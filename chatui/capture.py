"""Bounded, in-memory HTTP capture. Observe ASGI messages without buffering delivery."""

import json
import re
import time
from collections import OrderedDict
from collections import deque
from datetime import datetime, timezone
from uuid import uuid4

import httpx

from fastapi import Depends, HTTPException, Request
from fastapi.responses import JSONResponse

CAPTURE_PATHS = {"/chat/completions", "/v1/chat/completions"}
PREVIEW_BYTES = 32 * 1024
PREVIEW_EVENTS = 40


def bounded_preview(value):
    """Limit total displayed structure and text, including base64 and unknown fields."""
    budget = {"nodes": 1500, "text": 24000, "limited": False}

    def visit(item, depth=0):
        budget["nodes"] -= 1
        if depth > 12 or budget["nodes"] < 0 or budget["text"] <= 0:
            budget["limited"] = True
            return "… [预览省略]"
        if isinstance(item, str):
            keep = min(2000, budget["text"])
            budget["text"] -= min(len(item), keep)
            if len(item) > keep:
                budget["limited"] = True
                return item[:keep] + "… [预览省略]"
            return item
        if isinstance(item, (list, dict)):
            result = [] if isinstance(item, list) else {}
            entries = enumerate(item) if isinstance(item, list) else item.items()
            for index, (key, child) in enumerate(entries):
                if index >= 100 or budget["nodes"] <= 0 or budget["text"] <= 0:
                    budget["limited"] = True
                    break
                if isinstance(result, list):
                    result.append(visit(child, depth + 1))
                else:
                    # Oversized property names are also untrusted display text.
                    if len(key) > 256:
                        budget["limited"] = True
                        continue
                    budget["text"] -= len(key)
                    result[key] = visit(child, depth + 1)
            return result
        return item

    result = visit(value)
    return result, budget["limited"]


def parse_json(raw):
    try:
        value = json.loads(raw)
        # Invalid incoming JSON must remain inspectable in the raw view.
        json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        return value
    except (ValueError, UnicodeError, RecursionError):
        return None


def inspect_request(value):
    """Keep controls visible even when messages/images consume the body preview."""
    if not isinstance(value, dict):
        return None
    fields = list(value)[:100]
    parameters = {key: value[key] for key in fields if key not in ("messages", "message", "images")}
    result, limited = bounded_preview({"fields": fields, "parameters": parameters})
    result["limited"] = limited or len(value) > len(fields)
    result["complete"] = not result["limited"]
    return result


class CaptureStore:
    """Owned by one ASGI event loop; all mutations are synchronous."""

    def __init__(self, max_records=100, max_body_bytes=24 * 1024 * 1024,
                 max_total_bytes=128 * 1024 * 1024):
        self.records = OrderedDict()
        self.instance_id = uuid4().hex
        self.sequence = 0
        self.max_records = max_records
        self.max_body_bytes = max_body_bytes
        self.max_total_bytes = max_total_bytes
        self.total_bytes = 0
        self.evicted = 0

    def begin(self, scope, parent=None):
        if parent is None:
            self.sequence += 1
        record = {
            "id": uuid4().hex, "sequence": len(parent["_exchanges"]) + 1 if parent else self.sequence, "version": 0,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "method": scope["method"], "path": scope["path"],
            "client": (scope.get("client") or ["unknown"])[0],
            "status": "pending", "http_status": None, "duration_ms": None,
            "content_type": "", "model": "", "message_count": 0,
            "request_complete": False, "response_complete": False,
            "request_truncated": False, "response_truncated": False,
            "request_bytes": 0, "response_bytes": 0, "error": None,
            "_request": bytearray(), "_response": bytearray(),
            "_started": time.perf_counter(),
            "_exchanges": [],
            "_parent_id": parent["id"] if parent else None,
            "trace_supported": True,
        }
        if parent is None:
            self.records[record["id"]] = record
        elif parent["id"] in self.records:
            parent["_exchanges"].append(record)
            parent["version"] += 1
        self._trim()
        return record

    def retained_bytes(self, record):
        return len(record["_request"]) + len(record["_response"]) + sum(
            self.retained_bytes(child) for child in record["_exchanges"])

    def clear_bodies(self, record):
        record["_request"].clear()
        record["_response"].clear()
        for child in record["_exchanges"]:
            self.clear_bodies(child)

    def touch(self, record):
        record["version"] += 1
        parent = self.records.get(record.get("_parent_id"))
        if parent is not None:
            parent["version"] += 1

    def _trim(self):
        while self.records and (len(self.records) > self.max_records
                                or self.total_bytes > self.max_total_bytes):
            _, old = self.records.popitem(last=False)
            self.total_bytes -= self.retained_bytes(old)
            self.clear_bodies(old)
            self.evicted += 1

    def append(self, record, kind, data):
        if (record.get("_parent_id") or record["id"]) not in self.records:
            return
        record[kind + "_bytes"] += len(data)
        target = record["_" + kind]
        keep = data[:max(0, self.max_body_bytes - len(target))]
        target.extend(keep)
        self.total_bytes += len(keep)
        record[kind + "_truncated"] |= len(keep) < len(data)
        self.touch(record)
        self._trim()

    def finish(self, record):
        record["duration_ms"] = round((time.perf_counter() - record["_started"]) * 1000)
        if not record["error"] and "text/event-stream" in record["content_type"]:
            for event in sse_events(record["_response"].decode("utf-8", errors="replace")):
                if isinstance(event, dict) and "error" in event:
                    error = event["error"]
                    code = error.get("code") if isinstance(error, dict) else None
                    record["error"] = code if isinstance(code, str) else "stream_error"
                    break
        if record["error"]:
            record["status"] = "error"
        elif not record["response_complete"]:
            record["status"] = "interrupted"
        elif (record["http_status"] or 0) >= 400:
            record["status"] = "error"
        else:
            record["status"] = "complete"
        self.touch(record)

    def summary(self, record):
        result = {key: value for key, value in record.items() if not key.startswith("_")}
        if result["duration_ms"] is None:
            result["duration_ms"] = round((time.perf_counter() - record["_started"]) * 1000)
        return result

    def listing(self):
        return {"instance_id": self.instance_id, "latest_sequence": self.sequence,
                "preview_supported": True, "retained_body_bytes": self.total_bytes,
                "evicted": self.evicted, "max_records": self.max_records,
                "max_body_bytes": self.max_body_bytes,
                "max_total_bytes": self.max_total_bytes,
                "records": [self.summary(r) for r in reversed(self.records.values())]}

    def model_input(self, record_id):
        """Exact payloads the gateway sent to models, with image data elided."""
        record = self.records.get(record_id)
        if record is None:
            return None
        exchanges = []
        for child in record["_exchanges"]:
            raw = bytes(child["_request"]).decode("utf-8", errors="replace")
            payload = parse_json(raw)
            exchanges.append({
                "sequence": child["sequence"], "path": child["path"], "http_status": child["http_status"],
                "request_complete": child["request_complete"], "request_truncated": child["request_truncated"],
                "request_bytes": child["request_bytes"],
                "payload": elide_images(payload) if payload is not None else None,
                "raw": None if payload is not None else raw,
            })
        return {"id": record["id"], "version": record["version"], "exchanges": exchanges,
                "context_compaction": record.get("context_compaction")}

    def request_body(self, record_id):
        """The full incoming request body, every field kept; only image base64 is elided."""
        record = self.records.get(record_id)
        if record is None:
            return None
        raw = bytes(record["_request"]).decode("utf-8", errors="replace")
        payload = parse_json(raw) if record["request_complete"] and not record["request_truncated"] else None
        return {"id": record["id"], "request_complete": record["request_complete"],
                "request_truncated": record["request_truncated"], "request_bytes": record["request_bytes"],
                "payload": elide_images(payload) if payload is not None else None,
                "raw": None if payload is not None else raw}

    def detail(self, record_id, preview=False):
        record = self.records.get(record_id)
        if record is None:
            return None
        return self.record_detail(record, preview)

    def record_detail(self, record, preview=False):
        result = self.summary(record)
        result["context_compaction"] = record.get("context_compaction")
        result["exchanges"] = [self.record_detail(child, preview) for child in record["_exchanges"]]
        result["preview_only"] = preview
        result["request_inspection"] = record.get("_request_inspection")
        result["tool_history_preview"] = record.get("_tool_history_preview")
        is_stream = "text/event-stream" in record["content_type"]
        for kind in ("request", "response"):
            body = record["_" + kind]
            limited = preview and len(body) > PREVIEW_BYTES
            tail = kind == "response" and is_stream
            sample = (body[-PREVIEW_BYTES:] if tail else body[:PREVIEW_BYTES]) if preview else body
            raw = sample.decode("utf-8", errors="replace")
            if limited and tail:
                # A suffix can start inside an event or a multibyte character.
                boundary = re.search(r"\r\n\r\n|\n\n|\r\r", raw)
                raw = raw[boundary.end():] if boundary else ""
            result[kind + "_raw"] = raw
            value = parse_json(raw) if raw and not limited and not (tail and is_stream) else None
            if preview and value is not None:
                value, shortened = bounded_preview(value)
                limited |= shortened
            result[kind] = value
            result[kind + "_preview_limited"] = limited
        if is_stream:
            # Retain SSE exactly; decoded events are a separate inspection view.
            events = sse_events(result["response_raw"])
            if preview:
                recent = deque(maxlen=PREVIEW_EVENTS)
                count = 0
                for event in events:
                    recent.append(event)
                    count += 1
                result["response_events"], shortened = bounded_preview(list(recent))
                result["response_preview_limited"] |= shortened or count > PREVIEW_EVENTS
            else:
                result["response_events"] = list(events)
        return result


def elide_images(value):
    """Ollama images are bare base64 strings; data URLs appear in DeepSeek content parts."""
    def describe(text):
        return f"<图片 base64 已省略，{len(text) * 3 // 4 // 1024} KiB>"
    if isinstance(value, list):
        return [elide_images(item) for item in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key == "images" and isinstance(item, list):
                result[key] = [describe(image) if isinstance(image, str) else image for image in item]
            elif key == "url" and isinstance(item, str) and item.startswith("data:image/"):
                result[key] = item.split(",", 1)[0] + "," + describe(item)
            else:
                result[key] = elide_images(item)
        return result
    return value


def sse_events(raw):
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
    for frame in normalized.split("\n\n")[:-1]:
        lines = [line[5:].removeprefix(" ") for line in frame.split("\n")
                 if line.startswith("data:")]
        if lines:
            data = "\n".join(lines)
            value = parse_json(data)
            yield value if value is not None else data


class CapturedModelStream(httpx.AsyncByteStream):
    def __init__(self, response, capture):
        self.response = response
        self.capture = capture

    async def __aiter__(self):
        try:
            async for data in self.response.aiter_bytes():
                self.capture.append(data)
                yield data
            self.capture.finish(complete=True)
        except BaseException as exc:
            self.capture.finish(error=exc)
            raise


class CapturedModelCall:
    def __init__(self, request, payload, path="/api/chat"):
        self.store = getattr(request.app.state, "capture_store", None)
        parent = getattr(request.state, "capture_record", None)
        self.record = None
        self.finished = False
        if self.store is not None and parent is not None:
            self.record = self.store.begin({"method": "POST", "path": path}, parent)
            self.store.append(self.record, "request", json.dumps(
                payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            self.record["request_complete"] = True
            self.record["request_representation"] = "JSON payload"

    def headers(self, response):
        if self.record is not None:
            self.record["http_status"] = response.status_code
            self.record["content_type"] = response.headers.get("content-type", "")
            self.store.touch(self.record)

    def append(self, data):
        if self.record is not None:
            self.store.append(self.record, "response", data)

    def finish(self, complete=False, error=None):
        if self.record is not None and not self.finished:
            self.finished = True
            self.record["response_complete"] = complete
            self.record["error"] = type(error).__name__ if error else None
            self.store.finish(self.record)

    async def lines(self, response):
        if self.record is not None:
            self.record["response_representation"] = "HTTP decoded body bytes"
        decoded = httpx.Response(response.status_code,
            headers={"content-type": response.headers.get("content-type", "")},
            stream=CapturedModelStream(response, self))
        try:
            async for line in decoded.aiter_lines():
                yield line
        finally:
            await decoded.aclose()


class CaptureMiddleware:
    def __init__(self, app, store):
        self.app = app
        self.store = store

    async def __call__(self, scope, receive, send):
        if (scope["type"] != "http" or scope["method"] != "POST"
                or scope["path"].rstrip("/") not in CAPTURE_PATHS):
            return await self.app(scope, receive, send)
        record = self.store.begin(scope)
        scope.setdefault("state", {})["capture_record"] = record

        async def observed_receive():
            message = await receive()
            if message["type"] == "http.request":
                self.store.append(record, "request", message.get("body", b""))
                if not message.get("more_body", False):
                    record["request_complete"] = True
                    parsed = parse_json(record["_request"])
                    if isinstance(parsed, dict):
                        record["_request_inspection"] = inspect_request(parsed) if not record["request_truncated"] else None
                        model = parsed.get("model")
                        record["model"] = model if isinstance(model, str) else ""
                        messages = parsed.get("messages")
                        record["message_count"] = len(messages) if isinstance(messages, list) else 0
                        if isinstance(messages, list) and not record["request_truncated"]:
                            record["_tool_history_preview"] = bounded_preview([
                                {"message_index": index, "message": message}
                                for index, message in enumerate(messages)
                                if isinstance(message, dict) and message.get("role") in ("assistant", "tool")
                            ])
            return message

        async def observed_send(message):
            if message["type"] == "http.response.start":
                record["http_status"] = message["status"]
                record["content_type"] = dict(message.get("headers", [])).get(
                    b"content-type", b"").decode("latin-1")
                record["version"] += 1
            elif message["type"] == "http.response.body":
                self.store.append(record, "response", message.get("body", b""))
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                record["response_complete"] = True

        try:
            await self.app(scope, observed_receive, observed_send)
        except BaseException as exc:
            record["error"] = type(exc).__name__
            raise
        finally:
            self.store.finish(record)


def install_capture(app, authorize):
    store = CaptureStore()
    app.state.capture_store = store
    app.add_middleware(CaptureMiddleware, store=store)

    async def local_only(request: Request):
        if not request.client or request.client.host not in ("127.0.0.1", "::1"):
            raise HTTPException(403, "抓取记录仅允许网关本机读取，请在网关机器运行 chatui/server.py")

    dependencies = [Depends(local_only), Depends(authorize)]

    @app.get("/debug/captures", dependencies=dependencies, include_in_schema=False)
    async def captures():
        return JSONResponse(store.listing(), headers={"Cache-Control": "no-store"})

    @app.get("/debug/captures/{record_id}/model-input", dependencies=dependencies, include_in_schema=False)
    async def capture_model_input(record_id: str):
        result = store.model_input(record_id)
        if result is None:
            raise HTTPException(404, "记录不存在或已超出内存保留范围")
        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    @app.get("/debug/captures/{record_id}/request-body", dependencies=dependencies, include_in_schema=False)
    async def capture_request_body(record_id: str):
        result = store.request_body(record_id)
        if result is None:
            raise HTTPException(404, "记录不存在或已超出内存保留范围")
        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    @app.get("/debug/captures/{record_id}", dependencies=dependencies, include_in_schema=False)
    async def capture_detail(record_id: str, preview: bool = False):
        result = store.detail(record_id, preview=preview)
        if result is None:
            raise HTTPException(404, "记录不存在或已超出内存保留范围")
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
