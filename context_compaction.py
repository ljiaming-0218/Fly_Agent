"""Shared, provider-independent conversation compaction and expendable in-memory checkpoints."""

import asyncio
import hashlib
import json
import math
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Awaitable, Callable

from agents.super_agent import drop_earlier_tool_rounds, last_user_index, message_text

SUMMARY_FIELDS = ("goals", "entities", "constraints", "facts", "corrections", "pending")
SUMMARY_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": list(SUMMARY_FIELDS),
    "properties": {key: {"type": "array", "items": {"type": "string"}} for key in SUMMARY_FIELDS},
}
Summarize = Callable[[dict | None, list[dict], int], Awaitable[dict]]


class CompactionError(ValueError):
    """No replacement is safe; keep the original history and any previous checkpoint."""


def json_text(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def estimate_text_tokens(text: str) -> int:
    """Conservative shared approximation, not a provider tokenizer or a hard window guarantee."""
    # ASCII averages roughly 3 characters per token here; reserve 1.5 for other characters.
    ascii_chars = len(text.encode("ascii", errors="ignore"))
    return math.ceil(ascii_chars / 3 + (len(text) - ascii_chars) * 1.5)


def _data(message) -> dict:
    value = message.model_dump(exclude_none=True)
    if isinstance(value.get("content"), list):
        value["content"] = [
            part if part.get("type") == "text" else {
                "type": "image_omitted", "note": "历史图片未重新识别；仅保留已有文字分析，不得猜测图片内容。"}
            for part in value["content"]
        ]
    value.pop("reasoning_content", None)
    return value


def estimate_input_tokens(messages, tools=None) -> int:
    total = 3
    for message in messages:
        value = _data(message)
        # Images are never counted by their base64 size. Reserve space for vision input.
        if isinstance(message.content, list):
            total += 4096 * sum(part.type == "image_url" for part in message.content)
        if message.reasoning_content:
            value["reasoning_content"] = message.reasoning_content
        total += 8 + estimate_text_tokens(json_text(value))
    if tools:
        total += estimate_text_tokens(json_text([tool.model_dump(exclude_none=True) for tool in tools]))
    return total


@dataclass(frozen=True)
class CompactionPolicy:
    trigger_tokens: int = 600_000
    summary_tokens: int = 32_000
    keep_rounds: int = 4
    summary_batch_tokens: int = 200_000
    cache_entries: int = 128
    cache_bytes: int = 32 * 1024 * 1024
    cache_ttl_seconds: float = 3600

    def __post_init__(self):
        if (self.summary_tokens <= 0 or self.trigger_tokens <= self.summary_tokens
                or self.keep_rounds < 0 or self.summary_batch_tokens <= 0
                or self.cache_entries <= 0 or self.cache_bytes <= 0 or self.cache_ttl_seconds <= 0):
            raise ValueError("压缩阈值必须大于摘要预算，预算和缓存限制必须为正数，保留轮数不能为负数")


@dataclass(frozen=True)
class Checkpoint:
    covered_messages: int
    covered_rounds: int
    source_user_messages: int
    prefix_hash: str
    summary: dict
    expires: float
    size: int


@dataclass
class CompactionResult:
    messages: list
    stats: dict


class ContextCompactor:
    """Replace only completed history prefixes; checkpoints never own the source conversation."""

    def __init__(self, policy: CompactionPolicy, memory_header: str, clock=time.monotonic):
        self.policy, self.memory_header, self.clock = policy, memory_header, clock
        # Multiple content-addressed checkpoints permit retries and history branches without overwrites.
        self._cache: OrderedDict[tuple, Checkpoint] = OrderedDict()
        self._bytes = 0
        self._locks: dict[tuple, list] = {}

    @staticmethod
    def session_key(messages, user_id: str | None, session_id: str | None):
        if not session_id:
            return None
        instructions = json_text([m.model_dump(exclude_none=True) for m in messages if m.role == "system"])
        return (user_id or "", session_id, hashlib.sha256(instructions.encode()).hexdigest())

    @asynccontextmanager
    async def _session_lock(self, key):
        if key is None:
            yield
            return
        state = self._locks.setdefault(key, [asyncio.Lock(), 0])
        state[1] += 1
        try:
            async with state[0]:
                yield
        finally:
            state[1] -= 1
            if not state[1]:
                self._locks.pop(key, None)

    def _expire(self):
        now = self.clock()
        for key, entry in list(self._cache.items()):
            if entry.expires <= now:
                self._bytes -= self._cache.pop(key).size

    @staticmethod
    def _prefixes(messages, counts: set[int]):
        digest, count, result = hashlib.sha256(), 0, {}
        if not counts:
            return result
        maximum = max(counts)
        for index, message in enumerate(messages):
            if message.role == "system":
                continue
            digest.update(json_text(message.model_dump(exclude_none=True)).encode("utf-8"))
            digest.update(b"\n")
            count += 1
            if count in counts:
                result[count] = (digest.hexdigest(), index + 1)
            if count >= maximum:
                break
        return result

    def _find(self, messages, key):
        self._expire()
        if key is None:
            return None, 0
        current = last_user_index(messages)
        user_messages = sum(m.role == "user" for m in messages)
        candidates = [(cache_key, entry) for cache_key, entry in self._cache.items()
                      if cache_key[0] == key and entry.source_user_messages <= user_messages]
        prefixes = self._prefixes(messages, {entry.covered_messages for _, entry in candidates})
        for cache_key, entry in sorted(candidates, key=lambda pair: pair[1].covered_messages, reverse=True):
            digest, cut = prefixes.get(entry.covered_messages, (None, 0))
            if digest == entry.prefix_hash and current is not None and cut <= current:
                self._cache.move_to_end(cache_key)
                return entry, cut
        return None, 0

    def _summary_message(self, messages, summary):
        return type(messages[0]).model_construct(
            role="assistant", content=self.memory_header + "\n" + json_text(summary))

    def _replace(self, messages, cut, summary):
        # Instructions survive unchanged, including any system messages inside the archived prefix.
        return ([m for m in messages[:cut] if m.role == "system"]
                + [self._summary_message(messages, summary)] + list(messages[cut:]))

    def preview(self, messages, key):
        """Reuse verified memory for routing too, without creating a summary or mutating source messages."""
        entry, cut = self._find(messages, key)
        return self._replace(messages, cut, entry.summary) if entry else list(messages)

    def _store(self, key, entry):
        if key is None or entry.size > self.policy.cache_bytes:
            return
        cache_key = (key, entry.covered_messages, entry.prefix_hash)
        previous = self._cache.pop(cache_key, None)
        if previous:
            self._bytes -= previous.size
        self._cache[cache_key] = entry
        self._bytes += entry.size
        while len(self._cache) > self.policy.cache_entries or self._bytes > self.policy.cache_bytes:
            self._bytes -= self._cache.popitem(last=False)[1].size

    @staticmethod
    def _completed_rounds(messages):
        users = [i for i, m in enumerate(messages) if m.role == "user"]
        completed = []
        for start, end in zip(users, users[1:]):
            last = next((m for m in reversed(messages[start:end]) if m.role != "system"), None)
            if last is not None and last.role == "assistant" and not last.tool_calls and message_text(last).strip():
                completed.append((start, end))
        return completed

    def _records(self, messages):
        for message in messages:
            if message.role == "system":
                continue
            record = _data(message)
            if estimate_text_tokens(json_text(record)) <= self.policy.summary_batch_tokens:
                yield record
                continue
            # Keep oversized tool JSON intact as labelled text fragments, never as executable messages.
            text = json_text(record)
            width = max(1, self.policy.summary_batch_tokens // 3)
            parts = math.ceil(len(text) / width)
            for number, start in enumerate(range(0, len(text), width), 1):
                yield {"source_role": message.role, "part": number, "parts": parts,
                       "record_json_fragment": text[start:start + width]}

    async def _summarize(self, previous, messages, summarize):
        summary, batch, tokens, calls = previous, [], 0, 0

        async def consume(records):
            nonlocal summary, calls
            candidate = await summarize(summary, records, self.policy.summary_tokens)
            if (not isinstance(candidate, dict) or set(candidate) != set(SUMMARY_FIELDS)
                    or any(not isinstance(candidate[key], list)
                           or any(not isinstance(item, str) for item in candidate[key]) for key in SUMMARY_FIELDS)
                    or not any(item.strip() for key in SUMMARY_FIELDS for item in candidate[key])):
                raise CompactionError("摘要模型未返回有效的结构化历史摘要")
            try:
                json_text(candidate).encode("utf-8")
            except UnicodeEncodeError as exc:
                raise CompactionError("摘要模型返回了非法 Unicode 文本，原始历史未修改") from exc
            if estimate_text_tokens(json_text(candidate)) > self.policy.summary_tokens:
                raise CompactionError("历史摘要超过配置的 token 预算")
            summary, calls = candidate, calls + 1

        for record in self._records(messages):
            size = estimate_text_tokens(json_text(record)) + 8
            if batch and tokens + size > self.policy.summary_batch_tokens:
                await consume(batch)
                batch, tokens = [], 0
            batch.append(record)
            tokens += size
        if batch:
            await consume(batch)
        return summary, calls

    async def compact(self, messages, tools, summarize: Summarize, *, key=None, managed_tools=True):
        async with self._session_lock(key):
            return await self._compact(list(messages), tools, summarize, key, managed_tools)

    async def _compact(self, messages, tools, summarize, key, managed_tools):
        clean = drop_earlier_tool_rounds if managed_tools else list
        before = estimate_input_tokens(clean(messages), tools)
        entry, old_cut = self._find(messages, key)
        view = self._replace(messages, old_cut, entry.summary) if entry else messages
        prepared = clean(view)
        stats = {"status": "cached" if entry else "unchanged", "cache_hit": entry is not None,
                 "estimated_input_tokens_before": before,
                 "estimated_input_tokens_after": estimate_input_tokens(prepared, tools),
                 "trigger_tokens": self.policy.trigger_tokens, "summary_budget_tokens": self.policy.summary_tokens,
                 "covered_messages": entry.covered_messages if entry else 0,
                 "covered_rounds": entry.covered_rounds if entry else 0, "summary_calls": 0}
        if stats["estimated_input_tokens_after"] < self.policy.trigger_tokens:
            return CompactionResult(prepared, stats)
        current = last_user_index(messages)
        rounds = self._completed_rounds(messages)
        eligible = [(start, end) for start, end in rounds if start >= old_cut]
        keep = min(self.policy.keep_rounds, len(eligible))
        cut = eligible[-keep][0] if keep else current
        if cut is None:
            return CompactionResult(prepared, {**stats, "status": "protected_input"})
        # Recent rounds are a preference. Reserve the full summary budget while choosing a safe cut.
        while keep:
            protected = [m for m in messages[:cut] if m.role == "system"] + messages[cut:]
            if estimate_input_tokens(clean(protected), tools) + self.policy.summary_tokens < self.policy.trigger_tokens:
                break
            keep -= 1
            cut = eligible[-keep][0] if keep else current
        if cut <= old_cut or not any(m.role != "system" for m in messages[old_cut:cut]):
            return CompactionResult(prepared, {**stats, "status": "protected_input"})
        summary, calls = await self._summarize(entry.summary if entry else None, messages[old_cut:cut], summarize)
        result = clean(self._replace(messages, cut, summary))
        after = estimate_input_tokens(result, tools)
        if after >= stats["estimated_input_tokens_after"]:
            raise CompactionError("生成的摘要没有缩短历史；原始历史和已有摘要未被替换")
        count = sum(m.role != "system" for m in messages[:cut])
        digest, _ = self._prefixes(messages, {count})[count]
        checkpoint = Checkpoint(count, sum(end <= cut for _, end in rounds),
                                sum(m.role == "user" for m in messages), digest, summary,
                                self.clock() + self.policy.cache_ttl_seconds,
                                len(json_text(summary).encode("utf-8")) + 256)
        self._store(key, checkpoint)
        stats.update(status="compressed", estimated_input_tokens_after=after, covered_messages=count,
                     covered_rounds=checkpoint.covered_rounds, retained_completed_rounds=keep, summary_calls=calls,
                     summary_estimated_tokens=estimate_text_tokens(json_text(summary)))
        return CompactionResult(result, stats)
