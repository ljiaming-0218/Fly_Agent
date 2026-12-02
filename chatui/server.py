"""Local, read-only capture viewer for the running model gateway."""

import argparse
import json
import re
import socket
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.mjs": ("app.mjs", "text/javascript; charset=utf-8"),
    "/core.mjs": ("core.mjs", "text/javascript; charset=utf-8"),
    "/trace.mjs": ("trace.mjs", "text/javascript; charset=utf-8"),
    "/trace.css": ("trace.css", "text/css; charset=utf-8"),
    "/model-input.mjs": ("model-input.mjs", "text/javascript; charset=utf-8"),
    "/model-input.css": ("model-input.css", "text/css; charset=utf-8"),
    "/final-response.mjs": ("final-response.mjs", "text/javascript; charset=utf-8"),
    "/request-body.mjs": ("request-body.mjs", "text/javascript; charset=utf-8"),
}


class ExclusiveServer(ThreadingHTTPServer):
    """Fail to start when the port is taken, so a stale viewer never keeps answering."""

    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):  # Windows otherwise lets two processes share a port.
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Handler(BaseHTTPRequestHandler):
    server_version = "ChatCapture/2.0"

    def log_message(self, format, *args):
        pass  # Polling is quiet; prompts and credentials never enter access logs.

    def reply(self, status, data, content_type="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    def error(self, status, message):
        self.reply(status, json.dumps({"error": {"message": message}}, ensure_ascii=False).encode())

    def local_request(self):
        try:
            host = self.headers.get("Host", "")
            parsed = urlsplit("http://" + host)
            if parsed.hostname not in ("127.0.0.1", "localhost") or parsed.port != self.server.server_port:
                return False
            origin = self.headers.get("Origin")
            return not origin or origin == "http://" + host
        except ValueError:
            return False

    def do_GET(self):
        if not self.local_request():
            self.error(403, "仅允许从本地抓取查看页访问。")
            return
        path = urlsplit(self.path).path
        if path == "/favicon.ico":
            self.reply(204, b"", "image/x-icon")
            return
        if re.fullmatch(r"/api/captures(?:/[0-9a-f]{32}(?:/model-input|/request-body)?)?", path):
            query = parse_qs(urlsplit(self.path).query)
            self.read_captures(path, preview=query.get("preview") == ["1"])
            return
        asset = ASSETS.get(path)
        if not asset:
            self.error(404, "页面不存在。")
            return
        try:
            self.reply(200, (ROOT / asset[0]).read_bytes(), asset[1])
        except OSError:
            self.error(500, "静态文件读取失败，请确认 chatui 文件完整。")

    def do_HEAD(self):
        self.do_GET()

    def do_POST(self):
        self.error(405, "此页面只读取抓取记录。请到原有聊天网页发送消息。")

    def read_captures(self, path, preview=False):
        headers = {"Accept": "application/json"}
        if self.server.api_key:
            headers["Authorization"] = "Bearer " + self.server.api_key
        target = self.server.gateway + path.replace("/api/", "/debug/", 1)
        if preview:
            target += "?preview=true"
        request = Request(target, headers=headers)
        opener = build_opener(ProxyHandler({}), NoRedirect())
        try:
            with opener.open(request, timeout=10) as response:
                payload = json.loads(response.read())
            if path == "/api/captures":
                if not isinstance(payload, dict) or "records" not in payload:
                    raise ValueError("Unexpected gateway response")
                payload["gateway"] = self.server.gateway
            self.reply(200, json.dumps(payload, ensure_ascii=False).encode())
        except HTTPError as exc:
            status = exc.code
            exc.close()
            if status == 404:
                message = ("网关尚未加载抓取功能，请重启 python app.py 后重试。"
                           if path == "/api/captures" else "该记录已被淘汰或网关已重启。")
            elif status in (401, 403):
                message = "无法读取抓取记录，请确认查看页与网关运行在同一机器，并使用相同的 .env 配置后重启。"
            else:
                message = f"网关读取失败（HTTP {status}），请稍后重试。"
            self.error(status, message)
        except (URLError, TimeoutError, OSError):
            self.error(502, "未连接到网关，请先启动 python app.py；启动后本页会自动重连。")
        except (ValueError, UnicodeError):
            self.error(502, "网关未返回有效抓取数据，请检查网关地址和版本。")


def main():
    parser = argparse.ArgumentParser(description="查看现有聊天网页触发的网关请求和响应")
    parser.add_argument("--port", type=int, default=8088, help="本地查看页端口（默认 8088）")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port 必须为 1 到 65535")
    sys.path.insert(0, str(ROOT.parent))
    from app import load_settings

    settings = load_settings()
    try:
        server = ExclusiveServer(("127.0.0.1", args.port), Handler)
    except OSError as exc:
        sys.exit(f"端口 {args.port} 已被占用（{exc.strerror}）。请先关闭已在运行的查看页，"
                 f"或使用 --port 换一个端口。")
    server.gateway = f"http://127.0.0.1:{settings.port}"
    server.api_key = settings.api_key
    print(f"JSON 抓取查看页: http://127.0.0.1:{args.port}", flush=True)
    print(f"正在观察网关: {server.gateway}；请在现有聊天网页发起请求。", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

