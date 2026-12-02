"""Capture one public document, keeping HTTP and rendered evidence on disk."""

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import httpx


class PreparationError(Exception):
    """An actionable preparation failure, safe to display in the CLI."""


@dataclass
class Capture:
    source_url: str
    final_url: str
    captured_at: str
    method: str
    html: str
    sha256: str
    directory: Path
    metadata: dict


def validate_url(url: str) -> None:
    parsed = urlsplit(url)
    if parsed.scheme not in {"https", "http"} or not parsed.hostname or parsed.username or parsed.password:
        raise PreparationError("请提供完整的 HTTP/HTTPS 网页 URL，且不要包含账号密码。")


def new_directory(root: Path, slug: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = root / f"{slug}-{stamp}-{uuid4().hex[:8]}"
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def save_metadata(directory: Path, metadata: dict) -> None:
    (directory / "capture.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def render_page(url: str, timeout: float, channel: str) -> tuple[str, str]:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise PreparationError("网页需要浏览器渲染。请安装 rag/knowledge/requirements.txt 后重试。") from exc

    # Use an installed browser when possible; the default Playwright Chromium is
    # also supported after the user runs `python -m playwright install chromium`.
    channels = [channel] if channel != "auto" else ["msedge", "chrome", "chromium"]
    with sync_playwright() as playwright:
        failures = []
        browser = None
        for candidate in channels:
            try:
                browser = playwright.chromium.launch(
                    headless=True, **({"channel": candidate} if candidate != "chromium" else {})
                )
                break
            except Exception as exc:
                failures.append(f"{candidate}: {str(exc).splitlines()[0]}")
        if browser is None:
            raise PreparationError(
                "没有可用浏览器。可安装 Edge/Chrome，或运行 python -m playwright install chromium。\n"
                + "\n".join(failures)
            )
        try:
            page = browser.new_page(locale="zh-CN")
            page.set_default_timeout(timeout * 1000)
            response = page.goto(url, wait_until="domcontentloaded", timeout=timeout * 1000)
            if response is not None and response.status >= 400:
                raise PreparationError(f"浏览器访问返回 HTTP {response.status}。")
            page.wait_for_function(
                """() => Array.from(document.querySelectorAll('table')).some(
                    t => t.querySelectorAll('tr').length > 1)""",
                timeout=timeout * 1000,
            )
            # Wait for the table DOM to stop changing, without requiring unrelated
            # analytics or sockets to become network-idle.
            page.evaluate("""() => new Promise((resolve, reject) => {
                let elapsed = 0, stable = 0, last = '';
                const timer = setInterval(() => {
                    const now = Array.from(document.querySelectorAll('table'))
                        .map(t => t.outerHTML).join('');
                    stable = now === last ? stable + 1 : 0;
                    last = now; elapsed += 200;
                    if (stable >= 3) { clearInterval(timer); resolve(); }
                    else if (elapsed >= 10000) {
                        clearInterval(timer); reject(new Error('表格持续变化，无法确认快照完整性'));
                    }
                }, 200);
            })""")
            return page.content(), page.url
        finally:
            browser.close()


def capture_page(url: str, snapshot_root: Path, slug: str, has_tables,
                 timeout: float = 40, channel: str = "auto", html_file: Path | None = None,
                 http_only: bool = False) -> Capture:
    validate_url(url)
    directory = new_directory(snapshot_root, slug)
    metadata = {
        "source_url": url,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "status": "capturing",
        "page_updated_at": None,
        "attempts": [],
    }
    save_metadata(directory, metadata)
    try:
        final_url = url
        if html_file is not None:
            raw = html_file.read_bytes()
            html = raw.decode("utf-8-sig")
            (directory / "input.html").write_bytes(raw)
            method = "local_html"
            metadata["input_file"] = str(html_file.resolve())
            metadata["input_sha256"] = sha256(raw).hexdigest()
        else:
            html = ""
            try:
                with httpx.Client(follow_redirects=True, timeout=timeout,
                                  headers={"User-Agent": "FlyAgentKnowledge/1.0"}) as client:
                    response = client.get(url)
                (directory / "http-response.html").write_bytes(response.content)
                metadata["http_status"] = response.status_code
                metadata["http_sha256"] = sha256(response.content).hexdigest()
                response.raise_for_status()
                # Honor HTML charset metadata when the server omits its charset.
                from bs4 import UnicodeDammit
                html = UnicodeDammit(response.content, is_html=True).unicode_markup or ""
                final_url = str(response.url)
                metadata["attempts"].append({"method": "http", "has_tables": has_tables(html)})
            except httpx.HTTPError as exc:
                metadata["attempts"].append({"method": "http", "error": str(exc)})
                if http_only:
                    raise PreparationError(f"HTTP 抓取失败：{exc}") from exc
            method = "http"
            if not has_tables(html) and not http_only:
                save_metadata(directory, metadata)
                html, final_url = render_page(url, timeout, channel)
                method = "browser_rendered"
                metadata["attempts"].append({"method": method, "has_tables": has_tables(html)})

        (directory / "content.html").write_text(html, encoding="utf-8")
        digest = sha256((directory / "content.html").read_bytes()).hexdigest()
        metadata.update({"status": "captured", "method": method, "final_url": final_url,
                         "content_sha256": digest})
        if not has_tables(html):
            raise PreparationError("未获取到包含数据行的正文表格。已保存快照，未生成核验文档。")
        save_metadata(directory, metadata)
        return Capture(url, final_url, metadata["captured_at"], method, html, digest, directory, metadata)
    except Exception as exc:
        metadata.update({"status": "failed", "error": str(exc)})
        save_metadata(directory, metadata)
        if isinstance(exc, PreparationError):
            raise PreparationError(f"{exc}\n诊断目录：{directory.resolve()}") from exc
        raise PreparationError(f"采集失败：{exc}\n诊断目录：{directory.resolve()}") from exc
