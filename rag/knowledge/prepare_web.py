"""CLI: fetch one webpage and create a pending Markdown review document."""

import argparse
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

from .capture import PreparationError, capture_page, save_metadata
from .parsing import has_tables, parse_page
from .review import prepare_review

DIRECTORY = Path(__file__).resolve().parent
DEFAULT_URL = "https://developer.dji.com/doc/cloud-api-tutorial/cn/overview/product-support.html"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="采集单个网页，将表格逐行总结为自然语言段落，来源另存元数据。")
    parser.add_argument("url", nargs="?", default=DEFAULT_URL, help="源网页 URL，默认 DJI 产品支持页")
    parser.add_argument("--output", type=Path, help="核验 Markdown 路径；已有文件会生成候选版本")
    parser.add_argument("--snapshot-root", type=Path, default=DIRECTORY / "data" / "snapshots")
    parser.add_argument("--html", type=Path, help="从 UTF-8 HTML 快照整理，跳过网络请求")
    parser.add_argument("--title", help="覆盖配套元数据中的文档标题")
    parser.add_argument("--timeout", type=float, default=40, help="HTTP 和浏览器步骤超时秒数，默认 40")
    parser.add_argument("--http-only", action="store_true", help="只抓取 HTTP 内容，不启动浏览器")
    parser.add_argument("--browser-channel", choices=["auto", "msedge", "chrome", "chromium"], default="auto")
    args = parser.parse_args(argv)
    if not 0 < args.timeout <= 120:
        parser.error("--timeout 必须在 0 到 120 秒之间")
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", Path(urlsplit(args.url).path).stem).strip("-") or "web-document"
    output = args.output or DIRECTORY / "review" / f"{slug}.review.md"
    capture = None
    try:
        print("正在获取网页正文并保存来源快照……", file=sys.stderr)
        capture = capture_page(args.url, args.snapshot_root, slug, has_tables,
                               args.timeout, args.browser_channel, args.html, args.http_only)
        page = parse_page(capture.html, capture.final_url, args.title)
        destination, summary = prepare_review(page, capture, output, slug)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"已生成待核验文件：{destination.resolve()}", file=sys.stderr)
        return 0
    except (PreparationError, OSError, UnicodeError) as exc:
        if capture is not None:
            capture.metadata.update({"status": "failed", "error": str(exc)})
            save_metadata(capture.directory, capture.metadata)
        print(f"整理失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
