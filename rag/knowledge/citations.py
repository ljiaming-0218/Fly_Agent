"""Source locators use original table text; citation scores belong to a query."""

from collections import defaultdict
import re
from urllib.parse import quote, urldefrag, urlsplit


LEGACY_SOURCE_FIELDS = ("title", "source_locator", "source_deep_url", "source_link_status")


def normalized(text: str) -> str:
    return " ".join(text.split())


def source_label(record: dict) -> str:
    if record.get("source_label"):
        return normalized(record["source_label"])
    for field in record.get("raw_fields", []):
        if any(name in field["name"] for name in ("相机名称", "产品名称", "飞行平台", "设备名称", "name")):
            if field.get("value"):
                return normalized(field["value"])
    # Read old releases, but never emit their retired title field.
    return record.get("title") or record.get("chapter") or "网页资料"


def attach_source_links(records: list[dict]) -> list[dict]:
    """Check uniqueness against the full source, before filtering to the top hits.

    Emit only source_label and source_text. source_text is the URL-encoded text
    directive after ':~:text=', including disambiguating context when necessary.
    An empty string means no unique text locator. Never use rewritten content.
    """
    groups = defaultdict(list)
    for record in records:
        groups[urldefrag(record.get("source_url") or "")[0]].append(record)
    result = {}
    for base_url, group in groups.items():
        # Preserve order and line boundaries for immediate prefix/suffix context.
        lines = [[normalized(line) for field in row.get("raw_fields", [])
                  for line in (field.get("value") or "").splitlines() if normalized(line)] for row in group]
        source = " ".join(line for row_lines in lines for line in row_lines).casefold()
        for row, row_lines in zip(group, lines):
            label = source_label(row)
            candidates = sorted(range(len(row_lines)), key=lambda i: (row_lines[i] != label, i))
            locator = None
            for contextual in (False, True):
                for i in candidates:
                    text = row_lines[i]
                    if not text or re.fullmatch(r"[\s\-—–]+", text):
                        continue
                    contexts = [(None, None)] if not contextual else [
                        (None, row_lines[i + 1] if i + 1 < len(row_lines) else None),
                        (row_lines[i - 1] if i else None, None),
                        (row_lines[i - 1] if i else None,
                         row_lines[i + 1] if i + 1 < len(row_lines) else None)]
                    for prefix, suffix in contexts:
                        if contextual and not (prefix or suffix):
                            continue
                        needle = " ".join(v for v in (prefix, text, suffix) if v).casefold()
                        if source.find(needle) == source.rfind(needle) != -1:
                            locator = {"text": text, "prefix": prefix, "suffix": suffix}
                            break
                    if locator:
                        break
                if locator:
                    break
            directive = ""
            if "source_text" in row and urlsplit(base_url).scheme in ("https", "http"):
                # A persisted locator was checked before filtering the corpus.
                # Do not weaken or discard it when reading a subset/export.
                directive = row.get("source_text") or ""
            elif locator and urlsplit(base_url).scheme in ("https", "http"):
                # Hyphens are text-fragment grammar delimiters, including at the
                # boundaries of encoded text. quote() alone leaves them unescaped.
                encode = lambda value: quote(value, safe="").replace("-", "%2D")
                directive = encode(locator["text"])
                if locator["prefix"]:
                    directive = encode(locator["prefix"]) + "-," + directive
                if locator["suffix"]:
                    directive += ",-" + encode(locator["suffix"])
            result[row["chunk_id"]] = {
                **{key: value for key, value in row.items() if key not in LEGACY_SOURCE_FIELDS},
                "source_label": label, "source_text": directive}
    return [result[row["chunk_id"]] for row in records]


def source_link(record: dict) -> str:
    """Build a source URL from durable fields without storing a duplicate URL."""
    base_url = urldefrag(record.get("source_url") or "")[0]
    anchor = quote(record.get("source_anchor") or "", safe="")
    url = base_url + ("#" + anchor if anchor else "")
    if record.get("source_text") and urlsplit(base_url).scheme in ("http", "https"):
        url = base_url + "#" + anchor + ":~:text=" + record["source_text"]
    return url


SOURCE_DOCUMENT = "DJI 上云 API 文档"


def source_path(row: dict) -> str:
    """文档 / 章节 / 小节[ / 表n 第m行], mirroring the error-code "文件 / 工作表 / 第n行" line."""
    parts = [SOURCE_DOCUMENT]
    for value in [row.get("chapter"), *(row.get("heading_path") or [])]:
        value = normalized(str(value)) if value else ""
        if value and value not in parts:
            parts.append(value)
    label = normalized(row.get("source_label") or source_label(row))
    if label and label not in parts:
        parts.append(label)
    if row.get("table_no") and row.get("row_start"):
        start, end = row["row_start"], row.get("row_end") or row["row_start"]
        parts.append(f"表{row['table_no']} 第{start}行" if start == end else f"表{row['table_no']} 第{start}-{end}行")
    return " / ".join(parts)


def sources_markdown(rows: list[dict]) -> str:
    # rrf_score stays in the results for ranking/debugging; it is not shown to users.
    entries = {}
    seen = set()
    for row in rows:
        identifier = row["chunk_id"]
        if identifier in seen:
            continue
        seen.add(identifier)
        url = source_link(row)
        # Keep Markdown delimiters out of a destination, including old page URLs.
        url = url.replace(" ", "%20").replace("(", "%28").replace(")", "%29").replace("<", "%3C").replace(">", "%3E")
        linked = urlsplit(url).scheme in ("http", "https")
        note = "" if row.get("source_text") else (
            "（原文无法唯一定位，链接至" + ("章节" if row.get("source_anchor") else "页面") + "）")
        # Several chunks of one section share a path: one line, extra links as 片段n.
        entry = entries.setdefault(source_path(row), {"urls": [], "note": note})
        if linked and url not in entry["urls"]:
            entry["urls"].append(url)
    lines = []
    for path, entry in entries.items():
        text = re.sub(r"([\\\[\]])", r"\\\1", path)
        urls = entry["urls"]
        line = "来源：" + (f"[{text}]({urls[0]})" if urls else text)
        if len(urls) > 1:
            line += "（" + "、".join(f"[片段{n}]({u})" for n, u in enumerate(urls[1:], 2)) + "）"
        lines.append(line + entry["note"])
    # Blank lines keep one source per line in Markdown renderers.
    return "\n\n".join(lines)


def with_sources(content: str, rows: list[dict]) -> str:
    """Replace a model's trailing citation list with the retrieved rows verbatim."""
    content = re.split(r"(?m)^\s*(?:#{1,6}\s*)?(?:\*\*)?来源(?:\*\*)?\s*[：:]?\s*$", content, maxsplit=1)[0]
    # Models may imitate earlier replies and append their own "来源：…" lines.
    content = re.sub(r"(?:\n\s*(?:\*\*)?来源(?:\*\*)?[：:][^\n]*)+\s*$", "", content)
    for row in rows:
        identifier = re.escape(row["chunk_id"])
        content = re.sub(r"(?<![\w-])(?:chunk_id\s*[：:]\s*)?(?:\*\*)?" + identifier + r"(?:\*\*)?(?![\w-])", "", content)
    sources = sources_markdown(rows)
    return content.rstrip() + ("\n\n" + sources if sources else "")


class CitationSession:
    """The last search owns its ranks; list pages accumulate without fake RRF."""

    def __init__(self):
        self.rows = []
        self.mode = None
        self.version = None

    def add(self, evidence: dict) -> None:
        rows = evidence.get("results") or []
        if not rows:
            return
        mode = evidence.get("mode", "search")
        version = evidence.get("corpus_version")
        if mode != "list" or mode != self.mode or version != self.version:
            self.rows = list(rows)
        else:
            known = {row["chunk_id"] for row in self.rows}
            self.rows.extend(row for row in rows if row["chunk_id"] not in known)
        self.mode, self.version = mode, version
