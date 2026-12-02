"""Restore table spans and prose without inferring meanings for blank cells."""

from dataclasses import dataclass, field
import re
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup, NavigableString, Tag

from .capture import PreparationError

SELECTORS = (".theme-default-content", "article", "main", ".markdown-body", "[role=main]")
SKIP = {"script", "style", "nav", "aside", "footer", "header", "svg", "button"}


@dataclass
class Cell:
    text: str
    markdown: str
    origin_row: int
    origin_column: int
    rowspan: int = 1
    colspan: int = 1
    links: list[dict] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)


@dataclass
class Table:
    number: int
    heading_path: list[str]
    anchor: str | None
    headers: list[str]
    rows: list[list[Cell | None]]
    header_rows: int
    spans: list[dict]


@dataclass
class Prose:
    number: int
    heading_path: list[str]
    anchor: str | None
    text: str
    markdown: str
    links: list[dict]


@dataclass
class Page:
    title: str
    items: list[Table | Prose]
    warnings: list[str]


def plain(node: Tag) -> str:
    clone = BeautifulSoup(str(node), "html.parser")
    for tag in clone.select(".header-anchor, .external-link-icon-sr-only, svg, script, style"):
        tag.decompose()
    for br in clone.find_all("br"):
        br.replace_with("\n")
    for block in clone.find_all(["p", "div", "li", "pre"]):
        block.insert_before("\n")
        block.insert_after("\n")
    lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in clone.get_text().splitlines()]
    return "\n".join(line for line in lines if line).strip()


def links_in(node: Tag, base_url: str) -> tuple[list[dict], list[str]]:
    links, issues = [], []
    for link in node.find_all("a"):
        if "header-anchor" in link.get("class", []):
            continue
        href = link.get("href", "").strip()
        label = plain(link)
        if not href:
            issues.append(f"原网页“{label or '链接'}”的链接地址为空，未补造官网地址。")
            continue
        url = urljoin(base_url, href)
        if urlsplit(url).scheme not in {"http", "https"}:
            issues.append(f"原网页“{label}”链接不是 HTTP/HTTPS 地址，已仅保留文字。")
            continue
        item = {"text": label, "url": url}
        if item not in links:
            links.append(item)
    return links, issues


def md_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("<", "&lt;").replace(">", "&gt;")


def cell_markdown(text: str, links: list[dict]) -> str:
    result = md_escape(text).replace("\n", "<br>")
    for link in links:
        label = md_escape(link["text"]).replace("\n", "<br>")
        url = link["url"].replace(" ", "%20").replace("|", "%7C").replace("(", "%28").replace(")", "%29")
        if label and label in result:
            result = result.replace(label, f"[{label}]({url})", 1)
        else:
            result += f" [链接]({url})"
    return result


def content_root(soup: BeautifulSoup) -> Tag | None:
    for selector in SELECTORS:
        for candidate in soup.select(selector):
            if candidate.find("table"):
                return candidate
    # Plain exported documents often have no article container.
    if soup.body and soup.body.find("table"):
        return soup.body
    if soup.find("table"):
        return soup
    return None


def has_tables(html: str) -> bool:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(list(SKIP)):
        tag.decompose()
    root = content_root(soup)
    return root is not None and any(len(t.find_all("tr")) > 1 for t in root.find_all("table"))


def span_value(tag: Tag, name: str) -> int:
    try:
        value = int(tag.get(name, 1))
    except (ValueError, TypeError) as exc:
        raise PreparationError(f"无效的表格 {name} 值。") from exc
    if not 1 <= value <= 1000:
        raise PreparationError(f"表格 {name} 超出支持范围 1..1000。")
    return value


def parse_table(node: Tag, number: int, headings: list[str], anchor: str | None, base_url: str) -> Table:
    rows = [row for row in node.find_all("tr") if row.find_parent("table") is node]
    if len(rows) < 2:
        raise PreparationError(f"表 {number} 没有可解析的数据行。")
    grid: dict[tuple[int, int], Cell] = {}
    spans = []
    width = 0
    for row_number, row in enumerate(rows):
        col = 0
        for cell in row.find_all(["td", "th"], recursive=False):
            while (row_number, col) in grid:
                col += 1
            rowspan, colspan = span_value(cell, "rowspan"), span_value(cell, "colspan")
            if row_number + rowspan > len(rows):
                raise PreparationError(f"表 {number} 第 {row_number + 1} 行的合并范围超出表格。")
            links, issues = links_in(cell, base_url)
            text = plain(cell)
            entry = Cell(text, cell_markdown(text, links), row_number + 1, col + 1,
                         rowspan, colspan, links, issues)
            for r in range(row_number, row_number + rowspan):
                for c in range(col, col + colspan):
                    if (r, c) in grid:
                        raise PreparationError(f"表 {number} 存在重叠的合并单元格。")
                    grid[r, c] = entry
            if rowspan > 1 or colspan > 1:
                spans.append({"origin_row": row_number + 1, "origin_column": col + 1,
                              "rowspan": rowspan, "colspan": colspan})
            col += colspan
            width = max(width, col)

    header_rows = 0
    for row in rows:
        cells = row.find_all(["td", "th"], recursive=False)
        in_thead = row.find_parent("thead") is not None
        if in_thead or (cells and all(c.name == "th" for c in cells)):
            header_rows += 1
        else:
            break
    # DJI's first table uses td for its first (header) row. The assumption is
    # disclosed in the review document rather than silently treated as certain.
    header_rows = header_rows or 1
    matrix = [[grid.get((r, c)) for c in range(width)] for r in range(len(rows))]
    headers = []
    for col in range(width):
        labels = []
        for row in matrix[:header_rows]:
            label = row[col].text if row[col] else ""
            if label and label not in labels:
                labels.append(label)
        headers.append(" / ".join(labels).replace("\n", " ") or f"未命名列{col + 1}")
    return Table(number, headings.copy(), anchor, headers, matrix[header_rows:], header_rows, spans)


def semantic_nodes(root: Tag):
    for child in root.children:
        if isinstance(child, NavigableString):
            if str(child).strip():
                wrapper = BeautifulSoup("<p></p>", "html.parser").p
                wrapper.string = str(child)
                yield wrapper
            continue
        if not isinstance(child, Tag) or child.name in SKIP:
            continue
        if re.fullmatch(r"h[1-6]", child.name) or child.name in {"table", "p", "pre"}:
            yield child
        elif child.name == "li":
            own = BeautifulSoup(str(child), "html.parser").li
            for nested in own.find_all(["ul", "ol"]):
                nested.decompose()
            if plain(own):
                yield own
            for nested in child.find_all(["ul", "ol"], recursive=False):
                yield from semantic_nodes(nested)
        elif child.find(["table", "p", "pre", "li", "h1", "h2", "h3", "h4", "h5", "h6"]) is None:
            if plain(child):
                yield child
        else:
            yield from semantic_nodes(child)


def parse_page(html: str, base_url: str, title: str | None = None) -> Page:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.select(".header-anchor, .external-link-icon-sr-only, svg, script, style, nav, aside, footer, header"):
        tag.decompose()
    root = content_root(soup)
    if root is None:
        raise PreparationError("没有找到正文表格，请检查网页快照或使用浏览器渲染。")
    heading = soup.find("h1")
    page_title = title or (plain(heading) if heading else "") or (plain(soup.title) if soup.title else "网页文档")
    items: list[Table | Prose] = []
    headings: list[tuple[int, str]] = [(1, page_title)]
    anchor = None
    table_number, prose_number = 0, 0
    warnings = []
    for node in semantic_nodes(root):
        if re.fullmatch(r"h[1-6]", node.name):
            level, label = int(node.name[1]), plain(node)
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, label))
            anchor = node.get("id")
            continue
        path = [label for _, label in headings]
        if node.name == "table":
            table_number += 1
            items.append(parse_table(node, table_number, path, anchor, base_url))
        else:
            text = plain(node)
            if not text:
                continue
            links, issues = links_in(node, base_url)
            warnings.extend(issues)
            prose_number += 1
            items.append(Prose(prose_number, path, anchor, text, cell_markdown(text, links), links))
    if not any(isinstance(item, Table) and item.rows for item in items):
        raise PreparationError("正文没有可整理的数据行。")
    return Page(page_title, items, list(dict.fromkeys(warnings)))
