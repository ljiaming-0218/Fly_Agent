"""One source table row per editable paragraph, with provenance in a sidecar."""

from collections import Counter
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import re
from uuid import uuid4

from .capture import Capture, PreparationError, save_metadata
from .citations import attach_source_links
from .parsing import Cell, Page, Prose, Table


DOMAIN_LABELS = {
    "0": "飞机类",
    "1": "负载类",
    "2": "遥控器类",
    "3": "机场类",
    "6": "中继类",
    "7": "电源类",
    "8": "基站类（网络基站，如 O4 地面站）",
    "9": "机场类（机场作为子设备接入网关设备时使用，如大疆机场 4）",
}


def domain_field(value: str) -> str:
    number = value.strip()
    label = DOMAIN_LABELS.get(number)
    return f"domain={number}（数字{number}表示{label}）" if label else f"domain={inline(value)}"


@dataclass
class Chunk:
    key: str
    text: str
    heading_path: list[str]
    anchor: str | None
    table_no: int
    row_start: int
    row_end: int
    subject: str
    aliases: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    chunk_id: str = ""


def digest(value) -> str:
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def inline(text: str, separator: str = "、") -> str:
    return separator.join(line.strip() for line in text.splitlines() if line.strip())


def meaningful(text: str) -> bool:
    return bool(text.strip()) and not re.fullmatch(r"[\s\-—–]+", text)


def sentence(text: str) -> str:
    return text.strip().rstrip("。；;，,") + "。" if meaningful(text) else ""


def product_text(subject: str, gateway: str, payload: str, remark: str, aliases: list[str]) -> str:
    text = f"飞行平台：{subject}"
    if aliases:
        text += f"，简称 {'、'.join(aliases)}"
    text += "。"
    gateway_name = inline(gateway)
    gap = " " if gateway_name.isascii() or re.match(r"[A-Za-z]", gateway_name) else ""
    relationship = f"{subject} 的网关设备为{gap}{gateway_name}" if meaningful(gateway) else ""
    # The remark explicitly names this dock, so resolve '机场自身' within this row.
    dock = re.search(r"搭配\s*(大疆机场\s*\d+)", remark)
    if dock and relationship:
        relationship += f"，搭配{dock.group(1)} 使用"
    text += sentence(relationship)
    if meaningful(payload):
        text += sentence(f"{subject} 的负载为 {inline(payload)}")
    # Remove documentation shorthand scaffolding while retaining actual conditions.
    for line in remark.splitlines():
        line = line.strip()
        if not meaningful(line) or "简称" in line or line.startswith("机型在后续文档中"):
            continue
        if dock:
            line = re.sub(r"搭配\s*" + re.escape(dock.group(1)) + r"(?:\s*使用)?[，,]?", "", line)
            line = line.replace("机场自身", dock.group(1) + " 自身")
        text += sentence(line)
    return text


def device_note(subject: str, note: str) -> str:
    if not meaningful(note):
        return ""
    lines = [line.strip().lstrip(">").strip() for line in note.splitlines() if line.strip()]
    combined = "、".join(lines)
    if combined.startswith("搭配"):
        combined = combined[2:].lstrip("、 ")
        return sentence(f"{subject} 搭配{combined} 使用")
    return sentence(f"{subject}：{inline(note, '；')}")


def gimbalindex_explanation(code: str, category: str = "") -> str:
    indexes = list(dict.fromkeys(re.findall(r"(?<![\d-])\d+-\d+-(\d+)(?![\d-])", code)))
    meanings = {
        "0": "对于 M300 RTK 机型，表示视线随机头朝前时的机身下方左云台，对于其他机型表示主云台",
        "1": "对于 M300 RTK 机型，表示视线随机头朝前时的机身下方右云台",
        "2": "对于 M300 RTK 机型，表示机身上方云台",
        "7": "表示 FPV 相机",
    }
    definitions = []
    for index in indexes:
        meaning = meanings.get(index, "为预留枚举值")
        # Dock camera rows also use 7; a general definition must not reclassify them.
        if index == "7" and "机场" in category:
            meaning = "的通用定义为 FPV 相机，本条记录中用于机场相机"
        definitions.append(f"gimbalindex={index} {meaning}")
    return sentence("其中，" + "；".join(definitions)) if definitions else ""


def camera_text(subject: str, category: str, domain: str, code: str, note: str) -> str:
    text = f"相机：{subject}。"
    if meaningful(category):
        text += sentence(f"{subject} 的产品类型为{inline(category)}")
    if meaningful(domain):
        text += sentence(f"{subject} 的 {domain_field(domain)}")
    lines = [line.strip() for line in code.splitlines() if line.strip()]
    if lines and lines[0] == "位于飞行器":
        positions = []
        for line in lines[1:]:
            match = re.fullmatch(r"(.+?)[：:]\s*(\d+-\d+-\d+)", line)
            if match:
                positions.append(f"位于飞行器{match.group(1)}时为 {match.group(2)}")
            else:
                positions.append(line)
        text += sentence(f"{subject} 的 type-subtype-gimbalindex：{'；'.join(positions)}")
    elif meaningful(code):
        text += sentence(f"{subject} 的 type-subtype-gimbalindex={inline(code, '；')}")
    if meaningful(note):
        note_lines = [line.strip() for line in note.splitlines() if line.strip()]
        if len(note_lines) == 2 and re.fullmatch(r"camera_position\s*[:：]\s*\d+", note_lines[1]):
            position = re.split(r"[:：]", note_lines[1], maxsplit=1)[1].strip()
            text += sentence(f"{subject} 对应{note_lines[0]}，camera_position={position}")
        else:
            text += sentence(f"{subject}：{inline(note, '；')}")
    return text + gimbalindex_explanation(code, category)


def make_table_chunk(table: Table, row: list[Cell | None], row_number: int) -> Chunk:
    def column(*names):
        return next((i for i, h in enumerate(table.headers) if any(n in h for n in names)), None)

    def value(index):
        return row[index].text if index is not None and row[index] else ""

    subject_column = column("飞行平台", "产品名称", "相机名称", "设备名称", "name")
    subject_column = subject_column if subject_column is not None else 0
    subject = inline(value(subject_column))
    gateway_column = column("网关设备")
    product_table = column("飞行平台") is not None and gateway_column is not None
    remark = value(column("备注"))
    aliases = list(dict.fromkeys(m.group(1).strip() for m in re.finditer(r"简称\s*[：:]\s*([^\n。；;]+)", remark)))
    if product_table:
        text = product_text(subject, value(gateway_column), value(column("负载")), remark, aliases)
    elif column("gimbalindex") is not None:
        text = camera_text(subject, value(column("产品类型")), value(column("domain")),
                           value(column("gimbalindex")), value(column("说明")))
    elif column("domain") is not None and column("sub_type") is not None:
        fields = []
        for name in ("type", "sub_type"):
            # 'type' is also a substring of 'sub_type'; match the main field explicitly.
            index = column("主类型") if name == "type" else column(name)
            if index is None and name == "type":
                index = next((i for i, h in enumerate(table.headers) if "type" in h and "sub_type" not in h), None)
            if meaningful(value(index)):
                fields.append(f"{name}={inline(value(index))}")
        domain = value(column("domain"))
        if meaningful(domain):
            text = f"{subject} 的 {domain_field(domain)}"
            if fields:
                text += f"，设备枚举为 {'、'.join(fields)}"
            text = sentence(text)
        else:
            text = sentence(f"{subject} 的设备枚举为 {'、'.join(fields)}")
        text += device_note(subject, value(column("说明")))
    else:
        text = sentence(subject)
        for index, header in enumerate(table.headers):
            if index != subject_column and meaningful(value(index)):
                text += sentence(f"{subject} 的{inline(header)}为 {inline(value(index), '；')}")

    issues = []
    for col, cell in enumerate(row):
        if cell is None:
            issues.append(f"第 {col + 1} 列缺少单元格，需核对原表结构。")
        else:
            issues.extend(cell.issues)
    identity = ["table", table.heading_path, table.headers, subject]
    if product_table:
        identity.append(value(gateway_column))
    if len(text) > 1000:
        issues.append("正文超过 1000 字符；入库前需检查 token 长度。")
    return Chunk(digest(identity), text, table.heading_path, table.anchor, table.number,
                 row_number, row_number, subject, aliases=aliases, issues=list(dict.fromkeys(issues)))


def build_chunks(page: Page) -> list[Chunk]:
    chunks = [make_table_chunk(item, row, number)
              for item in page.items if isinstance(item, Table)
              for number, row in enumerate(item.rows, 1)]
    # Equal codes and repeated names remain separate source records.
    counts = Counter()
    for chunk in chunks:
        key = chunk.key
        counts[key] += 1
        chunk.key = f"{key}:{counts[key]}"
    return chunks


def metadata_path(path: Path) -> Path:
    return path.with_suffix(".metadata.json")


def read_previous(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8-sig")
    previous = {}
    sidecar = metadata_path(path)
    if sidecar.exists():
        try:
            metadata = json.loads(sidecar.read_text(encoding="utf-8-sig"))
            entries = metadata["chunks"]
            paragraphs = re.split(r"\n\s*\n", text.strip()) if text.strip() else []
            if len(paragraphs) != len(entries):
                raise PreparationError("已有 Markdown 段落数量与元数据不一致；请同步调整元数据，未覆盖人工编辑。")
            for entry, paragraph in zip(entries, paragraphs):
                key = entry["source_key"]
                if not key or key in previous:
                    raise PreparationError("已有元数据存在缺失或重复的 source_key，未覆盖人工编辑。")
                previous[key] = {"chunk_id": entry["chunk_id"], "text": paragraph.strip()}
            return previous
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise PreparationError(f"已有文档元数据无效：{sidecar}；未覆盖人工编辑。") from exc
    # Migrate the original review format without losing existing record IDs.
    for match in re.finditer(r"^### 文本块 ([A-Za-z0-9_-]+)\s*$([\s\S]*?)(?=^### 文本块 |\Z)", text, re.MULTILINE):
        segment = match.group(2)
        meta = re.search(r"```json\s*\n([\s\S]*?)\n```", segment)
        body = re.search(r"^#### 文本\s*\n([\s\S]*?)^#### 待确认项", segment, re.MULTILINE)
        if not meta or not body:
            raise PreparationError(f"已有核验文档的块 {match.group(1)} 结构不完整；未覆盖人工编辑。")
        try:
            key = json.loads(meta.group(1))["source_key"]
        except (json.JSONDecodeError, KeyError) as exc:
            raise PreparationError("已有核验文档元数据无效；未覆盖人工编辑。") from exc
        if not key or key in previous:
            raise PreparationError("已有核验文档存在缺失或重复的 source_key，未覆盖该文档。")
        previous[key] = {"chunk_id": match.group(1), "text": body.group(1).strip()}
    if not previous:
        raise PreparationError(f"已有文件缺少可识别的配套元数据：{path}；为保护人工编辑，未覆盖。")
    return previous


def assign_ids(chunks: list[Chunk], slug: str, previous: dict[str, dict]) -> dict[str, list[str]]:
    used = {entry["chunk_id"] for entry in previous.values()}
    changes: dict[str, list[str]] = {"added": [], "changed": [], "unchanged": [], "removed": []}
    number = 0
    for chunk in chunks:
        if chunk.key in previous:
            old = previous[chunk.key]
            chunk.chunk_id = old["chunk_id"]
            changes["unchanged" if chunk.text == old["text"] else "changed"].append(chunk.chunk_id)
        else:
            while True:
                number += 1
                identifier = f"{slug}-{number:04d}"
                if identifier not in used:
                    break
            used.add(identifier)
            chunk.chunk_id = identifier
            changes["added"].append(identifier)
    keys = {chunk.key for chunk in chunks}
    changes["removed"] = [entry["chunk_id"] for key, entry in previous.items() if key not in keys]
    return changes


def review_metadata(page: Page, capture: Capture, chunks: list[Chunk], changes: dict) -> dict:
    tables = {item.number: item for item in page.items if isinstance(item, Table)}
    entries = []
    for number, chunk in enumerate(chunks, 1):
        table = tables[chunk.table_no]
        row = table.rows[chunk.row_start - 1]
        entries.append({
            "paragraph_number": number, "chunk_id": chunk.chunk_id,
            "parent_record_id": chunk.chunk_id + "-record", "source_key": chunk.key,
            "review_status": "pending", "chapter": page.title,
            "source_url": capture.source_url, "source_anchor": chunk.anchor,
            "heading_path": chunk.heading_path, "table_no": chunk.table_no,
            "row_start": chunk.row_start, "row_end": chunk.row_end,
            "source_snapshot_sha256": capture.sha256, "aliases": chunk.aliases,
            "alias_source": "原表备注明确提供" if chunk.aliases else None,
            "issues": chunk.issues, "token_length_checked": False,
            "raw_fields": [{"name": header, "value": cell.text if cell else None}
                           for header, cell in zip(table.headers, row)],
        })
    return {"format_version": 2, "title": page.title, "source_url": capture.source_url,
            "final_url": capture.final_url, "captured_at": capture.captured_at,
            "capture_method": capture.method, "source_snapshot_sha256": capture.sha256,
            "snapshot_directory": str(capture.directory.resolve()), "chunks": attach_source_links(entries),
            "source_notes": [asdict(item) for item in page.items if isinstance(item, Prose)],
            "warnings": page.warnings, "changes": changes}


def prepare_review(page: Page, capture: Capture, output: Path, slug: str) -> tuple[Path, dict]:
    previous = read_previous(output)
    chunks = build_chunks(page)
    changes = assign_ids(chunks, slug, previous)
    tables = [item for item in page.items if isinstance(item, Table)]
    expected = {(t.number, row) for t in tables for row in range(1, len(t.rows) + 1)}
    actual = {(c.table_no, c.row_start) for c in chunks}
    if expected != actual or len(chunks) != len(expected) or any(not c.text.strip() for c in chunks):
        raise PreparationError("来源覆盖校验失败，未生成核验文档。")
    if len({c.chunk_id for c in chunks}) != len(chunks):
        raise PreparationError("文本块 ID 重复，未生成核验文档。")

    output.parent.mkdir(parents=True, exist_ok=True)
    destination = output
    if output.exists():
        stamp = re.sub(r"[^0-9T]", "", capture.captured_at[:19])
        destination = output.with_name(f"{output.stem}.candidate-{stamp}-{uuid4().hex[:6]}.md")
    content = "\n\n".join(chunk.text for chunk in chunks) + "\n"
    metadata = review_metadata(page, capture, chunks, changes)
    # Exclusive creation protects files created by another process since the check.
    with metadata_path(destination).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    with destination.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)
    artifact = {"page": asdict(page), "chunks": [asdict(c) for c in chunks], "changes": changes}
    (capture.directory / "parsed.json").write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {"tables": len(tables), "data_rows": len(expected),
               "prose_items": len(metadata["source_notes"]), "chunks": len(chunks),
               "coverage": "100%", "review_status": "pending",
               "review_file": str(destination.resolve()),
               "metadata_file": str(metadata_path(destination).resolve()),
               "snapshot_directory": str(capture.directory.resolve()),
               "chunks_with_issues": sum(bool(c.issues) for c in chunks)}
    capture.metadata.update({"status": "prepared", "summary": summary})
    save_metadata(capture.directory, capture.metadata)
    return destination, summary
