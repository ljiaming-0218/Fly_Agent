"""Import selected manual sheets atomically; unchanged sources are a no-op."""

import argparse
import csv
import hashlib
import io
import json
import posixpath
import re
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urldefrag
from xml.etree import ElementTree as ET

from .config import DIRECTORY, RagSettings, load_settings
from .contracts import RagError
from .database import connect
from .extraction import normalize_code

NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
SHEETS = {"上云错误码": "cloud_error", "机场HMS告警": "hms_alert"}
OFFICIAL_ERROR_URL = "https://developer.dji.com/doc/cloud-api-tutorial/cn/error-code.html"
DESCRIPTION_LABELS = {
    "司空2/Pilot显示的信息", "错误码描述", "错误描述", "描述", "提示信息", "提示",
}
SOURCE_LABEL = "错误码描述来源"


def error_code_url(error_code: str, url: str = OFFICIAL_ERROR_URL) -> str:
    # 官网没有逐行锚点；文本片段让支持的浏览器定位并高亮对应错误码。
    return urldefrag(url)[0] + "#:~:text=" + quote(normalize_code(error_code), safe="")


def merge_description(fields: list[dict], description: str, url: str, error_code: str) -> list[dict]:
    url = error_code_url(error_code, url)
    result = [dict(field) for field in fields]
    found = False
    for field in result:
        if field["label"] in DESCRIPTION_LABELS:
            field["value"] = description
            found = True
    if not found:
        result.append({"label": "错误码描述", "value": description})
    provenance = next((field for field in result if field["label"] == SOURCE_LABEL), None)
    if provenance is None:
        result.append({"label": SOURCE_LABEL, "value": url})
    else:
        provenance["value"] = url
    return result


@dataclass
class ImportedSource:
    file: str
    sheet: str
    category: str
    sha256: str
    records: list[dict]


def cell_position(address: str) -> tuple[int, int]:
    match = re.fullmatch(r"([A-Z]+)([0-9]+)", address)
    if not match:
        raise ValueError("无效的Excel单元格位置")
    column = 0
    for char in match[1]:
        column = column * 26 + ord(char) - ord("A") + 1
    return int(match[2]), column


def make_source(file: str, sheet: str, category: str, sha256: str,
                grid: dict, merges: list[tuple]) -> ImportedSource:
    header_row = next((row for row in sorted(grid) if grid[row].get(1, "").strip() == "错误码"), None)
    if header_row is None:
        raise ValueError(f"{sheet} 未找到错误码表头")
    headers = {col: label.strip() for col, label in grid[header_row].items() if label.strip()}
    if len(headers) < 2 or len(headers.values()) != len(set(headers.values())):
        raise ValueError(f"{sheet} 表头缺失或重名")
    max_column = max(headers)
    code_groups = {}
    # Expand only explicit merged cells; ordinary blank cells stay missing.
    for first_row, first_col, last_row, last_col in merges:
        if first_row <= header_row:
            continue
        value = grid.get(first_row, {}).get(first_col, "")
        if first_col == last_col == 1:
            code_groups[first_row] = last_row
        for row in range(first_row, last_row + 1):
            for col in range(first_col, min(last_col, max_column) + 1):
                grid.setdefault(row, {}).setdefault(col, value)
    records = []
    covered_until = header_row
    for row in sorted(grid):
        if row <= covered_until:
            continue
        try:
            code = normalize_code(grid[row].get(1, ""))
        except ValueError:
            continue
        last_row = code_groups.get(row, row)
        fields = []
        for col, label in sorted(headers.items()):
            values = list(dict.fromkeys(grid.get(index, {}).get(col, "")
                                        for index in range(row, last_row + 1)
                                        if grid.get(index, {}).get(col, "").strip()))
            fields.append({"label": label, "value": "\n".join(values) if values else None})
        records.append({"error_code": code, "fields": fields, "row_start": row, "row_end": last_row})
        covered_until = last_row
    if not records:
        raise ValueError(f"{sheet} 没有可导入的错误码记录")
    return ImportedSource(file, sheet, category, sha256, records)


def read_sources(path: Path) -> list[ImportedSource]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if path.suffix.lower() == ".csv":
        rows = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
        grid = {index: {col: value for col, value in enumerate(row, 1) if value}
                for index, row in enumerate(rows, 1)}
        return [make_source(path.name, "上云错误码", "cloud_error", digest, grid, [])]
    if path.suffix.lower() != ".xlsx":
        raise ValueError("手册只支持.xlsx或UTF-8 CSV文件")
    sources = []
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            strings = ["".join(text.text or "" for text in item.iterfind(".//s:t", NS))
                       for item in ET.fromstring(archive.read("xl/sharedStrings.xml")).findall("s:si", NS)]
        relations = {item.attrib["Id"]: item.attrib["Target"] for item in
                     ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))}
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        for sheet in workbook.findall("s:sheets/s:sheet", NS):
            name = sheet.attrib["name"]
            if name not in SHEETS:
                continue
            target = relations[sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]]
            location = target.lstrip("/") if target.startswith("/") else posixpath.normpath("xl/" + target)
            root = ET.fromstring(archive.read(location))
            grid = {}
            for row in root.findall("s:sheetData/s:row", NS):
                for cell in row.findall("s:c", NS):
                    row_index, col = cell_position(cell.attrib["r"])
                    value = cell.find("s:v", NS)
                    text = value.text or "" if value is not None else ""
                    if cell.attrib.get("t") == "s":
                        text = strings[int(text)] if text else ""
                    elif cell.attrib.get("t") == "inlineStr":
                        text = "".join(item.text or "" for item in cell.iterfind(".//s:t", NS))
                    if text:
                        grid.setdefault(row_index, {})[col] = text
            merges = [(*cell_position(item.attrib["ref"].split(":")[0]),
                       *cell_position(item.attrib["ref"].split(":")[-1]))
                      for item in root.findall("s:mergeCells/s:mergeCell", NS)]
            sources.append(make_source(path.name, name, SHEETS[name], digest, grid, merges))
    if {source.sheet for source in sources} != set(SHEETS):
        raise ValueError("工作簿必须包含上云错误码、机场HMS告警两个工作表；未写入数据库")
    return sources


def import_sources(settings: RagSettings, sources: list[ImportedSource], force: bool = False) -> list[dict]:
    connection = connect(settings)
    locked = False
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT GET_LOCK(%s, %s) AS acquired", ("fly_agent_manual_import", 5))
            locked = cursor.fetchone()["acquired"] == 1
            if not locked:
                raise ValueError("另一个手册导入正在执行，请稍后重试")
            # DDL runs before the data transaction (MySQL DDL commits implicitly).
            for statement in (DIRECTORY / "sql" / "001_schema.sql").read_text(encoding="utf-8").split(";"):
                if statement.strip():
                    cursor.execute(statement)
            connection.begin()
            report = []
            official_descriptions = None
            for source in sources:
                cursor.execute("SELECT id, content_sha256 FROM maintenance_sources "
                               "WHERE source_file = %s AND source_sheet = %s FOR UPDATE", (source.file, source.sheet))
                previous = cursor.fetchone()
                if previous and previous["content_sha256"] == source.sha256 and not force:
                    report.append({"sheet": source.sheet, "status": "unchanged", "records": len(source.records)})
                    continue
                # 同步过官网后，即使重导旧 Excel/CSV，描述仍以官网为准。
                # 必须在删除旧来源记录之前读取，并与后续写入共用同一事务和锁。
                if source.category == "cloud_error" and official_descriptions is None:
                    cursor.execute("SELECT r.error_code,r.fields_json FROM maintenance_records r "
                                   "JOIN maintenance_sources s ON s.id=r.source_id WHERE s.category=%s FOR UPDATE",
                                   ("cloud_error",))
                    official_descriptions = {}
                    for record in cursor.fetchall():
                        fields = json.loads(record["fields_json"])
                        if not any(field["label"] == SOURCE_LABEL
                                   and urldefrag(field["value"] or "")[0] == OFFICIAL_ERROR_URL
                                   for field in fields):
                            continue
                        description = next((field["value"] for field in fields
                                            if field["label"] in DESCRIPTION_LABELS and field["value"]), None)
                        if description is not None:
                            official_descriptions[record["error_code"]] = description
                if previous:
                    source_id = previous["id"]
                    cursor.execute("DELETE FROM maintenance_records WHERE source_id = %s", (source_id,))
                    cursor.execute("UPDATE maintenance_sources SET content_sha256 = %s, category = %s WHERE id = %s",
                                   (source.sha256, source.category, source_id))
                else:
                    cursor.execute("INSERT INTO maintenance_sources "
                                   "(source_file, source_sheet, category, content_sha256) VALUES (%s,%s,%s,%s)",
                                   (source.file, source.sheet, source.category, source.sha256))
                    source_id = cursor.lastrowid
                cursor.executemany("INSERT INTO maintenance_records "
                                   "(source_id,error_code,fields_json,row_start,row_end) VALUES (%s,%s,%s,%s,%s)", [
                    (source_id, row["error_code"], json.dumps(
                        merge_description(row["fields"], official_descriptions[row["error_code"]],
                                          OFFICIAL_ERROR_URL, row["error_code"])
                        if source.category == "cloud_error" and row["error_code"] in (official_descriptions or {})
                        else row["fields"], ensure_ascii=False), row["row_start"], row["row_end"])
                    for row in source.records
                ])
                report.append({"sheet": source.sheet, "status": "imported", "records": len(source.records)})
            connection.commit()
            return report
    except BaseException:
        connection.rollback()
        raise
    finally:
        try:
            if locked:
                with connection.cursor() as cursor:
                    cursor.execute("SELECT RELEASE_LOCK(%s)", ("fly_agent_manual_import",))
        finally:
            connection.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="导入维修错误码和HMS告警；相同文件重复执行不会重复入库")
    parser.add_argument("--file", type=Path, default=DIRECTORY.parent / "datas" / "DJI上云常见问题汇总.xlsx")
    parser.add_argument("--dry-run", action="store_true", help="只检查资料并统计，不连接数据库")
    parser.add_argument("--force", action="store_true", help="文件未变化时也重新导入所选来源")
    args = parser.parse_args()
    try:
        sources = read_sources(args.file)
        report = ([{"sheet": item.sheet, "status": "validated", "records": len(item.records)} for item in sources]
                  if args.dry_run else import_sources(load_settings(), sources, args.force))
        print(json.dumps({"file": args.file.name, "sources": report}, ensure_ascii=False))
        return 0
    except (OSError, ValueError, zipfile.BadZipFile, ET.ParseError, RagError) as exc:
        print(f"手册导入失败：{exc}", file=sys.stderr)
        return 1
    except Exception:
        print("手册导入失败：请检查MySQL连接、账号权限、表结构和数据库状态；数据事务已回滚。", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
