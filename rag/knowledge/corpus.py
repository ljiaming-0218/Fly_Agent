"""Freeze approved paragraphs without rewriting user-reviewed content."""

from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from uuid import uuid4

from .capture import PreparationError
from .citations import attach_source_links
from .review import metadata_path


class IndexingError(PreparationError):
    """A failed build must never replace the previously active release."""


def hash_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def hash_value(value) -> str:
    return hash_text(canonical(value))


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid4().hex)
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def build_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".index-build.lock"
    try:
        stream = lock.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise IndexingError(f"已有构建任务或遗留锁：{lock}。确认没有构建进程后才可删除该锁。") from exc
    try:
        with stream:
            stream.write(canonical({"pid": os.getpid(), "started_at": datetime.now(timezone.utc).isoformat()}))
        yield
    finally:
        lock.unlink(missing_ok=True)


def read_review(path: Path) -> tuple[list[str], dict]:
    try:
        text = path.read_text(encoding="utf-8-sig")
        meta = json.loads(metadata_path(path).read_text(encoding="utf-8-sig"))
        paragraphs = re.split(r"\n\s*\n", text.strip()) if text.strip() else []
        entries = meta["chunks"]
        if not paragraphs or len(paragraphs) != len(entries):
            raise IndexingError("正文段落数量与配套元数据不一致，不能导出。")
        ids, keys = set(), set()
        for number, (paragraph, entry) in enumerate(zip(paragraphs, entries), 1):
            if (entry["paragraph_number"] != number or not entry["chunk_id"] or
                    entry["chunk_id"] in ids or not entry["source_key"] or entry["source_key"] in keys):
                raise IndexingError("段落顺序、块 ID 或 source_key 无效/重复。")
            if not entry.get("source_url") or not entry.get("source_snapshot_sha256"):
                raise IndexingError(f"{entry['chunk_id']} 缺少来源。")
            if len(paragraph.encode("utf-8")) > 60000:
                raise IndexingError(f"{entry['chunk_id']} 超过 Milvus 正文字段限制。")
            ids.add(entry["chunk_id"])
            keys.add(entry["source_key"])
        return paragraphs, meta
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise IndexingError(f"无法读取完整的核验文档及元数据：{path}") from exc


def approve_review(path: Path, evidence: str) -> dict:
    """Invoke only after explicit user approval, never as part of an index build."""
    if not evidence.strip():
        raise IndexingError("批准操作需要记录用户确认依据。")
    paragraphs, meta = read_review(path)
    now = datetime.now(timezone.utc).isoformat()
    for text, entry in zip(paragraphs, meta["chunks"]):
        entry.update(review_status="approved", approved_content_sha256=hash_text(text),
                     approved_at=now, approval_evidence=evidence)
    meta["approval"] = {"approved_at": now, "evidence": evidence,
                        "review_sha256": hash_text(path.read_text(encoding="utf-8-sig"))}
    atomic_json(metadata_path(path), meta)
    return {"approved_chunks": len(paragraphs), "review_file": str(path.resolve())}


def approved_records(path: Path) -> list[dict]:
    paragraphs, meta = read_review(path)
    records = []
    # Locate against every original row, including rows excluded from indexing.
    entries = attach_source_links([
        {key: value for key, value in entry.items() if key != "source_text" or not entry.get("raw_fields")}
        for entry in meta["chunks"]])
    for text, entry in zip(paragraphs, entries):
        if entry.get("review_status") != "approved":
            continue
        content_hash = hash_text(text)
        if entry.get("approved_content_sha256") != content_hash:
            raise IndexingError(f"{entry['chunk_id']} 正文在批准后有修改，请重新人工确认该版本。")
        if not entry.get("approval_evidence"):
            raise IndexingError(f"{entry['chunk_id']} 缺少批准依据。")
        record = {key: entry.get(key) for key in (
            "chunk_id", "parent_record_id", "chapter", "source_url", "source_anchor",
            "heading_path", "table_no", "row_start", "row_end", "source_snapshot_sha256", "aliases",
            "source_label", "source_text", "kind", "asset_id", "extraction_method", "figures")}
        record.update(content=text, content_sha256=content_hash,
                      raw_fields=entry.get("raw_fields", []), review_status="approved")
        records.append(record)
    if not records:
        raise IndexingError("没有已批准的文本块。")
    return records


def corpus_version(records: list[dict]) -> str:
    return hash_value(records)


def write_records(path: Path, records: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(canonical(record) + "\n")


def read_records(path: Path) -> list[dict]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records or len({record["chunk_id"] for record in records}) != len(records):
        raise IndexingError("语料文件为空或 ID 重复。")
    if any(hash_text(record["content"]) != record["content_sha256"] for record in records):
        raise IndexingError("语料正文哈希不一致。")
    return records
