"""Build both indexes, verify the same corpus, then atomically publish one pointer."""

from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

from .bm25 import BM25Index, TOKENIZER_VERSION
from .citations import attach_source_links
from .config import KnowledgeSettings
from .corpus import (IndexingError, approved_records, atomic_json, build_lock, corpus_version,
                     hash_value, read_records, write_records)
from .milvus import SCHEMA_VERSION


def file_hash(path: Path) -> str:
    from hashlib import sha256
    return sha256(path.read_bytes()).hexdigest()


def validate_local(directory: Path, manifest: dict) -> tuple[list[dict], BM25Index]:
    for name in ("chunks.jsonl", "bm25.json"):
        if file_hash(directory / name) != manifest["files"][name]:
            raise IndexingError(f"发布文件被修改或损坏：{name}")
    records = read_records(directory / "chunks.jsonl")
    bm25 = BM25Index.load(directory / "bm25.json")
    version = corpus_version(records)
    expected = {r["chunk_id"]: r["content_sha256"] for r in records}
    if (version != manifest["corpus_version"] or bm25.payload["corpus_version"] != version or
            bm25.payload["content_hashes"] != expected or set(bm25.ids) != set(expected) or
            len(records) != manifest["chunks"]):
        raise IndexingError("BM25、语料及发布清单不一致。")
    return records, bm25


def active_release(settings: KnowledgeSettings) -> tuple[Path, dict, list[dict], BM25Index]:
    try:
        pointer = json.loads((settings.data_dir / "active.json").read_text(encoding="utf-8"))
        directory = settings.data_dir / "releases" / pointer["directory"]
        if directory.resolve().parent != (settings.data_dir / "releases").resolve():
            raise IndexingError("活动版本路径无效。")
        if file_hash(directory / "manifest.json") != pointer["manifest_sha256"]:
            raise IndexingError("活动版本清单哈希不一致。")
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if (manifest["status"] != "ready" or manifest["release_id"] != pointer["release_id"] or
                manifest["milvus_uri"] != settings.milvus_uri):
            raise IndexingError("活动版本状态或 Milvus 地址与配置不一致。")
        records, bm25 = validate_local(directory, manifest)
        return directory, manifest, records, bm25
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise IndexingError("没有完整可用的知识库活动版本，请先构建两路索引。") from exc


def build_release(settings: KnowledgeSettings, review: Path, embedder, dense) -> dict:
    with build_lock(settings.data_dir):
        records = approved_records(review)
        texts = [r["content"] for r in records]
        lengths = embedder.token_lengths(texts)
        return _publish(settings, records, lengths, embedder.configuration, dense,
                        lambda: embedder.encode(texts))


def migrate_source_fields(settings: KnowledgeSettings, dense) -> dict:
    """Publish the two source fields, reusing vectors without calling BGE."""
    with build_lock(settings.data_dir):
        _, current, original, _ = active_release(settings)
        if current["embedding"]["dimension"] != settings.bge_dimension:
            raise IndexingError("现有向量维度与配置不同，不能复用向量迁移。")
        if hash_value(current["embedding"]) != current["embedding_version"]:
            raise IndexingError("现有编码配置与版本不一致，不能复用向量迁移。")
        records = attach_source_links(original)
        lengths = [current["token_lengths"][record["chunk_id"]] for record in records]
        return _publish(settings, records, lengths, current["embedding"], dense,
            lambda: dense.read_vectors(current["collection"], original, current["corpus_version"],
                                       current["embedding_version"]), verify_vectors=True)


def _publish(settings, records, lengths, embedding, dense, vectors_factory, *, verify_vectors=False):
    """Caller holds the build lock; publish only after both stores validate."""
    version = corpus_version(records)
    embedding_version = hash_value(embedding)
    identity = {"corpus_version": version, "embedding_version": embedding_version,
                "schema_version": SCHEMA_VERSION,
                "bm25": {"tokenizer": TOKENIZER_VERSION, "k1": 1.2, "b": 0.75}}
    release_id = hash_value(identity)
    if (settings.data_dir / "active.json").exists():
        try:
            _, current, current_records, _ = active_release(settings)
        except IndexingError:
            current = None
        if current and current["release_id"] == release_id:
            dense.validate(current["collection"], current_records, version, embedding_version)
            return {**current, "reused": True}

    attempt = release_id[:24] + "-" + uuid4().hex[:12]
    directory = settings.data_dir / "releases" / attempt
    directory.mkdir(parents=True, exist_ok=False)
    collection = settings.milvus_prefix + "_" + attempt.replace("-", "_")
    manifest = {"format_version": 1, "schema_version": SCHEMA_VERSION,
                "release_id": release_id, "corpus_version": version,
                "embedding_version": embedding_version, "embedding": embedding,
                "bm25": identity["bm25"], "chunks": len(records), "collection": collection,
                "milvus_uri": settings.milvus_uri, "status": "building",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "token_lengths": {r["chunk_id"]: count for r, count in zip(records, lengths)},
                "max_tokens_observed": max(lengths), "files": {}}
    atomic_json(directory / "manifest.json", manifest)
    try:
        write_records(directory / "chunks.jsonl", records)
        BM25Index.build(records, version).save(directory / "bm25.json")
        manifest["files"] = {name: file_hash(directory / name) for name in ("chunks.jsonl", "bm25.json")}
        validate_local(directory, manifest)
        vectors = vectors_factory()
        dense.create(collection, records, vectors, version, embedding_version)
        dense.validate(collection, records, version, embedding_version)
        if verify_vectors and dense.read_vectors(collection, records, version, embedding_version) != vectors:
            raise IndexingError("迁移后的向量与原向量不一致，未切换活动版本。")
        manifest.update(status="ready", published_at=datetime.now(timezone.utc).isoformat())
        atomic_json(directory / "manifest.json", manifest)
        validate_local(directory, manifest)
        pointer = {"directory": attempt, "release_id": release_id,
                   "manifest_sha256": file_hash(directory / "manifest.json")}
        atomic_json(settings.data_dir / "active.json", pointer)
        return {**manifest, "reused": False}
    except Exception:
        manifest["status"] = "failed"
        atomic_json(directory / "manifest.json", manifest)
        # Keep candidates for diagnosis; the previously active pointer is untouched.
        raise


def validate_active(settings: KnowledgeSettings, dense) -> dict:
    _, manifest, records, _ = active_release(settings)
    dense.validate(manifest["collection"], records, manifest["corpus_version"], manifest["embedding_version"])
    return {"status": "ready", "chunks": len(records), "corpus_version": manifest["corpus_version"],
            "collection": manifest["collection"], "release_id": manifest["release_id"]}


def search_index(settings: KnowledgeSettings, query: str, route: str, limit: int = 5,
                 embedder=None, dense=None) -> list[dict]:
    if not query.strip():
        return []
    if not 1 <= limit <= 100:
        raise IndexingError("limit 必须在 1 到 100 之间。")
    _, manifest, records, bm25 = active_release(settings)
    mapping = {record["chunk_id"]: record for record in attach_source_links(records)}
    if route == "bm25":
        hits = bm25.search(query, limit)
    elif route == "dense" and embedder is not None and dense is not None:
        if hash_value(embedder.configuration) != manifest["embedding_version"]:
            raise IndexingError("查询与入库的 BGE 配置不同，请使用同一版本。")
        hits = dense.search(manifest["collection"], embedder.encode([query])[0], limit)
    else:
        raise IndexingError("请选择 bm25 或 dense 检索路由。")
    results = []
    for hit in hits:
        record = mapping.get(hit["chunk_id"])
        if (record is None or hit["corpus_version"] != manifest["corpus_version"] or
                (route == "dense" and (hit["content_sha256"] != record["content_sha256"] or
                                       hit["embedding_version"] != manifest["embedding_version"]))):
            raise IndexingError("检索结果与活动语料版本不一致。")
        results.append({**record, **hit, "route": route})
    return results
