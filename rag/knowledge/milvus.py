"""One immutable Milvus collection per release; no writes to active collections."""

import math

from .citations import LEGACY_SOURCE_FIELDS
from .config import KnowledgeSettings
from .corpus import IndexingError


SCHEMA_VERSION = 2
TEXT_FIELDS = (("parent_record_id", 300), ("content", 60000), ("source_label", 2000),
               ("source_text", 60000), ("chapter", 2000), ("source_url", 6000),
               ("content_sha256", 64), ("corpus_version", 64), ("embedding_version", 64))


def record_fields(record: dict) -> dict:
    row = {field: record.get(field) or "" for field in
           ("chunk_id", *(name for name, _ in TEXT_FIELDS if name not in ("corpus_version", "embedding_version")))}
    row["metadata"] = {key: value for key, value in record.items()
                       if key not in row and key not in LEGACY_SOURCE_FIELDS
                       and key not in ("corpus_version", "embedding_version", "dense_vector")}
    return row


class MilvusIndex:
    def __init__(self, settings: KnowledgeSettings):
        from pymilvus import MilvusClient
        self.settings = settings
        try:
            self.client = MilvusClient(uri=settings.milvus_uri,
                                       token=settings.milvus_token.get_secret_value(),
                                       timeout=settings.milvus_timeout)
        except Exception as exc:
            raise IndexingError("无法连接 Milvus，请先通过 Docker Compose 启动 knowledge profile。") from exc

    def close(self):
        self.client.close()

    def create(self, name: str, records: list[dict], vectors: list[list[float]],
               version: str, embedding_version: str) -> None:
        from pymilvus import DataType
        if len(records) != len(vectors):
            raise IndexingError("语料与向量数量不一致。")
        # Always a fresh name. If a prior interrupted attempt exists, leave it for inspection.
        if self.client.has_collection(name, timeout=self.settings.milvus_timeout):
            raise IndexingError("候选 collection 已存在，拒绝覆盖。")
        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=256)
        for field, length in TEXT_FIELDS:
            schema.add_field(field, DataType.VARCHAR, max_length=length)
        schema.add_field("metadata", DataType.JSON)
        schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=self.settings.bge_dimension)
        indexes = self.client.prepare_index_params()
        indexes.add_index(field_name="dense_vector", index_type="FLAT", metric_type="COSINE")
        self.client.create_collection(name, schema=schema, index_params=indexes,
                                      consistency_level="Strong", timeout=self.settings.milvus_timeout)
        rows = []
        for record, vector in zip(records, vectors):
            row = record_fields(record)
            row.update(corpus_version=version, embedding_version=embedding_version,
                       dense_vector=vector)
            rows.append(row)
        for start in range(0, len(rows), 64):
            self.client.insert(name, rows[start:start + 64], timeout=self.settings.milvus_timeout)
        self.client.flush(name, timeout=self.settings.milvus_timeout)
        self.client.load_collection(name, timeout=self.settings.milvus_timeout)

    def validate(self, name: str, records: list[dict], version: str, embedding_version: str) -> None:
        current_schema = all("source_label" in record and "source_text" in record for record in records)
        legacy_fields = ("chunk_id", "parent_record_id", "content", "title", "chapter",
                         "source_url", "content_sha256")
        fields = [*legacy_fields, "corpus_version", "embedding_version", "metadata"]
        if current_schema:
            actual = {field["name"] for field in self.client.describe_collection(name)["fields"]}
            expected_fields = {"chunk_id", "metadata", "dense_vector", *(field for field, _ in TEXT_FIELDS)}
            if actual != expected_fields:
                raise IndexingError("Milvus 字段结构与当前语料不一致。")
            fields = ["chunk_id", "metadata", *(field for field, _ in TEXT_FIELDS)]
        expected = {record["chunk_id"]: record for record in records}
        found = {}
        iterator = self.client.query_iterator(name, batch_size=256, filter="",
            output_fields=fields,
            timeout=self.settings.milvus_timeout)
        try:
            while batch := iterator.next():
                for row in batch:
                    if row["chunk_id"] in found:
                        raise IndexingError("Milvus 记录 ID 重复。")
                    found[row["chunk_id"]] = row
        finally:
            iterator.close()
        if set(found) != set(expected):
            raise IndexingError("Milvus 与语料的 ID 集合不一致。")
        for identifier, record in expected.items():
            row = found[identifier]
            if (row["content_sha256"] != record["content_sha256"] or row["content"] != record["content"] or
                    row["corpus_version"] != version or row["embedding_version"] != embedding_version):
                raise IndexingError(f"Milvus 正文或版本不一致：{identifier}")
            if current_schema and any(row.get(field) != value for field, value in record_fields(record).items()):
                raise IndexingError(f"Milvus 来源字段或元数据不一致：{identifier}")
            if not current_schema:
                legacy = {field: record.get(field) or "" for field in legacy_fields}
                legacy["metadata"] = {key: value for key, value in record.items() if key not in legacy_fields}
                if any(row.get(field) != value for field, value in legacy.items()):
                    raise IndexingError(f"Milvus 旧版来源字段或元数据与本地语料不一致：{identifier}")

    def read_vectors(self, name: str, records: list[dict], version: str,
                     embedding_version: str) -> list[list[float]]:
        """Read vectors by business ID, validating the immutable source first."""
        self.validate(name, records, version, embedding_version)
        found = {}
        iterator = self.client.query_iterator(name, batch_size=256, filter="",
            output_fields=["chunk_id", "dense_vector"], timeout=self.settings.milvus_timeout)
        try:
            while batch := iterator.next():
                for row in batch:
                    identifier = row["chunk_id"]
                    vector = [float(value) for value in row["dense_vector"]]
                    if (identifier in found or len(vector) != self.settings.bge_dimension or
                            not all(math.isfinite(value) for value in vector)):
                        raise IndexingError("Milvus 导出的向量重复、维度不符或包含无效数值。")
                    found[identifier] = vector
        finally:
            iterator.close()
        if set(found) != {record["chunk_id"] for record in records}:
            raise IndexingError("Milvus 导出的向量 ID 与语料不一致。")
        return [found[record["chunk_id"]] for record in records]

    def search(self, name: str, vector: list[float], limit: int = 20) -> list[dict]:
        result = self.client.search(name, data=[vector], anns_field="dense_vector", limit=limit,
            search_params={"metric_type": "COSINE", "params": {}},
            output_fields=["chunk_id", "content_sha256", "corpus_version", "embedding_version"],
            timeout=self.settings.milvus_timeout)
        return [{"chunk_id": hit["entity"]["chunk_id"], "score": float(hit["distance"]), "rank": rank,
                 **hit["entity"]} for rank, hit in enumerate(result[0], 1)]
