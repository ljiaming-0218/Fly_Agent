"""Index invariants through the same interfaces as the build and query CLI."""

from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx

from rag.knowledge.bm25 import BM25Index, tokenize
from rag.knowledge.config import KnowledgeSettings
from rag.knowledge.corpus import (IndexingError, approve_review, approved_records, atomic_json,
                                  build_lock, corpus_version, hash_text, hash_value)
from rag.knowledge.embeddings import BGEClient
from rag.knowledge.milvus import MilvusIndex, record_fields
from rag.knowledge.releases import (active_release, build_release, migrate_source_fields,
                                     search_index, validate_active)
from rag.knowledge.review import metadata_path


def make_review(root):
    path = root / "review.md"
    texts = ["Matrice 5TD 的网关为 DJI O4 地面站，搭配大疆机场 4。domain=0。",
             "Matrice 4TD 搭配大疆机场 3。", "相机编码为 39-0-7，gimbalindex=7 表示 FPV。"]
    path.write_text("\n\n".join(texts) + "\n", encoding="utf-8")
    entries = [{"chunk_id": f"block-{i}", "source_key": f"key-{i}", "paragraph_number": i + 1,
                "title": "产品支持", "chapter": "产品支持", "source_url": "https://example.com/source",
                "source_snapshot_sha256": "f" * 64, "aliases": ["M5TD"] if i == 0 else [],
                "review_status": "pending"} for i, text in enumerate(texts)]
    atomic_json(metadata_path(path), {"chunks": entries})
    return path


class FakeEmbedder:
    configuration = {"model": "test", "revision": "r1", "dimension": 2}

    def token_lengths(self, texts):
        return [len(t) for t in texts]

    def encode(self, texts):
        return [[1.0, 0.0] for _ in texts]


class FakeDense:
    def __init__(self):
        self.collections = {}
        self.vectors = {}
        self.fail = False

    def create(self, name, records, vectors, version, embedding_version):
        if self.fail:
            self.collections[name] = (records[:1], version, embedding_version)
            raise IndexingError("injected partial insert failure")
        self.collections[name] = (deepcopy(records), version, embedding_version)
        self.vectors[name] = deepcopy(vectors)

    def validate(self, name, records, version, embedding_version):
        if self.collections.get(name) != (records, version, embedding_version):
            raise IndexingError("version mismatch")

    def search(self, name, vector, limit=20):
        records, version, embedding_version = self.collections[name]
        return [{"chunk_id": r["chunk_id"], "content_sha256": r["content_sha256"],
                 "corpus_version": version, "embedding_version": embedding_version,
                 "score": 1.0, "rank": i + 1} for i, r in enumerate(records[:limit])]

    def read_vectors(self, name, records, version, embedding_version):
        self.validate(name, records, version, embedding_version)
        return deepcopy(self.vectors[name])


class ApprovalTests(unittest.TestCase):
    def test_export_is_exact_and_edit_after_approval_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = make_review(Path(temp))
            with self.assertRaises(IndexingError):
                approved_records(path)
            approve_review(path, "user confirmed this version")
            records = approved_records(path)
            self.assertEqual(len(records), 3)
            self.assertTrue(all("source_label" in row and "source_text" in row for row in records))
            self.assertTrue(all("title" not in row and "source_deep_url" not in row for row in records))
            self.assertEqual(records[0]["content"], path.read_text(encoding="utf-8").split("\n\n")[0])
            first_version = corpus_version(records)
            approve_review(path, "user reconfirmed")
            self.assertEqual(corpus_version(approved_records(path)), first_version)
            path.write_text(path.read_text(encoding="utf-8").replace("机场 4", "机场 9"), encoding="utf-8")
            with self.assertRaisesRegex(IndexingError, "批准后"):
                approved_records(path)

    def test_duplicate_ids_and_lock_reentry_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = make_review(root)
            meta = json.loads(metadata_path(path).read_text(encoding="utf-8"))
            meta["chunks"][1]["chunk_id"] = meta["chunks"][0]["chunk_id"]
            atomic_json(metadata_path(path), meta)
            with self.assertRaises(IndexingError):
                approve_review(path, "user approved")
            with build_lock(root):
                with self.assertRaises(IndexingError):
                    with build_lock(root):
                        pass
            self.assertFalse((root / ".index-build.lock").exists())


class BM25Tests(unittest.TestCase):
    def test_identifiers_chinese_aliases_and_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = make_review(root)
            approve_review(path, "approved")
            records = approved_records(path)
            index = BM25Index.build(records, corpus_version(records))
            for query in ("M5TD", "Ｍ５ＴＤ", "地面站", "domain=0", "Matrice 5TD"):
                self.assertEqual(index.search(query)[0]["chunk_id"], "block-0")
            self.assertEqual(index.search("39-0-7")[0]["chunk_id"], "block-2")
            self.assertEqual(index.search(""), [])
            self.assertEqual(index.search("nothing_matches_xyz"), [])
            self.assertTrue(all(hit["score"] > 0 for hit in index.search("机场")))
            output = root / "bm25.json"
            index.save(output)
            self.assertEqual(index.search("M5TD"), BM25Index.load(output).search("M5TD"))
            payload = json.loads(output.read_text(encoding="utf-8"))
            payload["document_lengths"][0] += 1
            atomic_json(output, payload)
            with self.assertRaises(IndexingError):
                BM25Index.load(output)
        self.assertIn("gimbalindex", tokenize("gimbalindex"))
        self.assertIn("camera_position=0", tokenize("camera_position = 0"))
        self.assertIn("39-0-7", tokenize("39-0-7"))


class PublicationTests(unittest.TestCase):
    def test_partial_dense_failure_preserves_old_active_and_retry_replaces_removed_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = make_review(root)
            approve_review(path, "approved")
            settings = KnowledgeSettings(data_dir=root / "data", bge_dimension=2)
            dense, embedder = FakeDense(), FakeEmbedder()
            first = build_release(settings, path, embedder, dense)
            pointer = (settings.data_dir / "active.json").read_bytes()
            repeated = build_release(settings, path, embedder, dense)
            self.assertTrue(repeated["reused"])
            self.assertEqual(first["collection"], repeated["collection"])
            meta = json.loads(metadata_path(path).read_text(encoding="utf-8"))
            meta["chunks"][1]["review_status"] = "rejected"
            atomic_json(metadata_path(path), meta)
            dense.fail = True
            with self.assertRaisesRegex(IndexingError, "partial"):
                build_release(settings, path, embedder, dense)
            self.assertEqual((settings.data_dir / "active.json").read_bytes(), pointer)
            self.assertEqual(validate_active(settings, dense)["chunks"], 3)
            self.assertEqual(search_index(settings, "M5TD", "bm25")[0]["chunk_id"], "block-0")
            dense.fail = False
            new = build_release(settings, path, embedder, dense)
            self.assertNotEqual(new["collection"], first["collection"])
            _, manifest, records, index = active_release(settings)
            self.assertEqual({r["chunk_id"] for r in records}, {"block-0", "block-2"})
            self.assertNotIn("block-1", index.ids)
            self.assertEqual(validate_active(settings, dense)["chunks"], 2)
            self.assertEqual(len(search_index(settings, "query", "dense", embedder=embedder, dense=dense)), 2)
            embedder.configuration = {**embedder.configuration, "revision": "r2"}
            with self.assertRaisesRegex(IndexingError, "BGE 配置"):
                search_index(settings, "query", "dense", embedder=embedder, dense=dense)

    def test_no_active_on_first_failure_and_tampered_release_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = make_review(root)
            approve_review(path, "approved")
            settings = KnowledgeSettings(data_dir=root / "data")
            dense = FakeDense()
            dense.fail = True
            with self.assertRaises(IndexingError):
                build_release(settings, path, FakeEmbedder(), dense)
            self.assertFalse((settings.data_dir / "active.json").exists())
            dense.fail = False
            build_release(settings, path, FakeEmbedder(), dense)
            directory, _, _, _ = active_release(settings)
            (directory / "chunks.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(IndexingError, "发布文件"):
                active_release(settings)


class SourceFieldMigrationTests(unittest.TestCase):
    def legacy_release(self, root):
        review = make_review(root)
        approve_review(review, "approved")
        legacy = approved_records(review)
        for number, record in enumerate(legacy):
            record.pop("source_label")
            record.pop("source_text")
            record.update(title="旧标题", raw_fields=[{"name": "产品名称", "value": f"相机-{number}"}])
        settings = KnowledgeSettings(data_dir=root / "data", bge_dimension=2)
        dense = FakeDense()
        with patch("rag.knowledge.releases.approved_records", return_value=legacy), \
                patch("rag.knowledge.releases.SCHEMA_VERSION", 1):
            first = build_release(settings, review, FakeEmbedder(), dense)
        return settings, dense, first

    def test_migration_preserves_content_vectors_and_old_files_and_is_repeatable(self):
        with tempfile.TemporaryDirectory() as temp:
            settings, dense, old = self.legacy_release(Path(temp))
            directory, _, original, _ = active_release(settings)
            snapshot = {path.name: path.read_bytes() for path in directory.iterdir()}
            with patch.object(FakeEmbedder, "encode", side_effect=AssertionError("must reuse vectors")):
                result = migrate_source_fields(settings, dense)
            self.assertNotEqual(result["collection"], old["collection"])
            self.assertEqual(result["embedding_version"], old["embedding_version"])
            self.assertNotEqual(result["corpus_version"], old["corpus_version"])
            _, _, records, _ = active_release(settings)
            self.assertEqual([r["content"] for r in records], [r["content"] for r in original])
            self.assertTrue(all("title" not in r and r["source_text"] for r in records))
            self.assertEqual(dense.vectors[result["collection"]], dense.vectors[old["collection"]])
            self.assertEqual({path.name: path.read_bytes() for path in directory.iterdir()}, snapshot)
            self.assertTrue(migrate_source_fields(settings, dense)["reused"])
            self.assertEqual(len(dense.collections), 2)
            self.assertEqual(search_index(settings, "M5TD", "bm25")[0]["source_label"], "相机-0")

    def test_partial_insert_and_vector_corruption_do_not_replace_active_pointer(self):
        with tempfile.TemporaryDirectory() as temp:
            settings, dense, old = self.legacy_release(Path(temp))
            pointer = (settings.data_dir / "active.json").read_bytes()
            dense.fail = True
            with self.assertRaisesRegex(IndexingError, "partial"):
                migrate_source_fields(settings, dense)
            self.assertEqual((settings.data_dir / "active.json").read_bytes(), pointer)
            dense.fail = False
            read_vectors = dense.read_vectors
            def corrupt(name, *args):
                vectors = read_vectors(name, *args)
                if name != old["collection"]:
                    vectors[0] = [0., 1.]
                return vectors
            with patch.object(dense, "read_vectors", side_effect=corrupt):
                with self.assertRaisesRegex(IndexingError, "迁移后的向量"):
                    migrate_source_fields(settings, dense)
            self.assertEqual((settings.data_dir / "active.json").read_bytes(), pointer)
            self.assertEqual(validate_active(settings, dense)["collection"], old["collection"])
            self.assertFalse(migrate_source_fields(settings, dense)["reused"])

    def test_wrong_dimension_is_rejected_before_writing_any_candidate(self):
        with tempfile.TemporaryDirectory() as temp:
            settings, dense, _ = self.legacy_release(Path(temp))
            settings.bge_dimension = 3
            pointer = (settings.data_dir / "active.json").read_bytes()
            with self.assertRaisesRegex(IndexingError, "维度"):
                migrate_source_fields(settings, dense)
            self.assertEqual((settings.data_dir / "active.json").read_bytes(), pointer)
            self.assertEqual(len(list((settings.data_dir / "releases").iterdir())), 1)


class MilvusSearchTests(unittest.TestCase):
    def test_new_schema_stores_two_source_fields_without_retired_metadata(self):
        client = Mock()
        client.has_collection.return_value = False
        index = MilvusIndex.__new__(MilvusIndex)
        index.client = client
        index.settings = SimpleNamespace(milvus_timeout=60, bge_dimension=2)
        record = {"chunk_id": "a", "content": "正文", "source_label": "相机", "source_text": "A%2DB",
                  "title": "旧标题", "source_deep_url": "旧链接", "source_locator": {"text": "old"},
                  "source_link_status": "text_fragment", "raw_fields": [{"name": "名称", "value": "相机"}],
                  "metadata": {"business": {"serial": "keep-me"}}}
        index.create("new", [record], [[1.0, 0.0]], "c", "e")
        names = {call.args[0] for call in client.create_schema.return_value.add_field.call_args_list}
        self.assertEqual(len(names), 12)
        self.assertIn("source_label", names)
        self.assertIn("source_text", names)
        self.assertNotIn("title", names)
        row = client.insert.call_args.args[1][0]
        self.assertEqual(row["source_text"], "A%2DB")
        self.assertEqual(row["metadata"], {"raw_fields": record["raw_fields"], "metadata": record["metadata"]})

    def test_legacy_metadata_drift_is_rejected_before_vector_reuse(self):
        index = MilvusIndex.__new__(MilvusIndex)
        index.client = Mock()
        index.settings = SimpleNamespace(milvus_timeout=60)
        record = {"chunk_id": "a", "content": "原文", "content_sha256": "h", "title": "标题",
                  "metadata": {"business": "original"}}
        stored = {field: record.get(field) or "" for field in
                  ("chunk_id", "parent_record_id", "content", "title", "chapter", "source_url", "content_sha256")}
        stored.update(corpus_version="c", embedding_version="e", metadata={"metadata": record["metadata"]})
        iterator = index.client.query_iterator.return_value
        iterator.next.side_effect = [[deepcopy(stored)], []]
        index.validate("old", [record], "c", "e")
        stored["metadata"]["milvus_only"] = "must not silently disappear"
        iterator.next.side_effect = [[stored], []]
        with self.assertRaisesRegex(IndexingError, "元数据"):
            index.validate("old", [record], "c", "e")

    def test_vector_export_joins_by_id_and_rejects_missing_or_invalid_vectors(self):
        index = MilvusIndex.__new__(MilvusIndex)
        index.client = Mock()
        index.settings = SimpleNamespace(milvus_timeout=60, bge_dimension=2)
        index.validate = Mock()
        records = [{"chunk_id": "a"}, {"chunk_id": "b"}]
        iterator = index.client.query_iterator.return_value
        iterator.next.side_effect = [[{"chunk_id": "b", "dense_vector": [0, 1]},
                                      {"chunk_id": "a", "dense_vector": [1, 0]}], []]
        self.assertEqual(index.read_vectors("old", records, "c", "e"), [[1., 0.], [0., 1.]])
        iterator.close.assert_called_once()
        for vector in ([1], [float("nan"), 0], [float("inf"), 0]):
            iterator.next.side_effect = [[{"chunk_id": "a", "dense_vector": vector}], []]
            with self.assertRaises(IndexingError):
                index.read_vectors("old", records[:1], "c", "e")
        iterator.next.side_effect = [[{"chunk_id": "b", "dense_vector": [0, 1]}], []]
        with self.assertRaisesRegex(IndexingError, "ID"):
            index.read_vectors("old", records, "c", "e")

    def test_named_primary_key_result_preserves_versions_and_rank(self):
        # PyMilvus 3 returns the schema's primary key instead of an "id" field.
        entity = {"chunk_id": "block-0", "content_sha256": "h",
                  "corpus_version": "c", "embedding_version": "e"}
        client = Mock()
        client.search.return_value = [[{"chunk_id": "block-0", "distance": 0.9,
                                        "entity": entity}]]
        index = MilvusIndex.__new__(MilvusIndex)
        index.client = client
        index.settings = SimpleNamespace(milvus_timeout=60)
        self.assertEqual(index.search("collection", [1.0, 0.0], 3),
                         [{**entity, "score": 0.9, "rank": 1}])
        self.assertIn("chunk_id", client.search.call_args.kwargs["output_fields"])


class EmbeddingTests(unittest.TestCase):
    def client(self, root, response, dimension=2, max_tokens=20):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "a": 1, "b": 2}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        path = root / "tokenizer.json"
        tokenizer.save(str(path))
        self.calls = []
        def handler(request):
            self.calls.append(request)
            return httpx.Response(200, json=response)
        client = httpx.Client(transport=httpx.MockTransport(handler))
        self.addCleanup(client.close)
        return BGEClient(KnowledgeSettings(tokenizer_path=path, bge_dimension=dimension,
                                          bge_max_tokens=max_tokens), client)

    def test_reorders_by_index_and_normalizes(self):
        with tempfile.TemporaryDirectory() as temp:
            client = self.client(Path(temp), {"model": "bge-m3", "data": [
                {"index": 1, "embedding": [0, 2]}, {"index": 0, "embedding": [3, 0]}]})
            self.assertEqual(client.encode(["a", "b"]), [[1.0, 0.0], [0.0, 1.0]])

    def test_invalid_vectors_indexes_model_and_long_input_fail(self):
        cases = [
            {"model": "wrong", "data": []},
            {"model": "bge-m3", "data": [{"index": 1, "embedding": [1, 0]}]},
            {"model": "bge-m3", "data": [{"index": 0, "embedding": [1]}]},
            {"model": "bge-m3", "data": [{"index": 0, "embedding": [0, 0]}]},
            {"model": "bge-m3", "data": [{"index": 0, "embedding": [True, 0]}]},
        ]
        with tempfile.TemporaryDirectory() as temp:
            for response in cases:
                with self.subTest(response=response):
                    client = self.client(Path(temp), response)
                    with self.assertRaises(IndexingError):
                        client.encode(["a"])
            client = self.client(Path(temp), {}, max_tokens=2)
            with self.assertRaisesRegex(IndexingError, "超过"):
                client.encode(["a b a"])
            self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
