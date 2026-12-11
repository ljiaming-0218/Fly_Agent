"""Hybrid retrieval, immutable release checks, degradation and complete pagination."""

import asyncio
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rag.knowledge.config import KnowledgeSettings
from rag.knowledge.corpus import approve_review, IndexingError
from rag.knowledge.releases import active_release, build_release
from rag.knowledge.search import KnowledgeSearch, reciprocal_rank_fusion
from rag.tests.test_knowledge_indexes import FakeDense, FakeEmbedder, make_review


class FusionTests(unittest.TestCase):
    def test_ranks_are_fused_once_per_route_with_deterministic_ties(self):
        hit = lambda name: {"chunk_id": name, "score": 99}
        results = reciprocal_rank_fusion({"dense": [hit("a"), hit("b"), hit("a")],
                                          "bm25": [hit("b"), hit("c")]})
        self.assertEqual([r["chunk_id"] for r in results], ["b", "a", "c"])
        self.assertAlmostEqual(results[0]["rrf_score"], 1 / 62 + 1 / 61)
        self.assertEqual(results[0]["ranks"], {"dense": 2, "bm25": 1})
        self.assertEqual(reciprocal_rank_fusion({"dense": [], "bm25": []}), [])
        filtered = reciprocal_rank_fusion({"dense": [{"chunk_id": "a", "score": .4, "rank": 12}]})
        self.assertEqual(filtered[0]["ranks"], {"dense": 12})
        self.assertAlmostEqual(filtered[0]["rrf_score"], 1 / 72)


class SearchTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        review = make_review(root)
        approve_review(review, "approved test corpus")
        self.settings = KnowledgeSettings(data_dir=root / "data", bge_dimension=2, page_size=2)
        self.dense = FakeDense()
        self.dense.close = lambda: None
        self.embedder = FakeEmbedder()
        self.embedder.close = lambda: None
        build_release(self.settings, review, self.embedder, self.dense)
        self.search = KnowledgeSearch(self.settings, lambda _: self.embedder, lambda _: self.dense)

    async def asyncTearDown(self):
        if self.search.pending:
            await asyncio.gather(*self.search.pending, return_exceptions=True)
        self.temp.cleanup()

    async def test_both_routes_return_original_text_sources_and_ranks(self):
        result = await self.search.search("M5TD 用什么网关上云")
        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["degraded"])
        self.assertEqual(set(result["routes"]), {"dense", "bm25"})
        self.assertEqual(result["results"][0]["chunk_id"], "block-0")
        self.assertIn("DJI O4", result["results"][0]["content"])
        self.assertEqual(result["results"][0]["source_url"], "https://example.com/source")
        self.assertEqual(set(result["results"][0]["ranks"]), {"dense", "bm25"})
        self.assertNotIn("RRF", result["sources_markdown"])
        self.assertIn("source_label", result["results"][0])
        self.assertIn("source_text", result["results"][0])
        self.assertFalse({"title", "source_locator", "source_deep_url", "source_link_status"}
                         & result["results"][0].keys())

    async def test_dense_failure_degrades_to_bm25_and_no_match_stays_empty(self):
        with patch.object(self.dense, "search", side_effect=RuntimeError("offline")):
            result = await self.search.search("39-0-7")
            self.assertEqual(result["results"][0]["chunk_id"], "block-2")
            self.assertTrue(result["degraded"])
            self.assertEqual(result["routes"], ["bm25"])
            missing = await self.search.search("zzzzzz_unknown")
            self.assertEqual((missing["status"], missing["results"]), ("not_found", []))

    async def test_version_mismatch_rejects_all_results(self):
        original = self.dense.search
        def bad(*args):
            hits = deepcopy(original(*args))
            hits[0]["corpus_version"] = "different"
            return hits
        with patch.object(self.dense, "search", side_effect=bad):
            result = await self.search.search("M5TD")
        self.assertEqual((result["status"], result["results"]), ("unavailable", []))

    async def test_complete_codes_and_field_values_exclude_nearby_numeric_records(self):
        result = await self.search.search("39-0-7")
        self.assertEqual([r["chunk_id"] for r in result["results"]], ["block-2"])
        unknown = await self.search.search("39-0-700")
        self.assertEqual((unknown["status"], unknown["results"]), ("not_found", []))
        field = await self.search.search("domain = 0")
        self.assertEqual([r["chunk_id"] for r in field["results"]], ["block-0"])
        field_page = await self.search.search("这个domain=0是什么意思", mode="list")
        self.assertEqual([r["chunk_id"] for r in field_page["results"]], ["block-0"])

    async def test_list_pages_entire_corpus_without_dense_dependencies(self):
        with patch.object(self.dense, "search", side_effect=AssertionError("list must not recall")):
            first = await self.search.search("全部支持的型号", mode="list")
            second = await self.search.search("全部支持的型号", mode="list", offset=first["next_offset"])
        self.assertEqual(first["total"], 3)
        self.assertTrue(first["has_more"])
        self.assertFalse(second["has_more"])
        self.assertNotIn("RRF", first["sources_markdown"])
        self.assertEqual(len(first["results"] + second["results"]), 3)
        empty = await self.search.search("不存在的章节", mode="list", chapter="unknown")
        self.assertEqual(empty["results"], [])

    async def test_unscoped_list_never_pages_through_other_chapters(self):
        pointer, manifest, records, bm25 = active_release(self.settings)
        records = deepcopy(records)
        for record, chapter in zip(records, ("设备管理", "AI目标识别", "AI目标识别")):
            record["chapter"] = chapter
        with patch("rag.knowledge.search.active_release", return_value=(pointer, manifest, records, bm25)):
            inferred = await self.search.search("设备管理", mode="list")
            unknown = await self.search.search("全部支持的型号", mode="list")
        self.assertEqual({r["chapter"] for r in inferred["results"]}, {"设备管理"})
        self.assertEqual(inferred["total"], 1)
        self.assertEqual((unknown["status"], unknown["results"]), ("chapter_required", []))
        self.assertEqual(unknown["chapters"], ["设备管理", "AI目标识别"])

    async def test_guessed_chapter_returns_the_real_chapter_names(self):
        for mode in ("search", "list"):
            result = await self.search.search("错误码列表", mode=mode, chapter="错误码总览")
            self.assertEqual((result["status"], result["results"]), ("chapter_not_found", []))
            self.assertTrue(result["chapters"])

    async def test_disabled_invalid_and_unpublished_are_readable(self):
        self.assertEqual((await self.search.search("  "))["status"], "invalid_query")
        self.settings.enabled = False
        self.assertEqual((await self.search.search("M5TD"))["status"], "unavailable")
        self.settings.enabled = True
        (self.settings.data_dir / "active.json").unlink()
        self.assertEqual((await self.search.search("M5TD"))["status"], "unavailable")

    async def test_timeout_keeps_worker_slot_until_work_really_finishes(self):
        import threading
        started, release = threading.Event(), threading.Event()
        self.settings.search_timeout = .02
        self.search.slots = asyncio.Semaphore(1)
        def slow(*args):
            started.set()
            release.wait(2)
            return []
        with patch.object(self.search, "_dense_search", side_effect=slow):
            try:
                result = await self.search.search("M5TD")
                self.assertTrue(started.is_set())
                self.assertTrue(result["degraded"])
                self.assertTrue(self.search.slots.locked())
            finally:
                release.set()
                await asyncio.gather(*self.search.pending)
        self.assertFalse(self.search.slots.locked())
