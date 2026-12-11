"""Original-text locators and query-scoped source presentation."""

from copy import deepcopy
import unittest
from urllib.parse import unquote

from rag.knowledge.citations import (CitationSession, LEGACY_SOURCE_FIELDS, attach_source_links,
                                     source_link, sources_markdown, with_sources)


def record(identifier, name, value="165-0-7", url="https://example.com/product"):
    return {"chunk_id": identifier, "title": "产品支持", "source_url": url,
            "source_anchor": "相机枚举值", "content": "改写后的答案，不是原网页文字。",
            "raw_fields": [{"name": "相机名称", "value": name}, {"name": "编码", "value": value}]}


class CitationTests(unittest.TestCase):
    def test_each_final_camera_gets_its_own_original_text_link(self):
        names = ["DJI Dock 4 舱外相机", "DJI Dock 4 舱内相机", "DJI Dock 舱外相机",
                 "DJI Dock 2 舱外相机", "DJI Dock 3 舱外相机"]
        records = [record(f"product-{i}", name) for i, name in enumerate(names)]
        before = deepcopy(records)
        linked = attach_source_links(records)
        self.assertEqual(records, before)  # Immutable corpus/hash input stays intact.
        self.assertEqual(len({source_link(r) for r in linked}), 5)
        for name, row in zip(names, linked):
            self.assertEqual(row["source_label"], name)
            self.assertEqual(unquote(row["source_text"]), name)
            self.assertTrue(all(field not in row for field in LEGACY_SOURCE_FIELDS))
            self.assertIn(":~:text=" + name, unquote(source_link(row)))
            self.assertNotIn(row["content"], unquote(source_link(row)))

    def test_same_name_gets_immediate_original_suffix_in_the_full_corpus(self):
        linked = attach_source_links([record("a", "Matrice 350 RTK", "DJI RC Plus"),
                                      record("b", "Matrice 350 RTK", "0")])
        self.assertNotEqual(source_link(linked[0]), source_link(linked[1]))
        # The second record cannot use its bare name just because it is the only top hit.
        self.assertIn(",-0", unquote(linked[1]["source_text"]))

    def test_identical_original_rows_fall_back_honestly_instead_of_inventing_text(self):
        rows = attach_source_links([record("a", "重复相机"), record("b", "重复相机")])
        self.assertTrue(all(r["source_text"] == "" for r in rows))
        self.assertNotIn(":~:text=", source_link(rows[0]))
        self.assertIn("原文无法唯一定位", sources_markdown(rows))

    def test_fragment_reserved_characters_and_unicode_are_encoded(self):
        row = attach_source_links([record("a", "型号-A,(外部)&相机 [甲]", url="https://example.com/p?x=1#old")])[0]
        self.assertIn("%2D", row["source_text"])
        self.assertIn("%2C", row["source_text"])
        self.assertIn("%26", row["source_text"])
        self.assertNotIn("#old", source_link(row))
        self.assertIn(r"\[甲\]", sources_markdown([row]))

    def test_exported_source_fields_reconstruct_the_link_without_raw_fields(self):
        row = attach_source_links([record("a", "型号-A,(外部)&相机 [甲]")])[0]
        exported = {key: row[key] for key in ("chunk_id", "source_url", "source_label", "source_text")}
        self.assertIn("#:~:text=" + row["source_text"], source_link(exported))
        self.assertEqual(attach_source_links([exported]), [exported])
        self.assertIn("%2D", source_link(exported))
        self.assertNotIn("%252D", source_link(exported))

    def test_stored_label_and_page_fallback_survive_without_a_title(self):
        row = {"chunk_id": "a", "source_url": "https://example.com/p", "source_label": "显示名称",
               "source_text": ""}
        self.assertEqual(attach_source_links([row]), [row])
        self.assertIn("显示名称](https://example.com/p)", sources_markdown([row]))
        self.assertIn("链接至页面", sources_markdown([row]))

    def test_stored_locator_survives_subset_and_mixed_raw_field_exports(self):
        rows = attach_source_links([record("a", "Matrice 350 RTK", "DJI RC Plus"),
                                    record("b", "Matrice 350 RTK", "0")])
        self.assertEqual(attach_source_links(rows[1:]), rows[1:])
        exported = {key: value for key, value in rows[1].items() if key != "raw_fields"}
        self.assertEqual(attach_source_links([rows[0], exported])[1], exported)

    def test_overlapping_matches_are_not_mistaken_for_unique_text(self):
        rows = attach_source_links([record("a", "aa", "x"), record("b", "aaa", "y")])
        self.assertNotEqual(unquote(rows[0]["source_text"]), "aa")

    def test_system_sources_replace_model_ids_links_and_fabricated_scores(self):
        rows = attach_source_links([record("product-79", "DJI Dock 4 舱外相机")])
        rows[0]["rrf_score"] = 1 / 61 + 1 / 62
        text = with_sources("相机编码为 165-0-7。\n\n## 来源\n\n旧链接 chunk_id: **product-79** RRF：99", rows)
        self.assertTrue(text.startswith("相机编码为 165-0-7。"))
        self.assertEqual(text.count("来源："), 1)
        self.assertNotIn("RRF", text)
        self.assertNotIn("product-79", text)
        self.assertNotIn("旧链接", text)
        self.assertNotIn("99", text)

    def test_source_lines_use_document_chapter_section_path(self):
        base = {"source_url": "https://example.com/dm", "source_anchor": "impl", "chapter": "设备管理",
                "heading_path": ["设备管理", "接口详细实现"], "source_label": "接口详细实现"}
        rows = [{**base, "chunk_id": "a", "source_text": "one"}, {**base, "chunk_id": "b", "source_text": "two"},
                {"chunk_id": "c", "source_url": "https://example.com/ps", "chapter": "产品支持",
                 "heading_path": ["产品支持", "格式说明"], "source_label": "Matrice 5TD",
                 "table_no": 1, "row_start": 3, "row_end": 3, "source_text": "m5td"}]
        text = sources_markdown(rows)
        self.assertEqual(text.split("\n\n"), [
            "来源：[DJI 上云 API 文档 / 设备管理 / 接口详细实现](https://example.com/dm#impl:~:text=one)"
            "（[片段2](https://example.com/dm#impl:~:text=two)）",
            "来源：[DJI 上云 API 文档 / 产品支持 / 格式说明 / Matrice 5TD / 表1 第3行](https://example.com/ps#:~:text=m5td)"])
        self.assertNotIn("RRF", text)
        model_reply = "答案。\n\n来源：DJI 上云 API 文档 / 设备管理 / 模型自己写的"
        self.assertEqual(with_sources(model_reply, rows[:1]), "答案。\n\n" + sources_markdown(rows[:1]))

    def test_empty_results_and_list_mode_do_not_fabricate_scores(self):
        self.assertEqual(with_sources("未找到资料", []), "未找到资料")
        self.assertEqual(with_sources("未找到资料\n\n## 来源\n\n- 模型虚构的来源", []), "未找到资料")
        session = CitationSession()
        first, second = record("a", "相机甲"), record("b", "相机乙")
        session.add({"mode": "list", "results": [first]})
        session.add({"mode": "list", "results": [first, second]})
        self.assertEqual([r["chunk_id"] for r in session.rows], ["a", "b"])
        self.assertNotIn("RRF", sources_markdown(session.rows))

    def test_new_search_replaces_previous_query_scores_and_list_pages(self):
        session = CitationSession()
        session.add({"results": [{**record("a", "相机甲"), "rrf_score": .032}]})
        final = {**record("b", "相机乙"), "rrf_score": .016}
        session.add({"results": [final]})
        self.assertEqual(session.rows, [final])
        session.add({"results": []})
        self.assertEqual(session.rows, [final])
        session.add({"mode": "list", "results": [record("a", "相机甲")]})
        self.assertNotIn("RRF", sources_markdown(session.rows))


if __name__ == "__main__":
    unittest.main()
