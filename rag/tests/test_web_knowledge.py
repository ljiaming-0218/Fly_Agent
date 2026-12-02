"""Semantic preservation checks for webpage preparation, without model or DB calls."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from rag.knowledge.capture import Capture, PreparationError, capture_page
from rag.knowledge.parsing import Prose, Table, has_tables, parse_page
from rag.knowledge.prepare_web import main
from rag.knowledge.review import build_chunks, domain_field, gimbalindex_explanation, metadata_path, prepare_review, read_previous

URL = "https://example.com/product-support.html"
HTML = """<!doctype html><html><head><title>文档站</title></head><body>
<nav>不应进入正文</nav><main><h1>产品支持</h1><div class="theme-default-content">
<h2 id="products">机型支持</h2><p>三方负载暂时不支持。</p>
<table><tr><td>飞行平台<br>（附官网链接）</td><td>网关设备</td><td>负载</td><td>备注</td></tr>
<tr><td><a href="/models/m5td">Matrice 5TD</a></td><td>DJI O4 地面站</td><td>--</td>
<td>搭配大疆机场 4，机场自身不作为网关设备上云<br>简称：M5TD</td></tr>
<tr><td>Matrice 30</td><td>遥控器</td><td></td><td>暂时不支持</td></tr>
<tr><td>Matrice 30</td><td>大疆机场</td><td>--</td><td>暂时不支持</td></tr></table>
<h2 id="camera">相机枚举值</h2>
<table><tr><th>产品类型</th><th>相机名称</th><th>domain</th><th>type-subtype-gimbalindex</th></tr>
<tr><td rowspan="2">飞行器 FPV</td><td>A FPV</td><td>1</td><td>39-0-7</td></tr>
<tr><td>B FPV</td><td>1</td><td>39-0-7</td></tr>
<tr><td></td><td>C Camera</td><td>1</td><td>88-0-0</td></tr></table>
<p>说明：<code>camera_position</code> 是切换参数。</p>
</div></main><footer>站点页脚</footer></body></html>"""


def make_capture(root: Path, html=HTML) -> Capture:
    directory = root / "snapshot"
    directory.mkdir(exist_ok=True)
    (directory / "content.html").write_text(html, encoding="utf-8")
    digest = sha256(html.encode()).hexdigest()
    return Capture(URL, URL, "2026-11-26T00:00:00+00:00", "local_html", html, digest,
                   directory, {"source_url": URL})


class TablePreservationTests(unittest.TestCase):
    def test_spans_blanks_and_repeated_codes_keep_distinct_records(self):
        page = parse_page(HTML, URL)
        tables = [item for item in page.items if isinstance(item, Table)]
        self.assertEqual([len(t.rows) for t in tables], [3, 3])
        camera = tables[1]
        self.assertEqual(camera.rows[1][0].text, "飞行器 FPV")
        self.assertIs(camera.rows[1][0], camera.rows[0][0])
        self.assertEqual(camera.rows[2][0].text, "")
        self.assertEqual(camera.rows[1][3].text, "39-0-7")
        self.assertEqual(camera.spans, [{"origin_row": 2, "origin_column": 1, "rowspan": 2, "colspan": 1}])
        chunks = build_chunks(page)
        self.assertEqual(len([c for c in chunks if c.table_no is not None]), 6)
        self.assertEqual(len({c.key for c in chunks}), len(chunks))
        self.assertEqual(len([c for c in chunks if c.subject == "Matrice 30"]), 2)

    def test_product_transcription_links_and_negation(self):
        page = parse_page(HTML, URL)
        chunks = build_chunks(page)
        first = next(c for c in chunks if c.subject == "Matrice 5TD")
        self.assertIn("M5TD", first.text)
        self.assertEqual(first.aliases, ["M5TD"])
        self.assertNotIn("--", first.text)
        self.assertIn("大疆机场 4 自身不作为网关设备上云", first.text)
        self.assertNotIn("负载：不支持", first.text)
        second = next(c for c in chunks if c.table_no == 1 and c.row_start == 2)
        self.assertNotIn("原表为空白", second.text)
        self.assertIn("暂时不支持", second.text)
        table = next(item for item in page.items if isinstance(item, Table))
        self.assertEqual(table.rows[0][0].links, [{"text": "Matrice 5TD", "url": "https://example.com/models/m5td"}])
        prose_text = "\n".join(c.text for c in page.items if isinstance(c, Prose))
        self.assertIn("camera_position 是切换参数", prose_text)
        self.assertNotIn("站点页脚", prose_text)
        self.assertNotIn("不应进入正文", prose_text)

    def test_multilevel_headers_colspan_and_invalid_span(self):
        html = """<article><h1>测试</h1><table><thead><tr><th rowspan="2">名称</th>
        <th colspan="2">编码</th></tr><tr><th>domain</th><th>type</th></tr></thead>
        <tr><td>A</td><td>0</td><td>130</td></tr></table></article>"""
        table = next(i for i in parse_page(html, URL).items if isinstance(i, Table))
        self.assertEqual(table.headers, ["名称", "编码 / domain", "编码 / type"])
        self.assertEqual(len(table.rows), 1)
        with self.assertRaisesRegex(PreparationError, "合并范围超出"):
            parse_page(html.replace('<td>A</td>', '<td rowspan="3">A</td>'), URL)

    def test_shell_and_non_content_tables_do_not_pass(self):
        self.assertFalse(has_tables('<html><body><div id="app"></div></body></html>'))
        self.assertFalse(has_tables('<nav><table><tr><td>A</td></tr><tr><td>B</td></tr></table></nav>'))
        with self.assertRaises(PreparationError):
            parse_page('<html><body>没有表格</body></html>', URL)

    def test_field_definitions_keep_values_and_context(self):
        html = """<article><h1>格式</h1><ul><li>通过 type、sub_type、gimbalindex 确定负载。
        <ul><li>0，主云台。</li><li>7，FPV 相机。</li></ul></li>
        <li>domain 表示领域：<ul><li>0，飞机类。</li><li>9，机场作为子设备。</li></ul></li>
        <li>name 为共用名称。</li></ul>
        <table><tr><th>名称</th></tr><tr><td>A</td></tr></table></article>"""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            page = parse_page(html, URL)
            self.assertEqual(len(build_chunks(page)), 1)
            output, _ = prepare_review(page, make_capture(root, html), root / "review.md", "format")
            metadata = json.loads(metadata_path(output).read_text(encoding="utf-8"))
            notes = "\n".join(item["text"] for item in metadata["source_notes"])
            for value in ("gimbalindex", "7，FPV", "domain", "9，机场", "name"):
                self.assertIn(value, notes)
            self.assertNotIn("gimbalindex", output.read_text(encoding="utf-8"))

    def test_requested_first_two_paragraphs(self):
        html = """<article><h1>产品支持</h1><table><tr><th>飞行平台</th><th>网关设备</th>
        <th>负载</th><th>备注</th></tr><tr><td>Matrice 5TD</td><td>DJI O4 地面站</td><td>--</td>
        <td>三方负载暂时不支持<br>搭配大疆机场 4，机场自身不作为网关设备上云<br>机型在后续文档中，简称：M5TD</td></tr>
        <tr><td>Matrice 4D/Matrice 4TD</td><td>大疆机场 3</td><td>--</td>
        <td>三方负载暂时不支持<br>机型在后续文档中，简称：M4D/M4TD</td></tr></table></article>"""
        chunks = build_chunks(parse_page(html, URL))
        self.assertEqual([c.text for c in chunks], [
            "飞行平台：Matrice 5TD，简称 M5TD。Matrice 5TD 的网关设备为 DJI O4 地面站，搭配大疆机场 4 使用。三方负载暂时不支持。大疆机场 4 自身不作为网关设备上云。",
            "飞行平台：Matrice 4D/Matrice 4TD，简称 M4D/M4TD。Matrice 4D/Matrice 4TD 的网关设备为大疆机场 3。三方负载暂时不支持。",
        ])

    def test_enum_values_and_camera_position_relationships(self):
        html = """<article><h1>产品支持</h1><table><tr><th>产品名称(name)</th><th>领域(domain)</th>
        <th>主类型(type)</th><th>子类型(sub_type)</th><th>说明</th></tr>
        <tr><td>Matrice 5TD</td><td>0</td><td>130</td><td>0</td><td>搭配大疆机场 4</td></tr></table>
        <table><tr><th>产品类型</th><th>相机名称</th><th>领域(domain)</th><th>type-subtype-gimbalindex</th><th>说明</th></tr>
        <tr><td>相机</td><td>禅思 Z30</td><td>1</td><td>位于飞行器<br>左舷侧（主云台）：20-0-0<br>右舷侧：20-0-1<br>上侧：20-0-2</td><td>-</td></tr>
        <tr><td>机场相机</td><td>DJI Dock 2 内置相机</td><td>1</td><td>165-0-7</td><td>大疆机场 2<br>camera_position: 0</td></tr>
        </table></article>"""
        chunks = build_chunks(parse_page(html, URL))
        self.assertIn("domain=0（数字0表示飞机类），设备枚举为 type=130、sub_type=0", chunks[0].text)
        self.assertIn("搭配大疆机场 4 使用", chunks[0].text)
        for expected in ("domain=1（数字1表示负载类）", "左舷侧（主云台）时为 20-0-0", "右舷侧时为 20-0-1", "上侧时为 20-0-2"):
            self.assertIn(expected, chunks[1].text)
        self.assertIn("对应大疆机场 2，camera_position=0", chunks[2].text)
        self.assertIn("gimbalindex=0 对于 M300 RTK 机型", chunks[1].text)
        self.assertIn("对于其他机型表示主云台", chunks[1].text)
        self.assertIn("gimbalindex=1 对于 M300 RTK 机型", chunks[1].text)
        self.assertIn("gimbalindex=2 对于 M300 RTK 机型", chunks[1].text)
        self.assertIn("gimbalindex=7 的通用定义为 FPV 相机，本条记录中用于机场相机", chunks[2].text)
        self.assertNotIn("gimbalindex=0", chunks[2].text)

    def test_gimbalindex_explains_only_last_component_and_respects_model_scope(self):
        self.assertEqual(gimbalindex_explanation("39-0-7", "飞行器 FPV"), "其中，gimbalindex=7 表示 FPV 相机。")
        self.assertEqual(gimbalindex_explanation("20-0-10"), "其中，gimbalindex=10 为预留枚举值。")
        self.assertEqual(gimbalindex_explanation("未提供编码"), "")
        text = gimbalindex_explanation("20-0-0；20-0-1；20-0-2；20-0-0")
        self.assertEqual(text.count("gimbalindex=0"), 1)
        self.assertIn("视线随机头朝前时的机身下方左云台", text)
        self.assertIn("视线随机头朝前时的机身下方右云台", text)
        self.assertIn("M300 RTK 机型，表示机身上方云台", text)

    def test_domain_labels_distinguish_dock_roles_and_preserve_unknown_values(self):
        for code, label in {"0": "飞机类", "1": "负载类", "2": "遥控器类", "3": "机场类",
                            "6": "中继类", "7": "电源类", "8": "基站类（网络基站，如 O4 地面站）",
                            "9": "机场类（机场作为子设备接入网关设备时使用，如大疆机场 4）"}.items():
            with self.subTest(code=code):
                self.assertEqual(domain_field(code), f"domain={code}（数字{code}表示{label}）")
        self.assertEqual(domain_field("99"), "domain=99")


class ReviewWorkflowTests(unittest.TestCase):
    def test_review_is_pending_has_coverage_and_preserves_manual_edits(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            capture = make_capture(root)
            output = root / "review.md"
            page = parse_page(HTML, URL)
            destination, summary = prepare_review(page, capture, output, "product-support")
            self.assertEqual(destination, output)
            self.assertEqual(summary["data_rows"], 6)
            self.assertEqual(summary["coverage"], "100%")
            original = output.read_text(encoding="utf-8")
            metadata = json.loads(metadata_path(output).read_text(encoding="utf-8"))
            self.assertEqual(len(metadata["chunks"]), summary["chunks"])
            self.assertTrue(all(c["review_status"] == "pending" for c in metadata["chunks"]))
            self.assertTrue(all("source_label" in c and "source_text" in c for c in metadata["chunks"]))
            self.assertTrue(metadata["chunks"][0]["source_text"])
            self.assertTrue(all(not {"title", "source_locator", "source_deep_url", "source_link_status"}
                                & c.keys() for c in metadata["chunks"]))
            self.assertEqual(len(original.strip().split("\n\n")), 6)
            self.assertTrue(original.startswith("飞行平台：Matrice 5TD"))
            for noise in ("#", "```", "产品支持", "待确认", "|", "source_url", "原表为"):
                self.assertNotIn(noise, original)
            self.assertEqual(metadata["chunks"][0]["raw_fields"][2]["value"], "--")
            previous = read_previous(output)
            manual = original.replace("DJI O4 地面站", "DJI O4 地面站（人工已核对）", 1)
            output.write_text(manual, encoding="utf-8")
            candidate, _ = prepare_review(page, capture, output, "product-support")
            self.assertNotEqual(candidate, output)
            self.assertEqual(output.read_text(encoding="utf-8"), manual)
            generated = read_previous(candidate)
            self.assertEqual({k: v["chunk_id"] for k, v in generated.items()},
                             {k: v["chunk_id"] for k, v in previous.items()})
            candidate_metadata = json.loads(metadata_path(candidate).read_text(encoding="utf-8"))
            self.assertEqual(len(candidate_metadata["changes"]["changed"]), 1)
            self.assertTrue((capture.directory / "parsed.json").exists())

    def test_existing_malformed_file_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "review.md"
            output.write_text("我的人工笔记", encoding="utf-8")
            with self.assertRaises(PreparationError):
                prepare_review(parse_page(HTML, URL), make_capture(root), output, "product-support")
            self.assertEqual(output.read_text(encoding="utf-8"), "我的人工笔记")

    def test_row_insert_does_not_rename_existing_products(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "review.md"
            capture = make_capture(root)
            prepare_review(parse_page(HTML, URL), capture, output, "product-support")
            previous = read_previous(output)
            inserted = HTML.replace('<tr><td><a href=', '<tr><td>新型号</td><td>新网关</td><td>--</td><td>待核验</td></tr><tr><td><a href=', 1)
            candidate, summary = prepare_review(parse_page(inserted, URL), capture, output, "product-support")
            current = read_previous(candidate)
            self.assertEqual(summary["data_rows"], 7)
            for key, entry in previous.items():
                self.assertEqual(current[key]["chunk_id"], entry["chunk_id"])

    def test_source_note_changes_update_sidecar_without_changing_table_chunks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "review.md"
            capture = make_capture(root)
            prepare_review(parse_page(HTML, URL), capture, output, "product-support")
            previous = read_previous(output)
            changed = HTML.replace("camera_position</code> 是切换参数", "camera_position</code> 是直播切换参数")
            candidate, _ = prepare_review(parse_page(changed, URL), capture, output, "product-support")
            current = read_previous(candidate)
            self.assertEqual(set(current), set(previous))
            self.assertEqual({k: v["chunk_id"] for k, v in current.items()},
                             {k: v["chunk_id"] for k, v in previous.items()})
            parsed = json.loads((capture.directory / "parsed.json").read_text(encoding="utf-8"))
            self.assertEqual(parsed["changes"]["changed"], [])
            self.assertEqual(parsed["changes"]["added"], [])
            self.assertEqual(parsed["changes"]["removed"], [])
            metadata = json.loads(metadata_path(candidate).read_text(encoding="utf-8"))
            self.assertIn("是直播切换参数", "\n".join(n["text"] for n in metadata["source_notes"]))

    def test_paragraph_count_mismatch_protects_manual_edits(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "review.md"
            capture = make_capture(root)
            page = parse_page(HTML, URL)
            prepare_review(page, capture, output, "product-support")
            manual = output.read_text(encoding="utf-8") + "\n新增人工段落。\n"
            output.write_text(manual, encoding="utf-8")
            with self.assertRaisesRegex(PreparationError, "段落数量"):
                prepare_review(page, capture, output, "product-support")
            self.assertEqual(output.read_text(encoding="utf-8"), manual)

    def test_offline_cli_saves_evidence_and_bad_html_has_no_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            html_file = root / "input.html"
            html_file.write_text(HTML, encoding="utf-8")
            output = root / "review.md"
            args = [URL, "--html", str(html_file), "--output", str(output),
                    "--snapshot-root", str(root / "snapshots")]
            self.assertEqual(main(args), 0)
            self.assertTrue(output.exists())
            metadata = json.loads(next((root / "snapshots").glob("*/capture.json")).read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "prepared")
            self.assertEqual(metadata["method"], "local_html")
            html_file.write_text('<div id="app"></div>', encoding="utf-8")
            self.assertEqual(main([*args, "--output", str(root / "bad.md")]), 1)
            self.assertFalse((root / "bad.md").exists())
            self.assertTrue(any(json.loads(p.read_text(encoding="utf-8"))["status"] == "failed"
                                for p in (root / "snapshots").glob("*/capture.json")))


class CaptureFallbackTests(unittest.TestCase):
    def test_http_shell_renders_and_archives_both_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            response = httpx.Response(200, text='<html><div id="app"></div></html>',
                                      request=httpx.Request("GET", URL))
            with patch("rag.knowledge.capture.httpx.Client") as client, \
                    patch("rag.knowledge.capture.render_page", return_value=(HTML, URL)) as render:
                client.return_value.__enter__.return_value.get.return_value = response
                capture = capture_page(URL, Path(folder), "product-support", has_tables)
            self.assertEqual(capture.method, "browser_rendered")
            self.assertTrue((capture.directory / "http-response.html").exists())
            self.assertTrue((capture.directory / "content.html").exists())
            self.assertEqual(capture.sha256, sha256((capture.directory / "content.html").read_bytes()).hexdigest())
            render.assert_called_once()

    def test_http_only_shell_fails_with_saved_diagnostics(self):
        with tempfile.TemporaryDirectory() as folder:
            response = httpx.Response(200, text='<div id="app"></div>', request=httpx.Request("GET", URL))
            with patch("rag.knowledge.capture.httpx.Client") as client, \
                    patch("rag.knowledge.capture.render_page") as render:
                client.return_value.__enter__.return_value.get.return_value = response
                with self.assertRaisesRegex(PreparationError, "正文表格"):
                    capture_page(URL, Path(folder), "product-support", has_tables, http_only=True)
                render.assert_not_called()
            metadata = json.loads(next(Path(folder).glob("*/capture.json")).read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "failed")


if __name__ == "__main__":
    unittest.main()
