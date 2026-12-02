import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import httpx
from pydantic import ValidationError

from app import Settings, create_app
from rag.config import RagSettings, load_settings
from rag.contracts import Question, RagError, Record
from rag.database import ManualDatabase
from rag.extraction import extract_codes
from rag.import_manual import (OFFICIAL_ERROR_URL, SOURCE_LABEL, ImportedSource, error_code_url,
                               import_sources, make_source, merge_description, read_sources)
from rag.service import ManualLookup


def record(code="702503", identity=1):
    return Record.model_validate({
        "record_id": identity, "error_code": code, "category": "cloud_error",
        "fields": [{"label": "错误码", "value": code},
                   {"label": "提示信息", "value": "请确保通过空三重建的图像数量超过 10 张"},
                   {"label": "可能原因", "value": None},
                   {"label": "排障方案", "value": "第一步\n第二步"}],
        "source": {"file": "manual.xlsx", "sheet": "上云错误码", "row_start": 10,
                   "row_end": 10, "sha256": "a" * 64},
    })


def envelope(value):
    return {"done": True, "done_reason": "stop", "message": {
        "role": "assistant", "content": json.dumps(value, ensure_ascii=False),
    }}


class ExtractionTests(unittest.TestCase):
    def test_decimal_hex_fullwidth_and_deduplication(self):
        for text, expected in [
            ("错误码702503是什么？", ["702503"]),
            ("错误码７０２５０３和0X1911000A，702503", ["702503", "0x1911000a"]),
            ("0", ["0"]), ("错误码：1是什么", ["1"]),
            ("error code = 2", ["2"]), ("0X19110000", ["0x19110000"]),
            ("机场无法起飞", []), ("SN=ABC702503XYZ", []),
            ("错误码1234567890123", []),
            ("SN=702503", []), ("序列号：702503", []),
            ("机场SN是：702503", []),
            ("SN=702503，错误码316031是什么", ["316031"]),
            ("SN=702503，错误码702503是什么", ["702503"]),
            ("错误码是：1", ["1"]), ("错误码为：2", ["2"]),
            ("错误码1和2分别是什么", ["1", "2"]),
            ("错误码0、1、2分别是什么", ["0", "1", "2"]),
            ("错误码1和702503以及0X19110000", ["1", "702503", "0x19110000"]),
        ]:
            with self.subTest(text=text):
                self.assertEqual(extract_codes(text), expected)

    def test_limits(self):
        self.assertEqual(len(extract_codes(" ".join(str(700000 + n) for n in range(8)))), 8)
        with self.assertRaises(RagError):
            extract_codes(" ".join(str(700000 + n) for n in range(9)))

    def test_question_validation(self):
        for body in [{"question": " "}, {"question": "x" * 2001},
                     {"question": "702503", "sql": "SELECT 1"}]:
            with self.subTest(body=str(body)[:60]), self.assertRaises(ValidationError):
                Question.model_validate(body)

    def test_local_settings_literal_secrets_and_bad_lines(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / ".env"
            path.write_text("RAG_PASSWORD=literal${TOKEN}\nRAG_PORT=3311\n", encoding="utf-8")
            settings = load_settings(path)
            self.assertEqual(settings.password.get_secret_value(), "literal${TOKEN}")
            self.assertNotIn("literal", repr(settings))
            self.assertEqual(settings.port, 3311)
            path.write_text("RAG_ENABLED\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_settings(path)


class ImportTests(unittest.TestCase):
    def test_csv_preserves_newlines_nulls_and_skips_preamble(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "manual.csv"
            path.write_text('来源说明,,,\n错误码,提示信息,可能原因,排障方案\n702503,提示,,"第一步\n第二步"\n', encoding="utf-8-sig", newline="")
            source = read_sources(path)[0]
            self.assertEqual(len(source.records), 1)
            row = source.records[0]
            self.assertEqual(row["row_start"], 3)
            self.assertEqual(row["fields"][2]["value"], None)
            self.assertEqual(row["fields"][3]["value"], "第一步\n第二步")

    def test_hms_merged_rows_combine_materials_without_filling_unmerged_blanks(self):
        grid = {2: {1: "错误码", 2: "告警", 3: "原因", 4: "物料名称"},
                3: {1: "0X19110000", 2: "舱盖电机堵转", 4: "驱动器"},
                4: {4: "电机"}, 5: {1: "0x19110002", 2: "位置误差"}}
        source = make_source("manual.xlsx", "机场HMS告警", "hms_alert", "a" * 64,
                             grid, [(3, 1, 4, 1), (3, 2, 4, 2), (3, 3, 4, 3)])
        self.assertEqual(len(source.records), 2)
        first, second = source.records
        self.assertEqual((first["row_start"], first["row_end"]), (3, 4))
        self.assertEqual(first["fields"][3]["value"], "驱动器\n电机")
        self.assertEqual(first["fields"][2]["value"], None)
        self.assertEqual(second["fields"][3]["value"], None)

    def test_xlsx_inline_strings_relationships_and_selected_sheets(self):
        namespace = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.xlsx"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("xl/workbook.xml", f'<workbook {namespace} xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="上云错误码" r:id="a"/><sheet name="机场HMS告警" r:id="b"/></sheets></workbook>')
                archive.writestr("xl/_rels/workbook.xml.rels", '<Relationships><Relationship Id="a" Target="worksheets/a.xml"/><Relationship Id="b" Target="/xl/worksheets/b.xml"/></Relationships>')
                for name, code in [("a", "702503"), ("b", "0X19110000")]:
                    archive.writestr(f"xl/worksheets/{name}.xml", f'<worksheet {namespace}><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>错误码</t></is></c><c r="B1" t="inlineStr"><is><t>提示</t></is></c></row><row r="2"><c r="A2" t="inlineStr"><is><t>{code}</t></is></c><c r="B2" t="inlineStr"><is><t>测试</t></is></c></row></sheetData></worksheet>')
            sources = read_sources(path)
            self.assertEqual([s.records[0]["error_code"] for s in sources], ["702503", "0x19110000"])

    def test_invalid_source_fails_before_database_write(self):
        with self.assertRaises(ValueError):
            make_source("bad.csv", "上云错误码", "cloud_error", "x", {1: {1: "说明"}}, [])

    def test_retry_skips_unchanged_source(self):
        connection = MagicMock()
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.fetchone.side_effect = [{"acquired": 1}, {"id": 9, "content_sha256": "same"}]
        source = ImportedSource("a.xlsx", "上云错误码", "cloud_error", "same", [{"error_code": "1"}])
        with patch("rag.import_manual.connect", return_value=connection):
            report = import_sources(RagSettings(), [source])
        self.assertEqual(report[0]["status"], "unchanged")
        cursor.executemany.assert_not_called()
        connection.commit.assert_called_once()
        connection.close.assert_called_once()

    def test_partial_import_failure_rolls_back_all_sources_and_releases_lock(self):
        connection = MagicMock()
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.fetchone.side_effect = [{"acquired": 1}, None, None]
        cursor.executemany.side_effect = [None, RuntimeError("interrupted")]
        row = {"error_code": "1", "fields": [], "row_start": 2, "row_end": 2}
        sources = [ImportedSource("a.xlsx", name, kind, "new", [row]) for name, kind in
                   [("上云错误码", "cloud_error"), ("机场HMS告警", "hms_alert")]]
        with patch("rag.import_manual.connect", return_value=connection), self.assertRaises(RuntimeError):
            import_sources(RagSettings(), sources)
        connection.commit.assert_not_called()
        connection.rollback.assert_called_once()
        self.assertTrue(any("RELEASE_LOCK" in call.args[0] for call in cursor.execute.call_args_list))
        connection.close.assert_called_once()

    def test_description_source_links_locate_each_error_code(self):
        fields = [{"label": "提示信息", "value": "官网描述"},
                  {"label": "可能原因", "value": "手册原因"},
                  {"label": SOURCE_LABEL, "value": OFFICIAL_ERROR_URL}]
        for code in ["312014", "316029"]:
            with self.subTest(code=code):
                merged = merge_description(fields, "官网描述", OFFICIAL_ERROR_URL, code)
                self.assertEqual(merged[:-1], fields[:-1])
                self.assertEqual(merged[-1], {"label": SOURCE_LABEL,
                                             "value": OFFICIAL_ERROR_URL + "#:~:text=" + code})
                self.assertEqual(merge_description(merged, "官网描述", OFFICIAL_ERROR_URL, code), merged)
        self.assertEqual(fields[-1]["value"], OFFICIAL_ERROR_URL)
        self.assertEqual(error_code_url(" ３１２０１４ ", OFFICIAL_ERROR_URL + "#old"),
                         OFFICIAL_ERROR_URL + "#:~:text=312014")

    def test_manual_reimport_preserves_official_description(self):
        for provenance in [OFFICIAL_ERROR_URL, error_code_url("123")]:
            with self.subTest(provenance=provenance):
                self.check_manual_reimport(provenance)

    def check_manual_reimport(self, provenance):

        connection = MagicMock()
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.fetchone.side_effect = [{"acquired": 1}, {"id": 9, "content_sha256": "old"}]
        cursor.fetchall.return_value = [{
            "error_code": "123", "fields_json": json.dumps([
                {"label": "提示信息", "value": "官网描述"},
                {"label": SOURCE_LABEL, "value": provenance},
            ]),
        }]
        fields = [{"label": "提示信息", "value": "旧手册描述"},
                  {"label": "可能原因", "value": "手册原因"}]
        row = {"error_code": "123", "fields": fields, "row_start": 2, "row_end": 2}
        source = ImportedSource("a.xlsx", "上云错误码", "cloud_error", "new", [row])
        with patch("rag.import_manual.connect", return_value=connection):
            import_sources(RagSettings(), [source])
        stored = json.loads(cursor.executemany.call_args.args[1][0][2])
        self.assertIn({"label": "提示信息", "value": "官网描述"}, stored)
        self.assertIn({"label": "可能原因", "value": "手册原因"}, stored)
        self.assertIn({"label": SOURCE_LABEL, "value": error_code_url("123")}, stored)
        self.assertEqual(fields[0]["value"], "旧手册描述")
        connection.commit.assert_called_once()


class DatabaseTests(unittest.TestCase):
    def test_query_is_bound_read_only_and_closes_connection(self):
        database = ManualDatabase(RagSettings())
        connection = MagicMock()
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.fetchall.return_value = []
        attack = "702503' OR 1=1 --"
        with patch("rag.database.connect", return_value=connection):
            self.assertEqual(database.query([attack]), [])
        sql, params = cursor.execute.call_args.args
        self.assertNotIn(attack, sql)
        self.assertEqual(params, (attack,))
        self.assertEqual(cursor.execute.call_args_list[1].args[0], "START TRANSACTION READ ONLY")
        connection.close.assert_called_once()
        self.assertTrue(database.slots.acquire(blocking=False))
        database.slots.release()

    def test_database_failure_is_not_reported_as_no_match(self):
        database = ManualDatabase(RagSettings())
        with patch("rag.database.connect", side_effect=RuntimeError("password=SECRET")):
            with self.assertRaises(RagError) as error:
                database.query(["702503"])
        self.assertEqual(error.exception.code, "database_unavailable")
        self.assertNotIn("SECRET", error.exception.message)
        self.assertTrue(database.slots.acquire(blocking=False))
        database.slots.release()

    def test_driver_wrapped_socket_timeout_is_distinct_from_lost_connection(self):
        for timed_out, expected in [(True, "database_timeout"), (False, "database_unavailable")]:
            failure = RuntimeError(2013, "Lost connection during query")
            if timed_out:
                failure.__context__ = TimeoutError("socket read timed out")
            with patch("rag.database.connect", side_effect=failure), self.assertRaises(RagError) as error:
                ManualDatabase(RagSettings()).query(["702503"])
            self.assertEqual(error.exception.code, expected)


class ServiceTests(unittest.IsolatedAsyncioTestCase):
    async def run_lookup(self, question, rows, edit=None):
        database = Mock()
        database.query.return_value = rows
        module = ManualLookup(RagSettings(), database)
        calls = []

        async def model(messages, schema):
            calls.append((messages, schema))
            value = json.loads(messages[1]["content"])["verified_records"]
            return edit(value) if edit else envelope(value)

        return await module.ask(question, model), database, calls

    async def test_complete_grounded_flow(self):
        result, database, calls = await self.run_lookup("错误码702503是什么？", [record()])
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.answer_source, "model_validated")
        self.assertIn("可能原因：手册未提供", result.answer)
        self.assertIn("第一步\n第二步", result.answer)
        self.assertEqual(result.records[0], record())
        self.assertEqual(len(calls), 1)
        database.query.assert_called_once_with(["702503"])

    async def test_no_code_and_missing_code_skip_model(self):
        result, database, calls = await self.run_lookup("不能起飞怎么办？", [])
        self.assertEqual(result.status, "needs_clarification")
        database.query.assert_not_called()
        self.assertEqual(calls, [])
        result, _, calls = await self.run_lookup("错误码999999", [])
        self.assertEqual(result.status, "not_found")
        self.assertEqual(result.missing_codes, ["999999"])
        self.assertEqual(calls, [])

    async def test_partial_and_duplicate_source_rows_are_preserved(self):
        result, _, _ = await self.run_lookup("702503和999999", [record(), record(identity=2)])
        self.assertEqual(result.status, "partial")
        self.assertEqual(len(result.records), 2)
        self.assertEqual(result.missing_codes, ["999999"])

    async def test_model_hallucination_omission_and_truncation_fall_back(self):
        def hallucinate(value):
            value["records"][0]["fields"][2]["value"] = "请重启无人机"
            return envelope(value)

        def omit(value):
            value["records"][0]["fields"].pop()
            return envelope(value)

        def truncate(value):
            return {**envelope(value), "done_reason": "length"}

        for edit in [hallucinate, omit, truncate, lambda value: envelope({"records": []})]:
            result, _, _ = await self.run_lookup("702503", [record()], edit)
            self.assertEqual(result.answer_source, "template")
            self.assertEqual(result.records[0], record())
            self.assertTrue(result.warnings)
            self.assertNotIn("请重启无人机", result.answer)


class HttpTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.app = create_app(Settings(api_key="test-key", model="test-model", queue_timeout_seconds=0.01))
        self.lifespan = self.app.router.lifespan_context(self.app)
        await self.lifespan.__aenter__()
        self.app.state.rag.settings = RagSettings(enabled=True, password="DO_NOT_SEND")
        self.app.state.rag.database = Mock()
        self.app.state.rag.database.query.return_value = [record()]
        self.payloads = []
        self.failure = False

        async def upstream(request):
            payload = json.loads(request.content)
            self.payloads.append(payload)
            if self.failure:
                return httpx.Response(503)
            facts = json.loads(payload["messages"][1]["content"])["verified_records"]
            return httpx.Response(200, json=envelope(facts))

        self.model = httpx.AsyncClient(base_url="http://model.test", transport=httpx.MockTransport(upstream))
        self.app.state.ollama = self.model
        self.client = httpx.AsyncClient(base_url="http://gateway.test", transport=httpx.ASGITransport(app=self.app),
                                       headers={"Authorization": "Bearer test-key"})

    async def asyncTearDown(self):
        await self.client.aclose()
        await self.model.aclose()
        await self.lifespan.__aexit__(None, None, None)

    async def test_public_http_flow_auth_and_model_payload(self):
        response = await self.client.post("/rag/ask", json={"question": "错误码702503是什么？"})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["answer_source"], "model_validated")
        self.assertEqual(body["records"][0]["fields"][2]["value"], None)
        self.assertEqual(self.payloads[0]["model"], "test-model")
        self.assertFalse(self.payloads[0]["think"])
        self.assertIsInstance(self.payloads[0]["format"], dict)
        self.assertNotIn("DO_NOT_SEND", json.dumps(self.payloads))
        self.assertEqual(self.app.state.slots._value, 1)
        bad = await self.client.post("/rag/ask", headers={"Authorization": "Bearer bad"}, json={"question": "702503"})
        self.assertEqual(bad.status_code, 401)

    async def test_disabled_invalid_and_database_failure(self):
        for body in [{"question": " "}, {"question": "x" * 2001}, {"question": "702503", "sql": "SELECT 1"}]:
            response = await self.client.post("/rag/ask", json=body)
            self.assertEqual(response.status_code, 422)
        self.app.state.rag.settings.enabled = False
        response = await self.client.post("/rag/ask", json={"question": "702503"})
        self.assertEqual(response.json()["error"]["code"], "rag_disabled")
        self.app.state.rag.settings.enabled = True
        self.app.state.rag.database.query.side_effect = RagError(503, "database_unavailable", "数据库不可用")
        response = await self.client.post("/rag/ask", json={"question": "702503"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.payloads, [])

    async def test_unavailable_model_and_busy_slot_preserve_full_data(self):
        self.failure = True
        response = await self.client.post("/rag/ask", json={"question": "702503"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer_source"], "template")
        self.assertEqual(len(response.json()["records"][0]["fields"]), 4)
        self.assertEqual(self.app.state.slots._value, 1)
        await self.app.state.slots.acquire()
        try:
            response = await self.client.post("/rag/ask", json={"question": "702503"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["answer_source"], "template")
            self.assertTrue(response.json()["warnings"])
            self.assertEqual(self.app.state.slots._value, 0)
        finally:
            self.app.state.slots.release()

    async def test_serial_numbers_and_explicit_short_code_lists(self):
        for question in ["SN=702503", "序列号：702503"]:
            response = await self.client.post("/rag/ask", json={"question": question})
            self.assertEqual(response.json()["status"], "needs_clarification")
        self.app.state.rag.database.query.assert_not_called()
        self.assertEqual(self.payloads, [])
        self.app.state.rag.database.query.side_effect = lambda codes: [record(code, index + 1) for index, code in enumerate(codes)]
        for question, codes in [("错误码是：1", ["1"]), ("错误码1和2分别是什么", ["1", "2"])]:
            response = await self.client.post("/rag/ask", json={"question": question})
            self.assertEqual(response.json()["status"], "ok")
            self.assertEqual(response.json()["error_codes"], codes)
            self.assertEqual([row["error_code"] for row in response.json()["records"]], codes)


if __name__ == "__main__":
    unittest.main()
