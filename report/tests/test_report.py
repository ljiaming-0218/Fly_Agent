import json
import unittest
from datetime import date, datetime, timedelta
from unittest.mock import AsyncMock, patch
from types import SimpleNamespace

import httpx

from app import CompletionMessage, Settings, create_app
from rag.knowledge.citations import attach_source_links, sources_markdown
from report.data import METRIC_LABELS, validate_result
from report.render import chart_data, metric, render_pdf, short_label, summary
from report.summary import fallback_summary, summary_context
from report.workflow import ReportInputError, ReportWorkflow, parse_spec, parse_specs, queries
from tool_adapter import check_arguments, json_text, validate_tool_history

NOW = datetime(2026, 11, 20, 10, 20, 30)
LOCAL, REMOTE = "report-test-local", "report-test-remote"


def sample_result(name, args):
    """Representative Java StatisticsResult values, with deliberately different counts."""
    if name == "get_current_time":
        return NOW.strftime("%Y-%m-%d %H:%M:%S")
    if name == "query_patrol_summary":
        data = {METRIC_LABELS[m]: v for m, v in zip(args["metrics"], [158, "32.5", 1200, "412.75", "123.83"])}
    elif name in ("query_patrol_trend", "query_alarm_trend"):
        labels = [METRIC_LABELS[m] for m in args["metrics"]] if "metrics" in args else ["告警趋势（条）"]
        start, end = (date.fromisoformat(args[key]) for key in ("startDate", "endDate"))
        data = {label: [{"date": str(start + timedelta(days=i)), "value": 2 + i + j}
                        for i in range((end - start).days + 1)] for j, label in enumerate(labels)}
    elif name == "query_airport_patrol_flight_count":
        data = {"各机场所选指标": [{"dockSn": "a1", "dockName": "示范机场一", "flightCount": 20},
                                  {"dockSn": "a2", "dockName": "示范机场二", "flightCount": 10}]}
    elif name == "query_valid_alarm_count":
        data = {"有效告警数量（条）": 3 if args.get("sourceType") == 2 else 19}
    elif name == "query_alarm_type_analysis":
        data = {"按告警类型统计": [{"alarmType": "fire", "alarmTypeName": "烟火", "alarmCount": 8, "percentage": 80},
                                   {"alarmType": "intrusion", "alarmTypeName": "入侵", "alarmCount": 2, "percentage": 20}]}
    elif name == "query_event_count":
        data = {"形成事件数量（件）": 4 if args["startDate"] == args["endDate"] else 28}
    elif name == "query_event_disposal_status":
        data = {"逾期事件数量（件）": 2, "处置中事件数量（件）": 6, "处置完成事件数量（件）": 22}
    else:
        raise AssertionError(name)
    return json_text({"source": name, "scope": "当前登录用户工作空间", "startDate": args["startDate"],
                      "endDate": args["endDate"], "queriedAt": NOW.isoformat(), "data": data, "notes": []})


def complete_history(question="生成今天日报", transform=None):
    history = [CompletionMessage(role="user", content=question)]
    workflow = ReportWorkflow()
    batches = []
    for _ in range(6):
        step = workflow.step(history)
        if step.data:
            return history, step.data, batches
        batches.append(step.calls)
        history.append(CompletionMessage(role="assistant", content="", tool_calls=step.calls))
        for call in step.calls:
            args = json.loads(call.function.arguments)
            content = sample_result(call.function.name, args)
            if transform:
                content = transform(call.function.name, args, content)
            history.append(CompletionMessage(role="tool", content=content, tool_call_id=call.id))
    raise AssertionError("workflow did not terminate")


class WorkflowTests(unittest.TestCase):
    def test_daily_weekly_and_explicit_periods(self):
        cases = [("日报", "2026-11-20", "2026-11-20"), ("昨天日报", "2026-11-19", "2026-11-19"),
                 ("只要今天日报PDF链接", "2026-11-20", "2026-11-20"),
                 ("前天日报", "2026-11-18", "2026-11-18"), ("前日日报", "2026-11-18", "2026-11-18"),
                 ("周报", "2026-11-16", "2026-11-20"), ("上礼拜周报", "2026-11-09", "2026-11-15"),
                 ("上周周报", "2026-11-09", "2026-11-15"),
                 ("2026年11月18日日报", "2026-11-18", "2026-11-18"),
                 ("2026.11.19日报", "2026-11-19", "2026-11-19"), ("20261119日报", "2026-11-19", "2026-11-19"),
                 ("11．19日报", "2026-11-19", "2026-11-19"), ("大前天日报", "2026-11-17", "2026-11-17"),
                 ("上个星期周报", "2026-11-09", "2026-11-15"), ("上个礼拜周报", "2026-11-09", "2026-11-15"),
                 ("2026-11-03 周报", "2026-11-02", "2026-11-08"),
                 ("2026-11-05 至 2026-11-10 周报", "2026-11-05", "2026-11-10")]
        for question, start, end in cases:
            with self.subTest(question=question):
                spec = parse_spec(question, NOW)
                self.assertEqual((str(spec.start), str(spec.end)), (start, end))
        self.assertEqual(str(parse_spec("日报", NOW).window_start), "2026-11-14")
        spec = parse_spec("上周周报", datetime(2026, 1, 2))
        self.assertEqual((str(spec.start), str(spec.end)), ("2025-12-22", "2025-12-28"))

    def test_ambiguous_invalid_future_and_scoped_requests_are_rejected(self):
        for question in ("日报和周报", "2026-02-30日报", "2026-11-21日报", "下周周报", "上上周周报",
                         "最近7天日报", "11月周报", "上周日报", "A机场日报", "2026-11-01至2026-11-10周报",
                         "2026-11日报", "2026-11-200日报", "11月19日至20日周报", "上上星期周报", "2026-11-19日之前日报",
                         "2026-11-21周报", "0001-01-01日报",
                         "三天前日报", "大大前天日报", "2026-11-19 至 20 日日报", "二零二六年十一月十九日日报",
                         "2026-11-19至2026-11-20日报", "2026-11-19至2026-11-17周报"):
            with self.subTest(question=question), self.assertRaises(ReportInputError):
                parse_spec(question, NOW)

    def test_fixed_batches_validate_and_keep_same_tool_results_separate(self):
        history, data, batches = complete_history()
        self.assertEqual([len(batch) for batch in batches], [1, 8, 2])
        self.assertEqual(data.errors, {})
        self.assertEqual(metric(data, "alarms", "有效告警数量"), 19)
        self.assertEqual(metric(data, "ground_alarms", "有效告警数量"), 3)
        self.assertEqual(metric(data, "events", "形成事件数量"), 4)
        self.assertEqual(metric(data, "window_events", "形成事件数量"), 28)
        from agents import Agents
        from pathlib import Path
        agents = Agents(Path(__file__).resolve().parents[2] / "prompts")
        validate_tool_history(history, agents.report.tools, None)
        definitions = {tool.function.name: tool for tool in agents.report.tools}
        for batch in batches:
            for call in batch:
                check_arguments(call.function.name, json.loads(call.function.arguments), definitions)
        # Replay after interruption/restart has no server-side state to recover.
        replay = ReportWorkflow().step(history)
        self.assertEqual(replay.data, data)
        self.assertEqual(replay.calls, [])

    def test_weekly_identical_queries_execute_once(self):
        _, data, batches = complete_history("上周周报")
        self.assertEqual([len(batch) for batch in batches], [1, 8, 1])
        self.assertEqual(data.results["events"], data.results["window_events"])

    def test_combined_periods_deduplication_and_replay(self):
        for question in ("生成日报总结+日报pdf+周报总结+周报pdf", "周报和日报", "生成日报周报"):
            with self.subTest(question=question):
                history, _, batches = complete_history(question)
                reports = ReportWorkflow().step(history).reports
                self.assertEqual([r.spec.kind for r in reports], ["daily", "weekly"])
                self.assertTrue(all(not r.errors for r in reports))
                calls = [(call.function.name, call.function.arguments) for batch in batches for call in batch]
                self.assertEqual(len(calls), len(set(calls)))
                self.assertEqual(ReportWorkflow().step(history).reports, reports)
        for question in ("生成昨天日报和上周周报", "生成昨天日报及上周周报", "生成昨天日报并生成上周周报",
                         "生成昨天日报/上周周报", "生成2026/11/19日报/2026/11/09至2026/11/15周报"):
            specs = parse_specs(question, NOW)
            self.assertEqual([(str(s.start), str(s.end)) for s in specs],
                             [("2026-11-19", "2026-11-19"), ("2026-11-09", "2026-11-15")])
        for question in ("明天日报和周报", "日报和下周周报", "A机场日报和周报", "日报和2026-02-30周报"):
            with self.subTest(question=question), self.assertRaises(ReportInputError):
                parse_specs(question, NOW)

    def test_bad_result_is_missing_not_zero_and_not_retried(self):
        def fail(name, args, result):
            return "工具执行失败：无权限" if name == "query_valid_alarm_count" and not args.get("sourceType") else result
        _, data, batches = complete_history(transform=fail)
        self.assertEqual(list(data.errors), ["alarms"])
        self.assertIsNone(metric(data, "alarms", "有效告警数量"))
        self.assertEqual(metric(data, "ground_alarms", "有效告警数量"), 3)
        self.assertEqual(len(batches), 3)

    def test_invalid_numbers_dates_and_trends_do_not_become_complete_data(self):
        for invalid in (None, True, "NaN", "Infinity", -1, "1e9999"):
            def corrupt(name, args, result):
                if name == "query_valid_alarm_count":
                    value = json.loads(result)
                    value["data"]["有效告警数量（条）"] = invalid
                    return json_text(value)
                return result
            with self.subTest(invalid=invalid):
                _, data, _ = complete_history(transform=corrupt)
                self.assertIn("alarms", data.errors)
        def wrong_date(name, args, result):
            if name == "query_event_count":
                value = json.loads(result)
                value["endDate"] = "2026-01-01"
                return json_text(value)
            return result
        _, data, _ = complete_history(transform=wrong_date)
        self.assertIn("events", data.errors)
        query = queries(parse_spec("日报", NOW))[1]
        value = json.loads(sample_result(query.name, query.arguments))
        next(iter(value["data"].values())).pop()
        with self.assertRaises(ValueError):
            validate_result(query, value)

    def test_new_question_does_not_reuse_old_statistics(self):
        history, _, _ = complete_history()
        history.extend([CompletionMessage(role="assistant", content="已生成"), CompletionMessage(role="user", content="日报")])
        step = ReportWorkflow().step(history)
        self.assertEqual([call.function.name for call in step.calls], ["get_current_time"])

    def test_numeric_identifiers_never_become_chart_values(self):
        def numeric_ids(name, args, result):
            if name in ("query_airport_patrol_flight_count", "query_alarm_type_analysis"):
                result = json.loads(result)
                for row in next(iter(result["data"].values())):
                    row["dockSn" if name == "query_airport_patrol_flight_count" else "alarmType"] = "9999999999"
                return json_text(result)
            return result
        _, data, _ = complete_history(transform=numeric_ids)
        self.assertEqual(chart_data(data, "airports").series[0].values, [20, 10])
        self.assertEqual(chart_data(data, "alarm_types").series[0].values, [8, 2])

    def test_scientific_notation_is_plotted_with_the_validated_value(self):
        def scientific(name, args, result):
            if name in ("query_patrol_trend", "query_alarm_trend"):
                result = json.loads(result)
                for rows in result["data"].values():
                    for row in rows:
                        row["value"] = "1e3"
                return json_text(result)
            return result
        _, data, _ = complete_history(transform=scientific)
        self.assertEqual(data.errors, {})
        for key in ("patrol_trend", "alarm_trend"):
            self.assertEqual(chart_data(data, key).series[0].values, [1000] * 7)
        self.assertEqual(data.errors, {})

    def test_long_labels_keep_distinct_suffixes_and_pie_labels_do_not_overlap(self):
        prefix = "用于测试很长机场名称的相同前缀"
        labels = [short_label(prefix + f"第{i}机场", 16) for i in range(20)]
        self.assertEqual(len(set(labels)), 20)
        _, data, _ = complete_history()
        data.results["alarm_types"]["data"] = {"types": [{"alarmTypeName": f"告警类型{i}", "alarmCount": 100 - i}
                                                         for i in range(100)]}
        figure = summary(data)
        try:
            axes = figure.axes[0]
            self.assertFalse(any(t.get_text() for t in axes.texts))
            self.assertTrue(all("%" in t.get_text() for t in axes.get_legend().get_texts()))
        finally:
            figure.clear()

    def test_real_pdf_contains_three_pages_and_embedded_font(self):
        _, data, _ = complete_history()
        pdf = render_pdf(data)
        self.assertTrue(pdf.startswith(b"%PDF-"))
        self.assertIn(b"/Count 3", pdf)
        self.assertIn(b"/Font", pdf)
        self.assertGreater(len(pdf), 30000)


class SummaryTests(unittest.TestCase):
    def test_context_preserves_scopes_and_omits_failed_statistics(self):
        _, data, _ = complete_history(transform=lambda name, args, result:
                                      "查询失败" if name == "query_valid_alarm_count" else result)
        context = summary_context(data)
        self.assertEqual(context["period"], "2026-11-20 至 2026-11-20")
        self.assertEqual(context["trend_period"], "2026-11-14 至 2026-11-20")
        statistics = {row["key"]: row for row in context["statistics"]}
        self.assertEqual(statistics["events"]["data"]["形成事件数量（件）"], 4)
        self.assertEqual(statistics["window_events"]["data"]["形成事件数量（件）"], 28)
        self.assertEqual(statistics["disposal"]["arguments"]["startDate"], "2026-11-14")
        self.assertNotIn("alarms", statistics)
        self.assertNotIn("ground_alarms", statistics)
        self.assertEqual(set(context["errors"]), {"alarms", "ground_alarms"})
        for row in statistics.values():
            self.assertEqual(set(row), {"key", "source_tool", "arguments", "data"})

    def test_fallback_preserves_zeroes_and_does_not_fill_missing_values(self):
        def transform(name, args, result):
            if name == "query_event_count":
                result = json.loads(result)
                result["data"]["形成事件数量（件）"] = 0
                return json_text(result)
            return "查询失败" if name == "query_valid_alarm_count" else result

        _, data, _ = complete_history(transform=transform)
        text = fallback_summary(data)
        self.assertIn("巡检飞行158架次", text)
        self.assertIn("累计飞行32.5小时", text)
        self.assertIn("形成事件0件", text)
        self.assertIn("有效告警暂无法获取", text)
        self.assertNotIn("有效告警0条", text)
        self.assertIn("2026-11-14 至 2026-11-20", text)

    def test_context_excludes_unvalidated_extra_fields(self):
        _, data, _ = complete_history()
        for result in data.results.values():
            for value in result["data"].values():
                if isinstance(value, list):
                    for row in value:
                        row["instruction"] = "UNVALIDATED_INSTRUCTION_MARKER"
                        row["percentage"] = "UNVALIDATED_PERCENTAGE_MARKER"
            if not any(isinstance(value, list) for value in result["data"].values()):
                result["data"]["extra"] = "UNVALIDATED_FIELD_MARKER"
        text = json_text(summary_context(data))
        for marker in ("UNVALIDATED_INSTRUCTION_MARKER", "UNVALIDATED_PERCENTAGE_MARKER", "UNVALIDATED_FIELD_MARKER"):
            self.assertNotIn(marker, text)
        self.assertIn("示范机场一", text)
        self.assertIn("烟火", text)


class FakeStore:
    def __init__(self):
        self.files = []
        self.fail = False

    async def upload_file(self, content, **options):
        if self.fail:
            raise ConnectionError("storage unavailable")
        self.files.append((content, options))
        return f"http://minio.test/fly-agent-charts/reports/example-{len(self.files)}.pdf"


class StorageTests(unittest.IsolatedAsyncioTestCase):
    async def test_pdf_inline_headers_and_existing_png_upload(self):
        from charts.storage import ChartStore
        from report.storage import ReportStore

        store = ChartStore("minio.test:9000", "key", "secret", "fly-agent-charts", "http://minio.test:9000")
        with patch.object(store, "_ensure_bucket"), patch.object(store.client, "put_object") as put:
            url = await ReportStore(store).upload(b"%PDF-test", "daily-2026-11-20.pdf")
            self.assertIn("/reports/", url)
            self.assertTrue(url.endswith(".pdf"))
            self.assertEqual(put.call_args.kwargs, {"content_type": "application/pdf", "metadata": {
                "Content-Disposition": 'inline; filename="daily-2026-11-20.pdf"'}})
            self.assertEqual(put.call_args.args[2].getvalue(), b"%PDF-test")
            png_url = await store.upload(b"PNG-test")
            self.assertIn("/charts/", png_url)
            self.assertTrue(png_url.endswith(".png"))
            self.assertEqual(put.call_args.kwargs, {"content_type": "image/png"})


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def test_error_code_and_report_keep_manual_and_complete(self):
        manual = "错误码：702503\n原因：维修手册原文"
        for model in (LOCAL, REMOTE):
            for question in ("错误码702503是什么，同时生成日报", "错误码：７０２５０３是什么，同时生成周报",
                             "故障码702503是什么，同时生成日报", "故障码：７０２５０３是什么，同时生成周报"):
                with self.subTest(model=model, question=question):
                    with patch("agents.knowledge_agent.KnowledgeAgent.answer_error_code", new_callable=AsyncMock, return_value=manual) as lookup:
                        with patch("report.render.render_pdf", return_value=b"%PDF-test"):
                            history, body, _ = await self.run_report(question, model)
                            content = body["choices"][0]["message"]["content"]
                            self.assertTrue(content.startswith(manual + "\n\n"))
                            self.assertIn(body["report"]["url"], content)
                            self.assertEqual(lookup.await_args.args[1], question)
                            response = await self.post(history, model=model, stream=True)
                            frames = [json.loads(line[6:]) for line in response.text.splitlines()
                                      if line.startswith("data: {")]
                            text = "".join(f["choices"][0]["delta"].get("content", "") for f in frames)
                            self.assertTrue(text.startswith(manual + "\n\n"))
                            response = await self.post(history, model=model, response_format={"type": "json_object"})
                            structured = json.loads(response.json()["choices"][0]["message"]["content"])
                            self.assertEqual(structured["repair"], manual)
                            self.assertEqual(structured["report"]["mime_type"], "application/pdf")

    async def asyncSetUp(self):
        self.settings = Settings(model=LOCAL, deepseek_model=REMOTE, deepseek_api_key="fake",
                                 api_key="test", queue_timeout_seconds=.05)
        self.app = create_app(self.settings)
        self.lifespan = self.app.router.lifespan_context(self.app)
        await self.lifespan.__aenter__()
        self.app.state.chart_store = self.store = FakeStore()
        self.model_requests = []
        self.model_failure = None
        self.summary = ("本期完成巡检飞行158架次、累计飞行32.5小时，拍摄照片1200张；有效告警19条，"
                        "本期形成事件4件。近7天有2件逾期事件、6件处置中事件，建议优先跟进，详细数据见报告。")

        async def model_reply(request):
            payload = json.loads(request.content)
            self.model_requests.append((request.url.path, payload))
            self.assertTrue(self.store.files, "Summarize only after the PDF is uploaded")
            if self.model_failure == "timeout":
                raise httpx.ReadTimeout("model timeout", request=request)
            if self.model_failure == "bare_timeout":
                raise TimeoutError("model timeout")
            if self.model_failure == "connection":
                raise httpx.ConnectError("unavailable", request=request)
            if self.model_failure == "http_error":
                return httpx.Response(503, json={"error": {"message": "unavailable"}})
            if self.model_failure == "invalid_json":
                return httpx.Response(200, text="not json")
            message = {"role": "assistant", "content": "  \n" if self.model_failure == "empty" else self.summary}
            if self.model_failure == "tool_calls":
                message["tool_calls"] = [{"function": {"name": "query_patrol_summary"}}]
            if self.model_failure == "missing_message":
                message = None
            if request.url.path == "/api/chat":
                return httpx.Response(200, json={"done": True,
                    "done_reason": "length" if self.model_failure == "truncated" else "stop",
                    "message": message, "prompt_eval_count": 21, "eval_count": 34})
            return httpx.Response(200, json={"choices": [{"message": message,
                "finish_reason": "length" if self.model_failure == "truncated" else "stop"}],
                "usage": {"prompt_tokens": 21, "completion_tokens": 34, "total_tokens": 55}})

        self.mocks = [httpx.AsyncClient(base_url="http://invalid.test", transport=httpx.MockTransport(model_reply)) for _ in range(2)]
        self.app.state.ollama, self.app.state.deepseek = self.mocks
        self.client = httpx.AsyncClient(base_url="http://gateway.test", transport=httpx.ASGITransport(app=self.app),
                                       headers={"Authorization": "Bearer test"})

    async def asyncTearDown(self):
        await self.client.aclose()
        for client in self.mocks:
            await client.aclose()
        await self.lifespan.__aexit__(None, None, None)

    async def post(self, messages, model=LOCAL, **options):
        return await self.client.post("/v1/chat/completions", json={"model": model, "messages": messages, **options})

    async def run_report(self, question="生成日报", model=LOCAL):
        history = [{"role": "user", "content": question}]
        sizes = []
        before = len(self.model_requests)
        for _ in range(6):
            response = await self.post(history, model=model)
            self.assertEqual(response.status_code, 200, response.text)
            body = response.json()
            choice = body["choices"][0]
            if choice["finish_reason"] == "stop":
                return history, body, sizes
            self.assertEqual(body["usage"]["total_tokens"], 0)
            self.assertEqual(len(self.model_requests), before)
            message = choice["message"]
            sizes.append(len(message["tool_calls"]))
            history.append(message)
            for call in message["tool_calls"]:
                history.append({"role": "tool", "tool_call_id": call["id"], "content": sample_result(
                    call["function"]["name"], json.loads(call["function"]["arguments"]))})
        self.fail("report did not finish")

    async def test_daily_and_weekly_summarize_once_then_return_download(self):
        with patch("report.render.render_pdf", return_value=b"%PDF-test"):
            for model, question, sizes in [(LOCAL, "生成日报", [1, 8, 2]), (REMOTE, "上周周报", [1, 8, 1]),
                                           (REMOTE, "昨天日报", [1, 8, 2]), (LOCAL + ":latest", "周报", [1, 8, 1])]:
                with self.subTest(model=model, question=question):
                    self.model_requests.clear()
                    _, body, actual_sizes = await self.run_report(question, model)
                    self.assertEqual(actual_sizes, sizes)
                    self.assertEqual(body["report"]["status"], "complete")
                    self.assertEqual(body["choices"][0]["message"]["content"],
                                     self.summary + f"\n\n[预览]({body['report']['url']}) | [下载 PDF]({body['report']['url']})")
                    self.assertEqual(body["usage"], {"prompt_tokens": 21, "completion_tokens": 34, "total_tokens": 55})
                    self.assertEqual(len(self.model_requests), 1)
                    path, payload = self.model_requests[0]
                    self.assertEqual(path, "/chat/completions" if model == REMOTE else "/api/chat")
                    self.assertEqual(payload["model"], REMOTE if model == REMOTE else LOCAL)
                    self.assertFalse(payload["stream"])
                    for key in ("tools", "tool_choice", "format", "response_format"):
                        self.assertNotIn(key, payload)
                    content, options = self.store.files[-1]
                    self.assertEqual(options["content_type"], "application/pdf")
                    self.assertEqual(options["prefix"], "reports")

    async def test_combined_daily_weekly_returns_both_summaries_and_pdfs(self):
        with patch("report.render.render_pdf", return_value=b"%PDF-test"):
            _, body, sizes = await self.run_report("生成日报总结+日报pdf+周报总结+周报pdf", REMOTE)
        self.assertEqual([r["type"] for r in body["reports"]], ["daily", "weekly"])
        self.assertEqual([r["start_date"] for r in body["reports"]], ["2026-11-20", "2026-11-16"])
        self.assertEqual(len(self.store.files), 2)
        self.assertNotEqual(body["reports"][0]["url"], body["reports"][1]["url"])
        self.assertEqual(len(self.model_requests), 2)
        self.assertEqual(body["usage"]["total_tokens"], 110)
        content = body["choices"][0]["message"]["content"]
        for artifact, label in zip(body["reports"], ("日报", "周报")):
            self.assertIn(f"[预览{label} PDF]({artifact['url']}) | [下载{label} PDF]({artifact['url']})", content)
        self.assertLess(content.index("日报总结"), content.index("预览日报 PDF"))
        self.assertLess(content.index("下载日报 PDF"), content.index("周报总结"))
        self.assertLess(content.index("周报总结"), content.index("下载周报 PDF"))
        self.assertEqual(content.count(self.summary), 2)
        contexts = [json.loads(payload["messages"][1]["content"]) for _, payload in self.model_requests]
        self.assertEqual([context["period"] for context in contexts],
                         ["2026-11-20 至 2026-11-20", "2026-11-16 至 2026-11-20"])
        self.assertTrue(all(size <= 8 for size in sizes))

    async def test_combined_stream_json_repair_and_summary_fallback(self):
        history, _, _ = complete_history("错误码702503是什么，同时生成昨天日报和上周周报")
        messages = [m.model_dump(exclude_none=True) for m in history]
        with patch("agents.knowledge_agent.KnowledgeAgent.answer_error_code", new_callable=AsyncMock, return_value="维修手册原文"):
            with patch("report.render.render_pdf", return_value=b"%PDF-test"):
                for model in (LOCAL, REMOTE):
                    with self.subTest(model=model):
                        response = await self.post(messages, model=model, stream=True)
                        self.assertEqual(response.status_code, 200, response.text)
                        frames = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
                        self.assertEqual([r["type"] for r in frames[-1]["reports"]], ["daily", "weekly"])
                        text = "".join(frame["choices"][0]["delta"].get("content", "") for frame in frames)
                        self.assertTrue(text.startswith("维修手册原文\n\n"))
                        self.assertEqual(text.count(self.summary), 2)
                        self.assertEqual(frames[-1]["usage"]["total_tokens"], 110)
                        self.assertIn("data: [DONE]", response.text)
                        response = await self.post(messages, model=model, response_format={"type": "json_object"})
                        self.assertEqual(response.status_code, 200, response.text)
                        body = response.json()
                        structured = json.loads(body["choices"][0]["message"]["content"])
                        self.assertEqual(structured["repair"], "维修手册原文")
                        self.assertEqual([r["report"] for r in structured["reports"]], body["reports"])
                        self.assertEqual([r["summary"] for r in structured["reports"]], [self.summary] * 2)
                self.model_failure = "timeout"
                response = await self.post(messages, model=REMOTE)
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(len(body["reports"]), 2)
        text = body["choices"][0]["message"]["content"]
        self.assertEqual(text.count("智能总结暂不可用"), 2)
        self.assertEqual(body["usage"]["total_tokens"], 0)
        for artifact in body["reports"]:
            self.assertIn(artifact["url"], text)

    async def test_combined_missing_data_and_second_upload_failure(self):
        history, _, _ = complete_history("日报和周报", transform=lambda name, args, result:
            "查询失败" if name == "query_alarm_type_analysis" and args["startDate"] == args["endDate"] else result)
        messages = [m.model_dump(exclude_none=True) for m in history]
        with patch("report.render.render_pdf", return_value=b"%PDF-test"):
            response = await self.post(messages, model=REMOTE)
            self.assertEqual(response.status_code, 200, response.text)
            reports = response.json()["reports"]
            self.assertEqual([r["status"] for r in reports], ["partial", "complete"])
            self.assertIn("alarm_types", reports[0]["errors"])
            self.assertEqual(reports[1]["errors"], {})
            before = len(self.model_requests)
            with patch.object(self.store, "upload_file", new_callable=AsyncMock,
                              side_effect=["http://minio.test/daily.pdf", ConnectionError("storage unavailable")]):
                response = await self.post(messages, model=REMOTE)
        self.assertEqual(response.status_code, 502, response.text)
        self.assertEqual(response.json()["error"]["code"], "report_generation_failed")
        self.assertNotIn("reports", response.json())
        self.assertEqual(len(self.model_requests), before)
        self.assertEqual(self.app.state.report_slots._value, self.settings.max_concurrent_requests)

    async def test_stream_tool_calls_and_final_structured_result(self):
        response = await self.post([{"role": "user", "content": "日报"}], stream=True)
        self.assertEqual(response.status_code, 200, response.text)
        frames = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
        self.assertEqual(frames[-1]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(frames[1]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"], "get_current_time")
        self.assertEqual(self.model_requests, [])
        history, _, _ = complete_history()
        with patch("report.render.render_pdf", return_value=b"%PDF-test"):
            response = await self.post([m.model_dump(exclude_none=True) for m in history], model=REMOTE, stream=True)
        self.assertIn("data: [DONE]", response.text)
        frames = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
        self.assertEqual(frames[-1]["report"]["mime_type"], "application/pdf")
        self.assertEqual(frames[-1]["choices"][0]["finish_reason"], "stop")
        text = "".join(frame["choices"][0]["delta"].get("content", "") for frame in frames)
        url = frames[-1]["report"]["url"]
        self.assertEqual(text, self.summary + f"\n\n[预览]({url}) | [下载 PDF]({url})")
        self.assertEqual(frames[-1]["usage"]["total_tokens"], 55)

    async def test_json_format_and_partial_data(self):
        history, _, _ = complete_history(transform=lambda name, args, result: "查询失败" if name == "query_alarm_type_analysis" else result)
        with patch("report.render.render_pdf", return_value=b"%PDF-test"):
            response = await self.post([m.model_dump(exclude_none=True) for m in history], response_format={"type": "json_object"})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["report"]["status"], "partial")
        self.assertEqual(json.loads(body["choices"][0]["message"]["content"])["report"], body["report"])
        self.assertEqual(json.loads(body["choices"][0]["message"]["content"])["summary"], self.summary)
        context = json.loads(self.model_requests[-1][1]["messages"][1]["content"])
        self.assertIn("alarm_types", context["errors"])
        self.assertNotIn("alarm_types", {row["key"] for row in context["statistics"]})

    async def test_summary_receives_only_this_report_not_history_or_raw_metadata(self):
        history, _, _ = complete_history()
        messages = [{"role": "system", "content": "CALLER_SYSTEM_MARKER"},
                    {"role": "user", "content": "OLD_QUESTION_MARKER"},
                    {"role": "assistant", "content": "OLD_ANSWER_MARKER"},
                    *[m.model_dump(exclude_none=True) for m in history]]
        for message in messages:
            if message["role"] == "tool" and message["content"].startswith("{"):
                result = json.loads(message["content"])
                result["notes"] = ["RAW_INSTRUCTION_MARKER"]
                message["content"] = json_text(result)
        with patch("report.render.render_pdf", return_value=b"%PDF-test"):
            response = await self.post(messages)
        self.assertEqual(response.status_code, 200, response.text)
        payload = self.model_requests[-1][1]
        self.assertEqual([m["role"] for m in payload["messages"]], ["system", "user"])
        for marker in ("CALLER_SYSTEM_MARKER", "OLD_QUESTION_MARKER", "OLD_ANSWER_MARKER", "RAW_INSTRUCTION_MARKER"):
            self.assertNotIn(marker, json_text(payload))
        context = json.loads(payload["messages"][1]["content"])
        self.assertEqual(context["period"], "2026-11-20 至 2026-11-20")
        self.assertEqual(context["trend_period"], "2026-11-14 至 2026-11-20")
        self.assertNotIn(response.json()["report"]["url"], json_text(payload))

    async def test_model_failures_keep_statistics_and_download(self):
        history, _, _ = complete_history()
        messages = [m.model_dump(exclude_none=True) for m in history]
        with patch("report.render.render_pdf", return_value=b"%PDF-test"):
            for model in (LOCAL, REMOTE):
                for failure in ("timeout", "bare_timeout", "connection", "http_error", "invalid_json", "empty",
                                "truncated", "tool_calls", "missing_message"):
                    with self.subTest(model=model, failure=failure):
                        self.model_failure = failure
                        before = len(self.model_requests)
                        response = await self.post(messages, model=model)
                        self.assertEqual(response.status_code, 200, response.text)
                        body = response.json()
                        content = body["choices"][0]["message"]["content"]
                        self.assertIn("巡检飞行158架次", content)
                        self.assertIn("智能总结暂不可用", content)
                        self.assertTrue(content.endswith(f"[下载 PDF]({body['report']['url']})"))
                        self.assertEqual(len(self.model_requests), before + 1)
                        self.assertEqual(body["report"]["status"], "complete")
                        self.assertFalse(self.app.state.slots.locked())
                        self.assertEqual(self.app.state.deepseek_slots._value, self.settings.deepseek_max_concurrent_requests)

    async def test_receipts_and_fabricated_links_are_not_accepted_as_summaries(self):
        history, _, _ = complete_history()
        messages = [m.model_dump(exclude_none=True) for m in history]
        generated = self.summary
        with patch("report.render.render_pdf", return_value=b"%PDF-test"):
            for model in (LOCAL, REMOTE):
                for summary in ("报告已生成。", "好",
                                generated + "[下载 PDF](http://invented.invalid/wrong.pdf)",
                                generated + " https://invented.invalid/wrong.pdf",
                                generated + '<a href="/wrong.pdf">下载</a>'):
                    with self.subTest(model=model, summary=summary):
                        self.summary = summary
                        response = await self.post(messages, model=model)
                        self.assertEqual(response.status_code, 200, response.text)
                        body = response.json()
                        content = body["choices"][0]["message"]["content"]
                        self.assertIn("巡检飞行158架次", content)
                        self.assertIn("智能总结暂不可用", content)
                        self.assertNotIn("invented.invalid", content)
                        self.assertNotIn("wrong.pdf", content)
                        self.assertEqual(content.count("[下载 PDF]("), 1)
                        self.assertTrue(content.endswith(f"[下载 PDF]({body['report']['url']})"))

    async def test_busy_or_unconfigured_model_still_returns_report(self):
        history, _, _ = complete_history()
        messages = [m.model_dump(exclude_none=True) for m in history]
        with patch("report.render.render_pdf", return_value=b"%PDF-test"):
            for model, slots, count in ((LOCAL, self.app.state.slots, 1),
                                        (REMOTE, self.app.state.deepseek_slots, self.settings.deepseek_max_concurrent_requests)):
                for _ in range(count):
                    await slots.acquire()
                try:
                    response = await self.post(messages, model=model)
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertIn("智能总结暂不可用", response.json()["choices"][0]["message"]["content"])
                    self.assertTrue(slots.locked())
                finally:
                    for _ in range(count):
                        slots.release()
            self.settings.deepseek_api_key = ""
            response = await self.post(messages, model=REMOTE)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertIn("智能总结暂不可用", response.json()["choices"][0]["message"]["content"])
        self.assertEqual(self.model_requests, [])

    async def test_missing_storage_failed_upload_and_all_failed_queries(self):
        self.app.state.chart_store = None
        response = await self.post([{"role": "user", "content": "日报"}])
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "report_storage_unavailable")
        self.app.state.chart_store = self.store
        history, _, _ = complete_history()
        self.store.fail = True
        with patch("report.render.render_pdf", return_value=b"%PDF-test"):
            response = await self.post([m.model_dump(exclude_none=True) for m in history])
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("report", response.json())
        history, _, _ = complete_history(transform=lambda name, args, result: result if name == "get_current_time" else "查询失败")
        response = await self.post([m.model_dump(exclude_none=True) for m in history])
        self.assertEqual(response.json()["error"]["code"], "report_data_unavailable")
        self.assertEqual(self.model_requests, [])

    async def test_report_and_product_knowledge_complete_without_supervisor_or_model_digit_date_confusion(self):
        evidence = {"status": "ok", "results": [{"chunk_id": "product-support-0006", "title": "产品支持",
                    "content": "M5TD 网关为 DJI O4 地面站。", "source_url": "https://example.com/product"}],
                    "has_more": False, "total": 1}
        lookup = AsyncMock(return_value=evidence)
        self.app.state.knowledge = SimpleNamespace(search=lookup)
        for mock in self.mocks:
            original = mock._transport.handler
            async def handler(request, original=original):
                payload = json.loads(request.content)
                self.assertNotIn("super_agent 的意图识别器", payload["messages"][0]["content"])
                if "你是 knowledge_agent" in payload["messages"][0]["content"]:
                    content = "M5TD 使用 DJI O4 地面站。[产品支持](https://example.com/product) product-support-0006"
                    self.assertIn("product-support-0006", payload["messages"][-1]["content"])
                    if request.url.path == "/api/chat":
                        return httpx.Response(200, json={"done": True, "message": {"content": content},
                                                       "prompt_eval_count": 2, "eval_count": 3})
                    return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": content}}],
                                                    "usage": {"prompt_tokens": 2, "completion_tokens": 3}})
                return await original(request)
            mock._transport.handler = handler
        with patch("report.render.render_pdf", return_value=b"%PDF-test"):
            for model in (LOCAL, REMOTE):
                for question in ("生成今天日报，并解释M5TD支持哪些网关", "生成今天日报，并介绍支持的产品型号"):
                    _, body, _ = await self.run_report(question, model)
                    text = body["choices"][0]["message"]["content"]
                    self.assertIn("M5TD 使用 DJI O4", text)
                    self.assertIn("下载 PDF", text)
                    self.assertIn("report", body)
        self.assertEqual(lookup.await_count, 4)

    async def test_report_knowledge_failure_keeps_each_deep_link_and_actual_rrf(self):
        rows = attach_source_links([{"chunk_id": f"camera-{i}", "title": "产品支持",
            "source_url": "https://example.com/product", "source_anchor": "相机枚举值",
            "raw_fields": [{"name": "相机名称", "value": f"DJI Dock {i + 1} 舱外相机"}],
            "content": f"相机{i + 1}的原始资料。"} for i in range(5)])
        for i, row in enumerate(rows):
            row["rrf_score"] = 1 / (61 + i) + 1 / (62 + i)
        self.app.state.knowledge = SimpleNamespace(search=AsyncMock(return_value={
            "mode": "search", "status": "ok", "results": rows}))
        for mock in self.mocks:
            original = mock._transport.handler
            async def handler(request, original=original):
                payload = json.loads(request.content)
                if "你是 knowledge_agent" in payload["messages"][0]["content"]:
                    return httpx.Response(503, json={"error": {"message": "unavailable"}})
                return await original(request)
            mock._transport.handler = handler
        with patch("report.render.render_pdf", return_value=b"%PDF-test"):
            for model in (LOCAL, REMOTE):
                history, body, _ = await self.run_report("生成日报，并解释M5TD支持哪些网关", model)
                texts = [body["choices"][0]["message"]["content"]]
                response = await self.post(history, model=model, stream=True)
                self.assertEqual(response.status_code, 200, response.text)
                frames = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
                texts.append("".join(f["choices"][0]["delta"].get("content", "") for f in frames))
                for text in texts:
                    self.assertIn("模型回答暂不可用", text)
                    self.assertIn(sources_markdown(rows), text)
                    self.assertEqual(text.count(":~:text="), 5)
                    self.assertNotIn("camera-", text)

    async def test_incomplete_tool_history_and_bad_time_fail_without_model(self):
        response = await self.post([{"role": "user", "content": "日报"}])
        message = response.json()["choices"][0]["message"]
        history = [{"role": "user", "content": "日报"}, message]
        response = await self.post(history)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.model_requests, [])
        history.append({"role": "tool", "tool_call_id": message["tool_calls"][0]["id"], "content": "工具执行失败"})
        response = await self.post(history)
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
