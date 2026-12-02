"""Agent ownership and public tool round trips; no live models or business data."""

import json
import unittest
from unittest.mock import AsyncMock, Mock

import httpx

from agents import Agents, plan_route
from agents.repair_agent import wants_repair
from app import BASE_DIR, CompletionMessage, Settings, create_app
from rag.config import RagSettings
from rag.contracts import ManualField, RagError, Record, Source
from rag.service import ManualLookup, render_answer


class RoutingContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_latest_user_report_keywords_select_report(self):
        for question, expected in (("你好", "database_agent"), ("本月告警多少", "database_agent"),
                                   ("生成月报", "database_agent"), ("统计报告", "database_agent"),
                                   ("那上个月呢？", "database_agent"), ("生成日报", "report"),
                                   ("本周周报", "report")):
            with self.subTest(question=question):
                history = [CompletionMessage(role="user", content="生成日报"),
                           CompletionMessage(role="assistant", content="日报已生成"),
                           CompletionMessage(role="user", content=question)]
                classify = AsyncMock(return_value={"agent": "database_agent", "knowledge_query": None})
                self.assertEqual((await plan_route(history, classify)).agent, expected)
                self.assertEqual(classify.await_count, 0 if expected == "report" else 1)

    async def test_repair_remains_manual_only_or_chains_general(self):
        for keyword in ("故障码", "错误码"):
            for suffix, expected in (("是什么，怎么解决？", None), ("，是否需要重启？", None),
                                     ("，请帮我看看", None), ("，这是什么意思？", None),
                                     ("，请解释一下这个错误", None), ("，能查询出来吗", None),
                                     ("，对飞行有什么影响", None),
                                     ("，设备还能正常工作吗", None),
                                     ("，无人机还能飞行吗", None),
                                     ("，检查设备状态有用吗", None),
                                     ("，可以继续巡检吗", None),
                                     ("，查看告警详情能确认吗", None),
                                     ("是什么，再查机场状态", "general"),
                                     ("是什么 查询机场状态", "general"),
                                     ("查询机场状态", "general"),
                                     ("是什么和查询机场状态", "general"),
                                     ("，查询设备故障记录", "general"),
                                     ("，统计本月告警处理数量", "general"),
                                     ("，查看任务执行错误记录", "general"),
                                     ("，查询机场状态和故障记录", "general"),
                                     (" 查询当前时间", "general"),
                                     ("，机场在线吗", "general"),
                                     ("，查询编号123456的设备状态", "general"),
                                     ("是什么，顺便统计本月告警", "general"),
                                     ("是什么，顺便解释什么是无人机航线", "general"),
                                     ("是什么，同时生成日报", "report")):
                with self.subTest(keyword=keyword, suffix=suffix):
                    question = CompletionMessage(role="user", content=keyword + "702503" + suffix)
                    classify = AsyncMock(return_value={"agent": "database_agent", "knowledge_query": None})
                    route = await plan_route([question], classify)
                    self.assertEqual((route.agent, route.repair_question),
                                     ("database_agent" if expected == "general" else expected, question.content))

    def test_both_keywords_require_exactly_six_digits(self):
        for keyword in ("故障码", "错误码"):
            for code, expected in (("702503", True), ("： ７０２５０３", True),
                                   ("为000001", True), (" 12345", False),
                                   ("1234567", False), ("١٢٣٤٥٦", False), ("是多少", False)):
                with self.subTest(keyword=keyword, code=code):
                    self.assertEqual(wants_repair(keyword + code), expected)
        self.assertFalse(wants_repair("702503是什么"))


class DirectRepairTests(unittest.IsolatedAsyncioTestCase):
    async def test_database_lookup_without_model_or_inference_capacity(self):
        settings = Settings(model="routing-local", deepseek_model="routing-remote",
                            deepseek_api_key="", queue_timeout_seconds=.01)
        app = create_app(settings)
        record = Record(record_id=1, error_code="702503", category="cloud_error",
                        fields=[ManualField(label="原因", value="手册原文")],
                        source=Source(file="manual.xlsx", sheet="codes", row_start=2, row_end=2, sha256="test"))
        database = Mock()
        database.query.return_value = [record]
        expected = render_answer([record], [])

        async def reject_model(request):
            self.fail("Repair lookup must not call any model, including routing or summaries")

        async with app.router.lifespan_context(app):
            app.state.rag = ManualLookup(RagSettings(enabled=True), database)
            async with httpx.AsyncClient(base_url="http://upstream.test",
                                         transport=httpx.MockTransport(reject_model)) as upstream:
                app.state.ollama, app.state.deepseek = upstream, upstream
                # A direct database query must also work when inference is busy.
                slots = (app.state.slots, app.state.deepseek_slots)
                held = [0, 0]
                for index, semaphore in enumerate(slots):
                    while not semaphore.locked():
                        await semaphore.acquire()
                        held[index] += 1
                try:
                    async with httpx.AsyncClient(base_url="http://gateway.test",
                                                 transport=httpx.ASGITransport(app=app)) as client:
                        for model in (settings.model, settings.deepseek_model):
                            for keyword in ("故障码", "错误码"):
                                for question in (keyword + "702503是什么，怎么解决？",
                                                 keyword + "： ７０２５０３", keyword + "为702503\n请解释一下",
                                                 keyword + "702503，请帮我看看",
                                                 keyword + "702503，对飞行有什么影响",
                                                 keyword + "702503，设备还能正常工作吗",
                                                 keyword + "702503，检查设备状态有用吗",
                                                 keyword + "702503，可以继续巡检吗"):
                                    for stream in (False, True):
                                        with self.subTest(model=model, question=question, stream=stream):
                                            database.reset_mock()
                                            response = await client.post("/v1/chat/completions", json={
                                                "model": model, "messages": [{"role": "user", "content": question}],
                                                "stream": stream})
                                            self.assertEqual(response.status_code, 200, response.text)
                                            database.query.assert_called_once_with(["702503"])
                                            if stream:
                                                frames = [json.loads(line[6:]) for line in response.text.splitlines()
                                                          if line.startswith("data: {")]
                                                content = "".join(frame["choices"][0]["delta"].get("content", "")
                                                                  for frame in frames)
                                                self.assertIn("data: [DONE]", response.text)
                                                self.assertEqual(frames[-1]["usage"]["total_tokens"], 0)
                                            else:
                                                content = response.json()["choices"][0]["message"]["content"]
                                                self.assertEqual(response.json()["usage"]["total_tokens"], 0)
                                            self.assertEqual(content, expected)
                        response = await client.post("/v1/chat/completions", json={
                            "model": settings.model, "messages": [
                                {"role": "user", "content": "故障码702503是什么"},
                                {"role": "assistant", "content": "", "tool_calls": [{
                                    "id": "existing_call", "type": "function",
                                    "function": {"name": "query_devices", "arguments": "{}"}}]},
                                {"role": "tool", "tool_call_id": "existing_call", "content": "{}"}]})
                        self.assertEqual(response.status_code, 200, response.text)
                        self.assertEqual(response.json()["choices"][0]["message"]["content"], expected)
                        database.query.return_value = []
                        response = await client.post("/v1/chat/completions", json={
                            "model": settings.model, "messages": [{"role": "user", "content": "故障码000001"}]})
                        self.assertEqual(response.status_code, 200)
                        self.assertIn("手册中未找到以下错误码：000001", response.text)
                        database.query.side_effect = RagError(503, "database_unavailable", "数据库暂不可用")
                        response = await client.post("/v1/chat/completions", json={
                            "model": settings.deepseek_model,
                            "messages": [{"role": "user", "content": "错误码702503"}]})
                        self.assertEqual(response.status_code, 200)
                        self.assertIn("维修手册查询失败：数据库暂不可用", response.text)
                finally:
                    for semaphore, count in zip(slots, held):
                        for _ in range(count):
                            semaphore.release()

    def test_general_receives_full_catalog_and_rules(self):
        agents = Agents(BASE_DIR / "prompts")
        self.assertEqual(len(agents.general.tools), 29)
        self.assertEqual(agents.general.tools, agents.all_tools)
        self.assertEqual(len(agents.report.tools), 10)
        self.assertIn(agents.library.text("tool_rules.json", "rules"), agents.general.system_prompt)
        self.assertFalse(hasattr(agents, "chat"))


class GeneralToolRoundTripTests(unittest.IsolatedAsyncioTestCase):
    async def test_local_and_remote_can_call_business_tools_and_continue(self):
        settings = Settings(model="routing-local", deepseek_model="routing-remote", deepseek_api_key="fake")
        app = create_app(settings)
        offered = []
        question = "查询机场状态"
        answer = "机场在线"
        request_tool = True

        async def upstream(request):
            body = json.loads(request.content)
            if ("agent" in (body.get("format") or {}).get("properties", {}) or
                    "super_agent 的意图识别器" in body["messages"][0]["content"]):
                content = json.dumps({"agent": "database_agent", "knowledge_query": None})
                if request.url.path == "/api/chat":
                    return httpx.Response(200, json={"done": True, "message": {"content": content}})
                return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": content}}]})
            if request.url.path == "/api/chat":
                system = body["messages"][0]["content"]
                catalog = json.loads(system.split("\n可用工具：", 1)[1].split("\ntool_choice：", 1)[0])
                offered.append(catalog)
                decision = ({"response_type": "tool_call", "content": "",
                             "tool_calls": [{"name": "query_devices", "arguments": {}}]} if request_tool else
                            {"response_type": "chat", "content": answer, "tool_calls": []})
                return httpx.Response(200, json={"done": True, "done_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps(decision, ensure_ascii=False)},
                    "prompt_eval_count": 1, "eval_count": 1})
            offered.append(body["tools"])
            message = ({"role": "assistant", "content": "", "tool_calls": [{"id": "call_device",
                        "type": "function", "function": {"name": "query_devices", "arguments": "{}"}}]}
                       if request_tool else {"role": "assistant", "content": answer})
            return httpx.Response(200, json={"choices": [{"index": 0, "message": message,
                "finish_reason": "tool_calls" if request_tool else "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(base_url="http://ollama.test", transport=httpx.MockTransport(upstream)) as local:
                async with httpx.AsyncClient(base_url="https://deepseek.test", transport=httpx.MockTransport(upstream)) as remote:
                    app.state.ollama, app.state.deepseek = local, remote
                    async with httpx.AsyncClient(base_url="http://gateway.test",
                                                 transport=httpx.ASGITransport(app=app)) as client:
                        for model in (settings.model, settings.deepseek_model):
                            with self.subTest(model=model):
                                request_tool = True
                                history = [{"role": "user", "content": question}]
                                first = await client.post("/v1/chat/completions", json={"model": model, "messages": history})
                                self.assertEqual(first.status_code, 200, first.text)
                                reply = first.json()["choices"][0]["message"]
                                call = reply["tool_calls"][0]
                                self.assertEqual(call["function"]["name"], "query_devices")
                                history.extend([reply, {"role": "tool", "tool_call_id": call["id"],
                                                       "content": '{"online":true}'}])
                                request_tool = False
                                final = await client.post("/v1/chat/completions", json={"model": model, "messages": history})
                                self.assertEqual(final.status_code, 200, final.text)
                                self.assertEqual(final.json()["choices"][0]["message"]["content"], answer)
                        expected = [t.model_dump() for t in app.state.agents.all_tools]
                        self.assertEqual(offered, [expected] * 4)


if __name__ == "__main__":
    unittest.main()
