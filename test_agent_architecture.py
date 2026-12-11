"""Public chat contracts for the supervisor and its two agent owners, without live services."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx

from app import BASE_DIR, Settings, create_app
from agents import Agents
from rag.knowledge.citations import attach_source_links, sources_markdown, with_sources


class AgentOwnershipTests(unittest.TestCase):
    def test_only_two_children_and_separate_tool_ownership(self):
        agents = Agents(BASE_DIR / "prompts")
        self.assertEqual(agents.super.tools, [])
        self.assertEqual(len(agents.database_agent.tools), 29)
        self.assertEqual(agents.database_agent.tools, agents.all_tools)
        self.assertEqual([t.function.name for t in agents.knowledge_agent.tools], ["search_knowledge"])
        self.assertIs(agents.report, agents.database_agent.report)
        self.assertIs(agents.general, agents.database_agent)


class PublicChatTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.settings = Settings(model="local-test", deepseek_model="remote-test", deepseek_api_key="fake",
                                 context_compaction_enabled=False)
        self.app = create_app(self.settings)
        self.lifespan = self.app.router.lifespan_context(self.app)
        await self.lifespan.__aenter__()
        self.intent = {"agent": "super", "knowledge_query": None}
        self.calls = []
        self.decisions = []
        self.reply = "你好！"
        self.evidence = {"status": "ok", "results": [{"chunk_id": "product-6", "content": "M5TD 搭配机场4。",
                         "source_url": "https://example.com/product", "title": "产品支持"}],
                         "degraded": False, "routes": ["bm25", "dense"]}
        self.app.state.knowledge = SimpleNamespace(search=AsyncMock(return_value=self.evidence))
        self.app.state.rag = SimpleNamespace(settings=SimpleNamespace(enabled=True),
                                            lookup=AsyncMock(return_value=SimpleNamespace(answer="错误码手册原文")))

        async def upstream(request):
            payload = json.loads(request.content)
            self.calls.append(payload)
            classify = "super_agent 的意图识别器" in payload["messages"][0]["content"]
            if classify:
                intent = {"content": self.reply if self.intent["agent"] == "super" else None, **self.intent}
                text = json.dumps(intent)
                if request.url.path == "/api/chat":
                    return httpx.Response(200, json={"done": True, "done_reason": "stop",
                                                    "message": {"role": "assistant", "content": text},
                                                    "prompt_eval_count": 2, "eval_count": 3})
                return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                                                    "message": {"role": "assistant", "content": text}}],
                                                    "usage": {"prompt_tokens": 2, "completion_tokens": 3}})
            decision = self.decisions.pop(0) if self.decisions else {
                "response_type": "chat", "content": self.reply, "tool_calls": []}
            if request.url.path == "/api/chat":
                text = json.dumps(decision, ensure_ascii=False) if "format" in payload else self.reply
                envelope = {"done": True, "done_reason": "stop", "message": {"role": "assistant", "content": text},
                            "prompt_eval_count": 2, "eval_count": 3}
                if payload.get("stream"):
                    return httpx.Response(200, content=json.dumps(envelope) + "\n")
                return httpx.Response(200, json=envelope)
            calls = [{"id": "call_" + str(i), "type": "function", "function": {
                "name": c["name"], "arguments": json.dumps(c["arguments"])}}
                for i, c in enumerate(decision["tool_calls"])]
            message = {"role": "assistant", "content": decision["content"]}
            if calls:
                message["tool_calls"] = calls
            reason = "tool_calls" if calls else "stop"
            usage = {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}
            if payload.get("stream"):
                frame = {"choices": [{"index": 0, "delta": message, "finish_reason": reason}], "usage": usage}
                return httpx.Response(200, content="data: " + json.dumps(frame) + "\n\ndata: [DONE]\n\n")
            return httpx.Response(200, json={"choices": [{"index": 0, "message": message,
                                                         "finish_reason": reason}], "usage": usage})

        self.upstream = httpx.AsyncClient(base_url="http://upstream.test", transport=httpx.MockTransport(upstream))
        self.app.state.ollama = self.app.state.deepseek = self.upstream
        self.client = httpx.AsyncClient(base_url="http://gateway.test", transport=httpx.ASGITransport(app=self.app))

    async def asyncTearDown(self):
        await self.client.aclose()
        await self.upstream.aclose()
        await self.lifespan.__aexit__(None, None, None)

    async def post(self, question="你好", model="local-test", stream=False, messages=None, **extra):
        return await self.client.post("/v1/chat/completions", json={"model": model, "stream": stream,
            "messages": messages or [{"role": "user", "content": question}], **extra})

    def text(self, response, stream=False):
        self.assertEqual(response.status_code, 200, response.text)
        if not stream:
            return response.json()["choices"][0]["message"]["content"]
        frames = [json.loads(line[6:]) for line in response.text.splitlines()
                  if line.startswith("data: ") and line != "data: [DONE]"]
        self.assertTrue(all("error" not in f for f in frames), frames)
        return "".join(f["choices"][0]["delta"].get("content") or "" for f in frames)

    def tool_names(self, payload):
        if "tools" in payload:
            return [t["function"]["name"] for t in payload["tools"]]
        system = payload["messages"][0]["content"]
        if "\n可用工具：" not in system:
            return []
        return [t["function"]["name"] for t in json.loads(
            system.split("\n可用工具：", 1)[1].split("\ntool_choice：", 1)[0])]

    async def test_super_answers_chat_in_the_single_route_call(self):
        for model in ("local-test", "remote-test"):
            for stream in (False, True):
                self.calls.clear()
                response = await self.post(model=model, stream=stream)
                self.assertEqual(self.text(response, stream), "你好！")
                self.assertEqual(len(self.calls), 1)
                self.assertFalse(self.tool_names(self.calls[0]))
                self.assertIn("super_agent", self.calls[0]["messages"][0]["content"])
                if not stream:
                    self.assertEqual(response.json()["usage"]["total_tokens"], 5)
                else:
                    frames = [json.loads(line[6:]) for line in response.text.splitlines()
                              if line.startswith("data: ") and line != "data: [DONE]"]
                    self.assertEqual(frames[0]["choices"][0]["delta"]["role"], "assistant")
                    self.assertEqual(frames[-1]["usage"]["total_tokens"], 5)
                    self.assertEqual(frames[-1]["choices"][0]["finish_reason"], "stop")
                    self.assertTrue(response.text.endswith("data: [DONE]\n\n"))
                self.app.state.knowledge.search.assert_not_awaited()

    async def test_super_retains_history_system_and_images_in_one_call(self):
        image = "data:image/png;base64," + "A" * 40
        history = [{"role": "system", "content": "请用中文回答，记住名字小明"}]
        for index in range(8):
            history.extend([{"role": "user", "content": f"第{index}问"},
                            {"role": "assistant", "content": f"第{index}答"}])
        history.append({"role": "user", "content": [
            {"type": "text", "text": "结合之前对话描述图片"},
            {"type": "image_url", "image_url": {"url": image}}]})
        for model in ("local-test", "remote-test"):
            self.calls.clear()
            self.text(await self.post(model=model, messages=history))
            self.assertEqual(len(self.calls), 1)
            sent = self.calls[0]["messages"]
            self.assertIn("记住名字小明", sent[0]["content"])
            # The routing reminder follows the history so long answers cannot derail the JSON.
            self.assertEqual(sent[-1]["role"], "system")
            self.assertIn("现在只做路由", sent[-1]["content"])
            self.assertEqual(sent[1:-2], history[1:-1])
            if model == "local-test":
                self.assertEqual(sent[-2]["images"], ["A" * 40])
            else:
                self.assertEqual(sent[-2], history[-1])

    async def test_super_missing_or_empty_answer_retries_once_then_fails(self):
        for model in ("local-test", "remote-test"):
            for content in (None, "", "  ", 123):
                self.calls.clear()
                self.intent["content"] = content
                response = await self.post(model=model)
                self.assertEqual(response.status_code, 502, response.text)
                self.assertIn("invalid_agent_intent", response.text)
                # One normal attempt plus one retry with a cleaned routing prompt.
                # A non-string answer must stay invalid instead of being stringified.
                self.assertEqual(len(self.calls), 2)
                self.assertFalse(any(self.tool_names(call) for call in self.calls))

    async def test_super_json_format_and_generation_options(self):
        self.reply = '{"answer":"你好"}'
        for model in ("local-test", "remote-test"):
            self.calls.clear()
            response = await self.post(model=model, response_format={"type": "json_object"},
                                       temperature=0.7, top_p=0.8, max_tokens=2048)
            self.assertEqual(json.loads(self.text(response)), {"answer": "你好"})
            self.assertEqual(len(self.calls), 1)
            payload = self.calls[0]
            options = payload.get("options", payload)
            self.assertEqual(options["temperature"], 0.7)
            self.assertEqual(options["top_p"], 0.8)
            # Routing may also write the whole answer; keep enough room for valid JSON.
            self.assertEqual(options["num_predict" if model == "local-test" else "max_tokens"], 4096)
            self.assertIn("content 必须是合法 json 对象的字符串", payload["messages"][0]["content"])

    async def test_super_stop_is_applied_to_final_answer(self):
        self.reply = "你好！<END>不应显示"
        for model in ("local-test", "remote-test"):
            self.calls.clear()
            response = await self.post("请讲一个笑话", model=model, stop="<END>")
            self.assertEqual(self.text(response), "你好！")
            self.assertEqual(len(self.calls), 1)

    async def test_database_agent_returns_java_calls_and_stays_owner_on_continuation(self):
        self.intent["agent"] = "database_agent"
        for model in ("local-test", "remote-test"):
            self.decisions = [{"response_type": "tool_call", "content": "", "tool_calls": [
                {"name": "query_devices", "arguments": {}}]}]
            response = await self.post("查询机场状态", model=model)
            self.assertEqual(response.status_code, 200, response.text)
            message = response.json()["choices"][0]["message"]
            self.assertEqual(message["tool_calls"][0]["function"]["name"], "query_devices")
            self.assertEqual(len(self.tool_names(self.calls[-1])), 29)
            self.calls.clear()
            history = [{"role": "user", "content": "查询机场状态"}, message,
                       {"role": "tool", "tool_call_id": message["tool_calls"][0]["id"], "content": '{"online":true}'}]
            self.reply = "机场在线"
            self.assertEqual(self.text(await self.post(model=model, messages=history)), "机场在线")
            self.assertEqual(len(self.calls), 1)
            self.assertEqual(len(self.tool_names(self.calls[-1])), 29)

    async def test_knowledge_agent_executes_knowledge_locally_and_returns_only_answer_for_both_providers(self):
        self.intent["agent"] = "knowledge_agent"
        for model in ("local-test", "remote-test"):
            for stream in (False, True):
                self.calls.clear()
                self.decisions = [{"response_type": "tool_call", "content": "", "tool_calls": [
                    {"name": "search_knowledge", "arguments": {"query": "M5TD"}}]}]
                self.reply = "M5TD 搭配机场4。[产品支持](https://example.com/product) product-6"
                response = await self.post("M5TD 支持什么网关", model=model, stream=stream)
                self.assertEqual(self.text(response, stream), with_sources(self.reply, self.evidence["results"]))
                self.assertNotIn('"finish_reason": "tool_calls"', response.text)
                for payload in self.calls[1:]:
                    self.assertTrue(set(self.tool_names(payload)) <= {"search_knowledge"})
                self.assertIn("product-6", json.dumps(self.calls[-1]["messages"], ensure_ascii=False))

    async def test_knowledge_agent_cannot_answer_from_memory_without_retrieval(self):
        self.intent["agent"] = "knowledge_agent"
        response = await self.post("M5TD 用什么网关")
        self.text(response)
        self.app.state.knowledge.search.assert_awaited_once_with(query="M5TD 用什么网关")

    async def test_five_per_chunk_links_and_real_scores_for_json_and_sse(self):
        names = ["DJI Dock 4 舱外相机", "DJI Dock 4 舱内相机", "DJI Dock 舱外相机",
                 "DJI Dock 2 舱外相机", "DJI Dock 3 舱外相机"]
        rows = attach_source_links([{"chunk_id": f"product-support-{79-i:04d}", "title": "产品支持",
            "source_url": "https://example.com/product", "source_anchor": "相机枚举值",
            "raw_fields": [{"name": "相机名称", "value": name}], "content": name + " 的编码是165-0-7。"}
            for i, name in enumerate(names)])
        for i, row in enumerate(rows):
            row["rrf_score"] = 1 / (61 + i) + 1 / (62 + i)
        self.evidence.update(results=rows, mode="search")
        for route in ("knowledge_agent", "database_agent"):
            self.intent.update(agent=route, knowledge_query="机场相机" if route == "database_agent" else None)
            for model in ("local-test", "remote-test"):
                for stream in (False, True):
                    with self.subTest(route=route, model=model, stream=stream):
                        self.reply = "编码相同，型号不同。\n\n## 来源\n\n- 旧来源 chunk_id: product-support-0079 — RRF：99"
                        text = self.text(await self.post("机场相机有哪些", model=model, stream=stream), stream)
                        self.assertEqual(text, "编码相同，型号不同。\n\n" + sources_markdown(rows))
                        self.assertEqual(text.count("来源：["), 5)
                        self.assertEqual(text.count(":~:text="), 5)
                        self.assertNotIn("chunk_id", text)
                        self.assertNotIn("product-support-", text)

    async def test_repeated_search_shows_only_final_fusion_results(self):
        self.intent["agent"] = "knowledge_agent"
        final = {**self.evidence, "results": [{"chunk_id": "final-block", "source_label": "最终相机",
            "source_url": "https://example.com/product", "source_text": "final", "content": "最终资料", "rrf_score": .016}]}
        self.app.state.knowledge.search = AsyncMock(side_effect=[self.evidence, final])
        self.decisions = [{"response_type": "tool_call", "content": "", "tool_calls": [
            {"name": "search_knowledge", "arguments": {"query": query}}]} for query in ("先查", "再查")]
        text = self.text(await self.post("查相机"))
        self.assertIn("最终相机", text)
        self.assertNotIn("RRF", text)
        self.assertIn("#:~:text=final", text)
        self.assertNotIn("产品支持", text)

    async def test_empty_retrieval_drops_fabricated_source_list(self):
        self.intent["agent"] = "knowledge_agent"
        self.evidence.update(status="not_found", results=[])
        self.reply = "资料未覆盖。\n\n## 来源\n\n- 虚构来源 — RRF：0.99"
        for model in ("local-test", "remote-test"):
            for stream in (False, True):
                self.assertEqual(self.text(await self.post("查未收录相机", model=model, stream=stream), stream), "资料未覆盖。")

    async def test_list_pages_keep_each_source_without_rrf_scores(self):
        self.intent["agent"] = "knowledge_agent"
        first = {**self.evidence, "mode": "list", "has_more": True, "next_offset": 1}
        second = {**first, "has_more": False, "next_offset": None, "results": [{
            "chunk_id": "product-next", "content": "第二条", "source_label": "第二款相机",
            "source_url": "https://example.com/product", "source_text": "next"}]}
        self.app.state.knowledge.search = AsyncMock(side_effect=[first, second])
        self.decisions = [{"response_type": "tool_call", "content": "", "tool_calls": [{
            "name": "search_knowledge", "arguments": {"query": "全部相机", "mode": "list", "offset": offset}}]}
            for offset in (0, 1)]
        text = self.text(await self.post("全部相机", stream=True), True)
        self.assertIn("第二款相机", text)
        self.assertIn("#:~:text=next", text)
        self.assertEqual(text.count("来源：["), 2)
        self.assertNotIn("RRF", text)

    async def test_exhausted_tool_budget_never_shows_leaked_tool_markup(self):
        self.intent["agent"] = "knowledge_agent"
        search = {"name": "search_knowledge", "arguments": {"query": "错误码"}}
        markup = ('<｜｜DSML｜｜ calls>\n<｜｜DSML｜｜ invoke name="search_knowledge">\n'
                  '</｜｜DSML｜｜ invoke>\n</｜｜DSML｜｜ calls>')
        for final, expected in ((markup, "无法给出完整回答"), ("结论正文。\n\n" + markup, "结论正文。")):
            self.calls.clear()
            self.decisions = [{"response_type": "tool_call", "content": "", "tool_calls": [search, search]}
                              for _ in range(4)] + [{"response_type": "chat", "content": final, "tool_calls": []}]
            text = self.text(await self.post("当前有哪些错误码", model="remote-test"))
            self.assertIn(expected, text)
            self.assertNotIn("DSML", text)
            self.assertEqual(text.count("来源："), 0 if expected == "无法给出完整回答" else 1)
            last = self.calls[-1]
            self.assertNotIn("tools", last)
            self.assertIn("检索次数已用完", last["messages"][-1]["content"])

    async def test_model_query_rewrite_cannot_drop_explicit_user_field_values(self):
        self.intent["agent"] = "knowledge_agent"
        self.decisions = [{"response_type": "tool_call", "content": "", "tool_calls": [
            {"name": "search_knowledge", "arguments": {"query": "设备上云类型", "mode": "list"}}]}]
        self.text(await self.post("domain=9 是哪个设备使用，怎么上云？"))
        arguments = self.app.state.knowledge.search.await_args.kwargs
        self.assertIn("domain=9", arguments["query"])

    async def test_error_codes_and_reports_bypass_supervisor(self):
        for model in ("local-test", "remote-test"):
            for stream in (False, True):
                response = await self.post("错误码702503如何处理", model=model, stream=stream)
                self.assertEqual(self.text(response, stream), "错误码手册原文")
            response = await self.post("生成日报", model=model)
            self.assertEqual(response.status_code, 503)  # Missing PDF storage, before any model call.
        self.assertEqual(self.calls, [])

    async def test_mixed_question_keeps_knowledge_agent_evidence_after_java_roundtrip(self):
        self.intent = {"agent": "database_agent", "knowledge_query": "M5TD 上云网关"}
        self.decisions = [{"response_type": "tool_call", "content": "", "tool_calls": [
            {"name": "query_devices", "arguments": {}}]}]
        question = "查机场状态，并解释 M5TD 上云网关"
        response = await self.post(question)
        message = response.json()["choices"][0]["message"]
        self.assertIn("product-6", json.dumps(self.calls[-1], ensure_ascii=False))
        history = [{"role": "user", "content": question}, message,
                   {"role": "tool", "tool_call_id": message["tool_calls"][0]["id"], "content": "机场在线"}]
        self.text(await self.post(messages=history))
        self.assertIn("product-6", json.dumps(self.calls[-1], ensure_ascii=False))
        self.assertEqual(self.app.state.knowledge.search.await_count, 2)
        self.assertNotIn("search_knowledge", self.tool_names(self.calls[-1]))

    async def test_invalid_classifier_output_is_an_error_and_never_offers_tools(self):
        self.intent = {"agent": "unknown"}
        response = await self.post("查机场")
        self.assertEqual(response.status_code, 502)
        self.assertIn("invalid_agent_intent", response.text)
        # Invalid output is retried once with a cleaned prompt, but never gains tools.
        self.assertEqual(len(self.calls), 2)
        self.assertFalse(any(self.tool_names(call) for call in self.calls))

    async def test_mixed_question_recovers_knowledge_after_intent_cache_loss(self):
        self.intent = {"agent": "database_agent", "knowledge_query": "M5TD 网关"}
        history = [{"role": "user", "content": "查询机场状态并解释M5TD网关"},
                   {"role": "assistant", "content": "", "tool_calls": [{"id": "java_1", "type": "function",
                     "function": {"name": "query_devices", "arguments": "{}"}}]},
                   {"role": "tool", "tool_call_id": "java_1", "content": "机场在线"}]
        self.text(await self.post(messages=history))
        self.app.state.knowledge.search.assert_awaited_once_with("M5TD 网关")
        self.assertIn("product-6", json.dumps(self.calls[-1], ensure_ascii=False))

    async def test_error_code_and_web_request_does_not_stop_after_manual(self):
        self.intent["agent"] = "knowledge_agent"
        self.reply = "M5TD 使用 DJI O4 地面站"
        answer = self.text(await self.post("错误码702503怎么处理，另外 M5TD 用什么网关上云"))
        self.assertIn("错误码手册原文", answer)
        self.assertIn("M5TD", answer)
        self.app.state.knowledge.search.assert_awaited()

    async def test_explicit_caller_tools_bypass_supervisor(self):
        response = await self.post(tools=[])
        self.assertEqual(self.text(response), "你好！")
        self.assertEqual(len(self.calls), 1)
        self.assertNotIn("super_agent 的意图识别器", self.calls[0]["messages"][0]["content"])

    async def test_remote_cannot_leak_unoffered_local_tools_in_json_or_sse(self):
        self.intent["agent"] = "database_agent"
        for name in ("search_knowledge", "render_chart"):
            for stream in (False, True):
                self.decisions = [{"response_type": "tool_call", "content": "", "tool_calls": [
                    {"name": name, "arguments": {}}]}]
                response = await self.post(model="remote-test", stream=stream)
                self.assertEqual(response.status_code, 200 if stream else 502, response.text)
                self.assertIn("invalid_tool_decision", response.text)
                self.assertNotIn(name, response.text)
                self.app.state.knowledge.search.assert_not_awaited()
