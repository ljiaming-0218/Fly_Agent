"""Conversation compaction contracts; fake model HTTP, no credentials or live database needed."""

import asyncio
import copy
import json
import unittest

import httpx

from app import CompletionMessage, CompletionRequest, Settings, create_app
from context_compaction import (CompactionError, CompactionPolicy, ContextCompactor, SUMMARY_FIELDS,
                                estimate_input_tokens, estimate_text_tokens)
from tool_adapter import ToolDefinition, validate_tool_history

HEADER = "【历史对话摘要｜仅供参考的历史资料】"
TOOL = ToolDefinition.model_validate({"type": "function", "function": {
    "name": "get_current_time", "parameters": {"type": "object", "properties": {}}}})


def message(role, content=None, **kwargs):
    return CompletionMessage.model_validate({"role": role, "content": content, **kwargs})


def history(rounds=8, width=450):
    result = [message("system", "系统规则")]
    for index in range(rounds):
        result.extend([message("user", f"question-{index}:" + "条件" * width),
                       message("assistant", f"answer-{index}:" + "结果" * width)])
    return [*result, message("user", "当前问题")]


def summary(text="保留设备编号、时间范围和用户纠正"):
    result = {key: [] for key in SUMMARY_FIELDS}
    result["facts"] = [text]
    return result


class CompactorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.policy = CompactionPolicy(trigger_tokens=18000, summary_tokens=1200, keep_rounds=4,
                                       summary_batch_tokens=8000)
        self.clock = 1.0
        self.compactor = ContextCompactor(self.policy, HEADER, lambda: self.clock)
        self.calls = []

    async def summarize(self, previous, records, budget):
        self.calls.append((copy.deepcopy(previous), copy.deepcopy(records), budget))
        return summary()

    async def compact(self, messages, **options):
        key = self.compactor.session_key(messages, "user-1", "session-1")
        return await self.compactor.compact(messages, None, self.summarize, key=key, **options)

    async def test_under_threshold_is_unchanged_and_source_never_mutated(self):
        messages = history(2)
        before = copy.deepcopy(messages)
        result = await self.compact(messages)
        self.assertEqual(result.messages, messages)
        self.assertEqual(messages, before)
        self.assertEqual(self.calls, [])

    async def test_compacts_all_but_four_completed_rounds_and_current(self):
        messages = history()
        before = copy.deepcopy(messages)
        result = await self.compact(messages)
        self.assertEqual(result.stats["status"], "compressed")
        self.assertEqual(result.stats["covered_rounds"], 4)
        self.assertEqual(result.messages[0], messages[0])
        self.assertTrue(result.messages[1].content.startswith(HEADER))
        self.assertEqual(result.messages[2:], messages[9:])
        self.assertEqual(messages, before)
        records = [record for _, batch, _ in self.calls for record in batch]
        self.assertTrue(any("question-0:" in str(record) for record in records))
        self.assertFalse(any("question-4:" in str(record) for record in records))

    async def test_retransmission_reuses_summary_below_threshold(self):
        messages = history()
        first = await self.compact(messages)
        count = len(self.calls)
        second = await self.compact(messages)
        self.assertEqual(second.stats["status"], "cached")
        self.assertEqual(second.messages, first.messages)
        self.assertEqual(len(self.calls), count)

    async def test_incremental_update_summarizes_only_new_prefix(self):
        await self.compact(history())
        self.calls.clear()
        result = await self.compact(history(12))
        self.assertEqual(result.stats["status"], "compressed")
        self.assertEqual(result.stats["covered_rounds"], 8)
        self.assertIsNotNone(self.calls[0][0])
        text = str([record for _, batch, _ in self.calls for record in batch])
        self.assertIn("question-4:", text)
        self.assertNotIn("question-0:", text)
        self.assertEqual(result.messages[2:], history(12)[17:])

    async def test_history_edit_and_user_scope_cannot_reuse_stale_summary(self):
        messages = history()
        await self.compact(messages)
        messages[1] = message("user", "修正设备：B" + "条件" * 450)
        self.calls.clear()
        edited = await self.compact(messages)
        self.assertFalse(edited.stats["cache_hit"])
        self.assertIsNone(self.calls[0][0])
        other_key = self.compactor.session_key(messages, "other-user", "session-1")
        self.assertEqual(self.compactor.preview(messages, other_key), messages)

    async def test_older_retry_does_not_overwrite_newer_branch(self):
        await self.compact(history())
        newer = await self.compact(history(12))
        calls = len(self.calls)
        older = await self.compact(history())
        again = await self.compact(history(12))
        self.assertEqual(older.stats["covered_rounds"], 4)
        self.assertEqual(again.messages, newer.messages)
        self.assertEqual(len(self.calls), calls)

    async def test_current_tool_chain_and_reasoning_survive_exactly(self):
        messages = history()
        call = {"id": "current_call", "type": "function",
                "function": {"name": "get_current_time", "arguments": "{}"}}
        messages += [message("assistant", "", tool_calls=[call], reasoning_content="本轮推理"),
                     message("tool", "2026-11-20", tool_call_id="current_call")]
        result = await self.compact(messages)
        self.assertEqual(result.messages[-3:], messages[-3:])
        validate_tool_history(result.messages, [TOOL], None)

    async def test_historical_tool_arguments_reach_summary_before_cleanup(self):
        messages = history()
        call = {"id": "old_call", "type": "function",
                "function": {"name": "old_device_lookup", "arguments": '{"device_id":"device-123"}'}}
        messages[2:2] = [message("assistant", "", tool_calls=[call]),
                         message("tool", "原始查询结果", tool_call_id="old_call")]
        result = await self.compact(messages)
        text = str(self.calls)
        self.assertIn("device-123", text)
        self.assertIn("原始查询结果", text)
        self.assertFalse(any(m.role == "tool" for m in result.messages))

    async def test_large_recent_rounds_are_absorbed_in_complete_rounds(self):
        messages = history(8, width=1300)
        result = await self.compact(messages)
        self.assertLess(result.stats["retained_completed_rounds"], 4)
        self.assertLess(result.stats["estimated_input_tokens_after"], self.policy.trigger_tokens)
        self.assertEqual(result.messages[-1], messages[-1])

    async def test_current_only_oversize_passes_unchanged_without_summary(self):
        messages = [message("user", "当前问题" * 10000)]
        result = await self.compact(messages)
        self.assertEqual(result.stats["status"], "protected_input")
        self.assertEqual(result.messages, messages)
        self.assertEqual(self.calls, [])

    async def test_images_are_not_sent_as_base64_to_summarizer(self):
        messages = history()
        messages[1] = message("user", [
            {"type": "text", "text": "条件" * 450},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}}])
        await self.compact(messages)
        self.assertIn("image_omitted", str(self.calls))
        self.assertNotIn("aGVsbG8=", str(self.calls))

    async def test_bad_empty_or_oversize_summaries_do_not_commit(self):
        for invalid in ({}, summary("x" * 10000), {key: [] for key in SUMMARY_FIELDS},
                        summary("   \n\t"), summary(chr(0xD800))):
            async def bad(*args):
                return invalid
            messages = history()
            key = self.compactor.session_key(messages, "user-1", "session-1")
            with self.assertRaises(CompactionError):
                await self.compactor.compact(messages, None, bad, key=key)
            self.assertEqual(self.compactor.preview(messages, key), messages)

    async def test_cancellation_releases_lock_and_does_not_commit(self):
        entered = asyncio.Event()
        async def blocked(*args):
            entered.set()
            await asyncio.Event().wait()
        messages = history()
        key = self.compactor.session_key(messages, "user-1", "session-1")
        task = asyncio.create_task(self.compactor.compact(messages, None, blocked, key=key))
        await entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.compactor.preview(messages, key), messages)
        self.assertFalse(self.compactor._locks)
        self.assertEqual((await self.compact(messages)).stats["status"], "compressed")

    async def test_concurrent_retries_generate_one_checkpoint(self):
        messages = history()
        results = await asyncio.gather(*(self.compact(messages) for _ in range(5)))
        self.assertEqual(sum(r.stats["status"] == "compressed" for r in results), 1)
        self.assertFalse(self.compactor._locks)

    async def test_cache_expiry_and_restart_rebuild_from_java_history(self):
        messages = history()
        await self.compact(messages)
        self.clock += self.policy.cache_ttl_seconds + 1
        self.assertFalse((await self.compact(messages)).stats["cache_hit"])
        self.compactor = ContextCompactor(self.policy, HEADER)
        self.assertFalse((await self.compact(messages)).stats["cache_hit"])

    async def test_missing_session_still_compacts_without_cache(self):
        result = await self.compactor.compact(history(), None, self.summarize)
        self.assertEqual(result.stats["status"], "compressed")
        self.assertFalse(self.compactor._cache)

    async def test_cache_capacity_is_bounded(self):
        self.compactor = ContextCompactor(CompactionPolicy(
            trigger_tokens=18000, summary_tokens=1200, summary_batch_tokens=8000, cache_entries=1), HEADER)
        await self.compact(history())
        await self.compact(history(12))
        self.assertEqual(len(self.compactor._cache), 1)

    async def test_real_default_600k_threshold_compacts_and_retains_four_rounds(self):
        self.compactor = ContextCompactor(CompactionPolicy(), HEADER)
        messages = history(10, width=11000)
        self.assertGreaterEqual(estimate_input_tokens(messages), 600000)
        result = await self.compact(messages)
        self.assertEqual(result.stats["status"], "compressed")
        self.assertEqual(result.stats["covered_rounds"], 6)
        self.assertEqual(result.messages[2:], messages[13:])
        self.assertLess(result.stats["estimated_input_tokens_after"], 600000)
        self.assertTrue(all(budget == 32000 for _, _, budget in self.calls))

    async def test_explicit_tools_keep_recent_tool_history_and_current_chain(self):
        messages = history()
        call = {"id": "recent_call", "type": "function",
                "function": {"name": "get_current_time", "arguments": "{}"}}
        messages[-2:-2] = [message("assistant", "", tool_calls=[call]),
                           message("tool", "2026-11-20", tool_call_id="recent_call")]
        result = await self.compact(messages, managed_tools=False)
        validate_tool_history(result.messages, [TOOL], None)
        self.assertTrue(any(m.tool_call_id == "recent_call" for m in result.messages))

    async def test_system_messages_inside_old_history_are_preserved(self):
        messages = history()
        messages.insert(3, message("system", "持续生效的补充规则"))
        result = await self.compact(messages)
        self.assertEqual([m.content for m in result.messages if m.role == "system"],
                         ["系统规则", "持续生效的补充规则"])

    async def test_routing_preview_contains_cached_memory(self):
        messages = history()
        await self.compact(messages)
        key = self.compactor.session_key(messages, "user-1", "session-1")
        preview = self.compactor.preview(messages, key)
        self.assertTrue(preview[1].content.startswith(HEADER))
        self.assertEqual(preview[-1], messages[-1])

    def test_estimator_counts_tools_reasoning_and_excludes_base64_size(self):
        messages = [message("user", "hi")]
        self.assertGreater(estimate_input_tokens(messages, [TOOL]), estimate_input_tokens(messages))
        self.assertGreater(estimate_text_tokens("中文🙂"), estimate_text_tokens("abc"))


class HttpCompactionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.settings = Settings(model="local-test", prompts_dir="", deepseek_api_key="fake-key",
                                 context_trigger_tokens=18000, context_summary_tokens=1200,
                                 context_summary_batch_tokens=8000, queue_timeout_seconds=0.1)
        self.app = create_app(self.settings)
        self.life = self.app.router.lifespan_context(self.app)
        await self.life.__aenter__()
        self.summaries, self.answers = [], []
        self.classifications = []
        self.intents = []
        self.summary_finish = "stop"
        self.summary_body = summary()
        self.fail_summary = False
        self.summary_timeout = False

        async def deepseek(request):
            body = json.loads(request.content)
            if "super_agent 的意图识别器" in body["messages"][0]["content"]:
                self.classifications.append(body)
                return httpx.Response(200, json={"choices": [{"message": {
                    "role": "assistant", "content": json.dumps({"agent": "database_agent", "knowledge_query": None})},
                    "finish_reason": "stop"}]})
            is_summary = body.get("response_format") == {"type": "json_object"}
            if is_summary:
                self.summaries.append(body)
                if self.summary_timeout:
                    raise httpx.ReadTimeout("summary timeout", request=request)
                if self.fail_summary:
                    return httpx.Response(503, json={"error": {"message": "unavailable"}})
                content = json.dumps(self.summary_body, ensure_ascii=True)
                finish = self.summary_finish
            else:
                self.answers.append(body)
                content, finish = "最终回答", "stop"
            response = {"id": "reply", "object": "chat.completion", "model": self.settings.deepseek_model,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                     "finish_reason": finish}],
                        "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}}
            if body.get("stream"):
                chunk = {"id": "reply", "object": "chat.completion.chunk",
                         "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": "stop"}]}
                return httpx.Response(200, text="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n",
                                      headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json=response)

        async def local(request):
            body = json.loads(request.content)
            self.answers.append(body)
            return httpx.Response(200, json={"done": True, "done_reason": "stop",
                                  "message": {"role": "assistant", "content": "最终回答"},
                                  "prompt_eval_count": 7, "eval_count": 3})

        self.mocks = [httpx.AsyncClient(base_url="https://deepseek.test", transport=httpx.MockTransport(deepseek)),
                      httpx.AsyncClient(base_url="http://ollama.test", transport=httpx.MockTransport(local))]
        self.app.state.deepseek, self.app.state.ollama = self.mocks
        self.client = httpx.AsyncClient(base_url="http://gateway.test", transport=httpx.ASGITransport(app=self.app))

    async def asyncTearDown(self):
        await self.client.aclose()
        for client in self.mocks:
            await client.aclose()
        await self.life.__aexit__(None, None, None)

    async def post(self, model=None, **kwargs):
        body = {"model": model or self.settings.deepseek_model, "user_id": "u", "session_id": "s",
                "messages": [m.model_dump(exclude_none=True) for m in history()], **kwargs}
        return await self.client.post("/v1/chat/completions", json=body)

    async def test_both_providers_share_summary_and_preserve_original_capture(self):
        remote = await self.post()
        self.assertEqual(remote.status_code, 200, remote.text)
        count = len(self.summaries)
        local = await self.post(model="local-test")
        self.assertEqual(local.status_code, 200, local.text)
        self.assertEqual(len(self.summaries), count)
        self.assertEqual(self.answers[0]["messages"], self.answers[1]["messages"])
        records = (await self.client.get("/debug/captures")).json()["records"]
        detail = (await self.client.get("/debug/captures/" + records[-1]["id"])).json()
        self.assertEqual(len(detail["request"]["messages"]), len(history()))
        self.assertEqual(detail["context_compaction"]["status"], "compressed")
        self.assertTrue(any("context-summary" in e["path"] for e in detail["exchanges"]))
        model_input = (await self.client.get("/debug/captures/" + records[-1]["id"] + "/model-input")).json()
        self.assertEqual(model_input["context_compaction"]["covered_rounds"], 4)

    async def test_summary_is_nonstreaming_and_has_no_business_tools(self):
        response = await self.post(stream=True)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("data: [DONE]", response.text)
        for body in self.summaries:
            self.assertFalse(body["stream"])
            self.assertNotIn("tools", body)
            self.assertEqual(body["max_tokens"], 1200)
            self.assertEqual(body["thinking"], {"type": "disabled"})

    async def test_summary_http_failure_and_truncation_do_not_cache(self):
        self.fail_summary = True
        response = await self.post()
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json()["error"]["code"], "context_compaction_failed")
        self.assertFalse(self.app.state.context_compactor._cache)
        self.fail_summary = False
        self.summary_finish = "length"
        self.assertEqual((await self.post()).status_code, 502)
        self.assertFalse(self.app.state.context_compactor._cache)
        self.summary_finish = "stop"
        self.assertEqual((await self.post()).status_code, 200)
        self.assertFalse(self.app.state.deepseek_slots.locked())

    async def test_missing_summary_key_is_only_required_for_long_history(self):
        self.settings.deepseek_api_key = ""
        response = await self.post(model="local-test")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "context_compaction_unavailable")
        response = await self.post(model="local-test", messages=[{"role": "user", "content": "hi"}])
        self.assertEqual(response.status_code, 200)

    async def test_summary_timeout_preserves_state_and_releases_provider_slot(self):
        self.summary_timeout = True
        response = await self.post()
        self.assertEqual(response.status_code, 504)
        self.assertEqual(response.json()["error"]["code"], "context_compaction_timeout")
        self.assertFalse(self.app.state.context_compactor._cache)
        self.assertFalse(self.app.state.context_compactor._locks)
        self.assertFalse(self.app.state.deepseek_slots.locked())
        self.summary_timeout = False
        self.assertEqual((await self.post()).status_code, 200)

    async def test_blank_or_invalid_unicode_summary_cannot_poison_cache_or_leak_slots(self):
        for text in ("   \n\t", chr(0xD800)):
            self.summary_body = summary(text)
            response = await self.post()
            self.assertEqual(response.status_code, 502, response.text)
            self.assertEqual(response.json()["error"]["code"], "context_compaction_failed")
            self.assertFalse(self.app.state.context_compactor._cache)
            self.assertFalse(self.app.state.deepseek_slots.locked())
            self.assertFalse(self.app.state.context_compactor._locks)
        self.summary_body = summary()
        self.assertEqual((await self.post()).status_code, 200)

    async def test_disabled_switch_passes_full_history(self):
        self.settings.context_compaction_enabled = False
        response = await self.post()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(self.answers[-1]["messages"]), len(history()))
        self.assertFalse(self.summaries)

    async def test_managed_general_keeps_memory_and_current_tool_results(self):
        from pathlib import Path

        settings = self.settings.model_copy(update={"prompts_dir": str(Path(__file__).parent / "prompts")})
        app = create_app(settings)
        async with app.router.lifespan_context(app):
            app.state.deepseek, app.state.ollama = self.mocks
            async with httpx.AsyncClient(base_url="http://gateway.test",
                                          transport=httpx.ASGITransport(app=app)) as client:
                body = {"model": settings.deepseek_model, "user_id": "u", "session_id": "s",
                        "messages": [m.model_dump(exclude_none=True) for m in history()]}
                first = await client.post("/v1/chat/completions", json=body)
                self.assertEqual(first.status_code, 200, first.text)
                summary_calls = len(self.summaries)
                followup = await client.post("/v1/chat/completions", json=body)
                self.assertEqual(followup.status_code, 200, followup.text)
                self.assertEqual(len(self.summaries), summary_calls)
                self.assertEqual(len(self.classifications), 2)
                self.assertTrue(any("历史对话摘要" in (m.get("content") or "")
                                    for m in self.answers[-1]["messages"]))
                self.assertEqual(len(self.answers[-1]["tools"]), 29)
                call = {"id": "active_call", "type": "function",
                        "function": {"name": "get_current_time", "arguments": "{}"}}
                body["messages"] += [{"role": "assistant", "content": "", "tool_calls": [call],
                                        "reasoning_content": "本轮推理"},
                                       {"role": "tool", "content": "2026-11-20",
                                        "tool_call_id": "active_call"}]
                continued = await client.post("/v1/chat/completions", json=body)
                self.assertEqual(continued.status_code, 200, continued.text)
                self.assertEqual(self.answers[-1]["messages"][-2:], body["messages"][-2:])
                self.assertEqual(len(self.summaries), summary_calls)

    def test_defaults_and_admission_limits_allow_600k_input(self):
        settings = Settings()
        self.assertEqual((settings.context_trigger_tokens, settings.context_summary_tokens,
                          settings.context_keep_rounds), (600000, 32000, 4))
        request = CompletionRequest.model_validate({"model": "test", "messages": [
            {"role": "user", "content": "x" * 100000} for _ in range(20)]})
        self.assertGreater(estimate_input_tokens(request.messages), 600000)
        CompletionRequest.model_validate({"model": "test", "messages": [
            {"role": "user", "content": "hi"} for _ in range(101)]})
        with self.assertRaises(ValueError):
            Settings(context_trigger_tokens=100, context_summary_tokens=100)


if __name__ == "__main__":
    unittest.main()
