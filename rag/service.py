"""Question -> code -> database -> grounded structured model result."""

import json
import logging
from typing import Awaitable, Callable

from starlette.concurrency import run_in_threadpool

from .config import RagSettings
from .contracts import Answer, Facts, ModelResult, Record
from .database import ManualDatabase
from .extraction import extract_codes

logger = logging.getLogger("rag")
ModelCall = Callable[[list[dict], dict], Awaitable[dict]]


def read_model_result(envelope: dict) -> ModelResult:
    if (envelope.get("done") is not True or envelope.get("done_reason", "stop") != "stop"
            or envelope.get("message", {}).get("role", "assistant") != "assistant"
            or envelope.get("message", {}).get("tool_calls")):
        raise ValueError("模型输出未完整结束")
    return ModelResult.model_validate_json(envelope["message"]["content"])


def render_answer(records: list[Record], missing: list[str]) -> str:
    blocks = []
    for record in records:
        lines = [f"错误码：{record.error_code}",
                 f"类型：{'上云错误码' if record.category == 'cloud_error' else '机场HMS告警'}"]
        lines.extend(f"{field.label}：{field.value if field.value is not None else '手册未提供'}"
                     for field in record.fields)
        source = record.source
        rows = str(source.row_start) if source.row_start == source.row_end else f"{source.row_start}-{source.row_end}"
        lines.append(f"来源：{source.file} / {source.sheet} / 第{rows}行")
        blocks.append("\n".join(lines))
    if missing:
        blocks.append("手册中未找到以下错误码：" + "、".join(missing) + "。请核对错误码或补充手册。")
    return "\n\n".join(blocks)


def default_format_prompt() -> str:
    from prompt_store import DEFAULT_DIRECTORY, PromptLibrary

    return PromptLibrary(DEFAULT_DIRECTORY).text("repair_agent.json", "format_system")


class ManualLookup:
    def __init__(self, settings: RagSettings, database: ManualDatabase, format_prompt: str | None = None):
        self.settings, self.database = settings, database
        self.format_prompt = format_prompt if format_prompt is not None else default_format_prompt()

    async def lookup(self, question: str) -> Answer:
        """Database records and their template text; no model call."""
        codes = extract_codes(question)
        if not codes:
            return Answer(status="needs_clarification", question=question, error_codes=[], missing_codes=[],
                          records=[], answer="请提供明确的错误码，例如：错误码702503是什么？或告警码0x19110000。",
                          answer_source="template", warnings=[])
        records = await run_in_threadpool(self.database.query, codes)
        found = {record.error_code for record in records}
        missing = [code for code in codes if code not in found]
        result = Answer(status="partial" if records and missing else "ok" if records else "not_found",
                        question=question, error_codes=codes, missing_codes=missing, records=records,
                        answer=render_answer(records, missing), answer_source="template", warnings=[])
        return result

    async def ask(self, question: str, model_call: ModelCall) -> Answer:
        result = await self.lookup(question)
        records = result.records
        if not records:
            return result
        expected = ModelResult(records=[Facts.model_validate(record.model_dump(exclude={"source"})) for record in records])
        facts = json.dumps(expected.model_dump(), ensure_ascii=False)
        if len(facts) > 30000:
            result.warnings.append("匹配记录较长，已直接返回完整手册原文，未调用模型。")
            return result
        try:
            output = read_model_result(await model_call([
                {"role": "system", "content": self.format_prompt},
                {"role": "user", "content": json.dumps({
                    "question": question, "verified_records": expected.model_dump(),
                    "output_schema": ModelResult.model_json_schema(),
                }, ensure_ascii=False)},
            ], ModelResult.model_json_schema()))
            if output != expected:
                raise ValueError("模型遗漏或改写手册事实")
            # Return the authoritative records, including source metadata not editable by the model.
            result.answer_source = "model_validated"
        except Exception:
            logger.warning("Manual model formatting failed validation; returning complete database records")
            result.warnings.append("模型暂不可用或未完整保留手册内容，已返回数据库原文。")
        return result
