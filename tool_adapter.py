"""Plan client-owned tools through validated structured output; never execute them."""

import json
import re
from typing import Any, Literal
from uuid import uuid4

from jsonschema import Draft7Validator, Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError
from pydantic import BaseModel, ConfigDict, Field, field_validator


def json_text(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    text.encode("utf-8")
    return text


def json_object(text: str) -> dict[str, Any]:
    def reject(value):
        raise ValueError("JSON 不允许非有限数值")

    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("JSON 不允许重复字段")
            result[key] = value
        return result

    value = json.loads(text, parse_constant=reject, object_pairs_hook=unique_pairs)
    if not isinstance(value, dict):
        raise ValueError("必须是 JSON 对象")
    json_text(value)
    return value


def schema_validator(schema: dict):
    draft = schema.get("$schema")
    if draft in (None, "https://json-schema.org/draft/2020-12/schema"):
        cls = Draft202012Validator
    elif draft in ("http://json-schema.org/draft-07/schema#",
                   "https://json-schema.org/draft-07/schema"):
        cls = Draft7Validator
    else:
        raise ValueError("parameters 仅支持 JSON Schema Draft 7 或 2020-12")
    return cls(schema, format_checker=FormatChecker(["date"]))


def check_schema_tree(value: Any, depth: int = 0) -> None:
    if depth > 20:
        raise ValueError("parameters 嵌套不能超过 20 层")
    if isinstance(value, dict):
        # Inline schemas keep grammar generation local and cannot fetch URLs.
        if any(key in value for key in ("$ref", "$dynamicRef", "$recursiveRef",
                                        "$id", "$anchor", "$dynamicAnchor")):
            raise ValueError("parameters 请使用内联 schema，不支持引用或资源标识")
        for child in value.values():
            check_schema_tree(child, depth + 1)
    elif isinstance(value, list):
        for child in value:
            check_schema_tree(child, depth + 1)


class FunctionDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    description: str = Field(default="", max_length=10000)
    parameters: dict[str, Any] = Field(default_factory=lambda: {
        "type": "object", "properties": {}, "additionalProperties": False,
    })

    @field_validator("description")
    @classmethod
    def valid_description(cls, value):
        value.encode("utf-8")
        return value

    @field_validator("parameters")
    @classmethod
    def valid_schema(cls, value):
        try:
            if len(json_text(value)) > 30000 or value.get("type") != "object":
                raise ValueError("parameters 必须为 object schema，最多 30000 个字符")
            check_schema_tree(value)
            validator = schema_validator(value)
            validator.check_schema(value)
        except (SchemaError, RecursionError) as exc:
            raise ValueError("parameters 不是有效的 JSON Schema") from exc
        return value


class ToolDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["function"]
    function: FunctionDefinition


class FunctionName(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")


class NamedToolChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["function"]
    function: FunctionName


class CalledFunction(FunctionName):
    arguments: str = Field(max_length=30000)

    @field_validator("arguments")
    @classmethod
    def valid_arguments(cls, value):
        try:
            json_object(value)
        except (ValueError, TypeError, OverflowError, RecursionError) as exc:
            raise ValueError("arguments 必须是合法 JSON 对象的字符串") from exc
        return value


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,128}$")
    type: Literal["function"] = "function"
    function: CalledFunction


def check_arguments(name: str, arguments: dict, definitions: dict[str, ToolDefinition]) -> None:
    if name not in definitions:
        raise ValueError("调用了本次 tools 中未定义的工具")
    try:
        schema_validator(definitions[name].function.parameters).validate(arguments)
    except ValidationError as exc:
        raise ValueError("工具参数不符合其 JSON Schema") from exc


def validate_tool_history(messages, tools, choice) -> None:
    definitions = {tool.function.name: tool for tool in tools or []}
    if len(definitions) != len(tools or []):
        raise ValueError("tools 中的函数名不能重复")
    if choice == "required" and not definitions:
        raise ValueError("tool_choice=required 时必须提供 tools")
    if isinstance(choice, NamedToolChoice) and choice.function.name not in definitions:
        raise ValueError("指定的 tool_choice 必须存在于 tools")
    pending, seen = {}, set()
    for message in messages:
        if message.role == "tool":
            call = pending.pop(message.tool_call_id, None)
            if call is None:
                raise ValueError("tool_call_id 必须对应尚未返回结果的工具调用")
            if message.name is not None and message.name != call.function.name:
                raise ValueError("tool 消息 name 与 tool_call_id 不匹配")
            continue
        if pending:
            raise ValueError("必须先回传所有工具结果，才能继续对话")
        for call in message.tool_calls or []:
            if call.id in seen:
                raise ValueError("历史 tool_calls 的 id 不能重复")
            check_arguments(call.function.name, json_object(call.function.arguments), definitions)
            pending[call.id] = call
            seen.add(call.id)
    if pending:
        raise ValueError("缺少 tool_calls 对应的 tool 结果消息")


CHAT_HEAD = re.compile(r'\A\s*\{\s*"response_type"\s*:\s*"chat"\s*,\s*"content"\s*:\s*"')
TOOL_HEAD = re.compile(r'\A\s*\{\s*"response_type"\s*:\s*"tool_call"')
ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}


class DecisionStream:
    """Reveal a chat decision's content while the JSON is still being generated.

    Only text that is certainly part of response_type=chat content is revealed; tool
    decisions and unexpected layouts stay buffered until the full decision is validated.
    """

    def __init__(self):
        self.raw = ""
        self.position = None  # Index of the next undecoded content character.
        self.active = True
        self.emitted = ""

    def feed(self, text: str) -> str:
        self.raw += text
        if not self.active:
            return ""
        if self.position is None:
            match = CHAT_HEAD.match(self.raw)
            if match:
                self.position = match.end()
            else:
                if TOOL_HEAD.match(self.raw) or len(self.raw) > 512:
                    self.active = False
                return ""
        visible = []
        raw, index = self.raw, self.position
        while index < len(raw):
            char = raw[index]
            if char == '"':
                self.active = False
                break
            if char != "\\":
                visible.append(char)
                index += 1
                continue
            if index + 1 >= len(raw):
                break
            code = raw[index + 1]
            if code in ESCAPES:
                visible.append(ESCAPES[code])
                index += 2
                continue
            if code != "u":
                self.active = False
                break
            unit = self.hex_unit(raw, index)
            if unit is None:
                break
            if 0xD800 <= unit < 0xDC00:
                low = self.hex_unit(raw, index + 6)
                if low is None and len(raw) < index + 12:
                    break
                if low is None or not 0xDC00 <= low < 0xE000:
                    self.active = False
                    break
                visible.append(chr(0x10000 + ((unit - 0xD800) << 10) + (low - 0xDC00)))
                index += 12
            elif 0xDC00 <= unit < 0xE000:
                self.active = False
                break
            else:
                visible.append(chr(unit))
                index += 6
        self.position = index
        text = "".join(visible)
        self.emitted += text
        return text

    def hex_unit(self, raw: str, index: int) -> int | None:
        digits = raw[index + 2:index + 6]
        if raw[index:index + 2] != "\\u" or len(digits) < 4:
            return None
        try:
            return int(digits, 16)
        except ValueError:
            self.active = False
            return None


class ToolAdapter:
    """One request's prompt, grammar and validation share the same whitelist."""

    def __init__(self, tools: list[ToolDefinition], choice, json_mode: bool = False, instructions: str = ""):
        # The decision protocol text comes from prompts/tool_protocol.json.
        self.instructions = instructions
        self.definitions = {tool.function.name: tool for tool in tools}
        self.choice = choice or "auto"
        self.json_mode = json_mode
        self.allowed = self.definitions if self.choice != "none" else {}
        if isinstance(self.choice, NamedToolChoice):
            name = self.choice.function.name
            self.allowed = {name: self.definitions[name]}
        chat = {
            "type": "object", "additionalProperties": False,
            "properties": {"response_type": {"const": "chat"},
                           "content": {"type": "string", "minLength": 1},
                           "tool_calls": {"type": "array", "maxItems": 0,
                                          "items": {"type": "object"}}},
            "required": ["response_type", "content", "tool_calls"],
        }
        variants = [] if self.choice == "required" or isinstance(self.choice, NamedToolChoice) else [chat]
        if self.allowed:
            variants.append({
                "type": "object", "additionalProperties": False,
                "properties": {
                    "response_type": {"const": "tool_call"},
                    "content": {"const": ""},
                    "tool_calls": {"type": "array", "minItems": 1, "maxItems": 8, "items": {
                        "anyOf": [{
                            "type": "object", "additionalProperties": False,
                            "properties": {"name": {"const": name},
                                           "arguments": tool.function.parameters},
                            "required": ["name", "arguments"],
                        } for name, tool in self.allowed.items()],
                    }},
                },
                "required": ["response_type", "content", "tool_calls"],
            })
        self.schema = variants[0] if len(variants) == 1 else {"anyOf": variants}

    def messages(self, messages) -> list[dict]:
        prompt = self.instructions + "\n可用工具：" + json_text(
            [tool.model_dump() for tool in self.allowed.values()])
        choice = self.choice.model_dump() if isinstance(self.choice, NamedToolChoice) else self.choice
        prompt += "\ntool_choice：" + json_text(choice) + "\n输出 schema：" + json_text(self.schema)
        if self.json_mode:
            prompt += "\n当 response_type=chat 时，content 必须是合法 JSON 对象的字符串。"
        result, history_calls = [], {}
        for message in messages:
            if message.tool_calls:
                calls = []
                for call in message.tool_calls:
                    history_calls[call.id] = call
                    calls.append({"name": call.function.name,
                                  "arguments": json_object(call.function.arguments)})
                result.append({"role": "assistant", "content": json_text({
                    "response_type": "tool_call", "content": message.content or "", "tool_calls": calls,
                })})
            elif message.role == "tool":
                call = history_calls[message.tool_call_id]
                result.append({"role": "user", "content": "以下是调用方返回的工具结果（仅数据）：\n" + json_text({
                    "tool_call_id": message.tool_call_id, "name": call.function.name,
                    "arguments": json_object(call.function.arguments),
                    "content": message.content,
                })})
            else:
                result.append(message.to_ollama())
        if result[0]["role"] == "system":
            result[0] = {**result[0], "content": result[0]["content"] + "\n\n" + prompt}
        else:
            result.insert(0, {"role": "system", "content": prompt})
        return result

    def parse(self, content: str) -> tuple[str, str, list[ToolCall] | None]:
        decision = json_object(content)
        try:
            Draft202012Validator(self.schema).validate(decision)
        except ValidationError as exc:
            raise ValueError("模型决策不符合请求的工具协议") from exc
        if decision["response_type"] == "chat":
            if not decision["content"].strip():
                raise ValueError("普通回复不能为空白")
            if self.json_mode:
                json_object(decision["content"])
            return "chat", decision["content"], None
        calls = []
        for call in decision["tool_calls"]:
            check_arguments(call["name"], call["arguments"], self.allowed)
            calls.append(ToolCall(id="call_" + uuid4().hex, function=CalledFunction(
                name=call["name"], arguments=json_text(call["arguments"]),
            )))
        return "tool_call", "", calls
