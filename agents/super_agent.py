"""Model-based supervisor with report/error-code shortcuts and stable tool ownership."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .repair_agent import needs_general, wants_repair


@dataclass
class Route:
    # Which agent writes the model reply; None means knowledge_agent's exact lookup is sufficient.
    agent: Literal["super", "database_agent", "knowledge_agent", "report"] | None
    # Question whose error codes repair_agent looks up and shows before any model reply.
    repair_question: str | None = None
    knowledge_query: str | None = None
    reply: str | None = None


class Intent(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    agent: Literal["super", "database_agent", "knowledge_agent"]
    knowledge_query: str | None = Field(default=None, max_length=2000)
    content: str | None = Field(default=None, max_length=200000)

    @model_validator(mode="after")
    def validate_answer(self):
        if self.agent == "super" and not (self.content and self.content.strip()):
            raise ValueError("super 路由必须包含最终回答")
        if self.agent != "super" and self.content is not None:
            raise ValueError("只有 super 路由可以返回最终回答")
        return self


def message_text(message) -> str:
    if isinstance(message.content, str):
        return message.content
    if message.content is None:
        return ""
    return "\n".join(part.text for part in message.content if part.type == "text")


def last_user_index(messages) -> int | None:
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].role == "user":
            return index
    return None


def drop_earlier_tool_rounds(messages):
    """Keep tool calls only for the current question; earlier rounds keep their final answers.

    Old tool calls may name tools the current agent does not offer, and their results
    are already summarized in the assistant replies that followed them.
    """
    index = last_user_index(messages)
    if index is None:
        return messages
    kept = []
    for position, message in enumerate(messages):
        if position < index and message.role == "tool":
            continue
        if position < index and message.tool_calls:
            if not message_text(message).strip():
                continue
            message = message.model_copy(update={"tool_calls": None})
        kept.append(message)
    return kept


def append_to_last_question(messages, note: str):
    """Copy of messages with note added after the latest user question's text."""
    index = last_user_index(messages)
    if index is None:
        return messages
    message = messages[index]
    if isinstance(message.content, str):
        content = message.content + "\n" + note
    else:
        # Keep image parts; append a copy of an existing text part carrying the note.
        text_parts = [part for part in message.content if part.type == "text"]
        if not text_parts:
            return messages
        content = [*message.content, text_parts[0].model_copy(update={"text": note})]
    return [*messages[:index], message.model_copy(update={"content": content}), *messages[index + 1:]]


async def plan_route(messages, classify=None, business_names=None) -> Route:
    index = last_user_index(messages)
    if index is None:
        return Route("super")
    text = message_text(messages[index]).strip()
    repair = text if wants_repair(text) else None
    # The latest question owns the route, including every tool-result continuation.
    # Import locally because report.workflow also uses the message helpers above.
    from report import wants_report

    if wants_report(text):
        return Route("report", repair)
    if repair is not None and not needs_general(text):
        return Route(None, repair)
    # Java returns its tools in a new HTTP request. Continue with their owner rather
    # than classifying tool output as a new user intent.
    names = {call.function.name for message in messages[index + 1:]
             for call in message.tool_calls or []}
    if names:
        if names <= {"search_knowledge"}:
            return Route("knowledge_agent", repair)
        if business_names is not None and names <= set(business_names):
            return Route("database_agent", repair)
    if classify is None:
        raise ValueError("普通问题必须通过 super_agent 的模型进行意图识别")
    intent = Intent.model_validate(await classify(drop_earlier_tool_rounds(messages)))
    return Route(intent.agent, repair, intent.knowledge_query, intent.content)
