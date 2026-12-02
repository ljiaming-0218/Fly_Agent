"""The system prompt and tool list one agent sends to the model."""

from pydantic import BaseModel

from prompt_store import PromptLibrary
from tool_adapter import ToolDefinition


def shared_rules(library: PromptLibrary) -> str:
    return (library.text("common_rules.json", "image_rules") + "\n\n"
            + library.text("common_rules.json", "security_rules"))


class AgentProfile:
    def __init__(self, system_prompt: str, tools: list[ToolDefinition], caller_header: str):
        self.system_prompt = system_prompt
        self.tools = tools
        self.caller_header = caller_header

    def with_note(self, note: str) -> "AgentProfile":
        return AgentProfile(self.system_prompt + "\n\n" + note, self.tools, self.caller_header)

    def with_tools(self, tools: list[ToolDefinition] | None) -> "AgentProfile":
        return AgentProfile(self.system_prompt, tools or [], self.caller_header)

    def apply_system(self, messages: list[BaseModel]) -> list[BaseModel]:
        """Put the agent prompt first; a caller's leading system text becomes a supplement."""
        first = messages[0]
        if first.role == "system":
            caller = first.content.strip()
            content = self.system_prompt + ("\n\n" + self.caller_header + "\n" + caller if caller else "")
            rest = messages[1:]
        else:
            content, rest = self.system_prompt, messages
        # Built without validation: the merged text may exceed the per-message caller limit.
        system = type(first).model_construct(role="system", content=content)
        return [system, *rest]
