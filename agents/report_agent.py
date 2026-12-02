"""DatabaseAgent's internal report profile: ten Java-executed statistics tools."""

from prompt_store import PromptLibrary
from tool_adapter import ToolDefinition

from .profile import AgentProfile, shared_rules


def build_report_agent(library: PromptLibrary, all_tools: list[ToolDefinition]) -> AgentProfile:
    tools = library.tools("report_tools.json")
    # report_tools.json is a copy of entries in tools.json; refuse to start if the two drift apart.
    known = {tool.function.name: tool for tool in all_tools}
    for tool in tools:
        if known.get(tool.function.name) != tool:
            raise ValueError(f"report_tools.json 中的 {tool.function.name} 与 tools.json 中的定义不一致")
    prompt = library.text("report_agent.json", "system") + "\n\n" + shared_rules(library)
    return AgentProfile(prompt, tools, library.text("common_rules.json", "caller_supplement_header"))
