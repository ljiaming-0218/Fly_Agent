"""Platform database agent; report workflow is an internal capability."""

from prompt_store import PromptLibrary
from tool_adapter import ToolDefinition
from .profile import AgentProfile, shared_rules
from .report_agent import build_report_agent


class DatabaseAgent(AgentProfile):
    def __init__(self, library: PromptLibrary, tools: list[ToolDefinition]):
        prompt = "\n\n".join((library.text("database_agent.json", "system"),
                                library.text("tool_rules.json", "rules"), shared_rules(library)))
        super().__init__(prompt, list(tools), library.text("common_rules.json", "caller_supplement_header"))
        self.report = build_report_agent(library, tools)
