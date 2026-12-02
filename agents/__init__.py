"""Supervisor and its database/Cloud API knowledge agents."""

from pathlib import Path

from prompt_store import PromptLibrary

from .database_agent import DatabaseAgent
from .knowledge_agent import KnowledgeAgent
from .profile import AgentProfile, shared_rules
from .super_agent import Route, plan_route

__all__ = ["AgentProfile", "Agents", "Route", "plan_route"]


class Agents:
    """Every prompt the chat endpoint uses, validated once at startup."""

    def __init__(self, directory: Path):
        self.library = PromptLibrary(directory)
        library = self.library
        self.all_tools = library.tools("tools.json")
        self.super = AgentProfile(library.text("super_agent.json", "system") + "\n\n" + shared_rules(library),
                                  [], library.text("common_rules.json", "caller_supplement_header"))
        self.intent_prompt = library.text("intent_router.json", "system")
        self.database_agent = DatabaseAgent(library, self.all_tools)
        self.knowledge_agent = KnowledgeAgent(library)
        # Compatibility names for existing integrations; these are capabilities,
        # not additional peers of database_agent/knowledge_agent.
        self.general = self.database_agent
        # Callers that send their own tools get only the shared rules, plus their own system text.
        self.caller = AgentProfile(shared_rules(library), [],
                                   library.text("common_rules.json", "caller_supplement_header"))
        self.report = self.database_agent.report
        self.report_summary_prompt = library.text("report_agent.json", "summary_system")
        # Gateway-run chart tool; offered only when chart storage is configured.
        self.chart_tool = library.tool("chart_tool.json", "tool")
        self.chart_rules = library.text("chart_tool.json", "rules")
        report_names = {tool.function.name for tool in self.report.tools}
        sources = self.chart_tool.function.parameters["properties"]["source_tool"]["enum"]
        if not set(sources) <= report_names or self.chart_tool.function.name in report_names:
            raise ValueError("chart_tool.json 的 source_tool 必须是 report_tools.json 中的工具，且工具名不能重复")
        self.report_chain_note = library.text("report_agent.json", "chain_note")
        self.report_chain_suffix = library.text("report_agent.json", "chain_user_suffix")
        self.general_chain_note = library.text("general_agent.json", "chain_note")
        self.general_chain_suffix = library.text("general_agent.json", "chain_user_suffix")
        self.tool_protocol = library.text("tool_protocol.json", "instructions")
        self.repair_format_prompt = library.text("repair_agent.json", "format_system")
