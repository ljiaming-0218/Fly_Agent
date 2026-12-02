"""Compatibility factory for the database agent (formerly general_agent)."""

from prompt_store import PromptLibrary
from tool_adapter import ToolDefinition

from .profile import AgentProfile
from .database_agent import DatabaseAgent


def build_general_agent(library: PromptLibrary, all_tools: list[ToolDefinition]) -> AgentProfile:
    return DatabaseAgent(library, all_tools)
