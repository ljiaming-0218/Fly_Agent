"""DJI Cloud API documentation agent; exact error codes use the existing manual store."""

from .profile import AgentProfile, shared_rules
from .repair_agent import answer, wants_repair


class KnowledgeAgent(AgentProfile):
    def __init__(self, library):
        prompt = library.text("knowledge_agent.json", "system") + "\n\n" + shared_rules(library)
        super().__init__(prompt, [library.tool("knowledge_tool.json", "tool")],
                         library.text("common_rules.json", "caller_supplement_header"))

    answer_error_code = staticmethod(answer)
    wants_error_code = staticmethod(wants_repair)
