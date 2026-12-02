"""All prompts and tool definitions live as JSON files under prompts/; loaded once at startup."""

import json
from pathlib import Path

from pydantic import TypeAdapter

from tool_adapter import ToolDefinition

TOOL_LIST = TypeAdapter(list[ToolDefinition])
TOOL = TypeAdapter(ToolDefinition)
DEFAULT_DIRECTORY = Path(__file__).resolve().parent / "prompts"


class PromptLibrary:
    """Read prompt texts and tool lists by file and key; edit the files and restart to apply.

    A prompt text is either one string or a list of lines, joined with newlines.
    """

    def __init__(self, directory: Path):
        if not directory.is_dir():
            raise ValueError(f"PROMPTS_DIR 指定的目录不存在：{directory}")
        self.directory = directory
        self._files: dict[str, object] = {}

    def _load(self, name: str):
        if name not in self._files:
            path = self.directory / name
            if not path.is_file():
                raise ValueError(f"提示词文件不存在：{path}")
            try:
                self._files[name] = json.loads(path.read_text(encoding="utf-8-sig"))
            except ValueError as exc:
                raise ValueError(f"提示词文件不是合法 JSON：{path}\n{exc}") from exc
        return self._files[name]

    def text(self, name: str, key: str) -> str:
        data = self._load(name)
        value = data.get(key) if isinstance(data, dict) else None
        if isinstance(value, list) and all(isinstance(line, str) for line in value):
            value = "\n".join(value)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"提示词文件 {self.directory / name} 缺少非空的 {key}（字符串或字符串数组）")
        return value.strip()

    def tools(self, name: str) -> list[ToolDefinition]:
        path = self.directory / name
        self._load(name)
        try:
            tools = TOOL_LIST.validate_json(path.read_bytes().removeprefix(b"\xef\xbb\xbf"))
        except ValueError as exc:
            raise ValueError(f"工具定义文件格式错误：{path}\n{exc}") from exc
        names = [tool.function.name for tool in tools]
        if len(set(names)) != len(names):
            raise ValueError(f"工具定义文件中的工具名不能重复：{path}")
        return tools

    def tool(self, name: str, key: str) -> ToolDefinition:
        data = self._load(name)
        try:
            return TOOL.validate_python(data.get(key) if isinstance(data, dict) else None)
        except ValueError as exc:
            raise ValueError(f"工具定义格式错误：{self.directory / name} 的 {key}：{exc}") from exc
