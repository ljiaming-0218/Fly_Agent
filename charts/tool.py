"""render_chart: a tool the gateway runs itself, between the model rounds of one Java request.

Java never sees render_chart. Once a chart exists, later rounds of the same request offer only
render_chart, so the request ends with the final answer rather than a Java tool call; Java's
next request would not carry the chart rounds, and the drawn charts would be lost.
"""

import asyncio
import json
import logging
import re

from .data import ChartError, extract
from .render import render

logger = logging.getLogger("charts")
TOOL_NAME = "render_chart"
MAX_CHARTS = 4
# render_chart calls per request, failures included; after this the model must answer.
MAX_CALLS = 6
IMAGE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)\)")
# Questions that may want a chart get render_chart; the rest keep token streaming and a shorter tool list.
WANTS_CHART = re.compile(r"图|表|可视化|画|绘|chart", re.IGNORECASE)


def wants_chart(question: str) -> bool:
    return bool(WANTS_CHART.search(question))


def split_calls(calls) -> tuple[list, list]:
    """(render_chart calls the gateway runs, calls Java runs)."""
    return ([call for call in calls if call.function.name == TOOL_NAME],
            [call for call in calls if call.function.name != TOOL_NAME])


def latest_result(messages, tool_name: str) -> str | None:
    """Content of the newest tool result for tool_name since the latest user question."""
    start = max((index for index, message in enumerate(messages) if message.role == "user"), default=-1)
    names, found = {}, None
    for message in messages[start + 1:]:
        for call in message.tool_calls or []:
            names[call.id] = call.function.name
        if message.role == "tool" and names.get(message.tool_call_id) == tool_name:
            found = message.content
    return found


def markdown(title: str, url: str) -> str:
    return f"![{title.replace('[', '').replace(']', '')}]({url})"


class ChartSession:
    """Charts drawn while answering one request."""

    def __init__(self, store):
        self.store = store
        self.images: list[tuple[str, str]] = []
        self.calls = 0

    @property
    def exhausted(self) -> bool:
        return self.calls >= MAX_CALLS or len(self.images) >= MAX_CHARTS

    async def run(self, arguments: str, messages) -> str:
        """Tool result text for the model: the image markdown, or why no chart was drawn."""
        self.calls += 1
        try:
            result = await self._draw(json.loads(arguments), messages)
        except ChartError as exc:
            result = self._failure(str(exc))
        except Exception:  # Rendering or MinIO failures must not fail the whole answer.
            logger.exception("render_chart failed")
            result = self._failure("图表服务暂时不可用")
        return json.dumps(result, ensure_ascii=False)

    @staticmethod
    def _failure(message: str) -> dict:
        return {"status": "error", "message": message,
                "instruction": "图表未生成。不要重试，直接用文字回答，并说明图表未能生成。"}

    async def _draw(self, arguments: dict, messages) -> dict:
        if len(self.images) >= MAX_CHARTS:
            raise ChartError(f"本次回答最多 {MAX_CHARTS} 张图，已达上限")
        source = arguments["source_tool"]
        content = latest_result(messages, source)
        if content is None:
            raise ChartError(f"本轮还没有 {source} 的结果，请先调用该工具查询数据")
        chart = extract(source, content)
        title = arguments["title"].strip()
        png = await asyncio.to_thread(render, chart, arguments["chart_type"], title)
        url = await self.store.upload(png)
        self.images.append((title, url))
        return {"status": "ok", "image_url": url, "markdown": markdown(title, url),
                "instruction": "最终回答中原样包含 markdown，不要改写图片地址。"}

    def finish(self, text: str) -> str:
        """The final reply with every drawn chart linked exactly once and no invented chart links.

        Small models sometimes miscopy the long URL; a broken link is dropped and the real one appended.
        """
        if not self.images:
            return text
        real = {url for _, url in self.images}
        prefix = self.store.url_prefix
        text = IMAGE.sub(lambda match: "" if match.group(1).startswith(prefix) and match.group(1) not in real
                         else match.group(0), text)
        linked = set(IMAGE.findall(text))
        missing = [markdown(title, url) for title, url in self.images if url not in linked]
        return text.rstrip() + ("\n\n" + "\n\n".join(missing) if missing else "")
