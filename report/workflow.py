"""Stateless report workflow. The caller executes the usual Java tool calls.

Only results after the latest user question are consumed. Each result is associated
with its exact function and arguments, so repeated tools with different periods or
sources never overwrite one another. A retry can rebuild the workflow from history.
"""

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from agents.super_agent import last_user_index, message_text
from agents.repair_agent import SIX_DIGITS, wants_repair
from tool_adapter import CalledFunction, ToolCall, json_object, json_text

from .data import validate_result

REPORT = re.compile(r"日报|周报")
DATE = re.compile(r"(?<!\d)(?:(\d{4})[-/.年])?(\d{1,2})[-/.月](\d{1,2})(?:日|号)?(?!\d)")
DAY = re.compile(r"大前天|前天|前日|昨天|昨日|今天|今日|当天|当日")
WEEK = re.compile(r"本周|这周|本星期|这星期|本礼拜|这礼拜|上周|上星期|上礼拜")
WEB_TOPIC = re.compile(r"上云|API|api|网关|产品支持|产品型号|支持的产品|支持.*型号|型号.*支持|Matrice|Mavic|M\d+[A-Za-z]*|gimbalindex|domain\s*=")
METRICS = ["flightCount", "flightDuration", "photoCount", "distance", "coverageArea"]


class ReportInputError(ValueError):
    """A report request or its tool history cannot be interpreted safely."""


def wants_report(question: str) -> bool:
    return bool(REPORT.search(question))


def split_report_knowledge(question: str) -> tuple[str, str | None]:
    """Keep explicit companion documentation clauses out of report date parsing."""
    clauses = re.split(r"[，,；;。\n]|并且|同时|另外|顺便|以及|并(?=解释|介绍|查询|说明|列出)|和(?=解释|介绍|查询|说明|列出)", question)
    knowledge = [clause.strip() for clause in clauses if WEB_TOPIC.search(clause) and not REPORT.search(clause)
                 and not wants_repair(clause)]
    if not knowledge:
        return question, None
    return "，".join(clause for clause in clauses if clause.strip() not in knowledge), "；".join(knowledge)


@dataclass(frozen=True)
class ReportSpec:
    kind: str
    start: date
    end: date
    window_start: date
    queried_at: datetime

    @property
    def title(self) -> str:
        return "一网统飞平台巡检" + ("日报" if self.kind == "daily" else "周报")

    @property
    def period(self) -> str:
        return f"{self.start} 至 {self.end}"

    @property
    def window(self) -> str:
        return f"{self.window_start} 至 {self.end}"

    @property
    def filename(self) -> str:
        return f"{self.kind}-{self.start}-{self.end}.pdf"


def parse_spec(question: str, now: datetime) -> ReportSpec:
    question = unicodedata.normalize("NFKC", question)
    if wants_repair(question):
        # The repair agent owns six-digit error codes; they are not report dates.
        question = SIX_DIGITS.sub("", question)
    question = re.sub(r"(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)", r"\1-\2-\3", question)
    question = re.sub(r"上(?:一?个)(周|星期|礼拜)", r"上\1", question)
    question = re.sub(r"这(?:一?个)(周|星期|礼拜)", r"本\1", question)
    kinds = set(REPORT.findall(question))
    if len(kinds) != 1:
        raise ReportInputError("请一次生成一种报告：日报或周报。")
    kind = "daily" if "日报" in kinds else "weekly"
    today = now.date()
    matches = list(DATE.finditer(question))
    dates = []
    for match in matches:
        year, month, day = match.groups()
        try:
            dates.append(date(int(year or today.year), int(month), int(day)))
        except ValueError as exc:
            raise ReportInputError("报告日期无效，请使用 YYYY-MM-DD 格式。") from exc
    if len(dates) > 2:
        raise ReportInputError("请只指定一个报告日期或一个起止日期范围。")
    if any(value > today for value in dates):
        raise ReportInputError("不能生成未来日期的报告。")
    days, weeks = DAY.findall(question), WEEK.findall(question)
    remainder = WEEK.sub("", DAY.sub("", REPORT.sub("", DATE.sub("", question))))
    # Consume date expressions completely. Unsupported text such as a shortened
    # range, a Chinese-number date or "三天前" must not silently become today.
    if (re.search(r"\d|年|月|日|天|周|星期|礼拜|近|过去|之前|以前|之后|以后", remainder)
            or re.search(r"上上|下下|大大", question)):
        raise ReportInputError("报告日期不完整或不支持，请使用 YYYY-MM-DD，周报范围请填写完整的起止日期。")
    if len(set(days)) > 1 or len(set(weeks)) > 1 or (days and weeks):
        raise ReportInputError("请只指定一个明确的报告周期。")
    if not dates and kind == "daily" and weeks:
        raise ReportInputError("日报需要明确到一天，例如“昨天日报”；按周统计请生成周报。")
    offset = {"大前天": 3, "前天": 2, "前日": 2, "昨天": 1, "昨日": 1}.get(days[0], 0) if days else 0
    if kind == "daily":
        end = dates[0] if dates else today - timedelta(days=offset)
        start = end
        if len(dates) == 2 and dates[1] != end:
            raise ReportInputError("日报只支持一天；多日统计请生成周报。")
    elif len(dates) == 2:
        start, end = dates
    else:
        anchor = dates[0] if dates else today - timedelta(days=offset)
        start = anchor - timedelta(days=anchor.weekday())
        if not dates and weeks and weeks[0].startswith("上"):
            start -= timedelta(days=7)
        end = min(start + timedelta(days=6), today)
    if start > end or end > today:
        raise ReportInputError("报告开始日期不能晚于结束日期，也不能查询未来日期。")
    if (end - start).days > 6:
        raise ReportInputError("周报的统计范围最多为连续 7 天。")
    if kind == "daily" and end.toordinal() <= 6:
        raise ReportInputError("日报日期过早，无法确定近 7 天的统计范围。")
    # Filtering only some sections would misrepresent a scoped report as a complete one.
    if re.search(r"机场|监控|设备", question):
        raise ReportInputError("固定日报/周报目前统计当前登录用户的整个工作空间，请去掉机场、设备等局部筛选条件。")
    return ReportSpec(kind, start, end, end - timedelta(days=6) if kind == "daily" else start, now)


def parse_specs(question: str, now: datetime) -> list[ReportSpec]:
    """Plan each requested kind once, retaining its own date expressions."""
    question = unicodedata.normalize("NFKC", question)
    if len(set(REPORT.findall(question))) < 2:
        return [parse_spec(question, now)]
    # A slash between digits belongs to a date such as 2026/11/19.
    clauses = re.split(r"[+，,、；;。\n]|(?<!\d)/|/(?!\d)|以及|并且|同时|还有|和|与|及|并", question)
    shared = [clause for clause in clauses if not REPORT.search(clause)]
    specs = []
    for label, other in (("日报", "周报"), ("周报", "日报")):
        selected = [clause.replace(other, "") for clause in clauses if label in clause]
        specs.append(parse_spec(" ".join([*shared, *selected]), now))
    return specs


@dataclass(frozen=True)
class Query:
    key: str
    name: str
    arguments: dict


def queries(spec: ReportSpec) -> list[Query]:
    current = {"startDate": str(spec.start), "endDate": str(spec.end)}
    window = {"startDate": str(spec.window_start), "endDate": str(spec.end)}
    return [
        Query("patrol", "query_patrol_summary", {**current, "metrics": METRICS}),
        Query("patrol_trend", "query_patrol_trend", {**window, "metrics": ["flightCount", "flightDuration", "distance", "coverageArea"]}),
        Query("airports", "query_airport_patrol_flight_count", {**current, "metrics": ["flightCount"], "sortBy": "flightCount", "limit": 20}),
        Query("alarms", "query_valid_alarm_count", current),
        Query("ground_alarms", "query_valid_alarm_count", {**current, "sourceType": 2}),
        Query("alarm_trend", "query_alarm_trend", {**window, "groupBy": "day"}),
        Query("alarm_types", "query_alarm_type_analysis", current),
        Query("events", "query_event_count", current),
        Query("window_events", "query_event_count", window),
        Query("disposal", "query_event_disposal_status", window),
    ]


@dataclass
class ReportData:
    spec: ReportSpec
    results: dict[str, dict]
    errors: dict[str, str]


@dataclass
class WorkflowStep:
    calls: list[ToolCall]
    reports: list[ReportData] = field(default_factory=list)

    @property
    def data(self) -> ReportData | None:
        return self.reports[0] if self.reports else None


class ReportWorkflow:
    """One pure step: request missing tools or return validated data for rendering."""

    def step(self, messages) -> WorkflowStep:
        index = last_user_index(messages)
        if index is None:
            raise ReportInputError("缺少报告问题。")
        question = message_text(messages[index])
        calls, results = {}, {}
        for message in messages[index + 1:]:
            for call in message.tool_calls or []:
                calls[call.id] = call
            if message.role == "tool":
                call = calls.get(message.tool_call_id)
                if call is not None:
                    # Canonicalize argument order when matching actual Java rounds.
                    signature = (call.function.name, json_text(dict(sorted(json_object(call.function.arguments).items()))))
                    results[signature] = message.content

        def signature(name, arguments):
            return name, json_text(dict(sorted(arguments.items())))

        def tool_call(name, arguments):
            # Unique per turn and query, stable across retry of the same pending batch.
            digest = hashlib.sha256(json_text([index, question, name, arguments]).encode()).hexdigest()[:24]
            return ToolCall(id="report_" + digest, function=CalledFunction(name=name, arguments=json_text(arguments)))

        clock = results.get(signature("get_current_time", {}))
        if clock is None:
            return WorkflowStep([tool_call("get_current_time", {})])
        try:
            now = datetime.strptime(clock.strip().strip('"'), "%Y-%m-%d %H:%M:%S")
        except (ValueError, AttributeError) as exc:
            raise ReportInputError("获取当前时间失败，无法确定报告周期，请重试。") from exc
        specs = parse_specs(question, now)
        plans = [(spec, queries(spec)) for spec in specs]
        # Identical queries (e.g. the week summary and window summary) execute once.
        missing = {}
        for _, plan in plans:
            for query in plan:
                key = signature(query.name, query.arguments)
                if key not in results:
                    missing[key] = query
        if missing:
            return WorkflowStep([tool_call(q.name, q.arguments) for q in list(missing.values())[:8]])

        reports = []
        for spec, plan in plans:
            data, errors = {}, {}
            for query in plan:
                content = results[signature(query.name, query.arguments)]
                try:
                    result = json_object(content)
                    validate_result(query, result)
                    data[query.key] = result
                except (ValueError, TypeError, RecursionError):
                    errors[query.key] = f"{query.name} 查询失败或返回数据不完整"
            reports.append(ReportData(spec, data, errors))
        return WorkflowStep([], reports)
