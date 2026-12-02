"""Validated context for a model-written report summary and a no-model fallback."""

import re

from .data import METRIC_LABELS, number
from .workflow import ReportData, queries


def _validated_statistics(query, result: dict) -> dict:
    """Project only fields checked by validate_result, excluding arbitrary tool metadata."""
    data = result["data"]
    if query.name in ("query_airport_patrol_flight_count", "query_alarm_type_analysis"):
        label, rows = next(iter(data.items()))
        fields = (("dockName", "flightCount") if query.name == "query_airport_patrol_flight_count"
                  else ("alarmTypeName", "alarmCount"))
        return {label: [{field: row[field] for field in fields} for row in rows]}
    if query.name in ("query_patrol_summary", "query_patrol_trend"):
        labels = [METRIC_LABELS[metric] for metric in query.arguments["metrics"]]
    else:
        labels = {
            "query_valid_alarm_count": ["有效告警数量（条）"],
            "query_event_count": ["形成事件数量（件）"],
            "query_event_disposal_status": ["逾期事件数量（件）", "处置中事件数量（件）", "处置完成事件数量（件）"],
            "query_alarm_trend": ["告警趋势（条）"],
        }[query.name]
    if query.name in ("query_patrol_trend", "query_alarm_trend"):
        return {label: [{"date": row["date"], "value": row["value"]} for row in data[label]] for label in labels}
    return {label: data[label] for label in labels}


def summary_context(report: ReportData) -> dict:
    spec = report.spec
    return {
        "title": spec.title, "period": spec.period, "trend_period": spec.window,
        "queried_at": spec.queried_at.strftime("%Y-%m-%d %H:%M:%S"),
        "statistics": [
            {"key": query.key, "source_tool": query.name, "arguments": query.arguments,
             "data": _validated_statistics(query, report.results[query.key])}
            for query in queries(spec)
            if query.key in report.results and query.key not in report.errors
        ],
        "errors": report.errors,
        "notes": [
            "本期汇总使用 period；飞行趋势、告警趋势和事件处置使用 trend_period。",
            "数据截至 queried_at；包含当天的周期尚未结束。",
            "飞行按任务创建日期统计已完成任务，照片按媒体创建日期统计。",
            "覆盖面积为估算值，有效告警不额外宣称去重，监控来源不等同于全部地面感知设备。",
            "事件按成功推送时间归入周期；处置状态截至取数时间，逾期和处置中可能重叠，不可相加。",
            "失败或缺失不等于零；不得凭这些统计推断系统无异常、运行正常或所有事件已处置。",
        ],
    }


def validate_summary(content: str) -> str:
    """Reject empty receipts and model-written links before adding the actual PDF URL."""
    content = content.strip()
    if (len(re.sub(r"\s", "", content)) < 40
            or not re.search(r"巡检|飞行|告警|事件|处置|照片|里程|覆盖面积", content)
            or not re.search(r"\d+(?:\.\d+)?\s*(?:架次|小时|张|条|件|公里|平方公里)|暂无法获取|未查询到|数据缺失", content)):
        raise ValueError("模型只返回回执或未提供实质统计摘要")
    if re.search(r"(?:https?|ftp|file|javascript|data):|www\.|\[[^\]\r\n]*\]\s*(?:\(|\[|:)|<[^>]+>",
                 content, re.IGNORECASE):
        raise ValueError("模型总结含自行生成的链接或标记")
    return content


def fallback_summary(report: ReportData) -> str:
    """Keep useful statistics and the PDF available if inference is unavailable."""
    def metric(key, field, label, unit):
        data = report.results.get(key, {}).get("data", {})
        value = None if key in report.errors else number(data.get(field))
        if value is None:
            return label + "暂无法获取"
        formatted = format(value, "f")
        if "." in formatted:
            formatted = formatted.rstrip("0").rstrip(".")
        return f"{label}{formatted}{unit}"

    metrics = [
        metric("patrol", "巡检飞行架次（次）", "巡检飞行", "架次"),
        metric("patrol", "累计飞行时长（小时）", "累计飞行", "小时"),
        metric("patrol", "拍摄照片数量（张）", "拍摄照片", "张"),
        metric("alarms", "有效告警数量（条）", "有效告警", "条"),
        metric("events", "形成事件数量（件）", "形成事件", "件"),
    ]
    spec = report.spec
    return (f"{spec.title}（{spec.period}）：" + "，".join(metrics) + "。"
            + f"趋势和事件处置统计范围为{spec.window}，数据截至{spec.queried_at:%Y-%m-%d %H:%M:%S}。"
            + "智能总结暂不可用，以上为本期统计摘要，详细数据请查看报告。")
