"""Validate report statistics before any value is printed or plotted."""

from datetime import date, timedelta
from decimal import Decimal, InvalidOperation

METRIC_LABELS = {"flightCount": "巡检飞行架次（次）", "flightDuration": "累计飞行时长（小时）",
                 "photoCount": "拍摄照片数量（张）", "distance": "巡检里程（公里）",
                 "coverageArea": "飞行覆盖面积（平方公里）"}


def number(value) -> Decimal | None:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        return None
    try:
        value = Decimal(str(value))
        return value if value.is_finite() and 0 <= value <= Decimal("1e15") else None
    except (InvalidOperation, ValueError):
        return None


def validate_result(query, result: dict) -> None:
    data = result.get("data")
    if result.get("status") == "error" or result.get("error") or not isinstance(data, dict) or not data:
        raise ValueError("没有有效统计数据")
    if result.get("startDate") != query.arguments["startDate"] or result.get("endDate") != query.arguments["endDate"]:
        raise ValueError("返回数据的日期范围与请求不一致")
    name = query.name
    if name == "query_patrol_summary":
        values = [data.get(METRIC_LABELS[metric]) for metric in query.arguments["metrics"]]
    elif name == "query_valid_alarm_count":
        values = [data.get("有效告警数量（条）")]
    elif name == "query_event_count":
        values = [data.get("形成事件数量（件）")]
    elif name == "query_event_disposal_status":
        values = [data.get(label) for label in ("逾期事件数量（件）", "处置中事件数量（件）", "处置完成事件数量（件）")]
    elif name in ("query_patrol_trend", "query_alarm_trend"):
        labels = [METRIC_LABELS[m] for m in query.arguments["metrics"]] if name == "query_patrol_trend" else ["告警趋势（条）"]
        start, end = (date.fromisoformat(query.arguments[key]) for key in ("startDate", "endDate"))
        dates = [(start + timedelta(days=i)).isoformat() for i in range((end - start).days + 1)]
        values = []
        for label in labels:
            rows = data.get(label)
            if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
                raise ValueError("趋势数据不完整")
            if [row.get("date") for row in rows] != dates:
                raise ValueError("趋势日期缺失或顺序错误")
            values.extend(row.get("value") for row in rows)
    else:
        if len(data) != 1 or not isinstance(next(iter(data.values())), list):
            raise ValueError("排名或类型分析数据不完整")
        rows = next(iter(data.values()))
        if len(rows) > 100 or not all(isinstance(row, dict) for row in rows):
            raise ValueError("排名或类型分析数据过长或格式错误")
        label = "dockName" if name == "query_airport_patrol_flight_count" else "alarmTypeName"
        if any(not isinstance(row.get(label), str) or len(row[label]) > 200 for row in rows):
            raise ValueError("排名或告警类型缺少名称")
        field = "flightCount" if name == "query_airport_patrol_flight_count" else "alarmCount"
        values = [row.get(field) for row in rows]
    if any(number(value) is None for value in values):
        raise ValueError("统计数值缺失、为负或不是有效有限数值")
