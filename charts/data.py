"""Turn a Java statistics tool result into rows a chart can plot; numbers never come from the model."""

import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

# English row fields some tools return, with the Chinese label and unit shown on charts.
FIELD_LABELS = {
    "flightCount": ("巡检飞行架次", "次"),
    "flightDurationHours": ("累计飞行时长", "小时"),
    "distanceKm": ("巡检里程", "公里"),
    "coverageAreaKm2": ("飞行覆盖面积", "平方公里"),
    "alarmCount": ("告警数量", "条"),
    "eventCount": ("事件数量", "件"),
    "percentage": ("占比", "%"),
    "count": ("数量", None),
    "total": ("数量", None),
}
# Fields naming a row, best first; codes (dockSn, alarmType) are only used when nothing better exists.
CATEGORY_FIELDS = ("dockName", "alarmTypeName", "deviceName", "sourceName", "airportName", "name")
UNIT = re.compile(r"[（(]([^（）()]+)[)）]\s*$")
NUMBER = re.compile(r"^-?\d+(\.\d+)?$")


class ChartError(ValueError):
    """The result cannot become the requested chart; the message is shown to the model."""


@dataclass
class Series:
    name: str
    unit: str | None
    values: list[float]

    @property
    def label(self) -> str:
        return f"{self.name}（{self.unit}）" if self.unit else self.name


@dataclass
class ChartData:
    source: str
    start: str | None
    end: str | None
    category_label: str
    categories: list[str]
    series: list[Series]
    # Trend data: categories are dates in order, so lines suit them and pies rarely do.
    is_time: bool = False
    # Numbers with different units (scalar summaries) only fit a table.
    table_only: bool = False

    @property
    def date_range(self) -> str | None:
        if self.start and self.end:
            return self.start if self.start == self.end else f"{self.start} 至 {self.end}"
        return self.start or self.end

    def plotted(self) -> tuple[list[Series], list[Series]]:
        """Series sharing the first series' unit go on the one y-axis; the rest are left out."""
        unit = self.series[0].unit
        kept = [series for series in self.series if series.unit == unit]
        return kept, [series for series in self.series if series.unit != unit]


def split_unit(key: str) -> tuple[str, str | None]:
    match = UNIT.search(key)
    if not match:
        return key.strip(), None
    return key[:match.start()].strip(), match.group(1).strip()


def number(value) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and NUMBER.match(value.strip()):
        try:
            return float(Decimal(value.strip()))
        except InvalidOperation:
            return None
    return None


def is_trend(value) -> bool:
    return (isinstance(value, list) and bool(value)
            and all(isinstance(row, dict) and "date" in row and "value" in row for row in value))


def from_trends(data: dict) -> tuple[str, list[str], list[Series]]:
    dates: list[str] = []
    for rows in data.values():
        for row in rows:
            if str(row["date"]) not in dates:
                dates.append(str(row["date"]))
    dates.sort()
    series = []
    for key, rows in data.items():
        by_date = {str(row["date"]): number(row["value"]) for row in rows}
        if any(value is None for value in by_date.values()):
            raise ChartError(f"{key} 中有非数值的数据，无法绘图")
        name, unit = split_unit(key)
        series.append(Series(name, unit, [by_date.get(date, 0.0) for date in dates]))
    return "日期", dates, series


def category_field(rows: list[dict]) -> str:
    keys = [key for key in rows[0] if all(isinstance(row.get(key), str) for row in rows)]
    for preferred in CATEGORY_FIELDS:
        if preferred in keys:
            return preferred
    named = [key for key in keys if key.lower().endswith("name")]
    if named:
        return named[0]
    if keys:
        return keys[0]
    raise ChartError("结果行中没有可作为类别的文字字段，无法绘图")


def from_rows(rows: list[dict]) -> tuple[str, list[str], list[Series]]:
    if not rows or not all(isinstance(row, dict) for row in rows):
        raise ChartError("结果中没有数据行，无法绘图")
    category = category_field(rows)
    numeric = [key for key in rows[0] if key != category
               and all(number(row.get(key)) is not None for row in rows)]
    if not numeric:
        raise ChartError("结果行中没有数值字段，无法绘图")
    # A percentage column is derived from the counts beside it; the pie computes its own shares.
    if len(numeric) > 1 and "percentage" in numeric:
        numeric.remove("percentage")
    series = []
    for key in numeric:
        name, unit = FIELD_LABELS.get(key, split_unit(key))
        series.append(Series(name, unit, [number(row[key]) for row in rows]))
    label = {"dockName": "机场", "alarmTypeName": "告警类型", "deviceName": "设备"}.get(category, "名称")
    return label, [row[category] or "未命名" for row in rows], series


def from_scalars(data: dict) -> tuple[str, list[str], list[Series], bool]:
    """Several single numbers, e.g. overdue / in-progress / done events; returns whether units match."""
    parts = [(split_unit(key), number(value)) for key, value in data.items()]
    units = {unit for (_, unit), _ in parts}
    if len(units) == 1:
        unit = units.pop()
        return "指标", [name for (name, _), _ in parts], [Series("数量" if unit else "数值", unit,
                                                                [value for _, value in parts])], True
    # Mixed units only fit a table: keep each unit in the row name.
    return "指标", list(data), [Series("数值", None, [value for _, value in parts])], False


def extract(tool_name: str, content: str) -> ChartData:
    """Read the StatisticsResult JSON the Java tool returned; plain-text results cannot be plotted."""
    try:
        result = json.loads(content)
    except ValueError as exc:
        raise ChartError(f"{tool_name} 返回的不是结构化统计数据（{content[:60]}），无法绘图") from exc
    if not isinstance(result, dict) or not isinstance(result.get("data"), dict) or not result["data"]:
        raise ChartError(f"{tool_name} 的结果中没有 data 统计数据，无法绘图")
    data = result["data"]
    values = list(data.values())
    same_units = True
    if all(is_trend(value) for value in values):
        label, categories, series = from_trends(data)
        is_time = True
    elif len(values) == 1 and isinstance(values[0], list):
        label, categories, series = from_rows(values[0])
        is_time = False
    elif all(number(value) is not None for value in values):
        label, categories, series, same_units = from_scalars(data)
        is_time = False
    else:
        raise ChartError(f"{tool_name} 的 data 结构不是趋势、排名或数值汇总，无法绘图")
    return ChartData(str(result.get("source") or tool_name), result.get("startDate"), result.get("endDate"),
                     label, categories, series, is_time, table_only=not same_units)
