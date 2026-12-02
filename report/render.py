"""Fixed three-page PDF layout. All numbers come from validated tool results.

Matplotlib already ships with the gateway; its PDF backend embeds the existing
Chinese font. No browser, model-generated HTML, or additional PDF dependency is needed.
"""

import math
import json
import textwrap
from io import BytesIO

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from charts.data import ChartError, extract
from charts.render import FONT_PATH, PALETTE, font

from .data import METRIC_LABELS, number
from .workflow import ReportData

INK, BLUE, MUTED, LIGHT, GRID = "#18334d", "#087cad", "#5d7488", "#edf5fa", "#dfe8ef"


def formatted(value) -> str:
    value = number(value)
    if value is None:
        return "暂无法获取"
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def short_label(value: str, limit=18) -> str:
    value = " ".join(value.split())
    if len(value) <= limit:
        return value
    front = (limit - 1) // 2
    return value[:front] + "…" + value[-(limit - front - 1):]


def metric(report: ReportData, key: str, label: str):
    data = report.results.get(key, {}).get("data", {})
    for name, value in data.items():
        if name == label or name.startswith(label + "（") or name.startswith(label + "("):
            return number(value)
    return None


def text(figure, x, y, value, size=10, color=INK, **kwargs):
    # PDF text remains selectable, with no external resources or markup execution.
    figure.text(x, y, str(value), fontproperties=font(size), color=color, **kwargs)


def paragraph(figure, x, y, value, width=60, size=9, step=.022):
    for original in str(value).splitlines():
        for line in textwrap.wrap(original, width=width, replace_whitespace=False) or [""]:
            text(figure, x, y, line, size)
            y -= step
    return y


def page(report: ReportData, index: int):
    figure = Figure(figsize=(8.27, 11.69), dpi=110, facecolor="white")
    spec = report.spec
    text(figure, .07, .955, spec.title, 21, weight="bold")
    text(figure, .07, .925, f"统计日期：{spec.period}（含首尾日期）", 10, MUTED)
    text(figure, .07, .903, f"范围：当前登录用户工作空间  |  取数时间：{spec.queried_at:%Y-%m-%d %H:%M:%S}", 8, MUTED)
    figure.add_artist(Rectangle((.07, .883), .86, .002, transform=figure.transFigure, color=BLUE))
    text(figure, .07, .025, "一网统飞平台 · 固定报告工作流", 8, MUTED)
    text(figure, .93, .025, f"{index} / 3", 8, MUTED, ha="right")
    if spec.end == spec.queried_at.date():
        text(figure, .5, .047, "本周期尚未结束，数据截至取数时间", 8, BLUE, ha="center")
    return figure


def heading(figure, y, title, period=None):
    text(figure, .07, y, title, 14, BLUE, weight="bold")
    if period:
        text(figure, .07, y - .026, period, 8, MUTED)


def cards(figure, y, items):
    width = .86 / len(items)
    for i, (label, value, unit) in enumerate(items):
        x = .07 + i * width
        figure.add_artist(Rectangle((x, y - .10), width - .006, .10,
                                   transform=figure.transFigure, color=LIGHT))
        text(figure, x + width / 2, y - .023, label, 8, MUTED, ha="center")
        shown = formatted(value)
        text(figure, x + width / 2, y - .061, shown, 17 if len(shown) < 10 else 10, BLUE, ha="center")
        text(figure, x + width / 2, y - .087, unit, 8, MUTED, ha="center")


def chart_data(report, key):
    if key in report.errors:
        return None
    try:
        result = report.results[key]
        data = result["data"]
        # Java identifiers can be numeric strings. Never let the generic chart
        # extractor turn an airport serial or alarm type code into a plotted metric.
        if key in ("airports", "alarm_types"):
            label, metric_name = ("dockName", "flightCount") if key == "airports" else ("alarmTypeName", "alarmCount")
            rows = next(iter(data.values()))
            data = {key: [{label: row[label], metric_name: float(number(row[metric_name]))} for row in rows]}
        elif key == "patrol_trend":
            data = {METRIC_LABELS[m]: data[METRIC_LABELS[m]] for m in ("flightCount", "flightDuration", "distance", "coverageArea")}
        elif key == "alarm_trend":
            data = {"告警趋势（条）": data["告警趋势（条）"]}
        if key in ("patrol_trend", "alarm_trend"):
            data = {label: [{"date": row["date"], "value": float(number(row["value"]))} for row in rows]
                    for label, rows in data.items()}
        chart = extract(key, json.dumps({**result, "data": data}, ensure_ascii=False))
        if len(chart.categories) > 100 or any(not isinstance(category, str) for category in chart.categories):
            report.errors.setdefault(key, "图表类别不完整或过多")
            return None
        if any(not math.isfinite(value) or value < 0 for series in chart.series for value in series.values):
            report.errors.setdefault(key, "图表数值无法绘制")
            return None
        return chart
    except (ChartError, KeyError, TypeError, ValueError, OverflowError):
        # An empty, successfully queried ranking is a valid no-records result.
        if key in report.results and list(report.results[key].get("data", {}).values()) != [[]]:
            report.errors.setdefault(key, "图表数据无法绘制")
        return None


def style(axes, title):
    axes.set_title(title, fontproperties=font(10), loc="left", color=INK, pad=12)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(GRID)
    axes.tick_params(length=0, colors=MUTED, labelsize=7)
    axes.grid(axis="y", color=GRID, linewidth=.6)
    axes.set_axisbelow(True)


def no_chart(axes, title):
    axes.set_axis_off()
    axes.set_title(title, fontproperties=font(10), loc="left", color=INK)
    axes.text(.5, .5, "暂无法获取数据或无可绘制记录", ha="center", va="center",
              fontproperties=font(10), color=MUTED, transform=axes.transAxes)


def trend(figure, box, title, report, key, series_index=0, metric_name=None):
    axes = figure.add_axes(box)
    chart = chart_data(report, key)
    if chart is None or series_index >= len(chart.series):
        no_chart(axes, title)
        return
    series = next((s for s in chart.series if s.name == metric_name), None) if metric_name else chart.series[series_index]
    if series is None:
        no_chart(axes, title)
        return
    positions = list(range(len(chart.categories)))
    axes.plot(positions, series.values, color=PALETTE[series_index % len(PALETTE)], linewidth=2, marker="o", markersize=3)
    step = max(1, len(positions) // 7)
    shown = positions[::step]
    axes.set_xticks(shown, [chart.categories[i][-5:] for i in shown], fontproperties=font(7))
    axes.set_ylim(bottom=0)
    axes.set_ylabel(series.unit or "", fontproperties=font(7), color=MUTED)
    style(axes, title)


def overview(report):
    figure = page(report, 1)
    heading(figure, .845, "01  总体情况", f"统计周期：{report.spec.period}  |  值班人员：未配置")
    cards(figure, .795, [
        ("巡检飞行架次", metric(report, "patrol", "巡检飞行架次"), "架次"),
        ("累计飞行时长", metric(report, "patrol", "累计飞行时长"), "小时"),
        ("拍摄照片数", metric(report, "patrol", "拍摄照片数量"), "张"),
        ("有效告警", metric(report, "alarms", "有效告警数量"), "条"),
        ("形成事件", metric(report, "events", "形成事件数量"), "件"),
    ])
    heading(figure, .65, "02  航班执行情况", f"汇总：{report.spec.period}；趋势：{report.spec.window}")
    cards(figure, .60, [
        ("飞行架次", metric(report, "patrol", "巡检飞行架次"), "架次"),
        ("飞行时长", metric(report, "patrol", "累计飞行时长"), "小时"),
        ("巡检里程", metric(report, "patrol", "巡检里程"), "公里"),
        ("覆盖面积（估算）", metric(report, "patrol", "飞行覆盖面积"), "平方公里"),
    ])
    titles = ["飞行架次趋势", "飞行时长趋势", "巡检里程趋势", "覆盖面积趋势（估算）"]
    names = ["巡检飞行架次", "累计飞行时长", "巡检里程", "飞行覆盖面积"]
    for index, title in enumerate(titles):
        trend(figure, [.11 + .44 * (index % 2), .315 - .21 * (index // 2), .35, .135], title,
              report, "patrol_trend", index, names[index])
    text(figure, .07, .075, "来源：query_patrol_summary / query_patrol_trend；不同单位分别绘制。", 8, MUTED)
    return figure


def alarms(report):
    figure = page(report, 2)
    heading(figure, .845, "02  各机场飞行架次（前 20 名）", f"统计周期：{report.spec.period}；按机场统计，不等同于按飞机统计。")
    axes = figure.add_axes([.24, .55, .65, .225])
    chart = chart_data(report, "airports")
    if chart is None:
        no_chart(axes, "机场飞行架次")
    else:
        count = min(20, len(chart.categories))
        positions = list(range(count))
        axes.barh(positions, chart.series[0].values[:count], color=PALETTE[0])
        axes.set_yticks(positions, [short_label(name, 16) for name in chart.categories[:count]], fontproperties=font(7))
        axes.invert_yaxis()
        style(axes, "机场飞行架次")
    text(figure, .07, .515, "来源：query_airport_patrol_flight_count", 8, MUTED)
    heading(figure, .47, "03  告警情况", f"汇总：{report.spec.period}；趋势：{report.spec.window}")
    cards(figure, .42, [
        ("有效告警", metric(report, "alarms", "有效告警数量"), "条"),
        ("监控来源有效告警", metric(report, "ground_alarms", "有效告警数量"), "条"),
        ("本期形成事件", metric(report, "events", "形成事件数量"), "件"),
    ])
    trend(figure, [.12, .13, .76, .13], "告警数量趋势（按告警发生时间与工具统计口径）", report, "alarm_trend")
    text(figure, .07, .08, "来源：query_valid_alarm_count（监控来源 sourceType=2）/ query_alarm_trend", 8, MUTED)
    return figure


def summary(report):
    figure = page(report, 3)
    heading(figure, .845, "03  告警类型分析", f"统计周期：{report.spec.period}；来源：query_alarm_type_analysis")
    axes = figure.add_axes([.13, .61, .74, .19])
    chart = chart_data(report, "alarm_types")
    if chart is None or not sum(chart.series[0].values):
        no_chart(axes, "告警类型占比")
    else:
        values, labels = list(chart.series[0].values[:7]), list(chart.categories[:7])
        if len(chart.categories) > 7:
            values.append(sum(chart.series[0].values[7:]))
            labels.append("其他")
        wedges, _ = axes.pie(values, colors=PALETTE, startangle=90)
        total = sum(values)
        legend = [f"{short_label(label, 14)}  {value / total:.1%}" for label, value in zip(labels, values)]
        axes.legend(wedges, legend, prop=font(8), loc="center left", bbox_to_anchor=(1, .5), frameon=False)
    heading(figure, .565, "04  事件推送与处置情况", f"事件形成时间范围：{report.spec.window}；处置状态截至取数时间。")
    cards(figure, .515, [
        ("形成事件", metric(report, "window_events", "形成事件数量"), "件"),
        ("处置中", metric(report, "disposal", "处置中事件数量"), "件"),
        ("逾期事件", metric(report, "disposal", "逾期事件数量"), "件"),
        ("处置完成", metric(report, "disposal", "处置完成事件数量"), "件"),
    ])
    text(figure, .07, .39, "来源：query_event_count / query_event_disposal_status", 8, MUTED)
    heading(figure, .35, "统计摘要（规则生成）")
    value = (f"本期完成巡检 {formatted(metric(report, 'patrol', '巡检飞行架次'))} 架次，"
             f"累计飞行 {formatted(metric(report, 'patrol', '累计飞行时长'))} 小时；"
             f"有效告警 {formatted(metric(report, 'alarms', '有效告警数量'))} 条，"
             f"形成事件 {formatted(metric(report, 'events', '形成事件数量'))} 件。")
    paragraph(figure, .07, .32, value, width=53)
    notes = [
        "飞行指标按任务创建日期统计已完成任务；照片按媒体创建日期统计。",
        "覆盖面积按每公里 0.3 平方公里估算，不代表实测去重覆盖面积。",
        "有效告警与原始告警口径不同，本报告不宣称额外执行了告警去重。",
        "监控来源不等同于所有地面感知设备；值班人员需由业务另行配置。",
        "事件按成功推送时间归入周期；逾期和处置中可能重叠，不可相加求总数。",
    ]
    if report.errors:
        notes.append("部分查询失败，相关指标标注暂无法获取；失败不等于零。")
    y = .235
    text(figure, .07, y, "统计口径与数据完整性", 10, BLUE)
    y -= .025
    for note in notes:
        y = paragraph(figure, .07, y, note, width=57, size=8, step=.017) - .008
    return figure


def render_pdf(report: ReportData) -> bytes:
    if not FONT_PATH.is_file():
        raise ValueError("缺少报告所需的中文字体文件")
    buffer = BytesIO()
    # Explicit metadata avoids injecting the renderer machine's date into the report.
    metadata = {"Title": report.spec.title, "Author": "一网统飞平台", "Creator": "Fly Agent report workflow",
                "CreationDate": report.spec.queried_at, "ModDate": report.spec.queried_at}
    with PdfPages(buffer, metadata=metadata) as pdf:
        for make_page in (overview, alarms, summary):
            figure = make_page(report)
            try:
                pdf.savefig(figure)
            finally:
                figure.clear()
    return buffer.getvalue()
