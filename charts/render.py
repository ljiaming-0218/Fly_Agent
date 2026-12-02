"""Draw ChartData as a PNG with matplotlib's object API; no display and no pyplot global state."""

from io import BytesIO
from pathlib import Path

from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .data import ChartData, ChartError

FONT_PATH = Path(__file__).resolve().parents[1] / "assets" / "fonts" / "NotoSansCJKsc-Regular.otf"
CHART_TYPES = ("line", "bar", "pie", "table")
MAX_PIE_SLICES = 8
MAX_TABLE_ROWS = 40
# Categorical palette in fixed order (validated light-mode default); never cycled past eight.
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
OTHER = "#898781"
SURFACE, INK, INK_2, MUTED, GRID, AXIS, HEADER = (
    "#ffffff", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#f4f3ef")
WIDTH_PX, HEIGHT_PX, DPI = 1200, 675, 100


def font(size: float) -> font_manager.FontProperties:
    if not FONT_PATH.is_file():
        raise ChartError(f"缺少中文字体文件 {FONT_PATH}")
    return font_manager.FontProperties(fname=str(FONT_PATH), size=size)


def fmt(value: float) -> str:
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def new_figure(chart: ChartData, title: str, height_px: int = HEIGHT_PX):
    """Figure with title and one axes whose title line carries the date range and data source."""
    figure = Figure(figsize=(WIDTH_PX / DPI, height_px / DPI), dpi=DPI, facecolor=SURFACE)
    # Reserve a fixed 96 px band at the top for the title lines; the plot fills the rest.
    figure.set_layout_engine("constrained", rect=(0, 0, 1, 1 - 96 / height_px))
    left = 24 / WIDTH_PX
    figure.text(left, 1 - 20 / height_px, title, ha="left", va="top", fontproperties=font(18), color=INK)
    subtitle = " · ".join(filter(None, (chart.date_range, None if chart.source == title else chart.source)))
    if subtitle:
        figure.text(left, 1 - 56 / height_px, subtitle, ha="left", va="top", fontproperties=font(11), color=INK_2)
    axes = figure.add_subplot()
    axes.set_facecolor(SURFACE)
    return figure, axes


def style_axes(axes, chart: ChartData, plotted) -> None:
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(AXIS)
    axes.grid(axis="y", color=GRID, linewidth=1)
    axes.set_axisbelow(True)
    axes.tick_params(colors=MUTED, length=0)
    for label in axes.get_xticklabels() + axes.get_yticklabels():
        label.set_fontproperties(font(10))
    axes.set_ylabel(plotted[0].unit or "", fontproperties=font(11), color=INK_2)
    axes.set_xlabel(chart.category_label, fontproperties=font(11), color=INK_2)
    whole = all(float(value).is_integer() for series in plotted for value in series.values)
    axes.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=whole))
    lowest = min(min(series.values) for series in plotted)
    axes.set_ylim(bottom=min(0, lowest))
    if len(plotted) > 1:
        axes.legend(prop=font(10), frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0),
                    ncol=min(len(plotted), 4), labelcolor=INK_2, borderaxespad=0.2)


def category_ticks(axes, categories: list[str], limit: int) -> None:
    step = max(1, -(-len(categories) // limit))
    positions = list(range(0, len(categories), step))
    axes.set_xticks(positions, [categories[index] for index in positions])
    if sum(len(categories[index]) for index in positions) > 110:
        for label in axes.get_xticklabels():
            label.set_rotation(30)
            label.set_horizontalalignment("right")
            label.set_fontproperties(font(10))


def draw_line(axes, chart: ChartData, plotted) -> None:
    positions = list(range(len(chart.categories)))
    for index, series in enumerate(plotted):
        color = PALETTE[index]
        axes.plot(positions, series.values, color=color, linewidth=2, solid_joinstyle="round",
                  solid_capstyle="round", label=series.name, zorder=2)
        if len(positions) <= 31:
            axes.scatter(positions, series.values, s=64, color=color, edgecolors=SURFACE, linewidths=2, zorder=3)
        # Label only the latest value of each line, not every point.
        axes.annotate(fmt(series.values[-1]), (positions[-1], series.values[-1]), xytext=(8, 0),
                      textcoords="offset points", va="center", fontproperties=font(10), color=INK_2)
    style_axes(axes, chart, plotted)
    category_ticks(axes, chart.categories, 16)
    axes.margins(x=0.03)


def draw_bar(axes, chart: ChartData, plotted) -> None:
    count, groups = len(plotted), len(chart.categories)
    slot = 0.8 / count
    # About 1100 px of plot width: keep each bar at or under roughly 24 px.
    width = min(slot * 0.9, 24 * groups / 1100)
    for index, series in enumerate(plotted):
        offset = (index - (count - 1) / 2) * slot
        bars = axes.bar([position + offset for position in range(groups)], series.values, width=width,
                        color=PALETTE[index], label=series.name, zorder=2)
        if groups * count <= 24:
            axes.bar_label(bars, labels=[fmt(value) for value in series.values], padding=3,
                           fontproperties=font(10), color=INK_2)
    style_axes(axes, chart, plotted)
    category_ticks(axes, chart.categories, 24)


def draw_pie(axes, chart: ChartData, plotted) -> None:
    series = plotted[0]
    if any(value < 0 for value in series.values):
        raise ChartError("数据含负数，不能画饼图")
    pairs = sorted(((name, value) for name, value in zip(chart.categories, series.values) if value > 0),
                   key=lambda pair: pair[1], reverse=True)
    if not pairs:
        raise ChartError("数据全部为 0，无法画饼图")
    if len(pairs) > MAX_PIE_SLICES:
        pairs = pairs[:MAX_PIE_SLICES - 1] + [("其他", sum(value for _, value in pairs[MAX_PIE_SLICES - 1:]))]
    names, values = zip(*pairs)
    colors = [OTHER if name == "其他" and index == len(names) - 1 else PALETTE[index]
              for index, name in enumerate(names)]
    total = sum(values)
    wedges, _ = axes.pie(values, colors=colors, startangle=90, counterclock=False,
                         wedgeprops={"width": 0.38, "edgecolor": SURFACE, "linewidth": 2})
    axes.set_aspect("equal")
    unit = series.unit or ""
    labels = [f"{name}  {fmt(value)}{unit}（{value / total:.1%}）" for name, value in zip(names, values)]
    axes.legend(wedges, labels, prop=font(11), frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5),
                labelcolor=INK_2)
    axes.text(0, 0, f"{fmt(total)}\n合计" + (f"（{unit}）" if unit else ""), ha="center", va="center",
              fontproperties=font(14), color=INK)


def draw_table(chart: ChartData, title: str) -> Figure:
    rows = list(zip(chart.categories, *(series.values for series in chart.series)))
    hidden = max(0, len(rows) - MAX_TABLE_ROWS)
    rows = rows[:MAX_TABLE_ROWS]
    header = [chart.category_label, *(series.label for series in chart.series)]
    figure, axes = new_figure(chart, title, max(280, 170 + 36 * (len(rows) + 1)))
    axes.axis("off")
    cells = [[str(name), *(fmt(value) for value in values)] for name, *values in rows]
    table = axes.table(cellText=cells, colLabels=header, cellLoc="left", colLoc="left",
                       bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    for (row, column), cell in table.get_celld().items():
        cell.set_text_props(fontproperties=font(11), color=INK if row else INK_2)
        cell.visible_edges = "B"
        cell.set_edgecolor(GRID)
        cell.set_linewidth(1)
        cell.set_facecolor(HEADER if row == 0 else SURFACE)
        if column > 0:
            cell.get_text().set_horizontalalignment("right")
            cell.PAD = 0.03
    if hidden:
        axes.set_xlabel(f"另有 {hidden} 行未显示", fontproperties=font(10), color=MUTED)
        axes.xaxis.set_visible(True)
    return figure


def render(chart: ChartData, chart_type: str, title: str) -> bytes:
    """PNG bytes, or ChartError explaining why this data cannot become this chart."""
    if chart_type not in CHART_TYPES:
        raise ChartError(f"不支持的图表类型 {chart_type}")
    if not chart.categories:
        raise ChartError("没有可绘制的数据")
    if chart_type == "table":
        figure = draw_table(chart, title)
    else:
        if chart.table_only:
            raise ChartError("这些指标单位不同，只能画成表格（chart_type=table）")
        plotted, skipped = chart.plotted()
        if len(plotted) > len(PALETTE):
            raise ChartError("数据系列超过 8 个，请减少指标或改用表格")
        if chart_type == "pie" and len(plotted) != 1:
            raise ChartError("饼图只能展示一个指标，请只查询一个指标或改用柱状图")
        figure, axes = new_figure(chart, title)
        {"line": draw_line, "bar": draw_bar, "pie": draw_pie}[chart_type](axes, chart, plotted)
        if skipped:
            figure.supxlabel("单位不同未画出：" + "、".join(series.label for series in skipped),
                             x=0.01, ha="left", fontproperties=font(10), color=MUTED)
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=DPI, facecolor=SURFACE)
    return buffer.getvalue()
