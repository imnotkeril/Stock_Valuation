"""Charts of the dossier and the notes: bars of several lines, horizontal bars and a ruler of prices (SPEC F70).

Each kind is drawn twice from the same data: as a PNG for PDF and PowerPoint and as a Plotly figure for HTML.
"""

from __future__ import annotations

import io
import logging
from typing import Any, Callable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from StockAnalysisSystem.src.utils.export import _CHART_COLORS, sanitize_pdf_text
from StockAnalysisSystem.src.utils.financial_data import to_float

logger = logging.getLogger(__name__)

GOOD, BAD, LINE = "#2ca02c", "#d62728", "#333333"
WIDTH = 8.0


def number_text(value: float, percent: bool, prefix: str) -> str:
    """Figure next to a bar or a point."""
    if percent:
        return f"{value:.1%}" if abs(value) < 0.1 else f"{value:.0%}"
    sign = "-" if value < 0 else ""
    if not prefix and value == int(value):
        return f"{value:,.0f}"
    return f"{sign}{prefix}{abs(value):,.{0 if abs(value) >= 1000 else 1 if abs(value) >= 100 else 2}f}"


def _numbers(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna(how="all")


def _drawn(draw: Callable[[Any], bool], height: float) -> Optional[bytes]:
    """PNG of what ``draw`` put on the axes; None when it drew nothing or failed."""
    try:
        figure = Figure(figsize=(WIDTH, height), dpi=120)
        FigureCanvasAgg(figure)
        axes = figure.add_subplot(111)
        if not draw(axes):
            return None
        axes.tick_params(labelsize=8)
        axes.set_axisbelow(True)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
        out = io.BytesIO()
        figure.savefig(out, format="png", bbox_inches="tight")
        return out.getvalue()
    except Exception as exc:  # noqa: BLE001 - a chart must never break the document
        logger.warning("Report chart rendering failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Bars: labels below, one colour per column, some columns as lines
# ---------------------------------------------------------------------------
def bars_png(data: pd.DataFrame, title: str, ylabel: str, percent: bool, stacked: bool, lines: Sequence[str],
             marks: Mapping[str, float], log: bool = False) -> Optional[bytes]:
    data = _numbers(data)
    if data.empty:
        return None

    def draw(axes: Any) -> bool:
        place, bars = np.arange(len(data)), [c for c in data if c not in lines]
        sizes = [len(str(label)) for label in data.index]  # about 95 letters fit below the picture
        crowded = len(data) > 10 or any((a + b) / 2 + 1 > 95 / len(data) for a, b in zip(sizes, sizes[1:]))
        width = 0.8 if stacked or len(bars) < 2 else 0.8 / len(bars)
        above, below = np.zeros(len(data)), np.zeros(len(data))
        for i, name in enumerate(bars):
            values, color = data[name].fillna(0).to_numpy(float), _CHART_COLORS[i % len(_CHART_COLORS)]
            label = sanitize_pdf_text(name)
            if stacked:
                start = np.where(values >= 0, above, below)
                axes.bar(place, values, width, bottom=start, color=color, label=label)
                above, below = above + np.clip(values, 0, None), below + np.clip(values, None, 0)
            else:
                axes.bar(place - 0.4 + width * (i + 0.5), values, width, color=color, label=label)
                if len(bars) == 1 and len(data) <= 12:
                    for x, value in zip(place, data[name]):
                        if pd.notna(value):
                            axes.annotate(number_text(value, percent, ""), (x, value), ha="center", fontsize=7.5,
                                          va="bottom" if value >= 0 else "top", xytext=(0, 2 if value >= 0 else -2), textcoords="offset points")
        for i, name in enumerate(lines):
            if name in data:
                axes.plot(place, data[name].to_numpy(float), color=LINE if i == 0 else _CHART_COLORS[4 + i], marker="o", markersize=3.5,
                          linewidth=1.6, label=sanitize_pdf_text(name))
        for name, value in marks.items():
            axes.axhline(value, color=LINE, linewidth=1.2, linestyle="--", label=sanitize_pdf_text(name))
        if log:
            axes.set_yscale("log")
            axes.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
            axes.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if f"{v:.0e}"[0] in "25" else ""))
            axes.tick_params(which="minor", labelsize=8)
        else:
            axes.axhline(0, color="#555555", linewidth=0.8)
        axes.set_xticks(place, [sanitize_pdf_text(label) for label in data.index], rotation=45 if crowded else 0)
        axes.set_title(sanitize_pdf_text(title), fontsize=11)
        axes.set_ylabel(sanitize_pdf_text(ylabel), fontsize=9)
        axes.grid(axis="y", alpha=0.3)
        axes.margins(y=0.12)
        if percent:
            axes.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
        if len(data.columns) + len(marks) > 1:
            axes.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.34 if crowded and len(data) <= 10 else -0.2 if crowded else -0.12), ncols=3, frameon=False)
        return True

    return _drawn(draw, 3.5)


def bars_figure(data: pd.DataFrame, ylabel: str, percent: bool, stacked: bool, lines: Sequence[str], marks: Mapping[str, float],
                log: bool = False) -> Any:
    import plotly.graph_objects as go

    fig, data = go.Figure(), _numbers(data)
    shape = "%{y:.1%}" if percent else "%{y:,.2f}"
    labels = [str(label) for label in data.index]
    for i, name in enumerate(c for c in data if c not in lines):
        fig.add_bar(x=labels, y=data[name], name=str(name), marker_color=_CHART_COLORS[i % len(_CHART_COLORS)],
                    hovertemplate=f"{name}: {shape}<extra></extra>")
    for i, name in enumerate(c for c in lines if c in data):
        fig.add_scatter(x=labels, y=data[name], name=str(name), mode="lines+markers", hovertemplate=f"{name}: {shape}<extra></extra>",
                        line={"color": LINE if i == 0 else _CHART_COLORS[4 + i], "width": 2})
    for name, value in marks.items():
        fig.add_hline(y=value, line_dash="dash", line_color=LINE, annotation_text=name, annotation_position="top left")
    fig.update_layout(barmode="relative" if stacked else "group")
    fig.update_xaxes(type="category")
    fig.update_yaxes(title=ylabel, tickformat=".0%" if percent else None, type="log" if log else None)
    return fig


# ---------------------------------------------------------------------------
# Horizontal bars with vertical marks
# ---------------------------------------------------------------------------
def rows_png(data: Mapping[str, Any], title: str, xlabel: str, percent: bool, prefix: str, marks: Mapping[str, float]) -> Optional[bytes]:
    rows = [(str(k), v) for k, raw in data.items() if (v := to_float(raw)) is not None]
    if not rows:
        return None

    def draw(axes: Any) -> bool:
        labels = [sanitize_pdf_text(name) for name, _ in rows]
        place, values = np.arange(len(rows)), [value for _, value in rows]
        axes.barh(place, values, color=[_CHART_COLORS[0] if v >= 0 else BAD for v in values], height=0.62)
        axes.set_yticks(place, labels)
        axes.invert_yaxis()
        for y, value in zip(place, values):
            axes.annotate(number_text(value, percent, prefix), (value, y), va="center", ha="left" if value >= 0 else "right", fontsize=8,
                          xytext=(4 if value >= 0 else -4, 0), textcoords="offset points")
        for i, (name, value) in enumerate(marks.items()):
            axes.axvline(value, color=LINE if i == 0 else GOOD, linewidth=1.4, linestyle="--" if i == 0 else "-",
                         label=sanitize_pdf_text(f"{name} {number_text(value, percent, prefix)}"))
        if marks:
            axes.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14 if len(rows) > 3 else -0.25), ncols=3, frameon=False)
        axes.axvline(0, color="#555555", linewidth=0.8)
        axes.set_title(sanitize_pdf_text(title), fontsize=11)
        axes.set_xlabel(sanitize_pdf_text(xlabel), fontsize=9)
        axes.grid(axis="x", alpha=0.3)
        axes.margins(x=0.14)
        if percent:
            axes.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
        return True

    return _drawn(draw, 1.1 + 0.36 * len(rows))


def rows_figure(data: Mapping[str, Any], xlabel: str, percent: bool, prefix: str, marks: Mapping[str, float]) -> Any:
    import plotly.graph_objects as go

    rows = [(str(k), v) for k, raw in data.items() if (v := to_float(raw)) is not None]
    fig = go.Figure()
    if rows:
        fig.add_bar(y=[name for name, _ in rows], x=[value for _, value in rows], orientation="h", showlegend=False, textposition="auto",
                    marker_color=[_CHART_COLORS[0] if v >= 0 else BAD for _, v in rows], text=[number_text(v, percent, prefix) for _, v in rows],
                    hovertemplate="%{y}: %{text}<extra></extra>")
    for i, (name, value) in enumerate(marks.items()):
        fig.add_vline(x=value, line_dash="dash" if i == 0 else "solid", line_color=LINE if i == 0 else GOOD,
                      annotation_text=f"{name} {number_text(value, percent, prefix)}", annotation_position="top" if i == 0 else "bottom")
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig.update_xaxes(title=xlabel, tickformat=".0%" if percent else None, tickprefix=prefix)
    return fig


# ---------------------------------------------------------------------------
# Ruler: values of several sources on one scale of prices
# ---------------------------------------------------------------------------
def ruler_png(rows: List[Mapping[str, Any]], title: str, marks: Mapping[str, float]) -> Optional[bytes]:
    """``rows``: ``{"row", "low", "high", "points": {name: value}}``, the first one on top."""
    if not rows:
        return None

    def draw(axes: Any) -> bool:
        for y, row in enumerate(rows):
            if row.get("low") is not None and row.get("high") is not None:
                axes.plot([row["low"], row["high"]], [y, y], color=_CHART_COLORS[y % 2], linewidth=11, alpha=0.25, solid_capstyle="butt")
            several = len(row.get("points") or {}) > 1
            for i, (name, value) in enumerate((row.get("points") or {}).items()):
                axes.plot([value], [y], marker="D", markersize=7, color=_CHART_COLORS[y % 2] if not several else _CHART_COLORS[(2, 0, 1)[i % 3]])
                text = f"{name} ${value:,.2f}" if several else f"${value:,.2f}"
                axes.annotate(text, (value, y), ha="center", fontsize=8, xytext=(0, 9 if i % 2 == 0 else -16), textcoords="offset points")
        for name, value in marks.items():
            axes.axvline(value, color=LINE, linewidth=1.2, linestyle="--")
            axes.annotate(sanitize_pdf_text(f"{name} ${value:,.2f}"), (value, -0.62), ha="center", va="bottom", fontsize=8.5, color=LINE,
                          annotation_clip=False)
        axes.set_yticks(range(len(rows)), [sanitize_pdf_text(row["row"]) for row in rows])
        axes.set_ylim(len(rows) - 0.4, -0.6)
        axes.set_xlim(left=0)
        axes.margins(x=0.08)
        axes.set_title(sanitize_pdf_text(title), fontsize=11, pad=16)
        axes.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
        axes.grid(axis="x", alpha=0.3)
        return True

    return _drawn(draw, 1.1 + 0.6 * len(rows))


def ruler_figure(rows: List[Mapping[str, Any]], marks: Mapping[str, float]) -> Any:
    import plotly.graph_objects as go

    fig = go.Figure()
    for y, row in enumerate(rows):
        color = _CHART_COLORS[y % 2]
        if row.get("low") is not None and row.get("high") is not None:
            fig.add_scatter(x=[row["low"], row["high"]], y=[row["row"]] * 2, mode="lines", line={"color": color, "width": 14}, opacity=0.25,
                            showlegend=False, hovertemplate="%{x:$,.2f}<extra></extra>")
        for name, value in (row.get("points") or {}).items():
            fig.add_scatter(x=[value], y=[row["row"]], mode="markers+text", text=[f"{name} ${value:,.2f}"], textposition="top center",
                            marker={"color": color, "size": 12, "symbol": "diamond"}, showlegend=False, hovertemplate="%{text}<extra></extra>")
    for name, value in marks.items():
        fig.add_vline(x=value, line_dash="dash", line_color=LINE, annotation_text=f"{name} ${value:,.2f}", annotation_position="top")
    fig.update_xaxes(tickprefix="$", rangemode="tozero")
    fig.update_yaxes(categoryorder="array", categoryarray=[row["row"] for row in reversed(rows)], automargin=True)
    return fig


# ---------------------------------------------------------------------------
# Points: two figures of many companies
# ---------------------------------------------------------------------------
def _points(data: Mapping[str, Any]) -> pd.DataFrame:
    """Companies with both figures that lie inside the picture; ``data["ranges"]`` are its edges."""
    points = data["points"].dropna(subset=["x", "y"])
    (left, right), (low, high) = data["ranges"]
    return points[points["x"].between(left, right) & points["y"].between(low, high)]


def points_png(data: Mapping[str, Any], title: str) -> Optional[bytes]:
    """``data``: ``points`` with x, y and label (empty for an unnamed one), ``names``, ``percent``, ``middle`` and ``ranges`` of both axes."""
    points = _points(data)
    if points.empty:
        return None

    def draw(axes: Any) -> bool:
        named = points[points["label"] != ""]
        axes.scatter(points["x"], points["y"], s=16, color=_CHART_COLORS[0], alpha=0.45, linewidths=0)
        axes.scatter(named["x"], named["y"], s=30, color=_CHART_COLORS[4])
        for row in named.itertuples():
            axes.annotate(sanitize_pdf_text(row.label), (row.x, row.y), fontsize=7.5, xytext=(4, 3), textcoords="offset points")
        axes.axvline(data["middle"][0], color="#777777", linewidth=1, linestyle=":")
        axes.axhline(data["middle"][1], color="#777777", linewidth=1, linestyle=":")
        for axis, setter, name, percent, edges in zip((axes.xaxis, axes.yaxis), (axes.set_xlim, axes.set_ylim), data["names"], data["percent"], data["ranges"]):
            setter(*edges)
            axis.set_label_text(sanitize_pdf_text(name), fontsize=9)
            if percent:
                axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
        axes.set_title(sanitize_pdf_text(title), fontsize=11)
        axes.grid(alpha=0.25)
        return True

    return _drawn(draw, 4.2)


def points_figure(data: Mapping[str, Any]) -> Any:
    import plotly.graph_objects as go

    fig, points = go.Figure(), _points(data)
    if points.empty:
        return fig
    shapes = [".1%" if percent else ".2f" for percent in data["percent"]]
    for rows, color, size in ((points[points["label"] == ""], _CHART_COLORS[0], 7), (points[points["label"] != ""], _CHART_COLORS[4], 10)):
        fig.add_scatter(x=rows["x"], y=rows["y"], mode="markers+text", text=rows["label"], textposition="top center", customdata=rows["name"],
                        marker={"color": color, "size": size, "opacity": 0.7}, showlegend=False,
                        hovertemplate=f"%{{customdata}}<br>{data['names'][0]}: %{{x:{shapes[0]}}}<br>{data['names'][1]}: %{{y:{shapes[1]}}}<extra></extra>")
    fig.add_vline(x=data["middle"][0], line_dash="dot", line_color="#777777")
    fig.add_hline(y=data["middle"][1], line_dash="dot", line_color="#777777")
    for update, name, percent, edges in zip((fig.update_xaxes, fig.update_yaxes), data["names"], data["percent"], data["ranges"]):
        update(title=name, range=list(edges), tickformat=".0%" if percent else None, zeroline=False)
    return fig
