"""Overall Picture tab of the Opinions section: every opinion on one price scale and why we differ (SPEC AC55.4)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import COLORS, VIZ_SETTINGS
from StockAnalysisSystem.src.models import implied
from StockAnalysisSystem.src.pages.company_analysis.charts import show_chart, style_figure
from StockAnalysisSystem.src.pages.company_analysis.expectations_panel import price_answers
from StockAnalysisSystem.src.pages.company_analysis.opinions.brokers_panel import load_brokers, price_and_value
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import (
    canonical_sector,
    fmt_pct,
    fmt_price,
    get_statement,
    is_quarterly,
)
from StockAnalysisSystem.src.utils import broker_targets, own_documents
from StockAnalysisSystem.src.utils.financial_data import to_float
from StockAnalysisSystem.src.valuation.accuracy import typical_range

KEY = "op_picture_"
OURS, BROKERS, MINE = "Our model", "Brokers", "Added by me"
#: A smaller distance between the middle target and our value, relative to the price, is not taken apart
SMALL_GAP = 0.05


# ---------------------------------------------------------------------------
# Where we differ
# ---------------------------------------------------------------------------
def cost_of_equity(base: Dict[str, Any]) -> Optional[float]:
    """Cost of equity of our valuation, wherever the sector model keeps it."""
    assumptions = base.get("assumptions") or {}
    for part in (assumptions, assumptions.get("wacc_components") or {}, assumptions.get("cost_of_capital") or {}):
        if (value := to_float(part.get("cost_of_equity"))) is not None:
            return value
    return None


def gap_parts(target: float, fair: float, grown: Optional[float], equity_rate: Optional[float]) -> Dict[str, Optional[float]]:
    """
    The distance between the middle target and our value, taken apart: ``gap``, ``time`` (a target is a price in twelve
    months, a value is a price today) and ``growth`` (the analysts' growth in our model). None: not computed.
    """
    return {"gap": target - fair, "time": target - target / (1 + equity_rate) if equity_rate else None,
            "growth": grown - fair if grown is not None else None}


def share_words(part: float, gap: float) -> str:
    """How much of the gap a part explains, also when it points the other way."""
    share = part / gap
    if share < -0.02:
        return "this would make the gap wider, not smaller"
    if share < 0.02:
        return "this explains almost nothing of the gap"
    if share > 1:
        return "this is more than the whole gap"
    return f"this explains **{share:.0%}** of the gap"


def difference_text(price: float, fair: float, summary: Dict[str, Any], grown: Optional[Dict[str, Any]], rates: List[float],
                    equity_rate: Optional[float], discount_rate: Optional[float]) -> List[str]:
    """Sentences for "Where we differ and why". Every share is computed, nothing is guessed."""
    median = summary["median"]
    parts = gap_parts(median, fair, grown["value"] if grown else None, equity_rate)
    lines = [f"The middle target of {summary['count']} firms is {fmt_price(median)}, {fmt_pct(median / price - 1, signed=True)} "
             f"to the price. Our value is {fmt_price(fair)}, {fmt_pct(fair / price - 1, signed=True)} to the price."]
    if abs(parts["gap"]) < SMALL_GAP * price:
        return lines + ["The two are close to each other, so there is little to explain."]
    lines.append(f"The gap between them is {fmt_price(abs(parts['gap']))} per share.")
    if parts["time"] is not None:
        lines.append(f"**Time.** A target is a price in 12 months, our value is for today. At our cost of equity of "
                     f"{fmt_pct(equity_rate)} the middle target is worth {fmt_price(median - parts['time'])} today: "
                     f"{share_words(parts['time'], parts['gap'])}.")
    if grown:
        def text(values: List[float]) -> str:
            return " and ".join(fmt_pct(v) for v in values)

        years = "this and next fiscal year" if len(rates) > 1 else "this fiscal year"
        lines.append(f"**Growth.** Analysts expect revenue to grow {text(rates)} {years}, our model takes {text(grown['ours'])}. "
                     f"With their growth in these years our value would be {fmt_price(grown['value'])}: "
                     f"{share_words(parts['growth'], parts['gap'])}.")
    elif rates:
        lines.append("**Growth.** Our model of this company does not start from revenue growth (or its cash flow method gives no "
                     "value), so the analysts' growth cannot be put into it.")
    else:
        lines.append("**Growth.** Yahoo Finance has no revenue estimates of analysts for this company.")
    rate = f" Our discount rate is {fmt_pct(discount_rate)}." if discount_rate else ""
    lines.append(f"**The rest** comes from growth in later years, margins, the discount rate and multiples. Brokers do not "
                 f"publish these here, so we do not split it further.{rate}")
    return lines


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------
def picture_figure(price: Optional[float], fair: Optional[float], spread: Optional[Dict[str, float]],
                   targets: pd.DataFrame, median: Optional[float], mine: Sequence[Dict[str, Any]] = ()) -> go.Figure:
    """One price axis: our value with its usual miss, every current target as a point, own entries, the price as a line."""
    fig = go.Figure()
    if spread:
        fig.add_trace(go.Scatter(x=[spread["low"], spread["high"]], y=[OURS, OURS], mode="lines", name="Usual miss of our value",
                                 line={"color": COLORS["primary"], "width": 12}, opacity=0.25,
                                 hovertemplate="%{x:$,.2f}<extra>Usual miss</extra>"))
    if fair:
        fig.add_trace(go.Scatter(x=[fair], y=[OURS], mode="markers+text", name="Our fair value", text=[fmt_price(fair)],
                                 textposition="top center", hovertemplate="Our fair value: %{x:$,.2f}<extra></extra>",
                                 marker={"color": COLORS["primary"], "size": 15, "symbol": "diamond"}))
    if len(targets):
        fig.add_trace(go.Scatter(x=targets["target"], y=[BROKERS] * len(targets), mode="markers", name="Target of one firm",
                                 marker={"color": COLORS["info"], "size": 10, "opacity": 0.5}, text=targets["firm"],
                                 hovertemplate="%{text}: %{x:$,.2f}<extra></extra>"))
    if median:
        fig.add_trace(go.Scatter(x=[median], y=[BROKERS], mode="markers+text", name="Middle target", text=[fmt_price(median)],
                                 textposition="bottom center", hovertemplate="Middle target: %{x:$,.2f}<extra></extra>",
                                 marker={"color": COLORS["warning"], "size": 15, "symbol": "diamond"}))
    if mine:
        fig.add_trace(go.Scatter(x=[m["target"] for m in mine], y=[MINE] * len(mine), mode="markers", name=MINE,
                                 marker={"color": COLORS["secondary"], "size": 13, "symbol": "square"},
                                 text=[f"{m['author']}, {m['date']}" for m in mine],
                                 hovertemplate="%{text}: %{x:$,.2f}<extra></extra>"))
    rows = [MINE, BROKERS, OURS] if mine else [BROKERS, OURS]
    style_figure(fig, height=300 + 60 * bool(mine), hovermode="closest")
    if price:
        fig.add_vline(x=price, line_dash="dash", line_color=VIZ_SETTINGS["text_color"], annotation_text=f"Price {fmt_price(price)}",
                      annotation_position="top")
    fig.update_xaxes(tickprefix="$", rangemode="tozero")
    fig.update_yaxes(categoryorder="array", categoryarray=rows, range=[-0.6, len(rows) - 0.4], automargin=True)
    fig.update_layout(margin={"t": 90})
    return fig


def own_targets(ticker: str, today: Optional[pd.Timestamp] = None) -> List[Dict[str, Any]]:
    """Own entries with a target that is not older than 12 months, like the targets of the brokers."""
    since = f"{(today or pd.Timestamp.now()) - pd.DateOffset(months=12):%Y-%m-%d}"
    return [e for e in own_documents.entries(ticker) if e.get("target") and str(e.get("date")) >= since]


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def render_overall_picture(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any],
                           price_data: pd.DataFrame) -> None:
    """One scale for all opinions and the reasons of the difference."""
    st.subheader("Who thinks what")
    own = price_and_value(ticker, financial_data, company_info, price_data)
    price, fair, base = own["price"], own["fair"], own["base"]
    with st.spinner("Loading broker targets..."):
        data = load_brokers(ticker)
    current = broker_targets.current_targets(data["history"], price, fair)
    fresh = current[~current["stale"].astype(bool)] if len(current) else current
    summary = broker_targets.target_summary(current)
    columns = st.columns(4)
    columns[0].metric("Price", fmt_price(price))
    columns[1].metric("Our fair value", fmt_price(fair), delta=_to_price(fair, price), delta_color="off")
    columns[2].metric("Middle broker target", fmt_price(summary["median"]), delta=_to_price(summary["median"], price),
                      delta_color="off", help="Median of the last target per firm, not older than 12 months.")
    columns[3].metric("Lowest and highest target", f"${summary['low']:,.0f}-{summary['high']:,.0f}" if summary["count"] else "N/A")
    if not (price or fair or summary["count"]):
        st.caption(f"There is neither a price nor an opinion for {ticker}.")
        return
    mine = own_targets(ticker)
    show_chart(picture_figure(price, fair, typical_range(fair, canonical_sector(company_info, financial_data)), fresh,
                              summary["median"], mine), key=f"{KEY}chart")
    if mine:
        st.caption(f"{MINE}: {len(mine)} of your own entries from the last 12 months. They are not part of the middle target.")
    st.caption("Pale bar: half of our past values in this sector missed the price 12 months later by more than that. External "
               "opinions never change our value or rating.")

    st.markdown("**What the price itself expects**")
    st.markdown(expected_growth_text(ticker, financial_data, company_info, _analyst_rates(data["payload"])))

    st.markdown("**Where we differ and why**")
    if not summary["count"]:
        st.caption("No firm has given a target in the last 12 months.")
    elif not (price and fair and fair > 0):
        st.caption("Our model gives no value for this company, so there is nothing to compare.")
    else:
        rates = _analyst_rates(data["payload"])
        assumptions = base.get("assumptions") or {}
        st.markdown("\n".join(f"- {line}" for line in difference_text(
            price, fair, summary, implied.value_with_growth(base, rates), rates, cost_of_equity(base),
            to_float(assumptions.get("discount_rate")))).replace("$", "\\$"))


def expected_growth_text(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any], rates: List[float]) -> str:
    """The assumption the price needs, next to ours and the analysts' (details: Valuation, Expectations)."""
    where = " More under Valuation, Expectations."
    if is_quarterly(get_statement(financial_data, "income_statement").columns):
        return "Choose annual financial statements in the sidebar: this needs full years."
    answers = price_answers(ticker, financial_data, company_info)
    if not answers:
        return "No market price, or no method of this company depends on growth or return."
    first = answers[0]
    if first.problem:
        return first.problem.replace("$", "\\$") + where
    theirs = f" Analysts expect {fmt_pct(rates[0])} this fiscal year." if first.kind == "growth" and rates else ""
    return f"{first.label}: the price needs **{fmt_pct(first.needed)}**, our model takes {fmt_pct(first.base)}.{theirs}{where}"


def _analyst_rates(payload: Dict[str, Any]) -> List[float]:
    """Expected revenue growth of this and next fiscal year, as far as known without a hole."""
    rates: List[float] = []
    for period in ("0y", "+1y"):
        growth = to_float(((payload.get("revenue_estimate") or {}).get(period) or {}).get("growth"))
        if growth is None or growth <= -1:
            break
        rates.append(growth)
    return rates


def _to_price(value: Optional[float], price: Optional[float]) -> Optional[str]:
    return f"{fmt_pct(value / price - 1, signed=True)} to price" if value and price else None
