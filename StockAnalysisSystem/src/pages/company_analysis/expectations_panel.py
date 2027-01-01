"""
Expectations tab of the Valuation section: what the market price implies (SPEC F53).

Most companies: growth, how long it must last, margin. Real estate trusts: price per dollar of FFO and cap rate. Banks and
insurers: return on equity. Regulated utilities: growth of the assets.
"""

from __future__ import annotations

import logging
import math
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import COLORS
from StockAnalysisSystem.src.models import base_rates, implied
from StockAnalysisSystem.src.models.implied import Duration, Implied
from StockAnalysisSystem.src.pages.company_analysis.charts import POSITIVE, show_chart, style_figure
from StockAnalysisSystem.src.pages.company_analysis.filing_panel import edgar_loaded
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import (
    fmt_pct,
    fmt_price,
    fmt_ratio,
    get_statement,
    is_quarterly,
    item_series,
    ratio_series,
)
from StockAnalysisSystem.src.pages.company_analysis.sector_valuation import (
    _fingerprint,
    base_model,
    base_valuation,
)
from StockAnalysisSystem.src.utils import sec_edgar
from StockAnalysisSystem.src.utils.data_loader import DataLoader
from StockAnalysisSystem.src.utils.financial_data import to_float
from StockAnalysisSystem.src.valuation.sector_specific.real_estate import ffo_per_share_history

logger = logging.getLogger("expectations_panel")

KEY = "val_expect_"
PRICE, OURS, PAST, ANALYSTS = "Needed for the price", "Our model", "Company so far", "Analysts"
GROUP_COLORS = {PRICE: COLORS["warning"], OURS: POSITIVE, PAST: COLORS["info"], ANALYSTS: COLORS["secondary"]}
BASE_RATE_NOTE = ("Share of companies: how many US companies with revenue of the same size grew at least that fast over the "
                  "same number of years, from SEC filings. Only companies listed today are counted, so the true share is lower.")


COMPARISON_PACE = "For comparison"
LINE_COLORS = (POSITIVE, COLORS["info"], COLORS["secondary"], COLORS["accent"])


# ---------------------------------------------------------------------------
# Words
# ---------------------------------------------------------------------------
def show_value(answer: Implied, value: Optional[float]) -> str:
    return fmt_ratio(value, 1) if answer.unit == "multiple" else fmt_pct(value)


def share_text(share: float) -> str:
    return "under 1%" if share < 0.01 else f"{share:.0%}"


def size_share(answer: Implied, revenue: Optional[float]) -> Optional[Tuple[int, Dict[str, Any]]]:
    """Years and base rate of the growth the price needs: the longest period with companies of this size."""
    for years in (10, 5):
        if rate := base_rates.lookup(revenue, answer.needed_average.get(years), years):
            return years, rate
    return None


def growth_sentence(answer: Implied, revenue: Optional[float]) -> str:
    """What the price needs, what we assume and how often companies of the size managed it."""
    text = f"The price of {fmt_price(answer.price)} fits revenue growth of **{fmt_pct(answer.needed)}** in the first year"
    average = answer.needed_average.get(10)
    if average is None:
        return text + f". Our model assumes {fmt_pct(answer.base)}."
    text += (f", slowing down later: **{fmt_pct(average)} a year** on average over 10 years. Our model assumes "
             f"{fmt_pct(answer.base)} and {fmt_pct(answer.base_average.get(10))}.")
    if found := size_share(answer, revenue):
        years, rate = found
        size = rate["size"] if rate["size"].startswith("over") else f"of {rate['size']}"
        text += (f" Of companies with revenue {size}, **{share_text(rate['share'])}** grew by "
                 f"{fmt_pct(answer.needed_average[years])} a year or more over {years} years "
                 f"({rate['observations']:,} periods of {rate['companies']} companies, started in "
                 f"{rate['first_start']}-{rate['last_start']}).")
    return text


def simple_sentence(answer: Implied) -> str:
    """The same for a margin, a return on equity, the growth of regulated assets, a price to FFO or a cap rate."""
    what = {"margin": f"At our growth, the price of {fmt_price(answer.price)} fits "
                      f"{'an' if answer.label[0] in 'AEIOU' else 'a'} {answer.label[0].lower()}{answer.label[1:]}",
            "roe": f"The price of {fmt_price(answer.price)} fits a long-run return on equity",
            "rate_base": f"The price of {fmt_price(answer.price)} fits yearly growth of the regulated assets",
            "ffo": f"The price of {fmt_price(answer.price)} fits a price per dollar of FFO",
            "cap_rate": f"The price of {fmt_price(answer.price)} fits a cap rate"}[answer.kind]
    return f"{what} of **{show_value(answer, answer.needed)}**. Our model assumes {show_value(answer, answer.base)}."


def years_word(years: int) -> str:
    return "1 year" if years == 1 else f"{years} years"


def duration_sentence(duration: Duration) -> str:
    """How long our own growth must last for the price."""
    pace = f"Our model lets revenue grow by {fmt_pct(duration.rate)} for {years_word(duration.ours)} and slow down afterwards."
    if duration.needed is None:
        return (f"{pace} Even {implied.MAX_YEARS} years at this pace give at most **{fmt_price(duration.highest)}** per share, "
                f"below the price of {fmt_price(duration.price)}.")
    if duration.needed == duration.ours:
        return f"{pace} The price of {fmt_price(duration.price)} does not need more than that."
    return f"{pace} The price of {fmt_price(duration.price)} needs this pace for **{years_word(duration.needed)}**."


def ffo_sentence(answer: Implied, past: Optional[float]) -> Optional[str]:
    """The same distance said in FFO: how much more of it our multiple needs, and how many years that takes."""
    if not answer.base_value or answer.base_value <= 0:
        return None
    more = answer.price / answer.base_value - 1
    if more <= 0.005:
        return f"At our {show_value(answer, answer.base)} today's FFO already supports the price."
    text = f"At our {show_value(answer, answer.base)} FFO per share would have to be **{fmt_pct(more, 0)} higher** than today."
    if past is not None and past > 0.001:
        text += (f" At the growth of the reported years, {fmt_pct(past)} a year, that takes about "
                 f"{years_word(max(math.ceil(math.log(1 + more) / math.log(1 + past)), 1))}.")
    elif past is not None:
        text += f" In the reported years it did not grow ({fmt_pct(past, signed=True)} a year)."
    return text


# ---------------------------------------------------------------------------
# Rows and chart
# ---------------------------------------------------------------------------
def growth_rows(answer: Implied, revenue: Optional[float], past: Dict[int, Optional[float]],
                analysts: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Growth figures of the chart: ``label, value, group, share``; ``share`` only where the horizon has base rates."""
    rows = []
    for group, averages in ((PRICE, answer.needed_average), (OURS, answer.base_average)):
        rows += [(f"{group}, {years} years", averages[years], group, years) for years in averages]
    rows += [(f"Last {years} years", value, PAST, years) for years, value in past.items()]
    for period, label in (("0y", "Analysts, this fiscal year"), ("+1y", "Analysts, next fiscal year")):
        rows.append((label, to_float((analysts.get(period) or {}).get("growth")), ANALYSTS, None))
    out = []
    for label, value, group, years in rows:
        if value is None:
            continue
        rate = base_rates.lookup(revenue, value, years) if years else None
        out.append({"label": label, "value": value, "group": group, "share": rate["share"] if rate else None})
    return out


def ladder_figure(rows: List[Dict[str, Any]], title: str, axis: str) -> go.Figure:
    """One point per row, first row on top; the share of companies is written next to the point."""
    fig = go.Figure()
    for group, color in GROUP_COLORS.items():
        part = [r for r in rows if r["group"] == group]
        if not part:
            continue
        fig.add_trace(go.Scatter(
            x=[r["value"] for r in part], y=[r["label"] for r in part], mode="markers+text", name=group,
            marker=dict(color=color, size=13), textposition="middle right", cliponaxis=False,
            text=[f"  {r['value']:.1%}" + (f" · {share_text(r['share'])} of companies" if r.get("share") is not None else "")
                  for r in part],
            hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    style_figure(fig, title=title, height=170 + 34 * len(rows), xaxis_title=axis, hovermode=None)
    values = [r["value"] for r in rows]
    low, high = min(values + [0.0]), max(values + [0.0])
    fig.update_xaxes(tickformat=".0%", range=[low - 0.02, high + max(0.45 * (high - low), 0.05)])  # room for the text
    fig.update_yaxes(automargin=True, categoryorder="array", categoryarray=[r["label"] for r in reversed(rows)])
    fig.update_layout(margin=dict(l=10, t=100))
    return fig


def duration_figure(items: List[Duration]) -> go.Figure:
    """Value per share by the number of years growth lasts, one line per pace, and the market price."""
    fig = go.Figure()
    price = items[0].price
    for item, color in zip(items, LINE_COLORS):
        fig.add_trace(go.Scatter(
            x=list(range(item.ours, item.ours + len(item.values))), y=item.values, mode="lines",
            name=f"{fmt_pct(item.rate)} a year ({item.source})", line=dict(color=color, width=2.5),
            hovertemplate="%{x} years: $%{y:,.2f}<extra></extra>"))
    style_figure(fig, title="Value by years of growth", height=430, xaxis_title="Years of growth before it slows down",
                 yaxis_title="Value per share, $")
    top = max(price * 2.0, items[0].values[0] * 1.2)  # fast lines would hide the point where they meet the price
    fig.update_yaxes(range=[0, top], tickprefix="$")
    fig.add_hline(y=price, line=dict(color=COLORS["warning"], dash="dash"),
                  annotation_text=f"Price {fmt_price(price)}", annotation_position="top left")
    return fig


def duration_table(items: List[Duration], revenue: Optional[float]) -> pd.DataFrame:
    rows = []
    for item in items:
        rate = base_rates.lookup(revenue, item.rate, 10)
        rows.append({
            "Growth a year": fmt_pct(item.rate), "Taken from": item.source,
            "Years the price needs": f"More than {implied.MAX_YEARS}" if item.needed is None
            else f"{item.needed} or fewer" if item.needed == item.ours else str(item.needed),
            "Companies, 10 years": share_text(rate["share"]) if rate else "No data"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def price_durations(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any],
                    rates: Dict[str, Optional[float]]) -> List[Duration]:
    signature = (ticker, _fingerprint(financial_data), tuple(rates.items()))
    stored = st.session_state.get(f"{KEY}years") or {}
    if stored.get("signature") != signature:
        base = base_valuation(ticker, financial_data, company_info)
        factory, model, sector, subsector = base_model(ticker, financial_data, company_info)
        items = implied.durations(factory, model, ticker, sector, subsector, financial_data, base, rates)
        stored = {"signature": signature, "items": items}
        st.session_state[f"{KEY}years"] = stored
    return stored["items"]


def price_answers(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> List[Implied]:
    signature = (ticker, _fingerprint(financial_data))
    stored = st.session_state.get(f"{KEY}memo") or {}
    if stored.get("signature") != signature:
        with st.spinner("Searching for the assumptions behind the price..."):
            base = base_valuation(ticker, financial_data, company_info)
            factory, model, sector, subsector = base_model(ticker, financial_data, company_info)
            answers = implied.expectations(factory, model, ticker, sector, subsector, financial_data, base)
        stored = {"signature": signature, "answers": answers,
                  "cost_of_equity": to_float((base.get("assumptions") or {}).get("cost_of_equity"))}
        st.session_state[f"{KEY}memo"] = stored
    return stored["answers"]


def _metrics(answer: Implied) -> None:
    cols = st.columns(4)
    cols[0].metric("Market price", fmt_price(answer.price))
    cols[1].metric("Value by this method", fmt_price(answer.base_value), help=answer.method)
    cols[2].metric("We assume", show_value(answer, answer.base), help=answer.label)
    cols[3].metric("The price needs", show_value(answer, answer.needed) if answer.needed is not None else "Out of range",
                   help=answer.label)


def _outcome(answer: Implied, sentence: Any) -> None:
    if answer.problem:
        st.info(answer.problem.replace("$", "\\$"))
    else:
        st.markdown(sentence().replace("$", "\\$"))
    if answer.note:
        st.caption(answer.note)


def _long_history(ticker: str) -> Optional[pd.Series]:
    """Revenue of eleven fiscal years from SEC filings, once the user asked for them."""
    st.caption("Growth over 5 and 10 years comes from SEC annual reports.")
    if not edgar_loaded(ticker, "expectations"):
        return None
    try:
        history = sec_edgar.get_annual_history(ticker, years=11)
    except Exception as e:  # noqa: BLE001 - the page works without the longer history
        logger.warning(f"SEC history of {ticker} unavailable: {e}")
        return None
    return history.loc["Revenue"] if "Revenue" in history.index else None


def _render_growth(ticker: str, answer: Implied, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> None:
    revenue = implied.latest_revenue(financial_data)
    st.markdown("**Growth**")
    _metrics(answer)
    _outcome(answer, partial(growth_sentence, answer, revenue))
    chart, source = st.container(), st.container()  # the button stands below the chart but decides what it shows
    with source:
        longer = _long_history(ticker)
    past = implied.past_growth(item_series(get_statement(financial_data, "income_statement"), "revenue"), longer)
    analysts = DataLoader().get_company_extras(ticker).get("revenue_estimate") or {}
    rows = growth_rows(answer, revenue, past, analysts)
    with chart:
        if rows:
            show_chart(ladder_figure(rows, "Revenue growth a year", "Growth a year"), key=f"{KEY}growth_chart")
            covered = any(r["share"] is not None for r in rows)
            st.caption(BASE_RATE_NOTE if covered else "Companies with revenue below \\$1 billion are not in the table of "
                                                      "growth by company size.")
    years = next((y for y in (5, 3) if past.get(y) is not None), None)
    _render_duration(ticker, financial_data, company_info, revenue, {
        **({f"Company, last {years} years": past[years]} if years else {}),
        "Analysts, next fiscal year": to_float((analysts.get("+1y") or {}).get("growth")), COMPARISON_PACE: 0.10})


def _render_duration(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any], revenue: Optional[float],
                     rates: Dict[str, Optional[float]]) -> None:
    items = price_durations(ticker, financial_data, company_info, rates)
    if not items:
        return
    st.markdown("**How long growth must last**")
    if items[0].source == "Our model":
        st.markdown(duration_sentence(items[0]).replace("$", "\\$"))
    else:
        st.markdown("Growth in our model is close to its long-run rate or below it, so more years of it add little. Other growth "
                    "rates for comparison:")
    show_chart(duration_figure(items), key=f"{KEY}years_chart")
    st.dataframe(duration_table(items, revenue), hide_index=True, width="stretch")
    st.caption("The growth of the first year is kept for more years; after them it slows down as in our model. The margin does not "
               "change. Growth rates that differ by less than 0.25 points are shown once. Companies, 10 years: how many companies "
               "with revenue of the same size kept at least this pace for 10 years; for 20 or 30 years the share is lower still.")


def _render_real_estate(answer: Implied, financial_data: Dict[str, Any]) -> None:
    st.markdown(f"**{answer.label}**")
    _metrics(answer)
    _outcome(answer, partial(simple_sentence, answer))
    if answer.kind == "cap_rate":
        st.caption("Cap rate: yearly operating income of the buildings divided by their price. A lower rate means that buyers pay "
                   "more for the same rent. It is compared with a typical rate for this kind of property.")
        return
    history = ffo_per_share_history(financial_data)
    past = None
    if len(history) > 1 and history.iloc[0] > 0 and history.iloc[-1] > 0:
        span = (pd.Timestamp(history.index[-1]) - pd.Timestamp(history.index[0])).days / 365.25
        past = float((history.iloc[-1] / history.iloc[0]) ** (1 / span) - 1)
    if sentence := ffo_sentence(answer, past):
        st.markdown(sentence.replace("$", "\\$"))
    if len(history):
        show_chart(ffo_figure(history, answer), key=f"{KEY}ffo_chart")
    st.caption("FFO, funds from operations: profit plus depreciation, without gains from sold buildings and write-downs. It is the "
               "usual measure for real estate, because buildings rarely lose value as fast as the books say. The cash flow model is "
               "not used here for the same reason.")


def ffo_figure(history: pd.Series, answer: Implied) -> go.Figure:
    fig = go.Figure(go.Bar(x=[str(pd.Timestamp(day).year) for day in history.index], y=history.to_list(), name="FFO per share",
                           marker_color=COLORS["info"], text=[fmt_price(v) for v in history], textposition="outside",
                           hovertemplate="%{x}: $%{y:,.2f}<extra></extra>"))
    style_figure(fig, title="FFO per share by fiscal year", height=360, yaxis_title="$ per share", showlegend=False,
                 hovermode=None)
    top = float(history.max())
    if answer.base_value and answer.base_value > 0 and history.iloc[-1] > 0:
        needed = float(history.iloc[-1]) * answer.price / answer.base_value
        top = max(top, needed)
        fig.add_hline(y=needed, line=dict(color=COLORS["warning"], dash="dash"),
                      annotation_text=f"Needed at our multiple {fmt_price(needed)}", annotation_position="top left")
    fig.update_yaxes(range=[min(float(history.min()) * 1.2, 0.0), top * 1.2], tickprefix="$")
    fig.update_xaxes(type="category")
    return fig


def _render_margin(answer: Implied, financial_data: Dict[str, Any]) -> None:
    st.markdown(f"**{answer.label}**")
    _metrics(answer)
    _outcome(answer, partial(simple_sentence, answer))
    income = get_statement(financial_data, "income_statement")
    history = ratio_series(item_series(income, "operating_income"), item_series(income, "revenue")).dropna()
    if not history.empty:
        st.caption(f"For comparison: the operating margin of the company, before tax, was {fmt_pct(history.min())} to "
                   f"{fmt_pct(history.max())} in the last {len(history)} fiscal years.")


def _render_roe(answer: Implied, financial_data: Dict[str, Any], cost_of_equity: Optional[float]) -> None:
    st.markdown(f"**{answer.label}**")
    _metrics(answer)
    _outcome(answer, partial(simple_sentence, answer))
    equity = item_series(get_statement(financial_data, "balance_sheet"), "common_equity")
    income = item_series(get_statement(financial_data, "income_statement"), "net_income_common")
    past = ratio_series(income, equity).dropna().iloc[::-1]
    rows = [{"label": label, "value": value, "group": group} for label, value, group in (
        (PRICE, answer.needed, PRICE), (OURS, answer.base, OURS),
        *((f"Fiscal year {pd.Timestamp(day).year}", float(value), PAST) for day, value in past.items())) if value is not None]
    if rows:
        show_chart(ladder_figure(rows, "Return on equity", "Return on equity"), key=f"{KEY}roe_chart")
    if cost_of_equity:
        st.caption(f"The cost of equity in our model is {fmt_pct(cost_of_equity)}. A company that earns exactly this return "
                   "is worth its book value. Past years: net income over equity at the year end.")


def _render_rate_base(answer: Implied, financial_data: Dict[str, Any]) -> None:
    st.markdown(f"**{answer.label}**")
    _metrics(answer)
    _outcome(answer, partial(simple_sentence, answer))
    past = implied.past_growth(item_series(get_statement(financial_data, "balance_sheet"), "net_ppe"))
    rows = [{"label": label, "value": value, "group": group} for label, value, group in (
        (PRICE, answer.needed, PRICE), (OURS, answer.base, OURS),
        *((f"Last {years} years", value, PAST) for years, value in past.items())) if value is not None]
    if rows:
        show_chart(ladder_figure(rows, "Growth of the regulated assets a year", "Growth a year"), key=f"{KEY}base_chart")
    st.caption("The regulator sets the return, so growth of the assets drives the value. Past years: net property, plant and "
               "equipment. It is not compared with the revenue growth of other companies.")


def render_expectations(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> None:
    """Growth, margin or return at which our model gives exactly the market price."""
    st.subheader("What the price expects")
    st.markdown("One assumption is changed until the model gives exactly the market price. All others stay as in our valuation. "
                "The question is whether you believe the result; the fair value does not change.")
    if is_quarterly(get_statement(financial_data, "income_statement").columns):
        st.info("Choose annual financial statements in the sidebar: this page needs full years.")
        return
    answers = price_answers(ticker, financial_data, company_info)
    if not answers:
        st.info("No market price, or no method of this company depends on growth, margin or return on equity.")
        return
    for answer in answers:
        if answer.kind == "growth":
            _render_growth(ticker, answer, financial_data, company_info)
        elif answer.kind == "margin":
            _render_margin(answer, financial_data)
        elif answer.kind in ("ffo", "cap_rate"):
            _render_real_estate(answer, financial_data)
        elif answer.kind == "roe":
            _render_roe(answer, financial_data, st.session_state[f"{KEY}memo"].get("cost_of_equity"))
        else:
            _render_rate_base(answer, financial_data)
