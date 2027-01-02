"""Tab Where the Money Goes of the Management section: ten years of cash, buybacks, new shares and acquisitions (SPEC F61)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import COLORS, VIZ_SETTINGS
from StockAnalysisSystem.src.models import capital_allocation as ca
from StockAnalysisSystem.src.models.red_flags import company_kinds
from StockAnalysisSystem.src.models.returns_on_capital import is_lender
from StockAnalysisSystem.src.pages.company_analysis.charts import NEGATIVE, POSITIVE, show_chart, style_figure
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import (
    close_series,
    fmt_money,
    fmt_pct,
    fmt_price,
    latest_close,
    plain_text,
)
from StockAnalysisSystem.src.utils import point_in_time as pit
from StockAnalysisSystem.src.utils import report_facts
from StockAnalysisSystem.src.utils.data_loader import DataLoader

KEY = "sh_money_"
NONE = "No data"
#: The uses that say what management chose to do; colours stay with the use
CHOICES = {"capex": COLORS["info"], "acquisitions": COLORS["secondary"], "buybacks": COLORS["primary"], "dividends": COLORS["warning"]}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def company_money(ticker: str) -> Dict[str, pd.DataFrame]:
    """Tables of the tab, counted once per company and session."""
    stored = st.session_state.get(f"{KEY}memo") or {}
    if stored.get("ticker") != ticker:
        facts = ca.AnnualFacts(report_facts.get_facts(ticker))
        flows, loader = ca.flows_by_year(facts), DataLoader()
        buybacks = goodwill = pd.DataFrame()
        if not flows.empty:
            start = flows.index[0] - pd.DateOffset(months=13)
            close = close_series(loader.get_historical_prices(ticker, start.strftime("%Y-%m-%d")))
            splits = pit.split_series(loader.get_company_extras(ticker).get("splits"))
            buybacks = ca.buybacks_by_year(facts, list(flows.index), close, splits)
            goodwill = ca.goodwill_by_year(facts, list(flows.index))
        stored = {"ticker": ticker, "flows": flows, "buybacks": buybacks, "goodwill": goodwill}
        st.session_state[f"{KEY}memo"] = stored
    return stored


def _money(value: Any) -> str:
    return NONE if value is None or pd.isna(value) else fmt_money(value)


def _year(end: pd.Timestamp) -> str:
    return f"{end:%b %Y}"


def _by_year(rows: Dict[str, List[str]], index: pd.Index) -> pd.DataFrame:
    """Years as columns, newest first."""
    return pd.DataFrame(rows, index=[_year(end) for end in index]).iloc[::-1].T


# ---------------------------------------------------------------------------
# Sources and uses
# ---------------------------------------------------------------------------
def totals_chart(flows: pd.DataFrame) -> go.Figure:
    """Sum of all years: money in to the right, money out to the left, the largest on top."""
    total = ca.totals(flows) / 1e9
    total = total[total.abs() > 0.005].sort_values()
    fig = go.Figure(go.Bar(
        x=total, y=[ca.NAMES[k] for k in total.index], orientation="h", marker_color=[POSITIVE if v > 0 else NEGATIVE for v in total],
        text=[f"{'+' if v > 0 else '-'}${abs(v):,.1f}B" for v in total], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: $%{x:,.2f}B<extra></extra>"))
    style_figure(fig, title=f"{len(flows)} fiscal years together: money in and out", height=90 + 34 * len(total), showlegend=False,
                 xaxis_title="USD billions")
    room = float(total.abs().max()) * 0.2
    fig.update_xaxes(range=[min(float(total.min()), 0) - room, max(float(total.max()), 0) + room])
    fig.update_yaxes(automargin=True)
    return fig


def choices_chart(flows: pd.DataFrame) -> go.Figure:
    """What was spent by year against the cash the business brought in."""
    labels, fig = [_year(end) for end in flows.index], go.Figure()
    for key, color in CHOICES.items():
        if flows[key].notna().any():
            fig.add_trace(go.Bar(x=labels, y=-flows[key] / 1e9, name=ca.NAMES[key], marker_color=color,
                                 hovertemplate=ca.NAMES[key] + ": $%{y:,.2f}B<extra></extra>"))
    fig.add_trace(go.Scatter(x=labels, y=flows["operating"] / 1e9, name=ca.NAMES["operating"], mode="lines+markers",
                             line={"color": VIZ_SETTINGS["text_color"], "width": 2},
                             hovertemplate=ca.NAMES["operating"] + ": $%{y:,.2f}B<extra></extra>"))
    style_figure(fig, title="Main uses against the cash from the business", height=400, yaxis_title="USD billions")
    fig.update_layout(barmode="relative")
    fig.update_xaxes(type="category")
    return fig


def flows_table(flows: pd.DataFrame) -> pd.DataFrame:
    rows = {ca.NAMES[key]: [_money(v) for v in flows[key]] for key in ca.FLOW_KEYS if flows[key].notna().any()}
    rows["Change of cash"] = [_money(v) for v in flows["change"]]
    return _by_year(rows, flows.index)


def spending_text(flows: pd.DataFrame) -> Optional[str]:
    """How much of the cash from the business each main use took."""
    earned = flows["operating"].sum()
    if earned <= 0:
        return f"Over {len(flows)} fiscal years the business itself used {fmt_money(-earned)} of cash."
    parts = [f"{ca.NAMES[k].lower()} {-flows[k].sum() / earned:.0%}" for k in CHOICES if flows[k].notna().any()]
    return f"Over {len(flows)} fiscal years the business brought in {fmt_money(earned)} of cash." + (f" Of this: {', '.join(parts)}." if parts else "")


def _render_flows(flows: pd.DataFrame, lender: bool) -> None:
    st.markdown(f"**{plain_text(spending_text(flows) or '')}**")
    if lender:
        st.caption("For a bank or an insurer the cash from the business says little: loans, deposits and securities move much more "
                   "money and stand in the lines for other investments and other financing.")
    show_chart(totals_chart(flows), key=f"{KEY}totals")
    if not lender:
        show_chart(choices_chart(flows), key=f"{KEY}choices")
    with st.expander("Every year and every line"):
        st.dataframe(flows_table(flows), width="stretch", key=f"{KEY}flows")
        st.caption("The lines of a year add up to its change of cash. “No data”: the report does not name the amount, so it is part "
                   "of the line for other investments or other financing.")


# ---------------------------------------------------------------------------
# Buybacks and new shares
# ---------------------------------------------------------------------------
def buyback_chart(table: pd.DataFrame, price: Optional[float]) -> go.Figure:
    """Average price paid against the average price of the year and the price of today."""
    known = table.dropna(subset=["average"])
    labels = [_year(end) for end in known.index]
    fig = go.Figure()
    for column, name, color in (("average", "Price the company paid", COLORS["primary"]), ("market", "Average price of the year", COLORS["info"])):
        fig.add_trace(go.Bar(x=labels, y=known[column], name=name, marker_color=color, hovertemplate=name + ": $%{y:,.2f}<extra></extra>"))
    if price:
        fig.add_hline(y=price, line_dash="dash", line_color=VIZ_SETTINGS["text_color"], annotation_text=f"Today {fmt_price(price)}",
                      annotation_position="top left")
    style_figure(fig, title="Average price of buybacks by fiscal year", height=360, yaxis_title="USD per share, today's shares")
    fig.update_xaxes(type="category")
    return fig


def buyback_text(found: ca.BuybackSummary, price: Optional[float]) -> str:
    years = f"{found.years} fiscal year{'s' if found.years > 1 else ''}"
    text = f"In {years} {fmt_money(found.paid)} bought {found.shares / 1e6:,.0f} million shares at {fmt_price(found.average)} on average."
    if found.market:
        gap = found.average / found.market - 1
        text += (" That is the average market price of those years." if abs(gap) < 0.005 else
                 f" That is {abs(gap):.1%} {'more' if gap > 0 else 'less'} than at the average market prices of those years.")
    if price:
        text += f" Today's price is {fmt_price(price)}."
    return text


def dilution_text(table: pd.DataFrame) -> Optional[str]:
    """How many of the bought shares only made up for new ones."""
    known = table.dropna(subset=["issued"])
    if known.empty:
        return None
    bought, issued = known["shares"].sum(), known["issued"].sum()
    if issued <= 0:
        return None
    return (f"In the same years {issued / 1e6:,.0f} million new shares came in, mostly for the staff or to pay for acquisitions: "
            + (f"{issued / bought:.0%} of the buybacks only made up for them." if issued < bought else "more than were bought back."))


def _count(value: Any) -> str:
    return NONE if pd.isna(value) else f"{value / 1e6:,.1f}M"


def buyback_table(table: pd.DataFrame, price: Optional[float]) -> pd.DataFrame:
    def cost(value: Any) -> str:
        return NONE if pd.isna(value) else fmt_price(value)

    rows = {"Spent on buybacks": [_money(v) for v in table["paid"]], "Shares bought": [_count(v) for v in table["shares"]],
            "Average price paid": [cost(v) for v in table["average"]], "Average price of the year": [cost(v) for v in table["market"]]}
    if price:
        rows["Today's price to the price paid"] = [NONE if pd.isna(v) else fmt_pct(price / v - 1, signed=True) for v in table["average"]]
    rows.update({"New shares": [_count(v) for v in table["issued"]], "Shares at the end of the year": [_count(v) for v in table["end_shares"]],
                 "Staff paid in shares": [_money(v) for v in table["staff_stock"]]})
    return _by_year(rows, table.index)


def _render_buybacks(table: pd.DataFrame, price: Optional[float]) -> None:
    st.subheader("Buybacks and new shares")
    found = ca.summarize_buybacks(table)
    if found:
        st.markdown(f"**{plain_text(buyback_text(found, price))}**")
        if text := dilution_text(table):
            st.markdown(plain_text(text))
        show_chart(buyback_chart(table, price), key=f"{KEY}buybacks")
    else:
        reasons = table["problem"].dropna()
        st.info(f"{NONE} on the price of buybacks: {reasons.iloc[-1] if len(reasons) else 'no annual report'}.")
    st.dataframe(buyback_table(table, price), width="stretch", key=f"{KEY}shares")
    gaps = [f"{_year(end)}: {why}" for end, why in table["problem"].dropna().items()]
    if gaps and found:
        st.caption("Years without a price. " + "; ".join(gaps) + ".")
    st.caption("Price paid = cash spent / shares bought, both from the annual report of the same year; payment and purchase can fall into two "
               "years, so it is close, not exact. Shares and prices are on today's split basis, prices without dividends. New shares = shares "
               "at the end less shares at the start plus shares bought.")


# ---------------------------------------------------------------------------
# Acquisitions
# ---------------------------------------------------------------------------
def acquisitions_text(table: pd.DataFrame) -> str:
    spent, written = table["acquisitions"].sum(min_count=1), table["impairment"].sum(min_count=1)
    first = ("The annual reports name no payments for companies bought." if pd.isna(spent) or not spent else
             f"{fmt_money(spent)} went to buying companies in {len(table)} fiscal years.")
    share = table["share"].dropna()
    now = len(share) and share.index[-1] == table.index[-1]
    second = (f" Goodwill, the price paid above the net assets of the companies bought, {'is' if now else 'was'} {share.iloc[-1]:.0%} of all "
              f"assets in {_year(share.index[-1])}{'' if now else '; later reports do not name it'}." if len(share) else
              " The reports show no goodwill on a line of its own.")
    third = (f" {fmt_money(written)} of goodwill was written off: some purchases turned out to be worth less than was paid."
             if not pd.isna(written) and written > 0 else "")
    return first + second + third


def _render_acquisitions(table: pd.DataFrame) -> None:
    st.subheader("Companies bought")
    st.markdown(plain_text(acquisitions_text(table)))
    if table.notna().any().any():
        rows = {"Paid for companies": [_money(v) for v in table["acquisitions"]], "Goodwill": [_money(v) for v in table["goodwill"]],
                "Goodwill to assets": [NONE if pd.isna(v) else fmt_pct(v) for v in table["share"]],
                "Goodwill written off": [_money(v) for v in table["impairment"]]}
        st.dataframe(_by_year(rows, table.index), width="stretch", key=f"{KEY}goodwill")
    st.caption("Paid in cash only; companies paid for with own shares are not in it. What new capital brought in: Financials > Returns on Capital.")


# ---------------------------------------------------------------------------
# Tab
# ---------------------------------------------------------------------------
def render_capital_allocation(ticker: str, company_info: Dict[str, Any], price_data: pd.DataFrame) -> None:
    """Where the money of the company goes. Context only, nothing is scored."""
    st.subheader("Where the money goes")
    with st.spinner("Reading the annual reports..."):
        found = company_money(ticker)
    if found["flows"].empty:
        st.info(f"{NONE}: this needs annual reports filed with SEC with a full cash flow statement in US dollars.")
        return
    info = company_info or {}
    _render_flows(found["flows"], is_lender(company_kinds(info.get("sector"), info.get("industry"))))
    _render_buybacks(found["buybacks"], latest_close(price_data))
    _render_acquisitions(found["goodwill"])
    st.caption(f"Source: annual reports filed with SEC, the newest figures for each year, last fiscal year to "
               f"{found['flows'].index[-1]:%b %d, %Y}; prices from Yahoo Finance. Not scored; for research and education only, not investment advice.")
