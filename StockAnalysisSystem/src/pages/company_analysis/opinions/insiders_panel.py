"""Insiders and Funds tab of the Opinions section: trades of directors, short interest, largest funds (SPEC F56)."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import COLORS, VIZ_SETTINGS
from StockAnalysisSystem.src.pages.company_analysis.charts import show_chart, style_figure
from StockAnalysisSystem.src.pages.company_analysis.filing_panel import edgar_loaded
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import fmt_money, fmt_pct
from StockAnalysisSystem.src.utils import insider, ownership, sec_edgar
from StockAnalysisSystem.src.utils.data_loader import DataLoader

KEY = "op_insiders_"
#: Name on the chart -> code, under a plan, colour, symbol
MARKS = {
    "Purchase with own money": ("P", None, COLORS["primary"], "triangle-up"),
    "Sale by own decision": ("S", False, COLORS["accent"], "triangle-down"),
    "Sale under a plan": ("S", True, COLORS["secondary"], "circle-open"),
}
VIEWS = ("Purchases and sales on the market", "Everything, also grants and taxes")


def render_insiders(ticker: str) -> None:
    """Trades of directors, then what Yahoo knows about funds and short positions."""
    st.subheader("Trades of directors and officers")
    if edgar_loaded(ticker, "insiders"):
        _render_trades(ticker)
    payload = DataLoader().get_ownership(ticker)
    _render_short(ticker, payload)
    _render_holders(ticker, payload)


# ---------------------------------------------------------------------------
# Trades
# ---------------------------------------------------------------------------
def insider_trades(ticker: str) -> pd.DataFrame:
    """Trades of the company, read once per session."""
    stored = st.session_state.get(f"{KEY}memo") or {}
    if stored.get("ticker") != ticker:
        bar = st.progress(0.0, text="Reading the reports of insiders; up to a minute the first time...")
        table = insider.get_insider_transactions(
            ticker, progress=lambda done, total, _: bar.progress(done / total, text=f"Reading reports: {done} of {total}"))
        bar.empty()
        stored = {"ticker": ticker, "table": table}
        if table.attrs.get("filings") and not table.attrs.get("unread"):  # an incomplete table is tried again
            st.session_state[f"{KEY}memo"] = stored
    return stored["table"]


def trades_figure(prices: pd.DataFrame, trades: pd.DataFrame) -> go.Figure:
    """Price of two years and the trades on the market at their prices."""
    fig = go.Figure()
    if len(prices):
        close = prices["Close"]
        fig.add_trace(go.Scatter(x=pd.DatetimeIndex(close.index).tz_localize(None), y=close, name="Price", mode="lines",
                                 line={"color": VIZ_SETTINGS["text_color"], "width": 1.4}))
    for name, (code, plan, color, symbol) in MARKS.items():
        part = trades[(trades["code"] == code) & trades["price"].notna()]
        if plan is not None:
            part = part[part["plan"].astype(bool) == plan]
        if part.empty:
            continue
        fig.add_trace(go.Scatter(
            x=part["date"], y=part["price"], mode="markers", name=name, marker={"color": color, "symbol": symbol, "size": 10},
            text=[f"{n}, {r}<br>{abs(s):,.0f} shares" for n, r, s in zip(part["name"], part["role"], part["shares"])],
            hovertemplate="%{text} at $%{y:,.2f}<br>%{x|%Y-%m-%d}<extra></extra>"))
    style_figure(fig, title="Price and trades on the market", height=400, yaxis_title="Price (USD)", hovermode="closest")
    return fig


def _render_trades(ticker: str) -> None:
    trades = insider_trades(ticker)
    unread, listed = trades.attrs.get("unread", 0), trades.attrs.get("filings", 0)
    if unread:
        why = "SEC limits requests and refused for now; try again in ten minutes" if sec_edgar.refused() else "try again later"
        st.info(f"{unread} of {listed} reports could not be read: {why}. The figures below are incomplete.", icon=":material/info:")
    if trades.empty:
        if not unread:
            st.caption(f"No transactions of insiders of {ticker} were reported in the last two years." if listed or
                       sec_edgar.get_cik(ticker) else f"{ticker} is not in the list of SEC, so there are no reports of insiders.")
        return
    summary = insider.summarize(trades)
    columns = st.columns(3)
    for column, label, part in zip(columns, ("Purchases with own money, 12 months", "Sales by own decision, 12 months",
                                             "Sales under a plan, 12 months"), ("purchases", "sales", "plan_sales")):
        found = summary[part]
        column.metric(label, fmt_money(found["value"]) if found["trades"] else "None",
                      help=f"{found['trades']} trades of {found['people']} people, {found['shares']:,.0f} shares")
    since = f"{pd.Timestamp.now() - pd.DateOffset(years=insider.YEARS):%Y-%m-%d}"
    show_chart(trades_figure(DataLoader().get_historical_prices(ticker, since), trades), key=f"{KEY}chart")
    st.caption("A purchase with own money is the rarest and most telling trade. Sales have many reasons: a house, taxes, too "
               "much in one share. A plan (Rule 10b5-1) is fixed months ahead, so its sales say almost nothing about today.")
    view = st.radio("Show", VIEWS, horizontal=True, key=f"{KEY}view", label_visibility="collapsed")
    shown = trades[trades["code"].isin(insider.MARKET_CODES)] if view == VIEWS[0] else trades
    if shown.empty:
        st.caption("Nobody traded on the market in the last two years; what is reported are grants, taxes and gifts.")
        return
    table = pd.DataFrame({
        "Date": shown["date"].dt.date, "Name": shown["name"], "Role": shown["role"], "Transaction": shown["type"],
        "Plan": shown["plan"].map({True: "Under a plan", False: ""}), "Shares": shown["shares"],
        "Price": pd.to_numeric(shown["price"], errors="coerce"), "Value": pd.to_numeric(shown["value"], errors="coerce").abs(),
        "Left after": pd.to_numeric(shown["holding_after"], errors="coerce"), "Filing": shown["url"]})
    st.dataframe(table.style.format("{:+,.0f}", subset=["Shares"]).format("${:,.2f}", subset=["Price"])
                 .format("${:,.0f}", subset=["Value"]).format("{:,.0f}", subset=["Left after"]),
                 hide_index=True, width="stretch", height=360, key=f"{KEY}table", placeholder="-",
                 column_config={"Filing": st.column_config.LinkColumn("Filing", display_text="Open")})
    st.caption(f"{len(shown)} transactions in two years, from SEC form 4 (due two business days after the trade). A dash: "
               "nothing was paid.")


# ---------------------------------------------------------------------------
# Short positions and funds
# ---------------------------------------------------------------------------
def _render_short(ticker: str, payload: Dict[str, Any]) -> None:
    st.subheader("Bets against the company")
    found = ownership.short_interest(payload)
    if not found:
        st.caption(f"No figures on short positions in {ticker}.")
        return
    columns = st.columns(3)
    columns[0].metric("Sold short, of the free float", _or_missing(found["of_float"], fmt_pct),
                      help=f"{found['shares']:,.0f} shares")
    columns[1].metric("Change to the month before", _or_missing(found["change"], lambda v: fmt_pct(v, signed=True)))
    columns[2].metric("Days to cover", _or_missing(found["days_to_cover"], lambda v: f"{v:.1f}"),
                      help="Days of usual trading volume needed to return all borrowed shares")
    days = f"As of {found['date']}" if found["date"] else "Date unknown"
    st.caption(f"{days}{', compared with ' + found['previous_date'] if found['previous_date'] else ''}. Published twice a "
               "month. For large companies 1-3% is usual; part of it protects other positions and is no bet.")


def _render_holders(ticker: str, payload: Dict[str, Any]) -> None:
    st.subheader("Largest funds and institutions")
    held = ownership.overall(payload)
    known = [f"{name} hold {fmt_pct(value)}" for name, value in (("institutions", held["institutions"]),
                                                                 ("insiders", held["insiders"])) if value is not None]
    if known:
        text = " and ".join(known)
        st.markdown(f"{text[0].upper()}{text[1:]} of the company.")
    tables = {"Funds": ownership.holders(payload, "funds"), "Institutions": ownership.holders(payload, "institutions")}
    if all(table.empty for table in tables.values()):
        st.caption(f"No list of holders for {ticker}.")
        return
    for name, holders in tables.items():
        st.markdown(f"**{name}**")
        if holders.empty:
            st.caption("No data")
            continue
        table = pd.DataFrame({"Name": holders["holder"], "Of the company": holders["share"] * 100,
                              "Change": holders["change"] * 100, "Value": holders["value"], "On": holders["date"]})
        st.dataframe(table.style.format("{:.1f}%", subset=["Of the company"])
                         .format("{:+.1f}%", subset=["Change"])
                         .format("${:,.0f}", subset=["Value"]),
                         hide_index=True, width="stretch", key=f"{KEY}{name.lower()}", placeholder="No data")
    st.caption("Source: Yahoo Finance. Change: shares against the report before. Index funds follow the index, so their changes "
               "are no opinion.")


def _or_missing(value: Any, words: Any) -> str:
    return "No data" if value is None else words(value)
