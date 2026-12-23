"""Company Analysis - Dividends and buybacks tab (SPEC AC27.3)."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import streamlit as st

from StockAnalysisSystem.src.models import shareholder_returns as sr
from StockAnalysisSystem.src.pages.company_analysis.charts import (
    financial_bars_chart,
    line_trend_chart,
    show_chart,
    style_figure,
)
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import (
    canonical_sector,
    fmt_money,
    fmt_pct,
    fmt_price,
    free_cash_flow_series,
    get_statement,
    is_quarterly,
    item_series,
    latest_close,
    period_label,
)
from StockAnalysisSystem.src.utils.data_loader import DataLoader

KEY = "sh_"
ICONS = {"good": ":material/check_circle:", "watch": ":material/warning:", "info": ":material/info:"}


def _dividend_chart(years: pd.DataFrame):
    import plotly.graph_objects as go

    from StockAnalysisSystem.src.config import COLORS

    shown = years.tail(20)
    labels = [str(y) if complete else f"{y} to date" for y, complete in shown["complete"].items()]
    fig = go.Figure(go.Bar(x=labels, y=shown["regular"], name="Regular", marker_color=COLORS["info"],
                           hovertemplate="Regular: $%{y:.2f}<extra></extra>"))
    if (shown["special"] > 0).any():
        fig.add_trace(go.Bar(x=labels, y=shown["special"], name="Special", marker_color=COLORS["secondary"],
                             hovertemplate="Special: $%{y:.2f}<extra></extra>"))
    style_figure(fig, title="Dividends per share by year", height=360, showlegend=len(fig.data) > 1)
    fig.update_layout(barmode="stack")
    fig.update_xaxes(type="category")
    fig.update_yaxes(tickprefix="$")
    return fig


def _render_dividends(ticker: str, history: Dict[str, Any], price: float) -> None:
    st.subheader("Dividends")
    if history["years"].empty:
        st.caption(f"{ticker} has not paid a dividend in the available history.")
        return
    columns = st.columns(4)
    columns[0].metric("Dividend yield (12 months)", fmt_pct(history["ttm"] / price) if price else "N/A",
                      help="Regular dividends of the last 12 months / latest price.")
    columns[1].metric("Dividends (12 months)", fmt_price(history["ttm"]),
                      help=f"Plus {fmt_price(history['ttm_special'])} special." if history["ttm_special"] else None)
    columns[2].metric("Years of increases in a row", history["raise_streak"])
    columns[3].metric("Years without a cut", history["no_cut_streak"])
    if not history["pays"]:
        st.info("No dividend was paid in the last 12 months.")
    show_chart(_dividend_chart(history["years"]), key=f"{KEY}dividends")
    if history["growth"]:
        st.markdown("Growth per year: " + ", ".join(
            f"**{fmt_pct(value, signed=True)}** over {years} year{'s' if years > 1 else ''}"
            for years, value in history["growth"].items()) + ".")
    st.caption("Amounts are adjusted for splits. Streaks and growth compare the last regular payment of each complete "
               "year; a payment more than twice the usual one counts as special.")


def _render_projection(history: Dict[str, Any], payout: pd.DataFrame, price: float, annual: bool) -> None:
    ratio = payout["payout_earnings"].iloc[-1] if annual and not payout.empty else None
    projection = sr.project_dividends(history, ratio)
    if not projection:
        return
    st.subheader("Dividend projection")
    table = projection["table"]
    if "growth" not in table:
        why = (f"the dividend was cut or suspended in {history['last_cut']}" if projection["recent_cut"]
               else "there are fewer than three full years of growth history")
        st.caption(f"No growth path is shown: {why}. The last 12 months paid {fmt_price(projection['base'])} per share.")
        return
    shown = pd.DataFrame({
        "Year ahead": table.index, "Dividend stays flat": table["flat"].map(fmt_price),
        "Past growth fades out": table["growth"].map(fmt_price)})
    if price:
        shown["Yield on today's price"] = (table["growth"] / price).map(fmt_pct)
    if "payout" in table:
        shown["Payout if earnings stay flat"] = table["payout"].map(fmt_pct)
    st.dataframe(shown, hide_index=True, key=f"{KEY}projection")
    if "payout" in table and (table["payout"] > 1).any():
        year = int(table.index[table["payout"] > 1][0])
        st.markdown(f"{ICONS['watch']} On this path the dividend exceeds today's earnings "
                    + (f"from year {year}" if year > 1 else "at once") + ": it needs profit growth.")
    st.caption(f"Arithmetic, not a forecast: growth starts at {fmt_pct(projection['start_growth'])} (median of the past "
               f"3, 5 and 10 years, at most {fmt_pct(sr.MAX_START_GROWTH, 0)}) and fades to "
               f"{fmt_pct(sr.LONG_RUN_GROWTH)} in year {sr.PROJECTION_YEARS}. Special dividends are left out.")


def _render_payout(payout: pd.DataFrame, use_cash_flow: bool, currency: str) -> None:
    st.subheader("Payout and buybacks")
    if payout.empty:
        st.caption("Financial statements are not available.")
        return
    bars = {"Dividends": payout["dividends"], "Buybacks": payout["buybacks"]}
    if use_cash_flow:
        bars["Free cash flow"] = payout["free_cash_flow"]
    show_chart(financial_bars_chart(bars, "Cash returned to shareholders", currency=currency), key=f"{KEY}returned")
    lines = {"Dividends / net income": payout["payout_earnings"]}
    if use_cash_flow:
        lines["Dividends / free cash flow"] = payout["payout_fcf"]
        lines["Dividends and buybacks / free cash flow"] = payout["total_payout_fcf"]
    if any(series.notna().any() for series in lines.values()):
        show_chart(line_trend_chart(lines, "Payout ratios", tickformat=".0%", reference_lines=[(1.0, "100 %")]),
                   key=f"{KEY}payout")
    if not use_cash_flow:
        st.caption("Free cash flow is not shown: it has no meaning for banks and insurers.")
    st.caption("Periods with a loss or negative free cash flow have no payout ratio.")


def _render_share_count(shares: pd.Series, diluted: bool, payout: pd.DataFrame, effect: Dict[str, Any]) -> None:
    st.subheader("Share count and EPS")
    if len(shares) < 2:
        st.caption("The share count history is not available.")
        return
    if effect:
        period = f"{period_label(effect['from'])} to {period_label(effect['to'])}"
        columns = st.columns(4)
        columns[0].metric("Share count change", fmt_pct(effect["share_change"], signed=True), help=period)
        columns[1].metric("Net income growth", fmt_pct(effect["profit_growth"], signed=True), help=period)
        columns[2].metric("Effect of the share count", fmt_pct(effect["share_effect"], signed=True), help=period)
        columns[3].metric("EPS growth", fmt_pct(effect["eps_growth"], signed=True), help=period)
        st.caption(f"{period}, total change. EPS growth combines profit growth with the effect of a smaller or larger "
                   "share count."
                   + ("" if diluted else " Shares at the end of each period are used: the source has no diluted "
                                         "average, so reported EPS can differ slightly."))
    else:
        st.caption("EPS growth cannot be split into profit and share count: a period has a loss, or the share count "
                   "jumped as in a split or merger.")
    label = "Diluted shares, millions" if diluted else "Shares outstanding, millions"
    show_chart(line_trend_chart({label: shares / 1e6}, label,
                                tickformat=",.0f"), key=f"{KEY}shares")
    if not payout.empty and payout["stock_compensation"].notna().any() and payout["buybacks"].sum() > 0:
        st.caption(f"Over the shown periods the company spent {fmt_money(payout['buybacks'].sum())} on buybacks and "
                   f"paid {fmt_money(payout['stock_compensation'].sum())} in shares to employees.")


def render_company_shareholder(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any],
                               price_data: pd.DataFrame, **_: Any) -> None:
    """Render the Dividends and buybacks tab."""
    income, cash_flow = get_statement(financial_data, "income_statement"), get_statement(financial_data, "cash_flow")
    use_cash_flow = canonical_sector(company_info, financial_data) != "Financials"
    net_income = item_series(income, "net_income_common")
    shares = item_series(income, "diluted_shares")
    diluted = len(shares) >= 2
    if not diluted:
        shares = item_series(get_statement(financial_data, "balance_sheet"), "shares_outstanding")
    history = sr.dividend_history(sr.payments_frame(DataLoader().get_company_extras(ticker).get("dividends")))
    payout = sr.payout_table(net_income, free_cash_flow_series(cash_flow), item_series(cash_flow, "dividends_paid"),
                             item_series(cash_flow, "share_repurchases"),
                             item_series(cash_flow, "stock_based_compensation"))
    effect = sr.eps_effect(net_income, shares)

    for kind, text in sr.findings(history, payout, effect, use_cash_flow):
        st.markdown(f"{ICONS[kind]} {text}")
    if is_quarterly(list(income.columns)):
        st.caption("Quarterly statements are selected: payout ratios of single quarters swing a lot.")
    _render_dividends(ticker, history, latest_close(price_data) or 0.0)
    _render_projection(history, payout, latest_close(price_data) or 0.0, not is_quarterly(list(income.columns)))
    _render_payout(payout, use_cash_flow, (company_info or {}).get("currency") or "USD")
    _render_share_count(shares, diluted, payout, effect)
    st.caption("Sources: Yahoo Finance (dividend history, financial statements). Not investment advice.")
