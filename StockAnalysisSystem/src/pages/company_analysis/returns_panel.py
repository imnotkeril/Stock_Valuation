"""Returns on capital (own tab of Financials), repayment of debt and financial stability (Balance Sheet), SPEC F62."""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import COLORS, SECTOR_DCF_PARAMETERS
from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.models import returns_on_capital as roc
from StockAnalysisSystem.src.models.trailing import Figures
from StockAnalysisSystem.src.pages.company_analysis.charts import NEGATIVE, POSITIVE, show_chart, style_figure
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import (
    canonical_sector,
    fmt_money,
    fmt_pct,
    get_statement,
    plain_text,
)
from StockAnalysisSystem.src.pages.company_analysis.red_flags_panel import _annual
from StockAnalysisSystem.src.valuation import capital

KEY = "fin_roc_"
NO = "No data: "


def company_figures(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> Figures:
    """Figures of all reports, shared with the journal and read once per company and session."""
    # journal_panel imports the opinions, which import the valuation pages, which import the panels of this section
    from StockAnalysisSystem.src.pages.company_analysis.journal_panel import _figures

    return _figures(ticker, financial_data, company_info)


def cost_of_capital(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any], lender: bool) -> float:
    """Today's WACC, for banks and insurers the cost of equity."""
    sector = canonical_sector(company_info, financial_data)
    rates = capital.cost_of_capital_for({**financial_data, **_annual(ticker, financial_data)},
                                        float(SECTOR_DCF_PARAMETERS.get(sector, {}).get("default_discount_rate", 0.10)))
    return rates["cost_of_equity"] if lender else rates["wacc"]


# ---------------------------------------------------------------------------
# Returns on capital
# ---------------------------------------------------------------------------
def returns_chart(table: pd.DataFrame, cost: float, name: str, cost_name: str) -> go.Figure:
    """Return of every year, green above and red below today's cost of capital."""
    shown = table["return"].dropna()
    fig = go.Figure(go.Bar(
        x=[f"{end:%b %Y}" for end in shown.index], y=shown, name=name, text=[f"{v:.0%}" for v in shown], textposition="outside",
        marker_color=[POSITIVE if v >= cost else NEGATIVE for v in shown], hovertemplate=f"{name} %{{y:.1%}}<extra></extra>"))
    fig.add_hline(y=cost, line_dash="dash", line_color="#ffffff", line_width=2)
    style_figure(fig, title=f"{name} by fiscal year; dashed line: today's {cost_name}, {cost:.1%}", height=380, yaxis_tickformat=".0%", showlegend=False)
    fig.update_xaxes(type="category")
    return fig


def returns_table(table: pd.DataFrame, cost: float, lender: bool) -> pd.DataFrame:
    """Years as columns, newest first."""
    years = table.iloc[::-1]
    earned = roc.economic_profit(years, cost)
    rows: Dict[str, Any] = {
        "ROTCE" if lender else "ROIC": years["return"].map(_share),
        "Above the cost of capital": ["No data" if pd.isna(v) else "yes" if v >= cost else "no" for v in years["return"]],
        "Economic profit": earned.map(fmt_money),
        "Profit for common shares" if lender else "Operating profit after tax": years["profit"].map(fmt_money),
        "Average tangible equity" if lender else "Average invested capital": years["capital"].map(fmt_money)}
    if not lender:
        rows["Margin after tax"] = years["margin"].map(_share)
        rows["Revenue per dollar of capital"] = years["turnover"].map(lambda v: "No data" if pd.isna(v) else f"{v:.2f}")
    return pd.DataFrame({name: list(values) for name, values in rows.items()}, index=[f"{end:%b %Y}" for end in years.index]).T


def _share(value: Any) -> str:
    return "No data" if pd.isna(value) else fmt_pct(value)


def new_capital_text(found: roc.NewCapital) -> str:
    if found.rate is None:
        return f"{NO}{found.why}."
    return (f"{fmt_money(found.capital)} of new capital came with {fmt_money(abs(found.profit))} "
            f"{'more' if found.profit >= 0 else 'less'} yearly profit.")


def render_returns(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any], _prices: pd.DataFrame) -> None:
    st.subheader("Returns on Capital")
    figures = company_figures(ticker, financial_data, company_info)
    table, lender = roc.returns_by_year(figures), roc.is_lender(figures.kinds)
    if table["return"].isna().all():
        st.info(f"{NO}{'profit and tangible equity' if lender else 'operating profit, debt, equity and cash'} of two years in a row "
                "are needed, with more capital than cash.")
        return
    cost = cost_of_capital(ticker, financial_data, company_info, lender)
    name, cost_name = ("ROTCE", "Cost of equity") if lender else ("ROIC", "WACC")
    known = table["return"].dropna()
    above = int((known >= cost).sum())
    last = known.index[-1]
    columns = st.columns(4)
    columns[0].metric(f"{name}, year to {last:%b %Y}", fmt_pct(known.iloc[-1]), f"{(known.iloc[-1] - cost) * 100:+.1f} points against the cost")
    columns[1].metric("Economic profit", fmt_money(roc.economic_profit(table, cost)[last]),
                      help="Profit less the cost of capital times the average capital. Above zero the year created value.")
    columns[2].metric("Years above the cost", f"{above} of {len(known)}")
    new = [roc.return_on_new_capital(table, years) for years in (3, 5)]
    columns[3].metric("Return on new capital, 5 years", "No data" if new[1].rate is None else fmt_pct(new[1].rate, 0),
                      help="Growth of the yearly profit divided by the growth of the capital.")
    show_chart(returns_chart(table, cost, name, cost_name), key=f"{KEY}chart")
    st.caption(f"Green: the year earned more than the capital costs, red: less. The line is **today's** {cost_name} for all years, because "
               "past betas and rates of each company are not stored. In years with other interest rates the real cost was different.")
    st.dataframe(returns_table(table, cost, lender), width="stretch", key=f"{KEY}table")
    st.markdown("**What the new capital earned**")
    for found in new:
        rate = "" if found.rate is None else f" **{found.rate:.0%} a year** on each new dollar."
        st.markdown(plain_text(f"{found.years} years: {new_capital_text(found)}") + rate)
    st.caption("Two single years are compared, so a very good or bad first year changes the answer a lot. Not scored.")
    st.caption(_method(figures, lender))


def _method(figures: Figures, lender: bool) -> str:
    source = "Figures as last reported to SEC; years it lacks come from Yahoo Finance."
    if lender:
        return ("ROTCE = profit for common shares / average equity without preferred stock, goodwill and other intangible assets. Banks and "
                f"insurers borrow as their business, so ROIC does not fit them. {source}")
    estate = (" Real estate companies subtract the wear of buildings that often keep their value, so their figure looks low."
              if rf._REIT in figures.kinds else "")
    return ("ROIC = operating profit after the tax rate of the year / average invested capital (debt without leases + equity - cash and "
            f"short-term investments) = margin x revenue per dollar of capital.{estate} {source}")


# ---------------------------------------------------------------------------
# Balance sheet: repayment of debt and financial stability
# ---------------------------------------------------------------------------
def wall_chart(wall: roc.DebtWall, cash: Optional[float]) -> go.Figure:
    values = [None if v is None else v / 1e9 for v in wall.due]
    fig = go.Figure(go.Bar(x=[f"Year {n}" for n in range(1, 6)], y=values, marker_color=COLORS["info"], textposition="outside",
                           text=["No data" if v is None else f"{v:,.1f}" for v in values], hovertemplate="%{x}: $%{y:,.2f}B<extra></extra>"))
    if cash is not None:
        fig.add_hline(y=cash / 1e9, line_dash="dash", line_color=POSITIVE, annotation_text=f"Cash and short-term investments {cash / 1e9:,.1f}",
                      annotation_position="top left", annotation_font_color=POSITIVE)
    style_figure(fig, title="Long-term debt to repay", height=340, yaxis_title="USD billions", showlegend=False)
    return fig


def _render_wall(figures: Figures) -> None:
    st.markdown("**When the debt has to be repaid**")
    wall = roc.debt_wall(figures.sec)
    if wall is None:
        st.info(f"{NO}the last annual report does not tag the repayments by year.")
        return
    report = next(iter(figures.sec.reports(1)))
    cash = rf._liquid(figures.sec.year(report.end))
    show_chart(wall_chart(wall, cash), key=f"{KEY}wall")
    years = wall.covered(cash)
    words = ("the cash does not cover even the first year" if years == 0 else
             f"the cash covers the repayments of {'all five years' if years == 5 else 'the first year' if years == 1 else f'the first {years} years'}"
             ) if years is not None else "the cover can not be counted: the cash or the first year is missing"
    later = f" Another {fmt_money(wall.later)} of debt is due after year five." if wall.later is not None else ""
    st.markdown(plain_text(f"Without any new loan and without the cash of the coming years, {words}.{later}"))
    source = f"[annual report]({wall.url})" if wall.url else "annual report"
    st.caption(f"Repayments counted from {wall.end:%b %d, %Y}, {source}. Cash as of {report.end:%b %d, %Y}. Long-term debt only: no leases, "
               "no commercial paper.")


def stability_table(found: roc.Stability) -> pd.DataFrame:
    rows = (("Own working capital", found.own), ("+ long-term liabilities", found.long_term),
            ("+ short-term loans", found.all_sources))
    return pd.DataFrame([{"Source": name, "Amount": fmt_money(value), "Less inventories": fmt_money(value - found.inventory),
                          "Enough": "yes" if value >= found.inventory else "no"} for name, value in rows])


def _render_stability(financial_data: Dict[str, Any], figures: Figures) -> None:
    st.markdown("**Type of financial stability**")
    if roc.is_lender(figures.kinds) or rf._REIT in figures.kinds:
        st.info("Does not apply to banks, insurers and real estate companies: they hold no inventories.")
        return
    found = roc.financial_stability(get_statement(financial_data, "balance_sheet"))
    if found is None:
        st.info(f"{NO}the method compares own working capital with inventories, and the balance sheet does not show both.")
        return
    st.markdown(plain_text(f"{found.kind.capitalize()}: {roc.STABILITY[found.kind]} Inventories {fmt_money(found.inventory)}."))
    st.dataframe(stability_table(found), hide_index=True, width="stretch", key=f"{KEY}stability")
    st.caption("Own working capital = equity less non-current assets. Textbook method (Sheremet, Negashev), a rule of thumb, not tested on history and not scored. Large US companies that buy back "
               "shares and pay suppliers late often come out as strained or critical without being in trouble.")


def render_debt_and_stability(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> None:
    """Two blocks under the balance sheet."""
    figures = company_figures(ticker, financial_data, company_info)
    left, right = st.columns(2)
    with left:
        _render_wall(figures)
    with right:
        _render_stability(financial_data, figures)
