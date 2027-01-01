"""Multiples of a company against its own past, on top of Valuation > History (SPEC F62)."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import COLORS
from StockAnalysisSystem.src.models import returns_on_capital as roc
from StockAnalysisSystem.src.pages.company_analysis.charts import show_chart, style_figure
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import close_series
from StockAnalysisSystem.src.pages.company_analysis.returns_panel import company_figures
from StockAnalysisSystem.src.utils.data_loader import DataLoader
from StockAnalysisSystem.src.utils.financial_data import to_float

KEY = "val_multiples_"
NO = "No data: "


def _by_week(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> pd.DataFrame:
    """Counted once per company, day and session."""
    signature = (ticker, date.today().isoformat())
    stored = st.session_state.get(f"{KEY}memo") or {}
    if stored.get("signature") != signature:
        figures, loader = company_figures(ticker, financial_data, company_info), DataLoader()
        start = pd.Timestamp.today() - pd.DateOffset(years=roc.WINDOWS[-1], months=1)
        close = close_series(loader.get_historical_prices(ticker, start.strftime("%Y-%m-%d"))) if figures.sec.filing_days else pd.Series(dtype=float)
        table = pd.DataFrame()
        if not close.empty:
            table = roc.multiples_by_week(figures, close, loader.get_company_extras(ticker).get("splits"),
                                          to_float((company_info or {}).get("market_cap")))
        stored = {"signature": signature, "table": table}
        st.session_state[f"{KEY}memo"] = stored
    return stored["table"]


def place_text(name: str, found: roc.Band) -> str:
    """Where today stands, in one sentence."""
    if found.place is None:
        why = "today the figure below the line is zero or negative" if found.median is not None else f"only {found.weeks} weeks with a multiple"
        return f"{name}, {found.years} years: {NO.lower()}{why}."
    higher = found.place >= 0.5
    share = found.place if higher else 1 - found.place
    return f"{name} is now {'higher' if higher else 'lower'} than in {share:.0%} of the weeks of the last {found.years} years."


def multiples_table(table: pd.DataFrame) -> pd.DataFrame:
    """One row per multiple and window."""
    def number(value: Optional[float]) -> str:
        return "No data" if value is None else f"{value:,.1f}"

    rows = []
    for key in table:
        for years in roc.WINDOWS:
            found = roc.band(table[key], years)
            rows.append({"Multiple": roc.MULTIPLES[key].name, "Years": years, "Now": number(found.now), "Median": number(found.median),
                         "Middle half of the weeks": "No data" if found.low is None else f"{found.low:,.1f} - {found.high:,.1f}",
                         "Weeks with a lower multiple": "No data" if found.place is None else f"{found.place:.0%}"})
    return pd.DataFrame(rows)


def multiple_chart(series: pd.Series, name: str, years: int) -> go.Figure:
    """The multiple by week with its median and the band between the quartiles."""
    found = roc.band(series, years)
    shown = series[series.index > series.index[-1] - pd.DateOffset(years=years)]
    fig = go.Figure(go.Scatter(x=shown.index, y=shown, mode="lines", name=name, line=dict(color=COLORS["info"], width=2), connectgaps=False,
                               hovertemplate="%{y:,.1f}<extra></extra>"))
    if found.median is not None:
        fig.add_hrect(y0=found.low, y1=found.high, fillcolor="rgba(116, 241, 116, 0.12)", line_width=0)
        fig.add_hline(y=found.median, line_dash="dash", line_color=COLORS["warning"], annotation_text=f"Median {found.median:,.1f}",
                      annotation_position="top left", annotation_font_color=COLORS["warning"])
        top = float(shown.max())
        if top > 4 * found.high:  # a year of tiny profit would flatten all the others
            fig.update_yaxes(range=[0, 3 * found.high])
    style_figure(fig, title=f"{name} over {years} years", height=360, showlegend=False)
    return fig


def render_multiples_history(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> None:
    st.subheader("Multiples against the own past")
    table = _by_week(ticker, financial_data, company_info)
    table = table.dropna(axis=1, how="all")
    if table.empty:
        st.info(f"{NO}this needs reports filed with SEC and a share count of the same class as the price.")
        return
    left, right = st.columns([3, 1])
    key = left.segmented_control("Multiple", list(table), default=list(table)[0], format_func=lambda k: roc.MULTIPLES[k].name,
                                 key=f"{KEY}pick") or list(table)[0]
    years = right.segmented_control("Years", roc.WINDOWS, default=roc.WINDOWS[-1], key=f"{KEY}years") or roc.WINDOWS[-1]
    multiple = roc.MULTIPLES[key]
    st.markdown(f"**{place_text(multiple.name, roc.band(table[key], years))}**")
    show_chart(multiple_chart(table[key], multiple.name, years), key=f"{KEY}chart")
    st.dataframe(multiples_table(table), hide_index=True, width="stretch", key=f"{KEY}table")
    st.caption(f"{multiple.name} = {multiple.meaning}. Each week uses the price of that week and the last twelve months **as they were known then**: "
               "a report counts from the day it was filed. Shares are on today's split basis. A loss is a gap in the line. The shaded band holds "
               "the middle half of the weeks. A high place can have a good reason, such as faster growth. Not scored.")
