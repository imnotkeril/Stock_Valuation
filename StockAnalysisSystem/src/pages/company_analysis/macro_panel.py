"""Company Analysis - Risk tab: how the share moved with rates, inflation, oil and the dollar (SPEC F41)."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import COLORS
from StockAnalysisSystem.src.industry.universe import MARKET_BENCHMARK
from StockAnalysisSystem.src.models import market_links as links
from StockAnalysisSystem.src.pages.company_analysis.charts import show_chart, style_figure
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import close_series, fmt_pct
from StockAnalysisSystem.src.utils.data_loader import DataLoader


class _Incomplete(Exception):
    """Carries the factors that did load past the cache, so the missing ones are retried on the next run."""


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_factors() -> Dict[str, pd.Series]:
    factors = links.load_factors(DataLoader())
    if len(factors) < len(links.FACTORS):
        raise _Incomplete(factors)
    return factors


def _factors() -> Dict[str, pd.Series]:
    try:
        return _cached_factors()
    except _Incomplete as partial:
        return partial.args[0]


def _close(ticker: str) -> pd.Series:
    end = pd.Timestamp.now().normalize()
    start = end - pd.DateOffset(years=links.LOOKBACK_YEARS)
    return close_series(DataLoader().get_historical_prices(ticker, f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}"))


def effects_figure(effects: pd.DataFrame) -> go.Figure:
    """Effect of each example shock with its 95 % interval; effects that may be zero are grey."""
    shown = effects.iloc[::-1]
    labels = [f"{links.FACTORS[code].label} {links.FACTORS[code].shock_label}" for code in shown.index]
    colors = [(COLORS["primary"] if row.effect > 0 else COLORS["danger"]) if row.clear else "#808080"
              for row in shown.itertuples()]
    fig = go.Figure(go.Scatter(
        x=shown["effect"], y=labels, mode="markers", marker=dict(size=12, color=colors),
        error_x=dict(type="data", symmetric=False, array=shown["high"] - shown["effect"],
                     arrayminus=shown["effect"] - shown["low"], color="#808080"),
        customdata=shown[["low", "high"]],
        hovertemplate="%{y}: %{x:+.1%}<br>95% interval %{customdata[0]:+.1%} to %{customdata[1]:+.1%}"
                      "<extra></extra>"))
    fig.add_vline(x=0, line=dict(color="#808080", dash="dash"))
    style_figure(fig, title="Share price move for an example change, market unchanged", height=320, showlegend=False,
                 hovermode="closest")
    fig.update_xaxes(tickformat="+.0%")
    return fig


def _verdict(row: Any) -> str:
    if not row.clear:
        return "No clear link"
    return "Rises with it" if row.effect > 0 else "Falls with it"


def render_macro_sensitivity(ticker: str) -> None:
    """Regression table and chart; explains itself when data is missing."""
    st.subheader("Sensitivity to the economy")
    factors = _factors()
    if not factors:
        st.caption("Macro data (FRED) is not available right now.")
        return
    result = links.macro_sensitivity(_close(ticker), _close(MARKET_BENCHMARK), factors)
    if result is None:
        st.caption(f"At least {links.MIN_WEEKS} weeks of common price and macro history are needed.")
        return
    effects = result["effects"]
    show_chart(effects_figure(effects), key="risk_macro_effects")
    st.dataframe(pd.DataFrame([{
        "Factor": links.FACTORS[row.Index].label, "Example change": links.FACTORS[row.Index].shock_label,
        "Share price": fmt_pct(row.effect, signed=True),
        "95 % interval": f"{fmt_pct(row.low, signed=True)} to {fmt_pct(row.high, signed=True)}",
        "Reading": _verdict(row),
    } for row in effects.itertuples()]), hide_index=True, key="risk_macro_table")
    missing = [factor.label for code, factor in links.FACTORS.items() if code not in effects.index]
    if missing:
        st.caption(f"Not available right now: {', '.join(missing)}.")
    st.caption(f"Weekly returns, {result['start']:%B %Y} to {result['end']:%B %Y} ({result['weeks']} weeks), all factors "
               f"and the S&P 500 in one regression. The market alone explains {result['r2_market']:.0%} of the moves, "
               f"with the macro factors {result['r2']:.0%}. The effect comes on top of the market move. "
               "It describes the past, is not a forecast and does not change the fair value. Source: FRED, Yahoo Finance.")
