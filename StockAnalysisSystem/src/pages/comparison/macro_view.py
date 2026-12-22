"""Macro context on Home (short) and on Sector Analysis (full). Never an input of a valuation."""

from __future__ import annotations

from typing import Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import COLORS, VIZ_SETTINGS
from StockAnalysisSystem.src.industry.universe import SECTOR_ETFS
from StockAnalysisSystem.src.utils import macro
from StockAnalysisSystem.src.utils.data_loader import DataLoader

NOT_AN_INPUT = "Context only: it does not change any fair value, rating or recommendation in this app."
UNAVAILABLE = "Macro data (FRED) is not available right now."


class _Incomplete(Exception):
    """Carries a partial result past the cache, so a failed download is retried on the next run."""


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_series() -> Dict[str, pd.Series]:
    series = macro.load_series(DataLoader())
    if len(series) < len(macro.SERIES):
        raise _Incomplete(series)
    return series


def _series() -> Dict[str, pd.Series]:
    try:
        return _cached_series()
    except _Incomplete as partial:
        return partial.args[0]


def _metrics(series: Dict[str, pd.Series]) -> None:
    curve2, curve3, risk, phase = st.columns(4)
    for column, code, label in ((curve2, "T10Y2Y", "10Y minus 2Y"), (curve3, "T10Y3M", "10Y minus 3M")):
        if code in series:
            value = series[code].iloc[-1]
            column.metric(label, f"{value:+.2f} pp", help=f"{macro.SERIES[code]}, {series[code].index[-1]:%Y-%m-%d}. "
                                                          "Below zero the curve is inverted.")
        else:
            column.metric(label, "N/A")
    history = macro.recession_history(series["T10Y3M"]) if "T10Y3M" in series else pd.DataFrame()
    if history.empty:
        risk.metric("Recession probability", "N/A")
    else:
        risk.metric("Recession probability", f"{history['probability'].iloc[-1]:.0%}",
                    help=f"US recession in {(history.index[-1] + 12).strftime('%B %Y')}, New York Fed yield-curve model, "
                         f"from the average spread of {history.index[-1].strftime('%B %Y')}.")
    regime = _regime(series)
    phase.metric("Regime", regime.phase if regime else "N/A",
                 help=None if not regime else f"{regime.as_of}. {_regime_text(regime)}")


def _path(series: Dict[str, pd.Series]) -> pd.DataFrame:
    if not {"INDPRO", "CPIAUCSL"} <= set(series):
        return pd.DataFrame()
    return macro.regime_path(series["INDPRO"], series["CPIAUCSL"])


def _regime(series: Dict[str, pd.Series]):
    return macro.current_regime(_path(series))


def _regime_text(regime: macro.Regime) -> str:
    text = (f"Industrial production {regime.growth:+.1f}% over a year ({regime.growth_change:+.1f} pp in six months), "
            f"inflation {regime.inflation:.1f}% ({regime.inflation_change:+.1f} pp).")
    return text if regime.clear else text + " One of the changes is small, so the phase is not clear-cut."


def render_macro_summary() -> None:
    """Four numbers for Home."""
    st.subheader("Macro context")
    series = _series()
    if not series:
        st.caption(UNAVAILABLE)
        return
    _metrics(series)
    regime = _regime(series)
    if regime:
        st.caption(f"{regime.phase}, {regime.as_of}: {_regime_text(regime)}")
    st.caption(f"Source: FRED, New York Fed model. {NOT_AN_INPUT} Details: Sector Analysis, view Macro context.")


def _layout(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=20, t=30, b=10), paper_bgcolor=VIZ_SETTINGS["background"],
                      plot_bgcolor=VIZ_SETTINGS["background"], font=dict(color=VIZ_SETTINGS["text_color"]),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    fig.update_xaxes(gridcolor=VIZ_SETTINGS["grid_color"], zeroline=False)
    fig.update_yaxes(gridcolor=VIZ_SETTINGS["grid_color"], zeroline=False)
    return fig


def curve_chart(series: Dict[str, pd.Series]) -> go.Figure:
    fig = go.Figure()
    for code, name, color in (("T10Y2Y", "10Y minus 2Y", COLORS["primary"]),
                              ("T10Y3M", "10Y minus 3M", COLORS["secondary"])):
        if code in series:
            fig.add_scatter(x=series[code].index, y=series[code], name=name, line=dict(color=color, width=2),
                            hovertemplate="%{y:+.2f} pp")
    fig.add_hline(y=0, line=dict(color=VIZ_SETTINGS["text_color"], width=1))
    fig.update_layout(hovermode="x unified", yaxis_title="Percentage points")
    return _layout(fig, 340)


def regime_chart(path: pd.DataFrame) -> go.Figure:
    """The last twelve months on the growth/inflation plane."""
    last = path.tail(12)
    size = max(1.0, 1.25 * last[["growth_change", "inflation_change"]].abs().to_numpy().max())
    labels = [m.strftime("%b %Y") for m in last.index]
    fig = go.Figure(go.Scatter(
        x=last["growth_change"], y=last["inflation_change"], mode="lines+markers+text", customdata=labels,
        text=[labels[0], *[""] * (len(last) - 2), labels[-1]] if len(last) > 1 else labels, textposition="top center",
        line=dict(color=COLORS["info"], width=2), cliponaxis=False, showlegend=False,
        marker=dict(color=COLORS["info"], size=[8] * (len(last) - 1) + [14]),
        hovertemplate="%{customdata}<br>Growth %{x:+.2f} pp<br>Inflation %{y:+.2f} pp<extra></extra>"))
    for x, y, phase in ((1, 1, macro.OVERHEAT), (-1, 1, macro.STAGFLATION), (1, -1, macro.RECOVERY),
                        (-1, -1, macro.SLOWDOWN)):
        fig.add_annotation(x=x * size * 0.97, y=y * size * 0.95, text=f"<b>{phase}</b>", showarrow=False,
                           bgcolor=VIZ_SETTINGS["background"],
                           xanchor="right" if x > 0 else "left")
    fig.add_hline(y=0, line=dict(color=VIZ_SETTINGS["text_color"], width=1))
    fig.add_vline(x=0, line=dict(color=VIZ_SETTINGS["text_color"], width=1))
    fig.update_xaxes(range=[-size, size], title="Growth: change in six months, pp")
    fig.update_yaxes(range=[-size, size], title="Inflation: change in six months, pp")
    return _layout(fig, 420)


def render_macro_context() -> None:
    """Full view on the Sector Analysis page."""
    st.header("Macro context")
    st.info(NOT_AN_INPUT, icon=":material/info:")
    series = _series()
    if not series:
        st.warning(f"{UNAVAILABLE} Try again later.")
    else:
        _metrics(series)
        missing = [macro.SERIES[c] for c in macro.SERIES if c not in series]
        if missing:
            st.caption(f"Not available right now: {', '.join(missing)}.")
        if {"T10Y2Y", "T10Y3M"} & set(series):
            st.subheader("Yield curve")
            st.plotly_chart(curve_chart(series), key="macro_curve")
            st.caption("Source: FRED T10Y2Y, T10Y3M. The recession probability is the New York Fed probit model "
                       "(Estrella and Mishkin): the monthly average 10Y minus 3M spread, 12 months ahead. "
                       "The Fed uses a slightly different 3-month rate, so its own figure can differ by a point or two. In 2022-2024 the "
                       "curve stayed inverted for a long time and no recession was declared, so it is a warning sign "
                       "and not a forecast.")
        path = _path(series)
        regime = macro.current_regime(path)
        if regime:
            st.subheader(f"Growth and inflation: {regime.phase}, {regime.as_of}")
            st.markdown(_regime_text(regime))
            st.plotly_chart(regime_chart(path), key="macro_regime")
            st.caption("Source: FRED INDPRO, CPIAUCSL: yearly change of the 3-month average, compared with six months "
                       "earlier. Figures are later revised.")
    st.subheader("Sectors by phase")
    colors = {"Led": f"color: {COLORS['success']}", "Lagged": f"color: {COLORS['accent']}"}
    st.dataframe(macro.tilt_table().style.map(lambda v: colors.get(v, "")), key="macro_tilts",
                 height=36 * (len(SECTOR_ETFS) + 1))
    st.caption("How sectors did against each other in US data of 1973-2004 (Greetham and Hartnett, The Investment "
               "Clock, Merrill Lynch 2004; only statistically significant differences). An empty cell means no clear "
               "effect; Real Estate was not studied. The phases were dated with hindsight, so this is a historical "
               "reference and not a signal.")
