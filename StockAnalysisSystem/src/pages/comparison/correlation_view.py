"""Peer Comparison - correlation of weekly returns between the compared companies (SPEC F42)."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import COLORS
from StockAnalysisSystem.src.models import market_links as links
from StockAnalysisSystem.src.pages.company_analysis.charts import show_chart, style_figure


def correlation_figure(matrix: pd.DataFrame) -> go.Figure:
    """Heatmap from -1 to 1; pairs without enough history stay empty."""
    values = matrix.to_numpy(dtype=float)
    text = [[f"{v:.2f}" if np.isfinite(v) else "n/a" for v in row] for row in values]
    fig = go.Figure(go.Heatmap(
        z=values, x=list(matrix.columns), y=list(matrix.index), text=text, texttemplate="%{text}", zmin=-1, zmax=1,
        colorscale=[[0, COLORS["danger"]], [0.5, "#2b2b2b"], [1, COLORS["primary"]]],
        hovertemplate="%{y} and %{x}: %{text}<extra></extra>"))
    style_figure(fig, title="Correlation of weekly returns", height=max(320, 90 + 45 * len(matrix)), showlegend=False,
                 hovermode="closest")
    fig.update_xaxes(type="category")
    fig.update_yaxes(type="category", autorange="reversed")
    return fig


def render_correlations(closes: Mapping[str, pd.Series], primary: str) -> None:
    """Heatmap and the closest / most independent peer."""
    st.subheader("Correlation")
    matrix = links.return_correlations(closes)
    summary = links.correlation_summary(matrix, primary)
    if summary is None:
        st.caption(f"At least two companies with {links.MIN_CORRELATION_WEEKS} common weeks of prices are needed: "
                   "choose a longer period or more peers.")
        return
    show_chart(correlation_figure(matrix), key="peer_correlation")
    columns = st.columns(3)
    columns[0].metric("Average with peers", f"{summary['average']:.2f}")
    columns[1].metric("Moves most alike", summary["closest"][0], f"{summary['closest'][1]:.2f}", delta_color="off",
                      delta_arrow="off")
    columns[2].metric("Moves most independently", summary["most_independent"][0],
                      f"{summary['most_independent'][1]:.2f}", delta_color="off", delta_arrow="off")
    st.caption("1 = the shares always move together, 0 = no link. Weekly returns over the selected period; correlation "
               "usually rises in a crisis, exactly when independence is wanted.")
