"""Sensitivity section of the Risk tab: tornado chart and what the market price needs."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import COLORS
from StockAnalysisSystem.src.models.sensitivity import analyse, display_table
from StockAnalysisSystem.src.pages.company_analysis.charts import show_chart, style_figure
from StockAnalysisSystem.src.pages.company_analysis.sector_valuation import (
    _fingerprint,
    base_model,
    base_valuation,
)
from StockAnalysisSystem.src.utils.financial_data import to_float

KEY = "risk_sensitivity"
BARS = 8

METHOD_NOTE = ("One assumption changes at a time: percentages by one point, multiples and prices by 10%. A jump in "
               "one direction can appear when a method drops out of the weighted fair value.")


def tornado_chart(table: pd.DataFrame, base_value: float) -> go.Figure:
    """Fair value at the lower and the higher assumption, largest effect on top."""
    top = table.head(BARS).iloc[::-1]
    fig = go.Figure()
    for column, name, color in (("value_low", "Assumption lower", COLORS["info"]),
                                ("value_high", "Assumption higher", COLORS["secondary"])):
        fig.add_bar(y=top["label"], x=top[column] - base_value, base=base_value, orientation="h", name=name,
                    marker_color=color, customdata=top[column], hovertemplate="%{y}: $%{customdata:,.2f}")
    fig.add_vline(x=base_value, line=dict(color=COLORS["warning"], width=1))
    style_figure(fig, height=130 + 36 * len(top), xaxis_title="Fair value per share", hovermode=None)
    fig.update_layout(barmode="overlay", margin=dict(l=10))
    fig.update_xaxes(tickprefix="$")
    fig.update_yaxes(automargin=True)
    return fig


def _run(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> Dict[str, Any]:
    base = base_valuation(ticker, financial_data, company_info)
    value = to_float(base.get("value_per_share"))
    if not value or value <= 0:
        return {}
    factory, model, sector, subsector = base_model(ticker, financial_data, company_info)
    methods = list(model.get_available_methods(subsector))

    def value_of(overrides: Dict[str, Any]):
        result = factory.get_company_valuation(ticker, sector=sector, subsector=subsector,
                                               financial_data=financial_data, methods=methods, **overrides)
        return to_float((result or {}).get("value_per_share"))

    price = to_float(base.get("current_price"))
    return {"value": value, "price": price,
            "table": analyse(value_of, model.get_parameters(subsector), base.get("assumptions") or {}, value, price)}


def render_sensitivity(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> None:
    st.subheader("Sensitivity")
    st.markdown("Which assumptions move the fair value most, and what the market price would need.")
    signature = (ticker, _fingerprint(financial_data))
    stored = st.session_state.get(KEY) or {}
    if stored.get("signature") != signature:
        if not st.button("Run sensitivity", key=f"{KEY}_run", icon=":material/tornado:"):
            return
        with st.spinner("Recalculating the fair value for every assumption..."):
            stored = {"signature": signature, **_run(ticker, financial_data, company_info)}
        st.session_state[KEY] = stored
    table = stored.get("table")
    if table is None or table.empty:
        st.info("The valuation model gave no fair value to test.")
        return
    show_chart(tornado_chart(table, stored["value"]), key=f"{KEY}_chart")
    st.dataframe(display_table(table), hide_index=True, key=f"{KEY}_table")
    price = stored.get("price")
    compared = f" The market price is ${price:,.2f}." if price else ""
    st.caption(f"Fair value with the model's own assumptions: ${stored['value']:,.2f}.{compared} {METHOD_NOTE} An empty "
               "cell in the last column means the assumption alone cannot explain the price, or it was not tested.")
