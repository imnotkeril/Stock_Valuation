"""History tab of the Valuation section: what the application showed on earlier days (SPEC F52)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import COLORS
from StockAnalysisSystem.src.pages.company_analysis.charts import POSITIVE, show_chart, style_figure
from StockAnalysisSystem.src.utils import history_store

KEY = "val_history_"


def history_figure(history: pd.DataFrame, title: str) -> go.Figure:
    """Price and fair value by day, the range of the methods, and a line where the method changed."""
    fig = go.Figure()
    band = history.dropna(subset=["low", "high"])
    if len(band) > 1:
        fig.add_trace(go.Scatter(x=band.index, y=band["high"], mode="lines", line_width=0, showlegend=False,
                                 hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=band.index, y=band["low"], mode="lines", line_width=0, fill="tonexty",
                                 fillcolor="rgba(116, 241, 116, 0.12)", name="Range of the methods", hoverinfo="skip"))
    for column, name, color in (("price", "Price", COLORS["info"]), ("fair_value", "Fair value", POSITIVE)):
        fig.add_trace(go.Scatter(x=history.index, y=history[column], mode="lines+markers", name=name,
                                 line=dict(color=color, width=2), customdata=history[["label"]].fillna("No data"),
                                 hovertemplate="$%{y:,.2f}" + (" (%{customdata[0]})" if column == "fair_value" else "")
                                               + f"<extra>{name}</extra>"))
    for day in history_store.method_changes(history):
        fig.add_shape(type="line", x0=day, x1=day, y0=0, y1=1, yref="paper",
                      line=dict(color=COLORS["warning"], dash="dot"))
        fig.add_annotation(x=day, y=1, yref="paper", yanchor="bottom", text="Method changed", showarrow=False,
                           font_color=COLORS["warning"])
    style_figure(fig, title=title, height=420, yaxis_title="USD per share")
    fig.update_xaxes(tickformat="%b %d, %Y", nticks=8)
    if (history.index[-1] - history.index[0]).days < 8:
        fig.update_xaxes(dtick=24 * 3600 * 1000)  # otherwise the same date is written several times
    return fig


def _delete(ticker: str, everything: bool) -> None:
    count = history_store.delete(None if everything else ticker)
    st.toast(f"Deleted {count} stored {'day' if count == 1 else 'days'}.")


def _render_delete(ticker: str) -> None:
    with st.popover("Delete history", icon=":material/delete:"):
        st.write("Stored days cannot be calculated again. Deleting cannot be undone.")
        st.button(f"Delete the history of {ticker}", key=f"{KEY}delete_one", on_click=_delete, args=(ticker, False))
        st.button("Delete the history of all companies", key=f"{KEY}delete_all", on_click=_delete, args=(ticker, True))


def render_value_history(ticker: str) -> None:
    """Chart and table of the stored days."""
    st.subheader("What this application showed")
    st.caption("The price and the fair value are stored once a day when you open a company with annual statements, or "
               "when you value the S&P 500 in the Market Screener. Nothing is filled in for other days.")
    history = history_store.history(ticker)
    if history.empty:
        st.info("No stored days yet.")
        return
    if len(history) == 1:
        st.info("One day is stored. The chart becomes useful as more days are added.")
    show_chart(history_figure(history, f"{ticker}: price and fair value by day"), key=f"{KEY}chart")
    table = history.iloc[::-1]
    st.dataframe(pd.DataFrame({
        "Day": table.index.strftime("%Y-%m-%d"), "Price": table["price"].to_numpy(),
        "Fair value": table["fair_value"].to_numpy(), "Low": table["low"].to_numpy(), "High": table["high"].to_numpy(),
        "Price against the model": table["label"].to_numpy(), "Confidence": table["confidence"].to_numpy(),
        "Risk-free rate (%)": table["risk_free_rate"].to_numpy() * 100, "Method": table["method_version"].to_numpy(),
    }), hide_index=True, key=f"{KEY}table", column_config={
        name: st.column_config.NumberColumn(format="$%.2f") for name in ("Price", "Fair value", "Low", "High")
    } | {"Risk-free rate (%)": st.column_config.NumberColumn(format="%.2f")})
    _render_delete(ticker)
