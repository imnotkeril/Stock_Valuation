"""History tab of the Valuation section: fair value by year as it would have been (F62) and what was really shown (F52)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import COLORS
from StockAnalysisSystem.src.pages.company_analysis.charts import POSITIVE, show_chart, style_figure
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import plain_text
from StockAnalysisSystem.src.utils import history_store
from StockAnalysisSystem.src.utils.data_loader import DataLoader
from StockAnalysisSystem.src.valuation import past_values

KEY = "val_history_"
PAST = "val_past_"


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


# ---------------------------------------------------------------------------
# Value by year, counted now
# ---------------------------------------------------------------------------
def past_figure(table: pd.DataFrame, title: str) -> go.Figure:
    """Price and fair value at the end of each year with the range of the methods."""
    fig = go.Figure()
    band = table.dropna(subset=["low", "high"])
    fig.add_trace(go.Scatter(x=[*band.index, *band.index[::-1]], y=[*band["high"], *band["low"][::-1]], fill="toself", line_width=0,
                             fillcolor="rgba(116, 241, 116, 0.12)", name="Range of the methods", hoverinfo="skip"))
    for column, name, color in (("price", "Price", COLORS["info"]), ("fair_value", "Value by today's method", POSITIVE)):
        fig.add_trace(go.Scatter(x=table.index, y=table[column], mode="lines+markers", name=name, line=dict(color=color, width=2),
                                 hovertemplate="$%{y:,.2f}<extra>" + name + "</extra>"))
    style_figure(fig, title=title, height=400, yaxis_title="USD per share, today's shares")
    fig.update_xaxes(tickvals=table.index, ticktext=[f"{day:%Y}" for day in table.index])
    fig.update_yaxes(rangemode="tozero")
    return fig


def past_table(table: pd.DataFrame) -> pd.DataFrame:
    """Newest year first; a year without a value says why."""
    rows = table.iloc[::-1]

    def dollars(value: float) -> str:
        return "No data" if pd.isna(value) else f"${value:,.2f}"

    return pd.DataFrame({
        "End of": [f"{day:%Y}" for day in rows.index], "Price": rows["price"].map(dollars).to_numpy(),
        "Value by today's method": rows["fair_value"].map(dollars).to_numpy(),
        "Price against the value": ["No data" if pd.isna(p / f) else f"{p / f - 1:+.0%}" for p, f in zip(rows["price"], rows["fair_value"])],
        "Range of the methods": ["No data" if pd.isna(low) else f"{dollars(low)} - {dollars(high)}" for low, high in zip(rows["low"], rows["high"])],
        "Report used, year to": ["No data" if pd.isna(day) else f"{pd.Timestamp(day):%b %Y}" for day in rows["fiscal_year_end"]],
        "Treasury yield": ["No data" if pd.isna(rate) else f"{rate:.1%}" for rate in rows["risk_free_rate"]],
        "Why there is no value": rows["why"].to_numpy()})


def _count(ticker: str) -> None:
    """Counts and stores; a run that gave no value at all leaves the stored one alone."""
    bar = st.progress(0.0, "Starting")
    values = past_values.count(ticker, DataLoader(), lambda share, text: bar.progress(min(share, 1.0), text))
    bar.empty()
    if any(value.fair_value is not None for value in values):
        past_values.save(ticker, values)
    else:
        st.info(plain_text(f"No data: {values[-1].why}. Nothing was stored."))


def render_past_values(ticker: str) -> None:
    """Price against the value by year, on a button."""
    st.subheader("Price against the value by year")
    st.caption("Counted with **today's method** from the reports that were known then. We did not publish these values at the time.")
    table = past_values.load(ticker)
    old = past_values.out_of_date(table) if not table.empty else ""
    if old:
        st.info(f"This was counted on {table['counted'].iloc[-1]}, and {old}. Count it again to bring it up to date.")
    if st.button("Count the years since 2015", key=f"{PAST}count", icon=":material/calculate:",
                 help="Takes up to half a minute: eleven years of prices, rates and annual reports. The result is stored."):
        _count(ticker)
        table = past_values.load(ticker)
    if table.empty:
        return
    show_chart(past_figure(table, f"{ticker}: price and value at the end of each year"), key=f"{PAST}chart")
    shown = past_table(table)
    st.dataframe(shown if table["why"].any() else shown.drop(columns="Why there is no value"), hide_index=True, width="stretch", key=f"{PAST}table")
    st.caption(f"Counted on {table['counted'].iloc[-1]}. Each value uses the last annual report filed before December 31, the price and the ten-year Treasury yield of that day and the "
               "beta of the five years before. The figures come straight from SEC, so the newest value can differ by some percent from the one in "
               "Summary, which uses Yahoo Finance. The multiples and limits of the method are today's, so it knows a little of what came later. "
               "A value far from the price was often simply wrong: see the past accuracy in Summary. Not scored.")


# ---------------------------------------------------------------------------
# What was really shown
# ---------------------------------------------------------------------------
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
