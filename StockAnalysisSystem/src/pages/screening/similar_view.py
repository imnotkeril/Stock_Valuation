"""Market Screener tab "Similar companies": groups inside a sector and the closest companies (SPEC F48)."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import SECTORS, VIZ_SETTINGS
from StockAnalysisSystem.src.pages.screening.stock_screener import render_analyze_jump
from StockAnalysisSystem.src.scoring.metrics import METRIC_INFO
from StockAnalysisSystem.src.scoring.similar import (
    MIN_COMPANIES,
    characteristics,
    closest_companies,
    group_companies,
)

CAP = "market_cap"


def label(key: str) -> str:
    """Column title of a characteristic with its unit."""
    if key == CAP:
        return "Market cap ($B)"
    return METRIC_INFO[key][0] + (" (%)" if METRIC_INFO[key][1] == "percent" else "")


def in_units(values: pd.DataFrame) -> pd.DataFrame:
    """Characteristics as shown on the screen: $B and percent points, titles instead of keys."""
    out = {}
    for key in values.columns:
        factor = 1e-9 if key == CAP else 100 if METRIC_INFO[key][1] == "percent" else 1
        out[label(key)] = pd.to_numeric(values[key], errors="coerce") * factor
    return pd.DataFrame(out, index=values.index)


@st.cache_data(show_spinner="Grouping companies ...", max_entries=30)
def _groups(values: pd.DataFrame, sector: str) -> Dict[str, Any]:
    return group_companies(values, sector)


def groups_figure(result: Dict[str, Any]) -> go.Figure:
    """Groups against characteristics: the text is the median, the colour its rank inside the sector."""
    medians = in_units(result["medians"])
    rows = [f"Group {number}" for number in medians.index]
    text = [["n/a" if pd.isna(v) else f"{v:,.1f}" for v in row] for row in medians.to_numpy()]
    fig = go.Figure(go.Heatmap(
        z=result["ranks"].to_numpy(), x=list(medians.columns), y=rows, text=text, texttemplate="%{text}",
        zmin=0, zmax=1, xgap=2, ygap=2, showscale=False,
        colorscale=[[0, "#8a6a2f"], [0.5, "#2b2b2b"], [1, "#2f6fb5"]],
        hovertemplate="%{y}<br>%{x}: %{text}<extra></extra>"))
    fig.update_xaxes(side="top", tickangle=-35, showgrid=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig.update_layout(
        template="plotly_dark", paper_bgcolor=VIZ_SETTINGS["background"], plot_bgcolor=VIZ_SETTINGS["background"],
        height=170 + 45 * len(rows), margin={"l": 10, "r": 10, "t": 30, "b": 10},
        font={"family": VIZ_SETTINGS["font_family"], "color": VIZ_SETTINGS["text_color"], "size": 13})


def _columns(table: pd.DataFrame) -> Dict[str, object]:
    config: Dict[str, object] = {name: st.column_config.NumberColumn(name, format="%.1f") for name in table.columns
                                 if pd.api.types.is_float_dtype(table[name])}
    config["Ticker"] = st.column_config.TextColumn("Ticker", pinned=True)
    return config


def _companies_table(cards: pd.DataFrame, symbols: List[str], sector: str) -> pd.DataFrame:
    chosen = cards.loc[symbols]
    table = in_units(chosen[characteristics(sector)])
    table.insert(0, "Name", chosen["name"])
    return table.rename_axis("Ticker").reset_index()


def _render_groups(cards: pd.DataFrame, sector: str, result: Dict[str, Any]) -> None:
    groups = result["groups"]
    st.subheader("Groups")
    st.caption("Companies with similar numbers. The words compare a group with its sector: \"high debt\" means more "
               "debt than most companies of the sector. Numbers are medians; blue is high for the sector, brown is low.")
    if not result["stable"]:
        st.info("The borders between these groups are blurry: some companies change group when a part of the sector "
                "is left out. Treat them as a rough guide.")
    sizes = groups.value_counts()
    for number, words in result["descriptions"].items():
        largest = cards.loc[groups.index[groups == number], CAP].astype(float).nlargest(4).index
        st.markdown(f"**Group {number}** ({sizes[number]} companies): {words}. Largest: {', '.join(largest)}.")
    st.plotly_chart(groups_figure(result), theme=None, key="ms_groups", config={"displaylogo": False})
    number = st.selectbox("Companies of group", list(result["descriptions"].index), key="ms_group",
                          format_func=lambda n: f"Group {n}: {result['descriptions'][n]}")
    members = cards.loc[groups.index[groups == number], CAP].astype(float).sort_values(ascending=False).index.tolist()
    table = _companies_table(cards, members, sector)
    st.dataframe(table, hide_index=True, height=320, column_config=_columns(table), key="ms_group_table")


def _render_closest(cards: pd.DataFrame, sector: str, result: Dict[str, Any]) -> None:
    st.subheader("Closest companies")
    options = cards.loc[result["groups"].index, CAP].astype(float).sort_values(ascending=False).index.tolist()
    ticker = st.selectbox("Company", options, key="ms_similar_ticker",
                          format_func=lambda s: f"{s} - {cards.at[s, 'name']}")
    distance = closest_companies(cards, ticker)
    table = _companies_table(cards, [ticker, *distance.index], sector)
    table.insert(2, "Difference", [0.0, *distance])
    table.insert(3, "Group", result["groups"].reindex(table["Ticker"]).to_numpy())
    st.dataframe(table, hide_index=True, column_config=_columns(table), key="ms_similar_table")
    st.caption("Difference: how many places out of 100 the companies are apart in the sector ranking, on average over the "
               "seven characteristics. 0 is identical; two random companies are about 33 apart. Similar numbers do not "
               "mean the same business: check what the companies do before you use them as peers.")
    render_analyze_jump(distance.index.tolist(), "ms_similar", cards["name"].to_dict())


def render_similar(listed: pd.DataFrame) -> None:
    """Groups and closest companies of one sector of the chosen list."""
    sector = st.selectbox("Sector", SECTORS, index=SECTORS.index("Technology") if "Technology" in SECTORS else 0,
                          key="ms_similar_sector")
    columns = ["sector", *characteristics(sector)]
    result = _groups(listed.loc[listed["sector"] == sector, columns].astype({c: float for c in columns[1:]}), sector)
    if result["groups"].empty:
        st.info(f"This list has fewer than {MIN_COMPANIES} companies with enough data in {sector}. "
                "Choose a larger list.")
        return
    if result["left_out"]:
        st.caption(f"{len(result['groups'])} companies compared, {result['left_out']} left out because two or more of "
                   "the seven characteristics are missing.")
    _render_groups(listed, sector, result)
    _render_closest(listed, sector, result)
