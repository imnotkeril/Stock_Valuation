"""Rating and analyst consensus sections of the company Overview tab (SPEC AC27.1-27.2)."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import COLORS, VIZ_SETTINGS
from StockAnalysisSystem.src.pages.company_analysis.charts import show_chart, style_figure
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import fmt_pct, fmt_price
from StockAnalysisSystem.src.pages.screening.market_screener import load_scorecard, metric_label
from StockAnalysisSystem.src.scoring.metrics import METRIC_INFO
from StockAnalysisSystem.src.scoring.scorecard import (
    BLOCK_LABELS,
    BLOCKS,
    MIN_COVERAGE,
    PROFILES,
    block_metrics,
    percentile,
)
from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.src.utils import consensus
from StockAnalysisSystem.src.utils.data_loader import DataLoader, provider_symbol
from StockAnalysisSystem.src.utils.financial_data import to_float

logger = logging.getLogger(__name__)

KEY = "ov_rating_"


@st.cache_data(show_spinner=False, max_entries=2)
def _share_class_map(path: str, modified: float) -> Dict[str, str]:
    """Secondary share class -> the class of the same company that is rated (GOOG -> GOOGL)."""
    snapshot = UniverseStore(path).load_snapshot()
    if snapshot.empty or "cik" not in snapshot.columns:
        return {}
    secondary = snapshot["secondary_class"].fillna(False).astype(bool)
    primary = {cik: symbol for symbol, cik in snapshot.loc[~secondary, "cik"].dropna().items()}
    return {symbol: primary[cik] for symbol, cik in snapshot.loc[secondary, "cik"].dropna().items() if cik in primary}


def rated_symbol(ticker: str, cards: pd.DataFrame) -> Optional[str]:
    """Scorecard row of ``ticker``: itself or the rated share class of the same company."""
    symbol = provider_symbol(ticker)
    if symbol in cards.index:
        return symbol
    store = UniverseStore()
    if not store.path.exists():
        return None
    other = _share_class_map(str(store.path), store.path.stat().st_mtime).get(symbol)
    return other if other in cards.index else None


def metric_table(cards: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Every metric behind the rating: value, percentile in the sector and in the whole market (100 = best)."""
    row = cards.loc[symbol]
    rows: List[Dict[str, Any]] = []
    for block, metrics in block_metrics(row["sector"]).items():
        for metric in metrics:
            value = to_float(row[metric])
            percent = METRIC_INFO[metric][1] == "percent"
            market = percentile(cards[metric], METRIC_INFO[metric][2])[symbol]
            rows.append({
                "Block": BLOCK_LABELS[block], "Metric": metric_label(metric),
                "Value": None if value is None else value * (100 if percent else 1),
                "Sector": to_float(row[f"pct_{metric}"]), "Market": to_float(market),
                "Meaning": METRIC_INFO[metric][3] + ("" if METRIC_INFO[metric][2] else ". Lower is better"),
            })
    return pd.DataFrame(rows)


def block_figure(row: pd.Series) -> go.Figure:
    """Block scores as bars on a 0-100 scale with the market median marked."""
    blocks = [b for b in BLOCKS if pd.notna(row[b])]
    fig = go.Figure(go.Bar(
        x=[row[b] for b in blocks], y=[BLOCK_LABELS[b] for b in blocks], orientation="h", width=0.6,
        marker={"color": COLORS["info"], "cornerradius": 4}, text=[f"{row[b]:.0f}" for b in blocks],
        textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:.0f} of 100<extra></extra>"))
    fig.add_vline(x=50, line={"color": "#8a8a8a", "width": 1, "dash": "dot"})
    style_figure(fig, height=44 * len(blocks) + 70, showlegend=False, hovermode="closest")
    fig.update_xaxes(range=[0, 105], showgrid=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def render_rating(ticker: str) -> None:
    """Rating, block scores and the metrics behind them, from the universe snapshot."""
    st.subheader("Company rating")
    cards = load_scorecard()
    if cards.empty:
        st.info("Ratings need the company universe. Open Market Screener and download it once.",
                icon=":material/info:")
        return
    symbol = rated_symbol(ticker, cards)
    if symbol is None:
        st.caption(f"{ticker} is not in the rated universe: US-listed companies with a market cap of $300M or more.")
        return
    row = cards.loc[symbol]
    as_of = cards.attrs.get("as_of")
    if symbol != provider_symbol(ticker):
        st.caption(f"Rated through {symbol}, the more traded share class.")
    if pd.isna(row["rating"]):
        st.caption(f"Not rated: {row['coverage']:.0%} of the metrics are available, {MIN_COVERAGE:.0%} are needed. "
                   "Companies that do not report under US GAAP and new listings are often in this group.")
    else:
        best = max(PROFILES, key=lambda p: -1 if pd.isna(row[f"profile_{p}"]) else row[f"profile_{p}"])
        columns = st.columns(3)
        columns[0].metric("Rating", f"{row['rating']:.0f} / 100", help="Better than this share of rated companies.")
        columns[1].metric(f"In {row['sector']}", f"{row['sector_rating']:.0f} / 100")
        columns[2].metric("Data available", f"{row['coverage']:.0%}")
        if pd.notna(row[f"profile_{best}"]):
            st.markdown(f"Strongest profile: **{best}**, {row[f'profile_{best}']:.0f} / 100. {PROFILES[best][0]}")
    if row[list(BLOCKS)].notna().any():
        show_chart(block_figure(row), key=f"{KEY}blocks")
    with st.expander("Metrics behind the rating"):
        score = st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100)
        st.dataframe(metric_table(cards, symbol), hide_index=True, key=f"{KEY}metrics", column_config={
            "Value": st.column_config.NumberColumn(format="%.2f"), "Sector": score, "Market": score,
            "Meaning": st.column_config.TextColumn(width="large")})
        st.caption("Sector and Market: percentile, 100 is best. The rating uses the sector percentile, or the market "
                   "one in sectors with fewer than 20 values.")
    st.caption(f"Data as of {as_of}, annual report of {row['fiscal_year_end'] or 'n/a'}. The rating compares companies "
               "with each other and does not enter the fair value.")


def target_figure(summary: Dict[str, Any]) -> go.Figure:
    """Range of analyst targets on one price axis with the price, the mean target and our fair value."""
    targets = summary["targets"]
    fig = go.Figure()
    if targets["low"] is not None and targets["high"] is not None:
        fig.add_trace(go.Scatter(x=[targets["low"], targets["high"]], y=[0, 0], mode="lines", showlegend=False,
                                 line={"color": "#6b6b6b", "width": 6}, hoverinfo="skip"))
        for label, value, side in (("low", targets["low"], "right"), ("high", targets["high"], "left")):
            fig.add_annotation(x=value, y=0, text=f"{label} {fmt_price(value)}", showarrow=False, yshift=-22,
                               xanchor="left" if side == "right" else "right")
    for name, value, color, shape in (("Price", summary["price"], VIZ_SETTINGS["text_color"], "line-ns-open"),
                                      ("Mean analyst target", targets["mean"], COLORS["info"], "circle"),
                                      ("Our fair value", summary["fair_value"], COLORS["primary"], "diamond")):
        if value:
            fig.add_trace(go.Scatter(x=[value], y=[0], mode="markers", name=f"{name} {fmt_price(value)}",
                                     marker={"color": color, "size": 24 if name == "Price" else 14, "symbol": shape,
                                             "line": {"width": 3 if name == "Price" else 1, "color": color}},
                                     hovertemplate=f"{name}: {fmt_price(value)}<extra></extra>"))
    style_figure(fig, height=190, hovermode="closest")
    fig.update_yaxes(visible=False, range=[-1, 1])
    fig.update_xaxes(tickprefix="$", showgrid=False)
    return fig


def render_consensus(ticker: str, price: Optional[float], fair_value: Optional[float]) -> None:
    """Analyst targets and ratings next to the model's fair value."""
    st.subheader("Analyst consensus")
    summary = consensus.summarize(DataLoader().get_company_extras(ticker).get("analyst"), price, fair_value)
    if not summary:
        st.caption(f"No analyst targets or ratings are available for {ticker}.")
        return
    columns = st.columns(4)
    columns[0].metric("Mean target", fmt_price(summary["targets"]["mean"]),
                      delta=None if summary["target_upside"] is None
                      else f"{fmt_pct(summary['target_upside'], signed=True)} to price", delta_color="off")
    columns[1].metric("Our fair value", fmt_price(fair_value),
                      delta=None if summary["fair_value_upside"] is None
                      else f"{fmt_pct(summary['fair_value_upside'], signed=True)} to price", delta_color="off")
    columns[2].metric("Mean rating", summary["rating"] or "N/A",
                      help=f"{summary['rating_mean']:.1f} on a scale from 1 (strong buy) to 5 (strong sell)."
                      if summary["rating_mean"] else None)
    columns[3].metric("Analysts", summary["analysts"] or "N/A")
    if any(summary["targets"].values()):
        show_chart(target_figure(summary), key=f"{KEY}targets")
    if summary["counts"]:
        st.markdown("Ratings: " + ", ".join(f"{label} **{n}**" for label, n in summary["counts"].items()) + ".")
    if summary["thin"]:
        st.warning(f"Only {summary['analysts']} analysts cover {ticker}: the average depends on single opinions.")
    st.caption("External opinion collected by Yahoo Finance. Targets usually look 12 months ahead, tend to be "
               "optimistic and follow the price. They are not used in our fair value or rating.")
