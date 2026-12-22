"""
Market Screener page: filter and rank the wide US universe by ratings and factor metrics (SPEC F25).

Entry point: :func:`run_market_screener_page`. Everything is read from the local snapshot
(``universe/``); only the refresh button uses the network.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Mapping, Optional, Tuple

import pandas as pd
import streamlit as st

from StockAnalysisSystem.src import config
from StockAnalysisSystem.src.config import SECTORS
from StockAnalysisSystem.src.pages.screening.stock_screener import render_analyze_jump
from StockAnalysisSystem.src.scoring import export
from StockAnalysisSystem.src.scoring.metrics import METRIC_INFO
from StockAnalysisSystem.src.scoring.scorecard import (
    BLOCK_LABELS,
    BLOCKS,
    DEFAULT_WEIGHTS,
    PROFILES,
    build_scorecard,
)
from StockAnalysisSystem.src.universe.build import RefreshError, refresh_universe
from StockAnalysisSystem.src.universe.store import UniverseStore

logger = logging.getLogger(__name__)

#: List name -> (first, last) market-cap rank; None = no limit
RANK_LISTS: Dict[str, Tuple[int, Optional[int]]] = {
    "Top 1000": (1, 1000), "Next 2000": (1001, 3000), "Top 3000": (1, 3000), "All": (1, None),
}
SP500 = "S&P 500"
LISTS = [SP500, *RANK_LISTS]
OVERALL = "Overall rating"
Bounds = Tuple[Optional[float], Optional[float]]


@st.cache_data(show_spinner="Scoring companies ...", max_entries=3)
def _scorecard(path: str, modified: float) -> pd.DataFrame:
    """Scorecard of the latest snapshot; ``modified`` invalidates the cache after a refresh."""
    return build_scorecard(UniverseStore(path).load_snapshot())


def load_scorecard() -> pd.DataFrame:
    """Scorecard of the latest snapshot, empty when none was built yet."""
    store = UniverseStore()
    return _scorecard(str(store.path), store.path.stat().st_mtime) if store.path.exists() else pd.DataFrame()


def rank_column(ranking: str) -> str:
    """Scorecard column behind an entry of the "Rank by" box."""
    return "rating" if ranking == OVERALL else f"profile_{ranking}"


def filter_companies(cards: pd.DataFrame, universe: str = "All", sectors: Optional[List[str]] = None,
                     ranking: str = OVERALL, minimum: float = 0, include_illiquid: bool = False,
                     bounds: Optional[Mapping[str, Bounds]] = None) -> pd.DataFrame:
    """
    Companies matching every filter, best first.

    ``bounds`` maps metric keys to ``(low, high)``. A company without the metric does not match.
    Companies without a score are listed only in the overall ranking, and only without a minimum.
    """
    if universe == SP500:
        mask = cards["in_sp500"].astype(bool)
    else:
        first, last = RANK_LISTS[universe]
        rank = pd.to_numeric(cards["cap_rank"])
        mask = (rank >= first) & (rank <= last if last else True)
    if sectors:
        mask &= cards["sector"].isin(sectors)
    if not include_illiquid:
        mask &= ~cards["illiquid"].astype(bool)
    column = rank_column(ranking)
    if ranking != OVERALL:
        mask &= cards[column].notna()
    if minimum > 0:
        mask &= cards[column] >= minimum
    for metric, (low, high) in (bounds or {}).items():
        if low is not None:
            mask &= cards[metric] >= low
        if high is not None:
            mask &= cards[metric] <= high
    result = cards[mask].sort_values([column, "market_cap"], ascending=False, na_position="last")
    result.attrs.update(cards.attrs)
    return result


def display_table(cards: pd.DataFrame, ranking: str, metrics: List[str]) -> pd.DataFrame:
    """Table for the screen: names instead of keys, percent in points, market cap in $B."""
    table = pd.DataFrame({"Ticker": cards.index, "Name": cards["name"].to_numpy()})
    if ranking != OVERALL:
        table[ranking] = cards[rank_column(ranking)].to_numpy()
    table["Rating"] = cards["rating"].to_numpy()
    table["Sector"] = cards["sector"].to_numpy()
    for block in BLOCKS:
        table[BLOCK_LABELS[block]] = cards[block].to_numpy()
    table["Price"] = pd.to_numeric(cards["price"]).to_numpy()
    table["Market cap ($B)"] = pd.to_numeric(cards["market_cap"]).to_numpy() / 1e9
    for metric in metrics:
        label, kind = METRIC_INFO[metric][:2]
        percent = kind == "percent"
        table[f"{label} (%)" if percent else label] = cards[metric].to_numpy() * (100 if percent else 1)
    table["Data (%)"] = cards["coverage"].to_numpy() * 100
    return table


def _column_config(table: pd.DataFrame, ranking: str) -> Dict[str, object]:
    scores = {"Rating", ranking, *BLOCK_LABELS.values()}
    columns: Dict[str, object] = {}
    for name in table.columns:
        if name in ("Rating", ranking):
            columns[name] = st.column_config.ProgressColumn(name, format="%.0f", min_value=0, max_value=100)
        elif name == "Name":
            columns[name] = st.column_config.TextColumn(name, width="medium")
        elif name in scores or name == "Data (%)":
            columns[name] = st.column_config.NumberColumn(name, format="%.0f")
        elif pd.api.types.is_numeric_dtype(table[name]):
            columns[name] = st.column_config.NumberColumn(name, format="%.2f")
    columns["Ticker"] = st.column_config.TextColumn("Ticker", pinned=True)
    return columns


def _refresh_button(label: str) -> None:
    if config.OFFLINE_MODE:
        st.caption("Offline mode is on: the snapshot cannot be refreshed.")
        return
    if not st.button(label, key="ms_refresh", icon=":material/refresh:"):
        return
    bar = st.progress(0.0, text="Starting ...")

    def progress(stage: str, done: int, total: int) -> None:
        bar.progress(done / max(total, 1), text=f"{stage}: {done} of {total}")

    try:
        summary = refresh_universe(progress=progress)
    except RefreshError as exc:
        bar.empty()
        st.error(f"The refresh failed and the previous snapshot is unchanged. {exc}")
        return
    st.session_state["ms_refresh_warnings"] = summary["warnings"]
    st.rerun()


def _render_empty() -> None:
    st.info("The company universe has not been downloaded yet. The first download covers about 3,500 US-listed "
            "companies and takes around 6 minutes; later updates take 2 to 3. If it is interrupted, start it again: "
            "it continues where it stopped.")
    st.caption("Annual reports come from SEC EDGAR, which needs SEC_EDGAR_USER_AGENT in .env. "
               "Without it companies are listed but not rated.")
    _refresh_button("Download the universe")


def _metric_filters() -> Dict[str, Bounds]:
    labels = {key: info[0] + (" (%)" if info[1] == "percent" else "") for key, info in METRIC_INFO.items()}
    chosen = st.multiselect("Metric filters", list(METRIC_INFO), key="ms_metrics", format_func=labels.get,
                            placeholder="Add a metric to filter by it and show it in the table")
    bounds: Dict[str, Bounds] = {}
    for metric in chosen:
        scale = 100 if METRIC_INFO[metric][1] == "percent" else 1
        low_column, high_column = st.columns(2)
        low = low_column.number_input(f"{labels[metric]}: from", value=None, key=f"ms_low_{metric}",
                                      help=METRIC_INFO[metric][3])
        high = high_column.number_input(f"{labels[metric]}: to", value=None, key=f"ms_high_{metric}")
        bounds[metric] = (None if low is None else low / scale, None if high is None else high / scale)
    return bounds


def _render_method() -> None:
    with st.expander("How the ratings work"):
        weights = ", ".join(f"{BLOCK_LABELS[b]} {w:.0%}" for b, w in DEFAULT_WEIGHTS.items())
        st.markdown(
            "Each metric is ranked against companies of the same sector. The ranks are averaged into seven blocks, "
            "and the blocks into a rating from 0 to 100: a rating of 90 means the company ranks above 90 % of the "
            f"rated companies.\n\n**Weights:** {weights}. They are a judgement, not the result of a back-test.\n\n"
            "**Rating and fair value are separate.** The rating compares companies with each other. Whether the price "
            "is attractive is answered by the valuation in Company Analysis.\n\n"
            "**Limits:** annual reports only, so figures can be up to a year old. Foreign companies that do not report "
            "under US GAAP and companies with under 70 % of the data are not rated. Top 1000 and Top 3000 are ranks by market cap, not Russell indexes.")
        st.dataframe(pd.DataFrame([{"Profile": name, "Looks for": text,
                                    "Weights": ", ".join(f"{BLOCK_LABELS[b]} {w:.0%}" for b, w in weights.items())}
                                   for name, (text, weights) in PROFILES.items()]), hide_index=True)


def run_market_screener_page() -> None:
    """Render the Market Screener page."""
    st.title("Market Screener")
    st.markdown("Rank US-listed companies by quality, value, growth, safety and other factors.")
    cards = load_scorecard()
    if cards.empty:
        _render_empty()
        return
    for warning in st.session_state.pop("ms_refresh_warnings", []):
        st.warning(warning)

    first, second, third = st.columns(3)
    universe = first.selectbox("List", LISTS, index=LISTS.index("Top 1000"), key="ms_list")
    ranking = second.selectbox("Rank by", [OVERALL, *PROFILES], key="ms_ranking")
    minimum = third.slider("Minimum score", 0, 95, 0, 5, key="ms_minimum")
    if ranking != OVERALL:
        second.caption(PROFILES[ranking][0])
    sectors = st.multiselect("Sectors", SECTORS, key="ms_sectors", placeholder="All sectors")
    bounds = _metric_filters()
    illiquid = st.checkbox("Include thinly traded companies (under $1M a day)", key="ms_illiquid")

    found = filter_companies(cards, universe, sectors, ranking, minimum, illiquid, bounds)
    rated = int(found["rating"].notna().sum())
    st.markdown(f"**{len(found):,} companies**, {rated:,} rated. Data as of {cards.attrs.get('as_of')}.")
    if found.empty:
        st.info("No company matches these filters. Widen a range or choose a larger list.")
    else:
        table = display_table(found, ranking, list(bounds))
        st.dataframe(table, hide_index=True, height=560, column_config=_column_config(table, ranking), key="ms_table")
        render_analyze_jump(found.index.tolist(), "ms", found["name"].to_dict())
        csv, js, _ = st.columns([1, 1, 3])
        name = f"scorecard_{cards.attrs.get('as_of')}"
        csv.download_button("Export CSV", lambda: export.to_csv(found), f"{name}.csv", "text/csv",
                            key="ms_csv", on_click="ignore", icon=":material/download:")
        js.download_button("Export JSON", lambda: export.to_json(found), f"{name}.json", "application/json",
                           key="ms_json", on_click="ignore", icon=":material/download:")
    _render_method()
    _refresh_button("Update data")
    st.caption("Sources: Yahoo Finance (quotes, prices), SEC EDGAR (annual reports), Wikipedia, CC BY-SA "
               "(S&P 500 members). For research and education only, not investment advice.")
