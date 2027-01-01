"""
Market Screener page: filter and rank the wide US universe by ratings and factor metrics (SPEC F25).

Entry point: :func:`run_market_screener_page`. Everything is read from the local snapshot
(``universe/``); only the refresh button uses the network.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src import config
from StockAnalysisSystem.src.config import COLORS, SECTORS, VIZ_SETTINGS
from StockAnalysisSystem.src.pages.screening.market_history import market_red_flags, market_styles
from StockAnalysisSystem.src.pages.screening.market_views import (
    render_by_history,
    render_map,
    render_record,
    render_styles,
    style_names,
)
from StockAnalysisSystem.src.pages.screening.similar_view import render_similar
from StockAnalysisSystem.src.pages.screening.stock_screener import render_analyze_jump
from StockAnalysisSystem.src.scoring import export
from StockAnalysisSystem.src.scoring.compare import (
    changes_csv,
    compare_scorecards,
    sector_medians,
    sector_standing,
)
from StockAnalysisSystem.src.scoring.metrics import METRIC_INFO
from StockAnalysisSystem.src.scoring.scorecard import (
    BLOCK_LABELS,
    BLOCKS,
    DEFAULT_WEIGHTS,
    PROFILES,
    build_scorecard,
)
from StockAnalysisSystem.src.universe import value_run
from StockAnalysisSystem.src.universe.build import RefreshError, refresh_universe
from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.src.utils import user_store
from StockAnalysisSystem.src.utils.data_loader import DataLoader

logger = logging.getLogger(__name__)

#: List name -> (first, last) market-cap rank; None = no limit
RANK_LISTS: Dict[str, Tuple[int, Optional[int]]] = {
    "Top 1000": (1, 1000), "Next 2000": (1001, 3000), "Top 3000": (1, 3000), "All": (1, None),
}
SP500 = "S&P 500"
LISTS = [SP500, *RANK_LISTS]
OVERALL = "Overall rating"
Bounds = Tuple[Optional[float], Optional[float]]

DEFAULT_LIST = "Top 1000"
CUSTOM = "Custom"
PRESETS_FILE = "market_presets"
#: Built-in presets in the format of :func:`current_preset` (metric bounds in display units)
BUILT_IN_PRESETS: Dict[str, Dict[str, Any]] = {
    "Quality at a fair price": {"ranking": "Long-term quality", "minimum": 70,
                                "bounds": {"earnings_yield": [4.0, None], "roic": [12.0, None]}},
    "Steady dividends": {"ranking": "Income", "minimum": 50,
                         "bounds": {"dividend_yield": [2.5, None], "interest_coverage": [4.0, None]}},
    "Growing and profitable": {"ranking": OVERALL, "minimum": 50,
                               "bounds": {"revenue_growth_3y": [10.0, None], "operating_margin": [10.0, None]}},
    "Low debt, low volatility": {"ranking": "Defensive", "minimum": 60,
                                 "bounds": {"debt_to_assets": [None, 30.0], "volatility_1y": [None, 25.0]}},
}
#: Metrics of the sector heatmap. Blocks are ranked inside the sector, so their sector medians say nothing.
HEATMAP_METRICS = ["earnings_yield", "fcf_yield", "book_to_price", "dividend_yield", "roe", "roic", "operating_margin",
                   "revenue_growth_3y", "debt_to_assets", "volatility_1y", "momentum_12_1"]


@st.cache_data(show_spinner="Scoring companies ...", max_entries=6)
def _scorecard(path: str, modified: float, as_of: Optional[str] = None) -> pd.DataFrame:
    """Scorecard of one snapshot; ``modified`` invalidates the cache after a refresh."""
    return build_scorecard(UniverseStore(path).load_snapshot(as_of))


def load_scorecard(as_of: Optional[str] = None) -> pd.DataFrame:
    """Scorecard of the snapshot of ``as_of`` (latest by default), empty when there is none."""
    store = UniverseStore()
    return _scorecard(str(store.path), store.path.stat().st_mtime, as_of) if store.path.exists() else pd.DataFrame()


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


def with_styles_and_flags(table: pd.DataFrame) -> pd.DataFrame:
    """Adds the styles a company fits and its serious red flags once the ten-year history was loaded."""
    found, flags = market_styles(), market_red_flags()
    if found is None or flags.empty:
        return table
    place = table.columns.get_loc("Sector") + 1
    table.insert(place, "Styles", style_names(found, table["Ticker"]).to_numpy())
    table.insert(place + 1, "Serious flags", flags["serious"].reindex(table["Ticker"]).to_numpy())
    table.insert(place + 2, "Which flags", flags["names"].reindex(table["Ticker"]).to_numpy())
    return table


# -- Presets ----------------------------------------------------------------
def current_preset() -> Dict[str, Any]:
    """The filters on the screen as a JSON-ready preset."""
    state = st.session_state
    metrics = state.get("ms_metrics", [])
    return {
        "list": state.get("ms_list", DEFAULT_LIST), "ranking": state.get("ms_ranking", OVERALL),
        "minimum": state.get("ms_minimum", 0), "sectors": list(state.get("ms_sectors", [])),
        "illiquid": bool(state.get("ms_illiquid", False)),
        "bounds": {m: [state.get(f"ms_low_{m}"), state.get(f"ms_high_{m}")] for m in metrics},
    }


def _number(value: Any) -> Optional[float]:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def apply_preset(preset: Mapping[str, Any]) -> None:
    """Load a preset into the filter widgets. Unknown entries (hand-edited or old files) are ignored."""
    state = st.session_state
    state["ms_list"] = preset.get("list") if preset.get("list") in LISTS else DEFAULT_LIST
    state["ms_ranking"] = preset.get("ranking") if preset.get("ranking") in [OVERALL, *PROFILES] else OVERALL
    state["ms_minimum"] = int(min(max(_number(preset.get("minimum")) or 0, 0), 95) // 5 * 5)
    state["ms_sectors"] = [s for s in preset.get("sectors") or [] if s in SECTORS]
    state["ms_illiquid"] = bool(preset.get("illiquid", False))
    bounds = {m: b for m, b in (preset.get("bounds") or {}).items()
              if m in METRIC_INFO and isinstance(b, (list, tuple)) and len(b) == 2}
    state["ms_metrics"] = list(bounds)
    for metric, (low, high) in bounds.items():
        state[f"ms_low_{metric}"], state[f"ms_high_{metric}"] = _number(low), _number(high)


def _preset_selected() -> None:
    name = st.session_state["ms_preset"]
    preset = {} if name == CUSTOM else BUILT_IN_PRESETS.get(name) or user_store.load(PRESETS_FILE).get(name)
    if isinstance(preset, dict):
        apply_preset(preset)


def _save_preset() -> None:
    try:
        name = user_store.clean_name(st.session_state.get("ms_preset_name", ""))
        if name == CUSTOM or name in BUILT_IN_PRESETS:
            raise ValueError(f"'{name}' is a built-in preset; choose another name.")
        user_store.save(PRESETS_FILE, {**user_store.load(PRESETS_FILE), name: current_preset()})
    except (ValueError, OSError) as exc:
        st.session_state["ms_preset_message"] = ("warning", str(exc))
        return
    st.session_state["ms_preset"], st.session_state["ms_preset_name"] = name, ""
    st.session_state["ms_preset_message"] = ("success", f"Saved preset '{name}'.")


def _delete_preset() -> None:
    name = st.session_state["ms_preset"]
    presets = user_store.load(PRESETS_FILE)
    if presets.pop(name, None) is not None:
        user_store.save(PRESETS_FILE, presets)
        st.session_state["ms_preset"] = CUSTOM
        st.session_state["ms_preset_message"] = ("success", f"Deleted preset '{name}'.")


def _render_presets() -> None:
    saved = user_store.load(PRESETS_FILE)
    options = [CUSTOM, *BUILT_IN_PRESETS, *sorted(n for n in saved if n not in BUILT_IN_PRESETS and n != CUSTOM)]
    if st.session_state.get("ms_preset") not in options:
        st.session_state["ms_preset"] = CUSTOM
    pick, menu = st.columns([3, 1], vertical_alignment="bottom")
    chosen = pick.selectbox("Preset", options, key="ms_preset", on_change=_preset_selected,
                            format_func=lambda n: f"{n} (saved)" if n in saved else n,
                            help="Fills in the filters below; change them freely afterwards. Custom resets them.")
    with menu.popover("Save preset", icon=":material/bookmark:", width="stretch"):
        st.text_input("Preset name", key="ms_preset_name", placeholder="e.g. Cheap industrials")
        st.button("Save current filters", key="ms_preset_save", on_click=_save_preset, width="stretch")
        if chosen in saved:
            st.button(f"Delete '{chosen}'", key="ms_preset_delete", on_click=_delete_preset, width="stretch")
    kind, text = st.session_state.pop("ms_preset_message", (None, ""))
    if kind:
        getattr(st, kind)(text)


# -- Charts -----------------------------------------------------------------
def _style(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(template="plotly_dark", paper_bgcolor=VIZ_SETTINGS["background"],
                      plot_bgcolor=VIZ_SETTINGS["background"], height=height, showlegend=False,
                      font={"family": VIZ_SETTINGS["font_family"], "color": VIZ_SETTINGS["text_color"], "size": 13},
                      margin={"l": 10, "r": 10, "t": 30, "b": 10})
    return fig


def metric_label(metric: str) -> str:
    return METRIC_INFO[metric][0] + (" (%)" if METRIC_INFO[metric][1] == "percent" else "")


def _scale(metric: str) -> int:
    return 100 if METRIC_INFO[metric][1] == "percent" else 1


def heatmap_figure(cards: pd.DataFrame) -> go.Figure:
    """Sector medians: the text is the value, the colour the standing among the sectors."""
    medians = sector_medians(cards, HEATMAP_METRICS)
    text = [["n/a" if pd.isna(v) else f"{v * _scale(m):.1f}" if _scale(m) == 100 else f"{v:.2f}"
             for m, v in row.items()] for _, row in medians.iterrows()]
    fig = go.Figure(go.Heatmap(
        z=sector_standing(medians).to_numpy(), x=[metric_label(m) for m in HEATMAP_METRICS], y=list(medians.index),
        text=text, texttemplate="%{text}", zmin=-1, zmax=1, xgap=2, ygap=2, showscale=False,
        colorscale=[[0, "#a8485c"], [0.5, "#2b2b2b"], [1, "#2f6fb5"]],
        hovertemplate="%{y}<br>%{x}: %{text}<extra></extra>"))
    fig.update_xaxes(side="top", tickangle=-35, showgrid=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _style(fig, 560)


def map_figure(cards: pd.DataFrame, x: str, y: str, sector: Optional[str] = None) -> go.Figure:
    """
    Two metrics against each other: companies of ``sector`` with its medians as lines, or the sector medians.

    The axes show the middle 96 % of companies; the rest would squeeze everything else into a corner.
    """
    if sector:
        points = cards[(cards["sector"] == sector) & cards[x].notna() & cards[y].notna()]
        hover = points["name"].fillna("") + " (" + points.index + ")"
    else:
        points = sector_medians(cards, list(dict.fromkeys([x, y]))).dropna()
        hover = pd.Series(points.index, index=points.index)
    fig = go.Figure(go.Scatter(
        x=points[x] * _scale(x), y=points[y] * _scale(y), mode="markers" if sector else "markers+text",
        text=hover if sector else points.index, textposition="top center", cliponaxis=bool(sector), customdata=list(points.index),
        marker={"size": 9 if sector else 13, "color": COLORS["info"],
                "opacity": 0.75 if sector else 1, "line": {"width": 1, "color": VIZ_SETTINGS["background"]}},
        hovertemplate=f"%{{text}}<br>{metric_label(x)}: %{{x:.2f}}<br>{metric_label(y)}: %{{y:.2f}}<extra></extra>"))
    if sector and len(points) >= 10:
        for metric, axis, add in ((x, fig.update_xaxes, fig.add_vline), (y, fig.update_yaxes, fig.add_hline)):
            values = points[metric] * _scale(metric)
            low, high = values.quantile(0.02), values.quantile(0.98)
            pad = (high - low) * 0.05 or 1
            axis(range=[low - pad, high + pad])
            add(values.median(), line={"color": "#8a8a8a", "width": 1, "dash": "dot"})
    fig.update_xaxes(title=metric_label(x), gridcolor=VIZ_SETTINGS["grid_color"], zeroline=False)
    fig.update_yaxes(title=metric_label(y), gridcolor=VIZ_SETTINGS["grid_color"], zeroline=False)
    return _style(fig, 560).update_layout(margin={"r": 70})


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
    if "Serious flags" in table:
        columns["Serious flags"] = st.column_config.NumberColumn(format="%.0f", help="Of the checks that the annual figures allow; the page of a company knows more")
        columns["Styles"] = st.column_config.TextColumn(help="At least 70% of the checks of the style passed")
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


def _render_value_run() -> None:
    """Fair values of the S&P 500 for today, stored in the value history (SPEC F52)."""
    symbols = value_run.members()
    if not symbols:
        return
    with st.expander("Value the S&P 500"):
        st.markdown("Runs the sector model of every member and adds price and fair value of today to its history "
                    "(Company Analysis, Valuation, History). A run takes 3 to 4 minutes.")
        todo = value_run.pending(symbols)
        st.write(f"Valued today: {len(symbols) - len(todo)} of {len(symbols)}.")
        if failed := st.session_state.pop("ms_value_failed", None):
            st.warning(f"No value for {len(failed)}: {', '.join(failed[:20])}{' ...' if len(failed) > 20 else ''}. "
                       "Start again to retry them.")
        if refused := st.session_state.pop("ms_value_refused", None):
            st.warning(refused)
        if config.OFFLINE_MODE:
            st.caption("Offline mode is on: only cached companies can be valued.")
        if not todo:
            return
        start, stop = st.columns(2)
        started = start.button("Value the S&P 500" if len(todo) == len(symbols) else f"Continue with {len(todo)}",
                               key="ms_value_run", icon=":material/play_arrow:")
        if not started:
            return
        # Any click reruns the page, which ends the run at its next progress step; finished companies are stored
        stop.button("Stop", key="ms_value_stop", icon=":material/stop:")
        bar = st.progress(0.0, text="Starting ...")
        try:
            st.session_state["ms_value_failed"] = value_run.run(
                todo, DataLoader(),
                lambda done, total, symbol: bar.progress(done / total, f"{symbol}: {done} of {total}"))
        except value_run.ProviderRefuses as exc:
            st.session_state["ms_value_refused"] = str(exc)
    st.rerun()


def _render_empty() -> None:
    st.info("The company universe has not been downloaded yet. The first download covers about 3,500 US-listed "
            "companies and takes around 6 minutes; later updates take 2 to 3. If it is interrupted, start it again: "
            "it continues where it stopped.")
    st.caption("Annual reports come from SEC EDGAR, which needs SEC_EDGAR_USER_AGENT in .env. "
               "Without it companies are listed but not rated.")
    _refresh_button("Download the universe")


def _metric_filters() -> Dict[str, Bounds]:
    labels = {key: metric_label(key) for key in METRIC_INFO}
    chosen = st.multiselect("Metric filters", list(METRIC_INFO), key="ms_metrics", format_func=labels.get,
                            placeholder="Add a metric to filter by it and show it in the table")
    bounds: Dict[str, Bounds] = {}
    for metric in chosen:
        scale = _scale(metric)
        for side in ("low", "high"):
            st.session_state.setdefault(f"ms_{side}_{metric}", None)
        low_column, high_column = st.columns(2)
        low = low_column.number_input(f"{labels[metric]}: from", key=f"ms_low_{metric}",
                                      help=METRIC_INFO[metric][3])
        high = high_column.number_input(f"{labels[metric]}: to", key=f"ms_high_{metric}")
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


def _render_companies(cards: pd.DataFrame) -> None:
    _render_presets()
    st.session_state.setdefault("ms_list", DEFAULT_LIST)
    st.session_state.setdefault("ms_minimum", 0)
    first, second, third = st.columns(3)
    universe = first.selectbox("List", LISTS, key="ms_list")
    ranking = second.selectbox("Rank by", [OVERALL, *PROFILES], key="ms_ranking")
    minimum = third.slider("Minimum score", 0, 95, step=5, key="ms_minimum")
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
        return
    table = with_styles_and_flags(display_table(found, ranking, list(bounds)))
    st.dataframe(table, hide_index=True, height=560, column_config=_column_config(table, ranking), key="ms_table")
    render_analyze_jump(found.index.tolist(), "ms", found["name"].to_dict())
    csv, js, _ = st.columns([1, 1, 3])
    name = f"scorecard_{cards.attrs.get('as_of')}"
    csv.download_button("Export CSV", lambda: export.to_csv(found), f"{name}.csv", "text/csv",
                        key="ms_csv", on_click="ignore", icon=":material/download:")
    js.download_button("Export JSON", lambda: export.to_json(found), f"{name}.json", "application/json",
                       key="ms_json", on_click="ignore", icon=":material/download:")


def _render_sectors(cards: pd.DataFrame) -> None:
    st.session_state.setdefault("ms_sector_list", DEFAULT_LIST)
    universe = st.selectbox("List", LISTS, key="ms_sector_list")
    listed = filter_companies(cards, universe)
    if listed.empty:
        st.info("This list has no companies in the snapshot.")
        return
    st.subheader("Sector heatmap")
    st.caption("Median company of each sector. Blue: stronger than most other sectors on this metric, red: weaker. "
               "For debt and volatility lower is stronger.")
    st.plotly_chart(heatmap_figure(listed), theme=None, key="ms_heatmap", config={"displaylogo": False})

    st.subheader("Sector map")
    metrics = list(METRIC_INFO)
    first, second, third = st.columns(3)
    scope = first.selectbox("Show", ["Sector medians", *SECTORS], key="ms_map_scope")
    x = second.selectbox("Horizontal", metrics, index=metrics.index("roe"), key="ms_map_x", format_func=metric_label)
    y = third.selectbox("Vertical", metrics, index=metrics.index("earnings_yield"), key="ms_map_y",
                        format_func=metric_label)
    sector = None if scope == "Sector medians" else scope
    figure = map_figure(listed, x, y, sector)
    symbols = list(figure.data[0].customdata) if figure.data[0].customdata is not None else []
    if not symbols:
        st.info("No company reports both metrics. Choose another pair.")
        return
    st.plotly_chart(figure, theme=None, key="ms_map", config={"displaylogo": False})
    if sector:
        st.caption(f"{len(symbols)} companies. Dotted lines: sector medians. The axes cover the middle 96 % of "
                   "companies; double-click the chart to see the outliers.")
        render_analyze_jump(symbols, "ms_map", listed["name"].to_dict())


def _listed(cards: pd.DataFrame, key: str, default: str = DEFAULT_LIST) -> pd.DataFrame:
    """Companies of the list chosen in the box with this key."""
    st.session_state.setdefault(key, default)
    return filter_companies(cards, st.selectbox("List", LISTS, key=key))


def _render_similar(cards: pd.DataFrame) -> None:
    render_similar(_listed(cards, "ms_similar_list"))


def _render_changes(cards: pd.DataFrame) -> None:
    dates = UniverseStore().snapshot_dates()
    if len(dates) < 2:
        st.info("There is one snapshot so far. Update the data on another day to see what changed.")
        return
    left, right = st.columns(2)
    after = left.selectbox("Compare the data of", dates[:-1], key="ms_changes_to")
    before = right.selectbox("with the data of", [d for d in dates if d < after], key="ms_changes_from")
    changes = compare_scorecards(load_scorecard(before), cards if after == dates[0] else load_scorecard(after))
    companies = changes["companies"]
    st.markdown(f"**{changes['from']} to {changes['to']}.** Added: {len(changes['added'])}, "
                f"removed: {len(changes['removed'])}, newly rated: {len(changes['newly_rated'])}, "
                f"no longer rated: {len(changes['no_longer_rated'])}, "
                f"new annual reports: {int(companies['new_report'].sum())}.")
    moved = companies[companies["rating_change"].abs() >= 0.5]
    moved = moved.loc[moved["rating_change"].abs().sort_values(ascending=False).index]
    if moved.empty:
        st.info("No rating changed by a point or more.")
    else:
        st.dataframe(pd.DataFrame({
            "Ticker": moved.index, "Name": moved["name"].to_numpy(), "Sector": moved["sector"].to_numpy(),
            "Before": moved["rating_before"].to_numpy(), "Now": moved["rating_after"].to_numpy(),
            "Change": moved["rating_change"].to_numpy(), "Main driver": moved["main_driver"].to_numpy(),
            "Price change (%)": moved["price_change"].to_numpy() * 100, "New report": moved["new_report"].to_numpy(),
        }), hide_index=True, height=480, key="ms_changes_table", column_config={
            "Before": st.column_config.NumberColumn(format="%.0f"), "Now": st.column_config.NumberColumn(format="%.0f"),
            "Change": st.column_config.NumberColumn(format="%+.0f"),
            "Price change (%)": st.column_config.NumberColumn(format="%+.1f")})
        st.caption("Ratings are ranks: a company can also move because others did.")
    for title, key, names in (("Added", "added", cards), ("Removed", "removed", None)):
        if changes[key]:
            with st.expander(f"{title}: {len(changes[key])}"):
                st.write(", ".join(f"{s} ({names.at[s, 'name']})" if names is not None else s for s in changes[key]))
    st.download_button("Export changes CSV", lambda: changes_csv(changes),
                       f"scorecard_changes_{changes['from']}_{changes['to']}.csv", "text/csv", key="ms_changes_csv",
                       on_click="ignore", icon=":material/download:")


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
    companies, tree, style, past, sectors, similar, changes, worked = st.tabs(
        ["Companies", "Map", "Styles", "By history", "Sectors", "Similar companies", "What changed", "Did it work"])
    with companies:
        _render_companies(cards)
    with tree:
        render_map(_listed(cards, "ms_tree_list", SP500))
    with style:
        render_styles(_listed(cards, "ms_style_list"))
    with past:
        render_by_history(_listed(cards, "ms_past_list"))
    with sectors:
        _render_sectors(cards)
    with similar:
        _render_similar(cards)
    with changes:
        _render_changes(cards)
    with worked:
        render_record()
    _render_method()
    _refresh_button("Update data")
    _render_value_run()
    st.caption("Sources: Yahoo Finance (quotes, prices), SEC EDGAR (annual reports), Wikipedia, CC BY-SA "
               "(S&P 500 members). For research and education only, not investment advice.")
