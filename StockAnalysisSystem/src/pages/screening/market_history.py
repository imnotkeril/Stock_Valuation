"""Ten years of every company for the pages: read once, counted again when a file changed (SPEC F65, F68)."""

from __future__ import annotations

import logging
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from StockAnalysisSystem.src import config
from StockAnalysisSystem.src.industry import sector_metrics as sm
from StockAnalysisSystem.src.pages.comparison.macro_view import _series
from StockAnalysisSystem.src.scoring import market_flags, styles
from StockAnalysisSystem.src.universe import fact_checks, history
from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.src.utils import history_store, sec_edgar

logger = logging.getLogger(__name__)

KEY = "ms_history_"
#: A fair value of ours older than this is not compared with today's price
MAX_VALUE_AGE_DAYS = 120


def _modified(path: Any) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner="Reading ten years of every company ...", max_entries=1)
def _history_table(universe: float, loaded: float, sectors: float, day: str) -> pd.DataFrame:
    """One row per company; the arguments renew the cache when a file changed. A copy on disk saves ten seconds after a start."""
    copy, state = history.store().path.with_name("market_table.parquet"), [universe, loaded, sectors, day[:7], *(_modified(Path(m.__file__)) for m in (fact_checks, history, styles))]
    if copy.exists():
        try:
            table = pd.read_parquet(copy)
            if table.attrs.get("state") == state:
                return table
        except (OSError, ValueError) as exc:
            logger.warning("The stored market table can not be read: %s", exc)
    table = _build_table()
    if len(table):
        table.attrs["state"] = state
        try:
            table.to_parquet(copy)
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("The market table can not be stored: %s", exc)
    return table


def _build_table() -> pd.DataFrame:
    snapshot = UniverseStore().load_snapshot()
    table = history.table(snapshot)
    if table.empty:
        return table
    table = styles.with_scheme(table)
    banks = sm.sector_table(snapshot.loc[table.index[table["scheme"] == sm.BANKS]], sm.BANKS)  # the ten years share column names with it
    wanted = [c for c in ("allowance_0", "loans_0") if c in banks]
    result = table.drop(columns=wanted, errors="ignore").join(banks[wanted])
    result.attrs["as_of"] = snapshot.attrs.get("as_of")
    return result


def inflation(years: int = 5) -> Optional[float]:
    """Growth of consumer prices a year; None without the series."""
    prices = _series().get("CPIAUCSL", pd.Series(dtype=float)).dropna()
    before = prices[prices.index <= prices.index[-1] - pd.DateOffset(years=years)] if len(prices) else prices
    return None if before.empty else float((prices.iloc[-1] / before.iloc[-1]) ** (1 / years) - 1)


@st.cache_data(show_spinner=False, max_entries=2)
def _results(universe: float, loaded: float, sectors: float, day: str, values: float, prices: Optional[float]) -> Optional[styles.Results]:
    table = _history_table(universe, loaded, sectors, day)
    if table.empty:
        return None
    known = history_store.latest_values(MAX_VALUE_AGE_DAYS)
    return styles.evaluate(table.assign(fair_value=known["fair_value"].reindex(table.index), inflation_5y=prices))


def market_table() -> pd.DataFrame:
    """Ten years of every company; empty before the download."""
    store = history.store()
    if not store.path.exists() or not history.price_months(store):
        return pd.DataFrame()
    return _history_table(_modified(UniverseStore().path), _modified(store.path), _modified(sm.store().path), date.today().isoformat())


def market_styles() -> Optional[styles.Results]:
    """Every style of every company; None before the market history was loaded."""
    if market_table().empty:
        return None
    return _results(_modified(UniverseStore().path), _modified(history.store().path), _modified(sm.store().path), date.today().isoformat(),
                    _modified(history_store.path()), inflation())


@st.cache_data(show_spinner=False, max_entries=1)
def _flags(universe: float, loaded: float, sectors: float, day: str) -> pd.DataFrame:
    return market_flags.count_flags(_history_table(universe, loaded, sectors, day))


def market_red_flags() -> pd.DataFrame:
    """Serious flags of every company as far as the market data goes; empty before the history was loaded."""
    if market_table().empty:
        return pd.DataFrame()
    return _flags(_modified(UniverseStore().path), _modified(history.store().path), _modified(sm.store().path), date.today().isoformat())


def our_values() -> pd.DataFrame:
    """Our last fair value of every company that has a recent one."""
    return history_store.latest_values(MAX_VALUE_AGE_DAYS)


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
@st.cache_data(ttl=600, show_spinner=False)
def _status(universe: float, loaded: float, day: str) -> Dict[str, Any]:
    return history.status(UniverseStore().load_snapshot())


def render_loader(prefix: str) -> bool:
    """What is loaded and the button that loads the rest. True when there is something to work with."""
    found = _status(_modified(UniverseStore().path), _modified(history.store().path), date.today().isoformat())
    there = not market_table().empty and found["ready"]
    due = found["frames_due"] + found["prices_due"]
    if not there:
        st.info(f"This needs ten years of every company: about {found['frames_due']} requests to SEC and the monthly prices of "
                f"{found['prices_due']:,} companies. The first download takes 10 to 15 minutes, later updates two or three. "
                "If it is interrupted, start it again: it continues where it stopped.", icon=":material/info:")
    if not due:
        return there
    if config.OFFLINE_MODE:
        st.caption("Offline mode is on: nothing can be downloaded.")
        return there
    if not sec_edgar.is_configured():
        st.caption(f"{sec_edgar.USER_AGENT_ENV} is not set in .env, so SEC can not be asked.")
        return there
    if not st.button("Update ten years of history" if there else "Load ten years of history", key=f"{KEY}{prefix}", icon=":material/download:"):
        return there
    bar, began = st.progress(0.0, text="Starting ..."), time.monotonic()

    def progress(stage: str, done: int, total: int) -> None:
        bar.progress(done / max(total, 1), text=f"{stage}: {done} of {total}, {(time.monotonic() - began) / 60:.0f} min")

    st.session_state[f"{KEY}result"] = history.refresh(UniverseStore().load_snapshot(), progress=progress)
    st.rerun()
    return there


def render_result() -> None:
    """What the last download could not get."""
    found = st.session_state.pop(f"{KEY}result", None)
    if not found:
        return
    missed = [text for count, text in ((found["frames_failed"], f"{found['frames_failed']} requests to SEC"),
                                       (found["without_prices"], f"the prices of {found['without_prices']} companies")) if count]
    if missed:
        st.caption(f"Not received: {' and '.join(missed)}. Start the update again to ask once more.")
