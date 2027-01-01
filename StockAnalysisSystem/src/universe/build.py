"""
Refresh of the universe snapshot: quotes -> SEC frames -> prices -> one row per company.

Interrupted runs continue where they stopped: stored SEC frames and the price statistics of the day are skipped.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set

import pandas as pd

from StockAnalysisSystem.src import config
from StockAnalysisSystem.src.universe import fact_checks, sources
from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.src.utils import sec_edgar

logger = logging.getLogger(__name__)

Progress = Callable[[str, int, int], None]

#: Frames of periods that ended this long ago hardly change any more
SETTLED_DAYS = 550
RECENT_FRAME_TTL_DAYS = 7
SETTLED_FRAME_TTL_DAYS = 180
#: The newest annual report may be this old before the fundamentals count as stale
MAX_REPORT_AGE_DAYS = 550
#: Periods must lie this close to a whole number of years before the latest one (52/53-week years)
YEAR_TOLERANCE_DAYS = 45
MAX_LAG_YEARS = 3
MIN_DOLLAR_VOLUME = 1e6


class RefreshError(RuntimeError):
    """The snapshot could not be built; the previous one is untouched."""


def _silent(stage: str, done: int, total: int) -> None:
    """Default progress callback."""


def due_frames(store: UniverseStore, specs: Sequence[sources.FrameSpec], today: date) -> List[sources.FrameSpec]:
    """Those of ``specs`` that are missing or out of date."""
    due = []
    for spec in specs:
        age = store.frame_age_days(spec.concept, spec.period)
        settled = (today - spec.period_end).days > SETTLED_DAYS
        if age is None or age > (SETTLED_FRAME_TTL_DAYS if settled else RECENT_FRAME_TTL_DAYS):
            due.append(spec)
    return due


def refresh_frames(store: UniverseStore, today: date, progress: Progress = _silent,
                   specs: Optional[Sequence[sources.FrameSpec]] = None) -> Dict[str, int]:
    """Download missing or outdated SEC frames, those of the snapshot by default. A failed frame is retried by the next run."""
    due = due_frames(store, sources.frame_specs(today) if specs is None else specs, today)
    failed = 0
    for i, spec in enumerate(due, start=1):  # sequential: about 2 requests/s, SEC allows 10
        try:
            store.save_frame(spec.concept, spec.period, spec.item, spec.priority, sources.fetch_frame(spec))
        except Exception as exc:  # noqa: BLE001 - network, HTTP or JSON: skip this frame only
            failed += 1
            logger.warning("SEC frame %s %s failed: %s", spec.concept, spec.period, exc)
        progress("SEC fundamentals", i, len(due))
    return {"frames_due": len(due), "frames_failed": failed}


def confirm_profits(store: UniverseStore, ciks: Set[int]) -> int:
    """
    Read the net incomes that look like a unit error (``fact_checks``) in the annual reports of these companies, one request each.

    Former registrants of the companies are read too. Returns the number of requests that failed; the next run asks for them again.
    """
    ciks = ciks | {sources.PREDECESSOR_CIKS[c] for c in ciks if c in sources.PREDECESSOR_CIKS}
    due: Dict[int, Set[str]] = {}
    for cik, end in fact_checks.to_confirm(store.raw_facts("WHERE item IN ('net_income', 'revenue', 'total_assets')")):
        if cik in ciks:
            due.setdefault(cik, set()).add(end)
    concept, failed = sources.DURATION_CONCEPTS["net_income"][0], 0
    for cik, ends in due.items():
        try:
            store.save_facts("net_income", fact_checks.CONFIRMED, [row for row in sources.fetch_annual(cik, concept) if row[1] in ends])
        except Exception as exc:  # noqa: BLE001 - network, HTTP or JSON: the figure stays missing
            failed += 1
            logger.warning("Annual reports of CIK %s failed: %s", cik, exc)
    return failed


def refresh_prices(store: UniverseStore, symbols: Sequence[str], as_of: str, progress: Progress = _silent) -> int:
    """Price statistics in batches; returns the number of symbols without usable prices."""
    done = store.price_stat_symbols(as_of)
    todo = [s for s in symbols if s not in done]
    missing = 0
    for start in range(0, len(todo), sources.PRICE_BATCH):
        batch = todo[start:start + sources.PRICE_BATCH]
        try:
            closes = sources.fetch_closes(batch)
        except Exception as exc:  # noqa: BLE001 - one failed batch must not stop the refresh
            logger.warning("Price batch failed: %s", exc)
            closes = pd.DataFrame()
        stats = {s: sources.price_statistics(closes[s]) for s in batch if s in closes.columns}
        stats = {s: row for s, row in stats.items() if row}
        store.save_price_stats(as_of, stats)
        missing += len(batch) - len(stats)
        progress("Prices", min(start + len(batch), len(todo)), len(todo))
    return missing


def fundamentals_table(facts: pd.DataFrame, today: date) -> pd.DataFrame:
    """
    One row per CIK with columns ``<item>_<lag>`` (lag 0 = latest fiscal year, 1 = the year before ...).

    The latest year is the newest period with net income or revenue; balance sheet values must lie on
    the same period ends. Companies whose latest report is too old are left out.
    """
    if facts.empty:
        return pd.DataFrame()
    anchor = facts[facts["item"].isin(["net_income", "revenue"])].groupby("cik")["period_end"].max()
    anchor = anchor[(pd.Timestamp(today) - anchor).dt.days <= MAX_REPORT_AGE_DAYS]
    table = by_years_back(facts, anchor)
    table["fiscal_year_end"] = anchor.dt.strftime("%Y-%m-%d")
    return table


def by_years_back(facts: pd.DataFrame, anchor: pd.Series, max_lag: int = MAX_LAG_YEARS) -> pd.DataFrame:
    """One row per CIK with columns ``<item>_<lag>``, counted back from the fiscal year end in ``anchor``."""
    data = facts[facts["cik"].isin(anchor.index)].copy()
    days = (data["cik"].map(anchor) - data["period_end"]).dt.days
    data["lag"] = (days / 365.25).round().astype(int)
    data["distance"] = (days - data["lag"] * 365.25).abs()
    data = data[(data["distance"] <= YEAR_TOLERANCE_DAYS) & data["lag"].between(0, max_lag)]
    data = data.sort_values("distance").drop_duplicates(["cik", "item", "lag"])
    data["column"] = data["item"] + "_" + data["lag"].astype(str)
    table = data.pivot(index="cik", columns="column", values="value")
    table.columns.name = None
    return table


def assemble(quotes: Sequence[Mapping[str, Any]], cik_map: Mapping[str, int], fundamentals: pd.DataFrame,
             prices: Mapping[str, Mapping[str, Any]], sp500: Set[str]) -> List[Dict[str, Any]]:
    """Join all inputs into snapshot rows and set the universe flags."""
    frame = pd.DataFrame(list(quotes))
    frame["cik"] = frame["symbol"].map(cik_map)
    # The most traded line of a company represents it; other classes and preferred shares are secondary
    frame["_value"] = (frame["price"] * frame["avg_volume"].fillna(0)).astype(float)
    order = frame.sort_values("_value", ascending=False)
    with_cik = order[order["cik"].notna()]
    primary = set(with_cik.drop_duplicates("cik")["symbol"]) | set(order[order["cik"].isna()]["symbol"])
    frame["secondary_class"] = ~frame["symbol"].isin(primary)
    frame["dollar_volume"] = frame["_value"]
    frame["illiquid"] = frame["_value"] < MIN_DOLLAR_VOLUME
    frame["in_sp500"] = frame["symbol"].isin(sp500)
    ranked = frame[~frame["secondary_class"]]["market_cap"].rank(ascending=False, method="first")
    frame["cap_rank"] = ranked.reindex(frame.index)
    if not fundamentals.empty:
        inherited = {new: old for new, old in sources.PREDECESSOR_CIKS.items()
                     if new not in fundamentals.index and old in fundamentals.index}
        fundamentals = pd.concat([fundamentals, fundamentals.loc[list(inherited.values())].set_axis(list(inherited))])
        frame = frame.merge(fundamentals, how="left", left_on="cik", right_index=True)
    else:
        frame["fiscal_year_end"] = None
    frame["no_fundamentals"] = frame["fiscal_year_end"].isna()
    stats = pd.DataFrame.from_dict(dict(prices), orient="index")
    if not stats.empty:
        frame = frame.merge(stats, how="left", left_on="symbol", right_index=True)
    frame = frame.drop(columns="_value").astype(object)
    return frame.where(frame.notna(), None).to_dict("records")


def refresh_universe(store: Optional[UniverseStore] = None, today: Optional[date] = None,
                     progress: Progress = _silent) -> Dict[str, Any]:
    """
    Build the snapshot of today and return a summary (row counts, coverage, failures).

    Raises:
        RefreshError: offline mode, or the company list is incomplete.
    """
    if config.OFFLINE_MODE:
        raise RefreshError("Offline mode is on: the last stored snapshot stays in use.")
    store, today = store or UniverseStore(), today or date.today()
    as_of = today.isoformat()
    quotes: Dict[str, Dict[str, Any]] = {}
    for i, sector in enumerate(sources.YAHOO_SECTORS, start=1):
        try:
            for row in sources.fetch_quotes(sector):
                quotes.setdefault(row["symbol"], row)
        except Exception as exc:  # a list without a whole sector would distort every rank
            raise RefreshError(f"Company list for {sector} is unavailable: {exc}") from exc
        progress("Company list", i, len(sources.YAHOO_SECTORS))
    if not quotes:
        raise RefreshError("The company list came back empty.")

    warnings: List[str] = []
    cik_map = sources.fetch_cik_map()
    frames = {"frames_due": 0, "frames_failed": 0}
    if sec_edgar.is_configured():
        frames = refresh_frames(store, today, progress)
        frames["frames_failed"] += confirm_profits(store, {cik_map[s] for s in quotes if s in cik_map})
        if frames["frames_failed"]:
            warnings.append(f"{frames['frames_failed']} SEC requests failed; run the refresh again to complete them.")
    else:
        warnings.append(f"{sec_edgar.USER_AGENT_ENV} is not set: no fundamentals, so no ratings.")
    try:
        sp500 = sources.fetch_sp500()
    except Exception as exc:  # noqa: BLE001 - membership is optional
        logger.warning("S&P 500 list unavailable: %s", exc)
        warnings.append("The S&P 500 list is unavailable.")
        sp500 = set()
    without_prices = refresh_prices(store, list(quotes), as_of, progress)
    rows = assemble(list(quotes.values()), cik_map,
                    fundamentals_table(store.load_facts(), today), store.load_price_stats(as_of), sp500)
    store.save_snapshot(as_of, rows)
    return {"as_of": as_of, "companies": len(rows),
            "with_fundamentals": sum(not r["no_fundamentals"] for r in rows),
            "sp500": sum(bool(r["in_sp500"]) for r in rows),
            "secondary_classes": sum(bool(r["secondary_class"]) for r in rows),
            "illiquid": sum(bool(r["illiquid"]) for r in rows),
            "without_prices": without_prices, **frames, "warnings": warnings}
