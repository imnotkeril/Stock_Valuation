"""
Figures of a company as they were known on any past day (SPEC rule R3).

* A figure counts from the day its filing was made. A restatement replaces it only from the day of the restated filing.
* Flows are sums of the last twelve months (:mod:`trailing`), balances are those of the last report.
* Share counts are on today's split basis, like the prices of Yahoo Finance: a count is restated for the splits after the
  filing it stands in. Price times shares is therefore the market value of that day.

The split arithmetic and the checks of the share count are those of the historical test (``scoring/validation.py``).
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import pandas as pd

from StockAnalysisSystem.src.models.trailing import TrailingYears
from StockAnalysisSystem.src.scoring import validation

COLUMNS = ["item", "filed", "end", "value"]
SHARES = "diluted_shares"
#: An annual report is followed by the next one within a year and a quarter; an older figure describes another company
STALE_DAYS = 460
EMPTY = pd.Series(dtype=float, index=pd.DatetimeIndex([]))


def split_series(splits: Optional[Sequence[Sequence[Any]]]) -> pd.Series:
    """``[[date, ratio]]`` of the data loader as a series by day."""
    found = {pd.Timestamp(day).tz_localize(None).normalize(): float(ratio) for day, ratio in splits or [] if ratio}
    return pd.Series(found, dtype=float).sort_index()


def known_figures(years: TrailingYears, items: Sequence[str], splits: Optional[Sequence[Sequence[Any]]] = None) -> pd.DataFrame:
    """
    Every value of ``items`` with the day it became known: ``item, filed, end, value``, oldest first. ``end`` is the end of
    the period. A value that a later filing only repeats is not listed again.
    """
    periods = sorted((r.filed, r.end) for r in years.reports(10 ** 6))
    factors = split_series(splits)
    rows: List[Tuple[str, str, pd.Timestamp, float]] = []
    last = dict.fromkeys(items)
    for filed in years.filing_days:
        ends = [end for day, end in periods if day <= filed]
        if not ends:
            continue
        end, known = max(ends), years.known(filed)
        for item in items:
            value = _shares(known, end, factors) if item == SHARES else known.level(item, end)
            if value is not None and (end, value) != last[item]:
                last[item] = (end, value)
                rows.append((item, filed, end, value))
    table = pd.DataFrame(rows, columns=COLUMNS)
    return table.assign(filed=pd.to_datetime(table["filed"]), end=pd.to_datetime(table["end"]))


def _shares(known: TrailingYears, end: pd.Timestamp, splits: pd.Series) -> Optional[float]:
    found = known.average_shares(end)
    if found is None:
        return None
    filed, count = found
    return count * float(validation.split_factor(splits, pd.Series([pd.Timestamp(filed)])).iloc[0])


def on_days(table: pd.DataFrame, days: pd.DatetimeIndex, items: Sequence[str] = ()) -> pd.DataFrame:
    """
    What was known on each of ``days`` (ascending), one column per item. Missing before the first filing and when out of
    date; ``items`` names columns that must be there even without any figure.
    """
    wanted = pd.DataFrame({"day": pd.DatetimeIndex(days).astype("datetime64[ns]")})
    found = {item: float("nan") for item in items}
    for item, rows in table.groupby("item", sort=False):
        rows = rows.assign(filed=rows["filed"].astype("datetime64[ns]")).sort_values("filed", kind="stable")
        joined = pd.merge_asof(wanted, rows, left_on="day", right_on="filed")
        fresh = (joined["day"] - joined["end"]).dt.days <= STALE_DAYS
        found[item] = joined["value"].where(fresh).to_numpy()
    return pd.DataFrame(found, index=pd.DatetimeIndex(days))


def market_value(known: pd.DataFrame, close: pd.Series, market_cap_now: Optional[float]) -> pd.Series:
    """
    Price times shares on every day of ``known`` (a result of :func:`on_days` for the days of ``close``).

    Empty when the latest one is far from today's market value: the report then counts another class of shares
    (Berkshire Hathaway) or another unit. Single counts that are far too high are errors of one filing and are left out.
    """
    if SHARES not in known or not market_cap_now or close.dropna().empty:
        return EMPTY.copy()
    shares = known[SHARES]
    shares_now = market_cap_now / float(close.dropna().iloc[-1])
    shares = shares.where(shares <= validation.MAX_SHARES_RATIO * shares_now)
    value = (shares * close).dropna()
    low, high = validation.UNIT_CHECK
    return value if len(value) and low < float(value.iloc[-1]) / market_cap_now < high else EMPTY.copy()
