"""
Price targets and grades of brokers, firm by firm (SPEC AC55.1-AC55.3): what they say and how often it came true.

Input is the payload of ``DataLoader.get_broker_history``. An external opinion: it never feeds a valuation or a rating.

Targets are published on the share basis of their day. Yahoo mixes both bases around a split, so
:func:`on_todays_basis` divides by the later splits and checks the result against the price of the day.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from StockAnalysisSystem.src.utils.financial_data import to_float

#: Older targets are marked and stay out of the median
STALE_MONTHS = 12
#: A record needs at least this many targets whose twelve months are over
MIN_RECORD = 5
#: Within this many days of a split a target may already (or still) be on the other basis
SPLIT_WINDOW_DAYS = 60
#: Up to this many days before a split Yahoo has restated some targets and not others; nothing tells which
UNSURE_DAYS = 400
#: Smaller ratios (spin-offs) cannot be told apart from an optimistic target
MIN_SPLIT_RATIO = 1.9
#: A target this many times above or below the price is checked for the wrong basis
IMPLAUSIBLE_RATIO = 1.7

#: Former names and spellings -> the house of today; only renamed or absorbed firms, keys as in _key()
HOUSES: Dict[str, str] = {
    "b of a": "Bank of America", "bank of america": "Bank of America", "bofa": "Bank of America",
    "bank of america merrill lynch": "Bank of America", "merrill lynch": "Bank of America",
    "bernstein": "Bernstein", "sanford c bernstein": "Bernstein", "alliancebernstein": "Bernstein",
    "bnp paribas": "BNP Paribas", "bnp paribas exane": "BNP Paribas", "exane bnp paribas": "BNP Paribas",
    "citi": "Citigroup", "citigroup": "Citigroup",
    "citizens": "Citizens JMP", "citizens jmp": "Citizens JMP", "jmp": "Citizens JMP",
    "cowen": "TD Cowen", "td cowen": "TD Cowen",
    "deutsche bank": "Deutsche Bank",
    "evercore isi": "Evercore ISI", "isi": "Evercore ISI", "evercore": "Evercore ISI", "evercore partners": "Evercore ISI",
    "freedom broker": "Freedom Broker", "freedom": "Freedom Broker",
    "jp morgan": "JP Morgan", "jpmorgan": "JP Morgan", "jpmorgan chase": "JP Morgan",
    "keybanc": "KeyBanc",
    "leerink": "Leerink Partners", "leerink swann": "Leerink Partners", "svb leerink": "Leerink Partners",
    "svb": "Leerink Partners",
    "nomura": "Nomura", "nomura instinet": "Nomura",
    "piper sandler": "Piper Sandler", "piper jaffray": "Piper Sandler",
    "rbc": "RBC Capital", "rbc capital": "RBC Capital",
    "redburn": "Rothschild & Co Redburn", "redburn atlantic": "Rothschild & Co Redburn",
    "rothschild": "Rothschild & Co Redburn", "rothschild co redburn": "Rothschild & Co Redburn",
    "roth": "Roth Capital", "roth mkm": "Roth Capital",
    "stifel": "Stifel", "stifel nicolaus": "Stifel",
    "suntrust robinson humphrey": "Truist Securities", "truist": "Truist Securities",
}
#: Endings that do not tell firms apart
_SUFFIXES = re.compile(r"( (securities|capital markets|capital|group|partners|co|inc|llc|and co|and company))+$")

COLUMNS = ["date", "firm", "grade", "old_grade", "action", "target_action", "target", "old_target", "change"]


# ---------------------------------------------------------------------------
# Names and share basis
# ---------------------------------------------------------------------------
def _key(name: str) -> str:
    text = re.sub(r"[^a-z0-9 ]", " ", str(name).lower().replace("&", " "))
    return re.sub(r"\s+", " ", text).strip()


def house(name: str) -> str:
    """One name per firm; unknown names stay as published."""
    key = _key(name)
    short = _SUFFIXES.sub("", key)
    return HOUSES.get(key) or HOUSES.get(short) or str(name).strip()


def on_todays_basis(target: Optional[float], day: pd.Timestamp, splits: Sequence[Tuple[pd.Timestamp, float]],
                    price: Optional[float]) -> Optional[float]:
    """
    ``target`` of ``day`` in shares of today; ``price`` is the split-adjusted close of that day.

    Close to a split the published figure can be on either basis. The other one is taken only when the normal reading is
    far from the price and the other one is nearer. Longer before a split the two cannot be told apart (a restated
    target of Apple looks like an honest target of a pessimist on Tesla), so there such a figure is dropped.
    """
    if target is None or target <= 0:
        return None
    factor = math.prod(ratio for when, ratio in splits if when > day)
    value = target / factor
    if not price or price <= 0:
        return value

    def distance(x: float) -> float:
        return abs(math.log(x / price))

    if distance(value) > math.log(IMPLAUSIBLE_RATIO):
        for when, ratio in splits:
            days_before = (when - day).days
            if not -SPLIT_WINDOW_DAYS <= days_before <= UNSURE_DAYS or max(ratio, 1 / ratio) < MIN_SPLIT_RATIO:
                continue
            other = value * ratio if when > day else value / ratio
            if distance(other) < distance(value):
                if days_before > SPLIT_WINDOW_DAYS:
                    return None
                value = other
    return value


# ---------------------------------------------------------------------------
# Table of targets
# ---------------------------------------------------------------------------
def _days(values: Any) -> pd.DatetimeIndex:
    index = pd.DatetimeIndex(pd.to_datetime(values))
    return (index.tz_localize(None) if index.tz is not None else index).normalize()


def _daily(prices: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Close, high and low by calendar day, oldest first."""
    if prices is None or prices.empty or "Close" not in prices:
        return pd.DataFrame(columns=["Close", "High", "Low"], dtype=float)
    frame = pd.DataFrame({c: prices[c if c in prices else "Close"].to_numpy(dtype=float) for c in ("Close", "High", "Low")},
                         index=_days(prices.index))
    return frame[frame["Close"] > 0].sort_index()


def _close_on(daily: pd.DataFrame, day: pd.Timestamp) -> Optional[float]:
    """Last close on or before ``day``; None when the prices begin later or stop long before."""
    position = daily.index.searchsorted(day, side="right") - 1
    if position < 0 or (day - daily.index[position]).days > 10:
        return None
    return float(daily["Close"].iloc[position])


def target_history(payload: Mapping[str, Any], prices: Optional[pd.DataFrame]) -> pd.DataFrame:
    """
    Every statement of a broker, newest first, on today's share basis (columns ``COLUMNS``; missing targets are NaN).

    ``change`` is the new target against the old one. Of several statements of a firm on one day the last counts.
    """
    splits = [(pd.Timestamp(day), float(ratio)) for day, ratio in payload.get("splits") or [] if ratio]
    daily = _daily(prices)
    rows = []
    for stamp, firm, grade, old_grade, action, target_action, target, old_target in payload.get("grades") or []:
        time = pd.Timestamp(stamp)
        time = time.tz_localize(None) if time.tzinfo else time
        day = time.normalize()
        close = _close_on(daily, day)
        new, old = (on_todays_basis(to_float(x), day, splits, close) for x in (target, old_target))
        rows.append({"time": time, "date": day, "firm": house(firm), "grade": grade or None, "old_grade": old_grade or None,
                     "action": action, "target_action": target_action, "target": new, "old_target": old,
                     "change": new / old - 1 if new and old else None})
    frame = pd.DataFrame(rows, columns=["time"] + COLUMNS).sort_values("time", kind="stable")
    frame = frame.drop_duplicates(["date", "firm"], keep="last").iloc[::-1].reset_index(drop=True)
    return frame[COLUMNS].astype({"target": float, "old_target": float, "change": float})


def current_targets(history: pd.DataFrame, price: Optional[float], fair_value: Optional[float],
                    today: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """
    The last target of every firm, newest first, with the latest grade.

    Adds ``to_price`` and ``to_value`` (target against the price and against our value) and ``stale`` (older than twelve
    months). A firm that withdrew its target or never gave one is left out.
    """
    today = (today or pd.Timestamp.now()).normalize()
    rows = []
    for _, statements in history.groupby("firm", sort=False):  # newest first
        given = statements[statements["target"].notna()]
        if given.empty or (statements.loc[: given.index[0], "target_action"] == "Removes").any():
            continue
        row = given.iloc[0].to_dict()
        row["grade"] = next((g for g in statements["grade"] if g), None)
        row["to_price"] = row["target"] / price - 1 if price else None
        row["to_value"] = row["target"] / fair_value - 1 if fair_value and fair_value > 0 else None
        row["stale"] = row["date"] < today - pd.DateOffset(months=STALE_MONTHS)
        rows.append(row)
    frame = pd.DataFrame(rows, columns=COLUMNS + ["to_price", "to_value", "stale"])
    return frame.sort_values("date", ascending=False, kind="stable").reset_index(drop=True)


def target_summary(current: pd.DataFrame) -> Dict[str, Any]:
    """Median, lowest and highest of the targets that are not stale; ``count`` 0 without any."""
    fresh = current[~current["stale"].astype(bool)]["target"] if not current.empty else pd.Series(dtype=float)
    if fresh.empty:
        return {"count": 0, "median": None, "low": None, "high": None}
    return {"count": len(fresh), "median": float(fresh.median()), "low": float(fresh.min()), "high": float(fresh.max())}


def median_path(history: pd.DataFrame, start: pd.Timestamp) -> pd.Series:
    """Middle target at every month end since ``start``: the last target per firm of the twelve months before."""
    given = history[history["target"].notna()]
    if given.empty:
        return pd.Series(dtype=float)
    months = pd.date_range(start, given["date"].max(), freq="ME").union([given["date"].max()])
    values = {}
    for month in months:
        known = given[(given["date"] <= month) & (given["date"] >= month - pd.DateOffset(months=STALE_MONTHS))]
        if not known.empty:
            values[month] = float(known.drop_duplicates("firm")["target"].median())  # newest first
    return pd.Series(values, dtype=float)


# ---------------------------------------------------------------------------
# Record
# ---------------------------------------------------------------------------
def outcomes(history: pd.DataFrame, prices: Optional[pd.DataFrame]) -> pd.DataFrame:
    """
    Targets whose twelve months are over: ``error`` |P(12m) / target - 1|, ``no_change`` |P(12m) / P(0) - 1| and
    ``touched`` (the price reached the target within the twelve months, by the high or low of a day).
    """
    daily = _daily(prices)
    rows = []
    for row in history[history["target"].notna()].itertuples():
        start, end = _close_on(daily, row.date), row.date + pd.DateOffset(years=1)
        if start is None or daily.index[-1] < end:
            continue
        final = _close_on(daily, end)
        if final is None:
            continue
        path = daily.loc[(daily.index > row.date) & (daily.index <= end)]
        touched = path["High"].max() >= row.target if row.target >= start else path["Low"].min() <= row.target
        rows.append({"firm": row.firm, "date": row.date, "error": abs(final / row.target - 1),
                     "no_change": abs(final / start - 1), "touched": bool(touched)})
    return pd.DataFrame(rows, columns=["firm", "date", "error", "no_change", "touched"])


def record(results: pd.DataFrame) -> pd.DataFrame:
    """
    Record per firm on this company, smallest error first: ``targets``, ``since``, median ``error`` and ``no_change``,
    ``touched`` (share) and ``better`` (closer than "the price stays"). Firms with fewer than MIN_RECORD targets are left out.
    """
    rows = [{"firm": firm, "targets": len(group), "since": group["date"].min(), **_medians(group)}
            for firm, group in results.groupby("firm") if len(group) >= MIN_RECORD]
    frame = pd.DataFrame(rows, columns=["firm", "targets", "since", "error", "no_change", "touched", "better"])
    return frame.sort_values("error").reset_index(drop=True)


def record_of_all(results: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """The same figures over all firms together; None with fewer than MIN_RECORD targets."""
    if len(results) < MIN_RECORD:
        return None
    return {"targets": len(results), "firms": results["firm"].nunique(), "since": results["date"].min(), **_medians(results)}


def _medians(group: pd.DataFrame) -> Dict[str, Any]:
    error, no_change = float(group["error"].median()), float(group["no_change"].median())
    return {"error": error, "no_change": no_change, "touched": float(group["touched"].mean()), "better": error < no_change}


# ---------------------------------------------------------------------------
# Estimates
# ---------------------------------------------------------------------------
PERIODS = {"0q": "This quarter", "+1q": "Next quarter", "0y": "This fiscal year", "+1y": "Next fiscal year"}
#: Column of Yahoo -> days back
TREND_COLUMNS = {"current": 0, "7daysAgo": 7, "30daysAgo": 30, "60daysAgo": 60, "90daysAgo": 90}


def estimate_changes(payload: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """
    Earnings per share expected per period: ``eps`` {days back: value}, ``change_90`` as a fraction of the older figure
    (None when that is not positive), revisions ``up_30`` and ``down_30``, ``currency``.
    """
    trend, revisions = payload.get("eps_trend") or {}, payload.get("eps_revisions") or {}
    rows = []
    for period, label in PERIODS.items():
        eps = {days: to_float((trend.get(period) or {}).get(column)) for column, days in TREND_COLUMNS.items()}
        if eps[0] is None:
            continue
        counts = revisions.get(period) or {}
        before = eps[90]
        rows.append({"period": label, "eps": eps, "change_90": eps[0] / before - 1 if before and before > 0 else None,
                     "up_30": _count(counts.get("upLast30days")), "down_30": _count(counts.get("downLast30days")),
                     "currency": (trend.get(period) or {}).get("currency")})
    return rows


def revenue_estimates(payload: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Expected revenue per period: ``average``, ``low``, ``high``, ``growth`` to the year before, ``analysts``, ``currency``."""
    table = payload.get("revenue_estimate") or {}
    rows = []
    for period, label in PERIODS.items():
        row = table.get(period) or {}
        if to_float(row.get("avg")) is None:
            continue
        rows.append({"period": label, "average": to_float(row["avg"]), "low": to_float(row.get("low")),
                     "high": to_float(row.get("high")), "growth": to_float(row.get("growth")),
                     "analysts": _count(row.get("numberOfAnalysts")), "currency": row.get("currency")})
    return rows


def _count(value: Any) -> Optional[int]:
    number = to_float(value)
    return int(number) if number is not None and np.isfinite(number) else None
