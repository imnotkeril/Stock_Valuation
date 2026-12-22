"""
Company events: next earnings and dividend dates, and how the price reacted to past reports (SPEC AC27.4).

A report published after the close moves the price on the next trading day, one published before the open on
the same day. When the time is unknown the two-day move around the date is used.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

import pandas as pd

from StockAnalysisSystem.src.utils.financial_data import to_float

EXCHANGE_TZ = "America/New_York"
MARKET_CLOSE_HOUR = 16
DRIFT_DAYS = 5
COLUMNS = ["date", "timing", "estimate", "reported", "surprise", "move", "sector_move", "excess", "drift"]


def _report_time(text: Any) -> Optional[pd.Timestamp]:
    """Exchange-local naive time of a report."""
    stamp = pd.to_datetime(text, errors="coerce")
    if pd.isna(stamp):
        return None
    return stamp.tz_convert(EXCHANGE_TZ).tz_localize(None) if stamp.tzinfo else stamp


def upcoming_events(extras: Mapping[str, Any], today: Optional[pd.Timestamp] = None) -> List[Dict[str, Any]]:
    """``{event, date, days}`` from today on, soonest first. The earnings date is an estimate until confirmed."""
    today = pd.Timestamp(today or pd.Timestamp.now()).normalize()
    calendar = extras.get("calendar") or {}
    dates = {"Ex-dividend date": [calendar.get("ex_dividend")], "Dividend payment": [calendar.get("dividend_payment")],
             "Earnings report": [calendar.get("earnings"), *(row[0] for row in extras.get("earnings") or [])]}
    events = []
    for name, candidates in dates.items():
        found = [t.normalize() for t in map(_report_time, candidates) if t is not None and t.normalize() >= today]
        if found:
            events.append({"event": name, "date": min(found), "days": (min(found) - today).days})
    return sorted(events, key=lambda e: e["date"])


def _move(close: pd.Series, first: int, last: int) -> Optional[float]:
    """Return from the close of position ``first`` to that of ``last``; None outside the history."""
    if first < 0 or last >= len(close) or not close.iloc[first] > 0:
        return None
    return float(close.iloc[last] / close.iloc[first] - 1)


def earnings_reactions(earnings: Optional[List[List[Any]]], close: pd.Series,
                       sector_close: Optional[pd.Series] = None) -> pd.DataFrame:
    """
    One row per published report inside the price history, newest first.

    ``move`` is the price change on the reaction day, ``excess`` the part above the sector ETF and ``drift``
    the change over the five trading days after it.
    """
    close = close.dropna().sort_index()
    sector = sector_close.dropna().sort_index() if sector_close is not None else pd.Series(dtype=float)
    rows = []
    for text, estimate, reported, surprise in earnings or []:
        when, reported = _report_time(text), to_float(reported)
        if when is None or reported is None or close.empty:
            continue
        day = when.normalize()
        if when == day:
            timing, before, after = "Unknown", close.index.searchsorted(day) - 1, close.index.searchsorted(day) + 1
        elif when.hour >= MARKET_CLOSE_HOUR:
            timing = "After close"
            after = close.index.searchsorted(day, side="right")
            before = after - 1
        else:
            timing = "Before open" if when.hour < 10 else "During trading"
            after = close.index.searchsorted(day)
            before = after - 1
        move = _move(close, before, after)
        if move is None:
            continue
        sector_move = None
        if not sector.empty:
            start, end = sector.index.searchsorted(close.index[before]), sector.index.searchsorted(close.index[after])
            if end < len(sector) and sector.index[start] == close.index[before] and sector.index[end] == close.index[after]:
                sector_move = _move(sector, start, end)
        rows.append({
            "date": day, "timing": timing, "estimate": to_float(estimate), "reported": reported,
            "surprise": to_float(surprise), "move": move, "sector_move": sector_move,
            "excess": None if sector_move is None else move - sector_move,
            "drift": _move(close, after, after + DRIFT_DAYS),
        })
    frame = pd.DataFrame(rows, columns=COLUMNS)
    return frame.sort_values("date", ascending=False).reset_index(drop=True)


def reaction_summary(reactions: pd.DataFrame) -> Dict[str, Any]:
    """Beat rate, typical move and the average move after beats and misses; empty without reports."""
    if reactions.empty:
        return {}
    known = reactions[reactions["estimate"].notna()]
    beats, misses = known[known["reported"] > known["estimate"]], known[known["reported"] < known["estimate"]]

    def mean(frame: pd.DataFrame) -> Optional[float]:
        return float(frame["move"].mean()) if len(frame) else None

    return {"reports": len(reactions), "with_estimate": len(known), "beats": len(beats), "misses": len(misses),
            "beat_rate": len(beats) / len(known) if len(known) else None,
            "typical_move": float(reactions["move"].abs().median()), "largest_move": float(reactions["move"].abs().max()),
            "after_beat": mean(beats), "after_miss": mean(misses)}
