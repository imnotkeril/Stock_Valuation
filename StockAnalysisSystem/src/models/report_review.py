"""
What a report brought, part by part (SPEC F59): figures for the page after each report.

Every part belongs to the report that is looked at. A part without data is None or empty and never filled with older
figures. The figures are those known on the day the report was filed. Nothing here feeds a valuation or a rating.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import median
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.models import thesis
from StockAnalysisSystem.src.models.trailing import Figures, Report
from StockAnalysisSystem.src.utils import guidance

#: Reports the user can choose from
SHOWN = 8
#: Reports the usual change of a figure is taken from (five years), and the fewest that make a norm
NORM_REPORTS, MIN_CHANGES = 20, 8
LARGEST = 5
BROKER_DAYS = 14
#: A report may be filed this long after the end of its period, and its results a little after the filing
LONGEST_WAIT_DAYS, LATE_DAYS = 120, 5
_SAME_NEWS_DAYS = 4
#: Yahoo needs a few days to show the new statements, so a value stored at once may still rest on the old ones
SETTLED_DAYS = 7
#: A smaller move of the risk-free rate is not named as a reason
RATE_STEP = 0.001


# ---------------------------------------------------------------------------
# One report, its filing, its release and the day the market heard of it
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Moment:
    """``published`` is the day of the results: the earnings date, else the release, else the filing."""

    report: Report
    release: Optional[Mapping[str, Any]] = None
    reaction: Optional[Mapping[str, Any]] = None  # row of events.earnings_reactions

    @property
    def published(self) -> Optional[pd.Timestamp]:
        if self.reaction is not None:
            return pd.Timestamp(self.reaction["date"])
        day = self.release["filed"] if self.release else self.report.filed
        return pd.Timestamp(day) if day else None


def match(report: Report, releases: Sequence[Mapping[str, Any]], reactions: pd.DataFrame) -> Moment:
    """
    The release (form 8-K, item 2.02) and the earnings date that belong to a report: both lie between the end of its
    period and its filing. Of several releases the one next to the earnings date counts, else the last before the filing.
    """
    filed = pd.Timestamp(report.filed) if report.filed else report.end + pd.Timedelta(days=LONGEST_WAIT_DAYS)
    until = filed + pd.Timedelta(days=LATE_DAYS)
    near = sorted((r for r in releases if report.end < pd.Timestamp(r["filed"]) <= until), key=lambda r: r["filed"])
    dates = reactions[(reactions["date"] > report.end) & (reactions["date"] <= until)] if len(reactions) else reactions
    if dates.empty:
        return Moment(report, near[-1] if near else None)
    if not near:
        return Moment(report, None, dates.iloc[0].to_dict())  # newest first: the last before the filing
    pairs = [(abs((row["date"] - pd.Timestamp(release["filed"])).days), release, row) for release in near
             for row in dates.to_dict("records")]
    distance, release, row = min(pairs, key=lambda pair: pair[0])
    return Moment(report, release, row) if distance <= _SAME_NEWS_DAYS else Moment(report, near[-1])


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Line:
    """One figure now and a year before; a share of revenue when ``share``."""

    name: str
    now: Optional[float]
    before: Optional[float]
    share: bool = False

    @property
    def change(self) -> Optional[float]:
        """Relative change of an amount (None when the earlier one is not positive), points of a share."""
        if self.now is None or self.before is None:
            return None
        if self.share:
            return self.now - self.before
        return self.now / self.before - 1 if self.before > 0 else None


_AMOUNTS = (("revenue", "Revenue"), ("operating_income", "Operating profit"), ("net_income", "Net income"))


def _lines(pairs: Mapping[str, Tuple[Optional[float], Optional[float]]]) -> List[Line]:
    lines = [Line(name, *pairs[item]) for item, name in _AMOUNTS if item in pairs]
    revenue = pairs["revenue"]

    def share(pair: Tuple[Optional[float], Optional[float]]) -> Tuple[Optional[float], Optional[float]]:
        now, before = (top / whole if top is not None and whole and whole > 0 else None for top, whole in zip(pair, revenue))
        return now, before

    for item, name in (("operating_income", "Operating margin"), ("net_income", "Net margin")):
        if item in pairs:
            lines.append(Line(name, *share(pairs[item]), share=True))
    return [line for line in lines if line.now is not None]


def results(figures: Figures, report: Report) -> Dict[str, List[Line]]:
    """``quarter`` alone and, for an annual report, the fiscal ``year``; each against the year before, empty without figures."""
    items = [item for item, _ in _AMOUNTS if not (item == "operating_income" and rf._FINANCIAL in figures.kinds)]
    sec = figures.sec.known(report.filed)
    found = {"quarter": _lines({item: sec.quarter_pair(item, report.end) for item in items}) if report.filed else [], "year": []}
    if report.annual:
        for year in figures.years(report):
            lines = _lines({item: year.pair(item) or (year(item), None) for item in items})
            if lines:
                found["year"] = lines
                break
    return found


# ---------------------------------------------------------------------------
# What changed more than usual
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Deviation:
    """Change of a figure since the report before, against the usual change of this company."""

    metric: thesis.Metric
    now: float
    before: float
    usual: float  # middle size of the earlier changes
    count: int  # how many earlier changes there are

    @property
    def change(self) -> float:
        return self.now - self.before

    @property
    def times(self) -> float:
        """How many usual changes this one is; a company whose figure hardly ever moves does not divide by zero."""
        return abs(self.change) / max(self.usual, self.metric.step / 4)

    def show_change(self) -> str:
        if self.metric.unit == thesis.PERCENT:
            return f"{self.change * 100:+.{2 if self.metric.step < 0.005 else 1}f} points"
        return f"{self.change:+.1f}x" if self.metric.unit == thesis.TIMES else f"{self.change:+.2f}"


def deviations(figures: Figures, report: Report, count: int = LARGEST) -> List[Deviation]:
    """
    The figures whose change since the report before is the largest against their usual change, that is the middle size of
    the changes at up to ``NORM_REPORTS`` earlier reports. All are over twelve months, so the season plays no part.
    """
    reports = [r for r in figures.reports(SHOWN + NORM_REPORTS + 2) if r.filed and r.end <= report.end][: NORM_REPORTS + 2]
    if not reports or reports[0].end != report.end:
        return []
    years = [figures.years(r)[:1] for r in reports]
    found = []
    for metric in thesis.applicable(figures.kinds):
        if metric.run is None:
            continue
        values = [reading.value if (reading := thesis.read(metric.key, y)[0]) and math.isfinite(reading.value) else None for y in years]
        steps = [None if None in (a, b) else abs(a - b) for a, b in zip(values, values[1:])]
        earlier = [s for s in steps[1:] if s is not None]
        if steps and steps[0] is not None and len(earlier) >= MIN_CHANGES:
            found.append(Deviation(metric, values[0], values[1], median(earlier), len(earlier)))
    return sorted((d for d in found if d.change), key=lambda d: d.times, reverse=True)[:count]


# ---------------------------------------------------------------------------
# Promises
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Promises:
    """``due`` are ranges given earlier for the period of this report, ``quotes`` what the release says about the future."""

    due: List[Dict[str, Any]] = field(default_factory=list)
    quotes: List[str] = field(default_factory=list)
    period: str = ""
    readable: bool = False


def promises(release: Mapping[str, Any], record: Sequence[Dict[str, Any]]) -> Promises:
    """``release`` with its ``exhibits``, ``record`` from :func:`guidance.track_record`."""
    exhibits = release.get("exhibits") or []
    now = guidance.reported_quarter(exhibits)
    wanted = {now.label} | ({guidance.Period(0, now.year).label} if now.quarter == 4 else set()) if now else set()
    due = [row for row in record if row["period"] in wanted and row["filed"] < release["filed"]]
    return Promises(due, guidance.outlook_quotes(exhibits), now.label if now else "", bool(exhibits) and guidance.readable(exhibits))


# ---------------------------------------------------------------------------
# Flags
# ---------------------------------------------------------------------------
_RANK = {rf.CLEAR: 0, rf.NOT_APPLICABLE: 0, rf.WATCH: 1, rf.SERIOUS: 2}


@dataclass(frozen=True)
class FlagChanges:
    """``(check, cell before, cell now)`` by what happened; ``unknown`` are checks without data on one of the sides."""

    came: List[Tuple[rf.Check, rf.Cell, rf.Cell]]
    went: List[Tuple[rf.Check, rf.Cell, rf.Cell]]
    stay: List[Tuple[rf.Check, rf.Cell, rf.Cell]]
    unknown: List[rf.Check]


def flag_cells(figures: Figures, report: Report) -> Dict[str, rf.Cell]:
    """Every check of the statements that applies to the company, over the twelve months to a report."""
    years = figures.years(report)
    return {check.key: rf._statement_cell(check, years, figures.sec.link) for check in rf.CHECKS
            if check.run and rf._applies(check, figures.kinds)}


def flag_changes(figures: Figures, report: Report, earlier: Optional[Report]) -> Optional[FlagChanges]:
    """Checks of the statements at this report against the report before; None without a report before."""
    if earlier is None:
        return None
    now, before = flag_cells(figures, report), flag_cells(figures, earlier)
    found = FlagChanges([], [], [], [])
    for check in rf.CHECKS:
        if check.key not in now:
            continue
        old, new = before[check.key], now[check.key]
        if rf.NO_DATA in (old.state, new.state):
            found.unknown.append(check)
        elif _RANK[new.state] > _RANK[old.state]:
            found.came.append((check, old, new))
        elif _RANK[new.state] < _RANK[old.state]:
            found.went.append((check, old, new))
        elif _RANK[new.state]:
            found.stay.append((check, old, new))
    return found


def filed_between(events: Optional[pd.DataFrame], report: Report, earlier: Optional[Report]) -> Optional[pd.DataFrame]:
    """Serious and watch events filed after the report before and up to this one; None when the list does not cover them."""
    since = events.attrs.get("since") if events is not None else None
    if not since or earlier is None or not earlier.filed or not report.filed or since > earlier.filed:
        return None
    return events[(events["filed"] > earlier.filed) & (events["filed"] <= report.filed) & (events["weight"] != "normal")]


# ---------------------------------------------------------------------------
# Fair value
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ValueMove:
    """Stored fair values around a report; one side is None when the application stored nothing in that time."""

    before: Optional[Mapping[str, Any]]  # row of history_store with ``day``
    after: Optional[Mapping[str, Any]]

    @property
    def change(self) -> Optional[float]:
        if not self.before or not self.after or self.before["fair_value"] <= 0:
            return None
        return self.after["fair_value"] / self.before["fair_value"] - 1

    @property
    def settled(self) -> bool:
        """Whether the statements of the report had time to reach the data source."""
        return bool(self.after) and self.after["waited"] >= SETTLED_DAYS

    def reasons(self) -> List[str]:
        """What else than the report differs between the two days."""
        if self.change is None:
            return []
        a, b, found = self.before, self.after, []
        if a["method_version"] != b["method_version"]:
            found.append(f"the method of this application changed (version {a['method_version']} to {b['method_version']})")
        if a["model"] != b["model"]:
            found.append(f"another model was used ({a['model']} before, {b['model']} after)")
        rates = [rf.fd.to_float(x["risk_free_rate"]) for x in (a, b)]
        if None not in rates and abs(rates[1] - rates[0]) >= RATE_STEP:
            up = rates[1] > rates[0]
            found.append(f"the risk-free rate went {'up' if up else 'down'} from {rates[0]:.2%} to {rates[1]:.2%}, which "
                         f"{'lowers' if up else 'raises'} a value")
        return found


def value_move(history: pd.DataFrame, published: Optional[pd.Timestamp], previous: Optional[pd.Timestamp],
               following: Optional[pd.Timestamp]) -> ValueMove:
    """
    The last value stored before the day of the results (not older than the results before) and the first one a week or
    more after it, else the latest since; never one from after the next results.
    """
    if published is None or history.empty:
        return ValueMove(None, None)
    known = history[history["fair_value"].notna()]
    before = known[(known.index < published) & (known.index >= (previous or published - pd.Timedelta(days=LONGEST_WAIT_DAYS)))]
    after = known[(known.index > published) & ((known.index < following) if following is not None else True)]
    settled = after[after.index >= published + pd.Timedelta(days=SETTLED_DAYS)]
    chosen = settled.head(1) if len(settled) else after.tail(1)

    def row(frame: pd.DataFrame) -> Optional[Dict[str, Any]]:
        return {**frame.iloc[-1].to_dict(), "day": frame.index[-1], "waited": (frame.index[-1] - published).days} if len(frame) else None

    return ValueMove(row(before), row(chosen))


# ---------------------------------------------------------------------------
# Brokers and price
# ---------------------------------------------------------------------------
def broker_moves(history: pd.DataFrame, published: Optional[pd.Timestamp]) -> pd.DataFrame:
    """Statements of brokers from the day of the results to two weeks after; ``target_history`` rows, newest first."""
    if published is None or history.empty:
        return history.head(0)
    return history[(history["date"] >= published) & (history["date"] <= published + pd.Timedelta(days=BROKER_DAYS))]


def usual_reaction(reactions: pd.DataFrame, published: Optional[pd.Timestamp]) -> Optional[Dict[str, Any]]:
    """Middle size of the moves after the earlier reports, for the day and the five days after it; needs four reports."""
    earlier = reactions[reactions["date"] < published] if len(reactions) and published is not None else reactions
    if len(earlier) < 4:
        return None
    drift = pd.to_numeric(earlier["drift"]).dropna()
    return {"reports": len(earlier), "move": float(pd.to_numeric(earlier["move"]).abs().median()),
            "drift": float(drift.abs().median()) if len(drift) else None}


# ---------------------------------------------------------------------------
# Idea
# ---------------------------------------------------------------------------
def idea_states(states: pd.DataFrame, report: Report, days: int) -> pd.DataFrame:
    """The last stored state of each condition for this report; ``days`` two dates of the same period may differ."""
    if states.empty:
        return states
    same = (pd.to_datetime(states["period"]) - report.end).abs() <= pd.Timedelta(days=days)
    return states[same].drop_duplicates("condition", keep="last")
