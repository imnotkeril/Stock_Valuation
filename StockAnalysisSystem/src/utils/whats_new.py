"""
What changed at the watched companies since the last look (SPEC F75).

One JSON file of the user holds, per company, the state of the last check, and the lines found so far. A check compares
the new state with the stored one; a line stays until the user marks it as read. A part that could not be read keeps its
earlier state, so the change is found next time and a gap never looks like news. Nothing runs while the app is closed.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.models import report_review as review
from StockAnalysisSystem.src.models import thesis
from StockAnalysisSystem.src.models.trailing import load_figures
from StockAnalysisSystem.src.universe import idea_check
from StockAnalysisSystem.src.utils import (
    broker_targets,
    events,
    guidance,
    history_store,
    holdings_13f,
    journal,
    sec_edgar,
    sec_events,
    user_store,
    watchlist,
)
from StockAnalysisSystem.src.utils.data_loader import DataLoader
from StockAnalysisSystem.src.utils.financial_data import to_float
from StockAnalysisSystem.src.valuation.sector_factor import ValuationFactory

logger = logging.getLogger(__name__)

FILE = "whats_new"
REFRESH_HOURS = 24
#: Lines nobody marked as read are dropped after this many days
KEEP_DAYS = 60
#: A smaller change of our value since it was last told is not news (rule of thumb)
VALUE_STEP = 0.05
CALENDAR_DAYS = 28
#: SEC publishes some documents, its letters above all, weeks after their date
LATE_DOCUMENT_DAYS, KNOWN_DAYS = 150, 200
TARGET_DAYS = 45
#: So many companies in a row without an answer mean that the provider refuses, not that they lack data
MAX_FAILURES_IN_A_ROW = 3

#: Kind of a line -> (weight, place in Company Analysis); the smallest weight stands first
KINDS: Dict[str, Tuple[int, Tuple[str, Optional[str]]]] = {
    "disproved": (0, ("Journal", None)),
    "broken": (1, ("Journal", None)),
    "serious document": (2, ("Reports and News", "Events")),
    "serious flag": (3, ("Reports and News", "After the Report")),
    "report": (4, ("Reports and News", "After the Report")),
    "value": (5, ("Valuation", "History")),
    "weakening": (6, ("Journal", None)),
    "flag": (7, ("Reports and News", "After the Report")),
    "document": (8, ("Reports and News", "Events")),
    "investor": (9, ("Opinions", "Investors")),
    "targets": (10, ("Opinions", "Brokers")),
}

State = Dict[str, Any]


@dataclass(frozen=True)
class Line:
    """One piece of news."""

    symbol: str
    kind: str
    text: str
    found: str  # day of the check

    @property
    def place(self) -> Tuple[str, Optional[str]]:
        return KINDS[self.kind][1]


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------
def _stored() -> Tuple[Dict[str, State], List[Line]]:
    data = user_store.load(FILE)
    companies = data.get("companies")
    lines = []
    for row in data.get("lines") if isinstance(data.get("lines"), list) else []:
        try:
            line = Line(**row)
        except TypeError:
            continue
        if line.kind in KINDS:
            lines.append(line)
    return {k: v for k, v in companies.items() if isinstance(v, dict)} if isinstance(companies, dict) else {}, lines


def _save(companies: Mapping[str, State], lines: Sequence[Line]) -> None:
    user_store.save(FILE, {"companies": dict(companies), "lines": [asdict(line) for line in lines]})


def followed() -> Dict[str, str]:
    """Symbol -> name of the companies on the watchlist and of those with an open idea."""
    names = {entry["symbol"]: entry["name"] for entry in watchlist.watched()}
    for idea in journal.ideas(only_open=True):
        names.setdefault(idea.symbol, idea.name)
    return names


def lines(symbols: Sequence[str], now: Optional[datetime] = None) -> List[Line]:
    """Lines nobody marked as read, the most important first, newer ones first within a kind."""
    oldest = ((now or datetime.now()) - timedelta(days=KEEP_DAYS)).date().isoformat()
    kept = [line for line in _stored()[1] if line.symbol in symbols and line.found >= oldest]
    return sorted(sorted(kept, key=lambda line: line.found, reverse=True), key=lambda line: KINDS[line.kind][0])


def mark_read() -> None:
    """Drop every line; the states they were compared with stay."""
    _save(_stored()[0], [])


def checked(symbols: Sequence[str]) -> Dict[str, Optional[datetime]]:
    """Time of the last check per company, None before the first."""
    companies = _stored()[0]
    return {s: _time(companies.get(s, {}).get("checked")) for s in symbols}


def _time(text: Any) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None


def due(symbols: Sequence[str], now: Optional[datetime] = None) -> List[str]:
    """Companies not checked for a day."""
    limit = (now or datetime.now()) - timedelta(hours=REFRESH_HOURS)
    return [s for s, last in checked(symbols).items() if last is None or last < limit]


def calendar(names: Mapping[str, str], today: Optional[pd.Timestamp] = None) -> Tuple[pd.DataFrame, List[str]]:
    """Reports of the next four weeks (``date, days, symbol, name``), soonest first, and the checked companies without a known date."""
    today = pd.Timestamp(today or pd.Timestamp.now()).normalize()
    companies, rows, unknown = _stored()[0], [], []
    for symbol, name in names.items():
        day = pd.to_datetime(companies.get(symbol, {}).get("next_report"), errors="coerce")
        if pd.isna(day) or day < today:
            unknown += [symbol] if symbol in companies else []
        elif (day - today).days <= CALENDAR_DAYS:
            rows.append({"date": day, "days": (day - today).days, "symbol": symbol, "name": name})
    table = pd.DataFrame(rows, columns=["date", "days", "symbol", "name"])
    return table.sort_values(["date", "symbol"]).reset_index(drop=True), unknown


# ---------------------------------------------------------------------------
# Comparing
# ---------------------------------------------------------------------------
def _day(day: Any) -> str:
    return f"{pd.Timestamp(day):%b %d, %Y}"


def _new_report(old: State, new: State) -> List[Tuple[str, str]]:
    before, now = old.get("report"), new.get("report")
    if before and now and now["end"] > before["end"]:
        return [("report", f"New report {now['form']}: {now['label'][0].lower()}{now['label'][1:]}, filed on {_day(now['filed'])}")]
    if old.get("release") and new.get("release") and new["release"] > old["release"]:
        return [("report", f"Results published on {_day(new['release'])}. The report itself is not filed yet")]
    return []


def _new_flags(old: State, new: State) -> List[Tuple[str, str]]:
    before, found = old.get("flags") or {}, []
    names = {check.key: check.name for check in rf.CHECKS}
    for key, state in (new.get("flags") or {}).items():
        was = before.get(key)
        if key in names and state in (rf.WATCH, rf.SERIOUS) and was not in (None, rf.NO_DATA) and review._RANK[state] > review._RANK[was]:
            found.append(("serious flag" if state == rf.SERIOUS else "flag", f"{names[key]}: {was} before, now {state}"))
    return found


def _new_documents(old: State, new: State, today: pd.Timestamp) -> List[Tuple[str, str]]:
    if old.get("documents") is None or new.get("documents") is None:
        return []
    known, oldest = {tuple(row[:3]) for row in old["documents"]}, f"{today - pd.Timedelta(days=LATE_DOCUMENT_DAYS):%Y-%m-%d}"
    return [("serious document" if weight == sec_events.SERIOUS else "document", f"{event}, filed on {_day(filed)}")
            for filed, code, event, weight in new["documents"] if (filed, code, event) not in known and filed >= oldest]


def _new_value(old: State, new: State) -> List[Tuple[str, str]]:
    before, now = old.get("value"), new.get("value")
    if not before or not now or before["fair"] <= 0 or abs(now["fair"] / before["fair"] - 1) < VALUE_STEP:
        return []
    why = ", with a new method of this application" if now["method"] != before["method"] else ""
    return [("value", f"Our value went from ${before['fair']:,.2f} to ${now['fair']:,.2f} ({now['fair'] / before['fair'] - 1:+.1%}){why}")]


def _new_targets(old: State, new: State) -> List[Tuple[str, str]]:
    before, now = old.get("targets"), new.get("targets")
    if not before or not now:
        return []
    known = {tuple(row[:2]) for row in before["statements"]}
    since = f"{pd.Timestamp(before['on'][:10]) - pd.Timedelta(days=7):%Y-%m-%d}"  # Yahoo lists some statements days late
    fresh = [row for row in now["statements"] if tuple(row[:2]) not in known and row[2] and row[0] >= since]
    up, down = sum(row[2] > 0 for row in fresh), sum(row[2] < 0 for row in fresh)
    if not up and not down:
        return []
    moved = " and ".join(f"{word} by {count}" for word, count in (("raised", up), ("cut", down)) if count)
    middle = f"; the middle target is ${now['median']:,.2f}" if now["median"] else ""
    was = f", before ${before['median']:,.2f}" if middle and before["median"] and abs(before["median"] - now["median"]) >= 0.005 else ""
    return [("targets", f"Price target {moved}{middle}{was}")]


def _new_investors(old: State, new: State) -> List[Tuple[str, str]]:
    before, now = old.get("investors"), new.get("investors")
    if not before or not now:
        return []
    found = []
    for firm in sorted(set(before["read"]) & set(now["read"])):  # an investor added to the list is no news
        was, held = before["held"].get(firm), now["held"].get(firm)
        if bool(was) != bool(held):
            on = _day(now["read"][firm])
            found.append(("investor", f"{firm} reports shares of the company again or for the first time, as of {on}" if held
                          else f"{firm} no longer reports shares of the company, as of {on}"))
    return found


def _idea_news(symbol: str, since: str) -> List[Tuple[str, str]]:
    """Conditions that broke or weakened in a check of the journal after ``since``; the first state of an idea is no news."""
    found = []
    for idea in journal.ideas(symbol, only_open=True):
        for _, rows in journal.states(idea.id).groupby("condition", sort=False):
            last = rows.iloc[-1]
            if len(rows) < 2 or last["checked"] <= since or pd.notna(last["ended"]) or last["state"] == rows["state"].iloc[-2]:
                continue
            if last["state"] == thesis.BROKEN:
                kind = "disproved" if last["disproves"] else "broken"
                note = ", you wrote that this would prove you wrong" if last["disproves"] else ""
                found.append((kind, f"Your condition is broken: {last['text']}, now {last['figure']}{note}"))
            elif last["state"] == thesis.WEAKENING:
                found.append(("weakening", f"Your condition is weakening: {last['text']}, now {last['figure']}"))
    return found


def compare(symbol: str, old: State, new: State, today: Optional[pd.Timestamp] = None) -> List[Line]:
    """News between two states of a company; the first state is only a start and brings none."""
    if not old.get("checked"):
        return []
    today = pd.Timestamp(today or pd.Timestamp.now()).normalize()
    found = [*_new_report(old, new), *_new_flags(old, new), *_new_documents(old, new, today), *_new_value(old, new),
             *_new_targets(old, new), *_new_investors(old, new), *_idea_news(symbol, old["checked"])]
    return [Line(symbol, kind, text, f"{today:%Y-%m-%d}") for kind, text in found]


def merge(old: State, new: State, told: Sequence[Line]) -> State:
    """The state to store: unread parts keep the earlier one, and a value counts as told only when it made a line."""
    merged = {**old, **{part: value for part, value in new.items() if value is not None}}
    if old.get("value") and not any(line.kind == "value" for line in told):
        merged["value"] = old["value"]  # so that many small steps add up to news
    return merged


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def _part(name: str, symbol: str, read: Callable[[], Any]) -> Any:
    """One part of a state; None when it could not be read."""
    try:
        return read()
    except Exception as exc:  # noqa: BLE001 - one source must not stop the others
        logger.warning("%s of %s was not read: %s", name, symbol, exc)
        return None


def read_state(symbol: str, loader: Any, factory: ValuationFactory, old: State, fresh: bool = False) -> State:
    """
    The present state of a company; a part that could not be read is None. ``fresh`` asks the providers again even when
    the copies of the day are still good.
    """
    state: State = {"checked": datetime.now().isoformat(timespec="seconds")}
    if fresh:
        _part("SEC list", symbol, lambda: sec_edgar.expire(symbol))
    info = _part("profile", symbol, lambda: loader.get_company_info(symbol)) or {}
    figures = _part("figures", symbol, lambda: load_figures(symbol, {}, info))
    reports = figures.reports(1) if figures else []
    if reports and reports[0].filed:
        last = reports[0]
        state["report"] = {"end": f"{last.end:%Y-%m-%d}", "form": last.form, "filed": last.filed, "label": last.label}
    releases = _part("releases", symbol, lambda: guidance.list_releases(symbol, 1))
    state["release"] = releases[0]["filed"] if releases else None
    state["documents"] = _part("documents", symbol, lambda: _documents(symbol))

    if fresh or (old.get("report") and state.get("report") and state["report"]["end"] > old["report"]["end"]):
        # statements are kept for days, and after a new report our value needs the new ones
        for kind in ("income", "balance", "cash"):
            _part("statements", symbol, lambda kind=kind: loader.get_financial_statements(symbol, kind, "annual", force_refresh=True))
    valued = _part("value", symbol, lambda: idea_check.value_today(symbol, loader, factory))
    fair = to_float(valued[1].get("value_per_share")) if valued else None
    if fair is not None:
        state["value"] = {"fair": fair, "method": history_store.METHOD_VERSION}
    if figures and valued:
        figures = replace(figures, yahoo=rf.YahooYears(valued[0]))
        _part("ideas", symbol, lambda: idea_check.judge_ideas(symbol, figures, valued[1]))
    if state.get("report"):
        state["flags"] = _part("flags", symbol, lambda: {key: cell.state for key, cell in review.flag_cells(figures, reports[0]).items()})

    extras = _part("dates", symbol, lambda: loader.get_company_extras(symbol, force_refresh=fresh)) or {}
    state["next_report"] = next((f"{e['date']:%Y-%m-%d}" for e in events.upcoming_events(extras) if e["event"] == "Earnings report"), None)
    state["targets"] = _part("targets", symbol, lambda: _targets(symbol, loader, fresh, state["checked"]))
    return state


def _documents(symbol: str) -> Optional[List[List[str]]]:
    found = sec_events.get_events(symbol, 1)
    if not found.attrs.get("since"):
        return None
    recent = found[(found["weight"] != sec_events.NORMAL) & (found["filed"] >= pd.Timestamp.now() - pd.Timedelta(days=KNOWN_DAYS))]
    return [[f"{row.filed:%Y-%m-%d}", str(row.code or row.form), row.event, row.weight] for row in recent.itertuples()]


def _targets(symbol: str, loader: Any, fresh: bool, now: str) -> Optional[Dict[str, Any]]:
    payload = loader.get_broker_history(symbol, force_refresh=fresh)
    if not payload.get("grades"):
        return None
    start = (datetime.now() - timedelta(days=500)).strftime("%Y-%m-%d")
    history = broker_targets.target_history(payload, loader.get_historical_prices(symbol, start))
    recent = history[history["date"] >= pd.Timestamp.now() - pd.Timedelta(days=TARGET_DAYS)]
    summary = broker_targets.target_summary(broker_targets.current_targets(history, None, None))
    return {"on": now, "median": summary["median"],
            "statements": [[f"{row.date:%Y-%m-%d}", row.firm, None if pd.isna(row.change) else float(row.change)] for row in recent.itertuples()]}


def _investors(symbol: str, name: str, managers: Sequence[holdings_13f.Manager], loaded: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """``read``: firm -> last quarter of its report; ``held``: firms with shares in it."""
    names = [n for n in (*sec_edgar.registrant_names(sec_edgar.get_cik(symbol) or ""), name) if n]
    positions = holdings_13f.company_positions(symbol, names, managers, loaded)
    read = {m.firm: max(data["quarters"]) for m, data in zip(managers, loaded) if data["quarters"] and not data["unread"]}
    return {"read": read, "held": {p.firm: True for p in positions if p.shares > 0 and p.firm in read}}


# ---------------------------------------------------------------------------
# Refresh
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Outcome:
    """What a refresh reached."""

    new: int
    failed: List[str]
    stopped: str = ""  # why it ended early


Progress = Callable[[float, str], None]


def refresh(names: Mapping[str, str], symbols: Sequence[str], loader: Any = None, progress: Optional[Progress] = None,
            fresh: bool = False) -> Outcome:
    """
    Check ``symbols`` one after another, so that SEC and Yahoo get few requests at a time. Each company is stored as soon as
    it is read: a refresh that is interrupted goes on with the rest next time.
    """
    loader = loader or DataLoader()
    factory, say = ValuationFactory(loader), progress or (lambda share, text: None)
    count, failed, row = 0, [], 0
    steps = len(symbols) + 1  # the reports of the investors come last
    for done, symbol in enumerate(symbols):
        if sec_edgar.refused():
            return Outcome(count, [*failed, *symbols[done:]], "SEC refuses requests for the moment. Try again in about ten minutes.")
        if row >= MAX_FAILURES_IN_A_ROW:
            return Outcome(count, [*failed, *symbols[done:]], "Yahoo Finance does not answer at the moment. Try again in 10 to 15 minutes.")
        say(done / steps, f"{symbol} ({done + 1} of {len(symbols)})")
        old = _stored()[0].get(symbol, {})
        state = read_state(symbol, loader, factory, old, fresh)
        if state.get("value") is None and state.get("targets") is None and state.get("report") is None:
            failed.append(symbol)
            row += 1
            continue
        row = 0
        count += _store(symbol, old, state)
    done = [s for s in symbols if s not in failed]
    if done and sec_edgar.is_configured() and not sec_edgar.refused():
        managers = holdings_13f.load_managers()
        loaded = _part("investors", "all", lambda: holdings_13f.load_quarters(
            managers, lambda n, total, firm: say((len(symbols) + n / max(total, 1)) / steps, f"reports of known investors, {firm}")))
        for symbol in done if loaded else ():
            old = _stored()[0].get(symbol, {})
            found = _part("investors", symbol, lambda symbol=symbol: _investors(symbol, names.get(symbol, ""), managers, loaded))
            if found:
                count += _store_investors(symbol, old, found)
    return Outcome(count, failed)


def _store(symbol: str, old: State, new: State) -> int:
    companies, kept = _stored()
    news = compare(symbol, old, new)
    companies[symbol] = merge(old, new, news)
    _save(companies, _without_double([*kept, *news]))
    return len(news)


def _store_investors(symbol: str, old: State, found: Dict[str, Any]) -> int:
    companies, kept = _stored()
    today = f"{pd.Timestamp.now():%Y-%m-%d}"
    news = [Line(symbol, kind, text, today) for kind, text in _new_investors(old, {"investors": found})]
    companies[symbol] = {**old, "investors": found}
    _save(companies, _without_double([*kept, *news]))
    return len(news)


def _without_double(found: Sequence[Line]) -> List[Line]:
    """Old lines leave, and the same news is kept once."""
    oldest = (datetime.now() - timedelta(days=KEEP_DAYS)).date().isoformat()
    return list({(line.symbol, line.text): line for line in found if line.found >= oldest}.values())
