"""
Idea journal: why a company looked good, the conditions of it and how they stood after every report (SPEC F60).

One SQLite file in the git-ignored ``data/user`` folder. It is the user's own record and can not be rebuilt: a stored state is
never changed (triggers refuse it), a condition that is edited is ended and a new one begins, and only the user deletes an
idea. There are no quantities and no money in it. Saved bear, base and bull cases (SPEC F63) and the user's own words about
the advantages of a company (F66) are kept here too.
"""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from StockAnalysisSystem.src.models import thesis
from StockAnalysisSystem.src.models.thesis import Condition, State
from StockAnalysisSystem.src.models.trailing import Figures, Report
from StockAnalysisSystem.src.utils import history_store, user_store
from StockAnalysisSystem.src.utils.financial_data import to_float

FILE = "journal.db"
RIGHT, WRONG, OTHER = "I was right", "I was wrong", "Right or wrong for another reason"
OUTCOMES = (RIGHT, WRONG, OTHER)
MAX_TEXT = 4000
MAX_IMPORT_BYTES = 10 * 1024 * 1024
FORMAT, FORMAT_VERSION = "stock-idea-journal", 1
#: Reports looked at when the journal is brought up to date: three years
REPORTS = 12
#: Yahoo and SEC can name the end of one fiscal year by different days
SAME_REPORT_DAYS = 15

MIGRATIONS = (
    """
    CREATE TABLE ideas (
        id TEXT PRIMARY KEY, symbol TEXT NOT NULL, name TEXT NOT NULL, created TEXT NOT NULL, price REAL, fair_value REAL,
        text TEXT NOT NULL, closed TEXT, outcome TEXT, lesson TEXT NOT NULL DEFAULT '');
    CREATE TABLE conditions (
        id TEXT PRIMARY KEY, idea TEXT NOT NULL REFERENCES ideas(id) ON DELETE CASCADE, place INTEGER NOT NULL, metric TEXT NOT NULL,
        direction TEXT NOT NULL, bound REAL NOT NULL, disproves INTEGER NOT NULL, added TEXT NOT NULL, ended TEXT);
    CREATE TABLE states (
        number INTEGER PRIMARY KEY AUTOINCREMENT, condition TEXT NOT NULL REFERENCES conditions(id) ON DELETE CASCADE,
        checked TEXT NOT NULL, period TEXT NOT NULL, filed TEXT NOT NULL, form TEXT NOT NULL, url TEXT NOT NULL,
        state TEXT NOT NULL, value REAL, figure TEXT NOT NULL, detail TEXT NOT NULL, source TEXT NOT NULL);
    CREATE INDEX states_of_condition ON states (condition);
    CREATE TRIGGER states_stay BEFORE UPDATE ON states BEGIN SELECT RAISE(ABORT, 'a stored state is never changed'); END;
    CREATE TRIGGER conditions_stay BEFORE UPDATE OF metric, direction, bound, idea, added ON conditions
        BEGIN SELECT RAISE(ABORT, 'an edited condition begins anew'); END;
    """,
    """
    CREATE TABLE scenarios (
        id TEXT PRIMARY KEY, symbol TEXT NOT NULL, created TEXT NOT NULL, price REAL, fair_value REAL, content TEXT NOT NULL);
    """,
    """
    CREATE TABLE advantages (symbol TEXT PRIMARY KEY, changed TEXT NOT NULL, text TEXT NOT NULL);
    """,
)
_STATE_COLUMNS = ("condition", "checked", "period", "filed", "form", "url", "state", "value", "figure", "detail", "source")


@dataclass(frozen=True)
class Idea:
    """One idea with the conditions that hold for it now."""

    id: str
    symbol: str
    name: str
    created: str
    price: Optional[float]
    fair_value: Optional[float]
    text: str
    closed: Optional[str]
    outcome: Optional[str]
    lesson: str
    conditions: Tuple[Condition, ...] = ()

    @property
    def open(self) -> bool:
        return self.closed is None


def path() -> Path:
    return Path(user_store.USER_DIR) / FILE


def _connect() -> AbstractContextManager[sqlite3.Connection]:
    return user_store.database(path(), MIGRATIONS)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _new_id() -> str:
    return uuid.uuid4().hex


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def ideas(symbol: Optional[str] = None, only_open: bool = False) -> List[Idea]:
    """Ideas about one company or about all, newest first."""
    if not path().exists():
        return []
    with _connect() as db:
        rows = db.execute("SELECT id, symbol, name, created, price, fair_value, text, closed, outcome, lesson FROM ideas "
                          "ORDER BY created DESC, rowid DESC").fetchall()
        conditions: Dict[str, List[Condition]] = {}
        for idea, key, metric, direction, limit, disproves in db.execute(
                "SELECT idea, id, metric, direction, bound, disproves FROM conditions WHERE ended IS NULL ORDER BY place"):
            if metric in thesis.METRIC:
                conditions.setdefault(idea, []).append(Condition(metric, direction, limit, bool(disproves), key))
    found = [Idea(*row, conditions=tuple(conditions.get(row[0], ()))) for row in rows]
    return [i for i in found if (symbol is None or i.symbol == symbol.strip().upper()) and (i.open or not only_open)]


def get(idea_id: str) -> Optional[Idea]:
    return next((i for i in ideas() if i.id == idea_id), None)


def states(idea_id: str) -> pd.DataFrame:
    """
    Every stored state of an idea in the order it was written, also those of ended conditions: the columns of the store
    plus ``metric``, ``direction``, ``bound``, ``disproves``, ``ended`` and ``text`` of the condition.
    """
    columns = [*_STATE_COLUMNS, "metric", "direction", "bound", "disproves", "ended"]
    if not path().exists():
        return pd.DataFrame(columns=[*columns, "text"])
    with _connect() as db:
        rows = db.execute(f"SELECT {', '.join('s.' + c for c in _STATE_COLUMNS)}, c.metric, c.direction, c.bound, c.disproves, "
                          "c.ended FROM states s JOIN conditions c ON c.id = s.condition WHERE c.idea=? ORDER BY s.number",
                          (idea_id,)).fetchall()
    table = pd.DataFrame(rows, columns=columns)
    table = table[table["metric"].isin(list(thesis.METRIC))].reset_index(drop=True)
    table["text"] = [Condition(m, d, b).text for m, d, b in zip(table["metric"], table["direction"], table["bound"])]
    return table


def latest(table: pd.DataFrame) -> pd.DataFrame:
    """The last state of every condition that still holds for the idea, by report and then by the time of the check."""
    current = table[table["ended"].isna()]
    return current.sort_values("period", kind="stable").drop_duplicates("condition", keep="last").set_index("condition")


def count_states(table: pd.DataFrame) -> Dict[str, int]:
    """How many conditions are in each state now."""
    now = latest(table)["state"]
    return {state: int((now == state).sum()) for state in thesis.STATES}


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def _check_form(conditions: Sequence[Condition]) -> None:
    for c in conditions:
        if c.metric not in thesis.METRIC or c.direction not in thesis.DIRECTIONS or to_float(c.limit) is None:
            raise ValueError("A condition needs a figure, a direction and a number.")


def _check(conditions: Sequence[Condition], found: Sequence[State]) -> None:
    if problems := thesis.problems(conditions, found):
        raise ValueError(" ".join(problems))


def _clean(text: Any) -> str:
    return str(text or "").strip()[:MAX_TEXT]


def _insert_conditions(db: sqlite3.Connection, idea_id: str, conditions: Sequence[Condition], start: int = 0) -> None:
    db.executemany("INSERT INTO conditions (id, idea, place, metric, direction, bound, disproves, added) VALUES (?,?,?,?,?,?,?,?)",
                   [(c.id, idea_id, start + n, c.metric, c.direction, float(c.limit), int(c.disproves), _now())
                    for n, c in enumerate(conditions)])


def _insert_states(db: sqlite3.Connection, found: Sequence[State]) -> None:
    db.executemany(f"INSERT INTO states ({', '.join(_STATE_COLUMNS)}) VALUES ({', '.join('?' * len(_STATE_COLUMNS))})",
                   [(s.condition.id, _now(), f"{s.report.end:%Y-%m-%d}", s.report.filed, s.report.form, s.report.url, s.state, s.value,
                     s.figure, s.detail, s.source) for s in found])


def add(symbol: str, name: Optional[str], text: str, conditions: Sequence[Condition], figures: Figures,
        price: Any = None, fair_value: Any = None) -> str:
    """
    Store an idea with the price and our value of the day and the state of its conditions after the last report. ``ValueError``
    says what is missing; then nothing is stored. Returns the id.
    """
    _check_form(conditions)
    conditions = thesis.with_ids(conditions, _new_id)
    today = {"price": price, "fair_value": fair_value}
    found = states_now(conditions, figures, today)
    _check(conditions, found)
    symbol, idea_id = symbol.strip().upper(), _new_id()
    with _connect() as db:
        db.execute("INSERT INTO ideas (id, symbol, name, created, price, fair_value, text) VALUES (?,?,?,?,?,?,?)",
                   (idea_id, symbol, name or symbol, _now(), to_float(price), to_float(fair_value), _clean(text)))
        _insert_conditions(db, idea_id, conditions)
        _insert_states(db, found)
    return idea_id


def edit(idea_id: str, text: str, conditions: Sequence[Condition], figures: Figures, price: Any = None,
         fair_value: Any = None) -> None:
    """
    Change the text and the conditions. A condition with another figure, side or limit is a new one that starts today; the
    old one is ended and keeps its states.
    """
    idea = get(idea_id)
    if idea is None or not idea.open:
        raise ValueError("This idea is closed or was deleted.")
    _check_form(conditions)
    before = {c.id: c for c in idea.conditions}
    same = [c for c in conditions if c.id in before
            and (c.metric, c.direction, c.limit) == (before[c.id].metric, before[c.id].direction, before[c.id].limit)]
    kept = {c.id for c in same}
    new = [Condition(c.metric, c.direction, c.limit, c.disproves, _new_id()) for c in conditions if c.id not in kept]
    today = {"price": price, "fair_value": fair_value}
    found = states_now([*same, *new], figures, today)
    # a condition that broke since stays in the idea, so only new marks are checked against today
    marked = {c.id for c in same if c.disproves and before[c.id].disproves}
    _check([*same, *new], [s for s in found if s.condition.id not in marked])
    with _connect() as db:
        db.execute("UPDATE ideas SET text=? WHERE id=?", (_clean(text), idea_id))
        db.executemany("UPDATE conditions SET ended=? WHERE id=?", [(_now(), key) for key in before if key not in kept])
        db.executemany("UPDATE conditions SET disproves=? WHERE id=?", [(int(c.disproves), c.id) for c in same])
        _insert_conditions(db, idea_id, new, start=1 + db.execute(
            "SELECT COALESCE(MAX(place), 0) FROM conditions WHERE idea=?", (idea_id,)).fetchone()[0])
        _insert_states(db, [s for s in found if s.condition.id not in kept])


def close(idea_id: str, outcome: str, lesson: str = "") -> None:
    if outcome not in OUTCOMES:
        raise ValueError("Choose how the idea ended.")
    with _connect() as db:
        db.execute("UPDATE ideas SET closed=?, outcome=?, lesson=? WHERE id=?", (_now(), outcome, _clean(lesson), idea_id))


def reopen(idea_id: str) -> None:
    with _connect() as db:
        db.execute("UPDATE ideas SET closed=NULL, outcome=NULL WHERE id=?", (idea_id,))


def delete(idea_id: str) -> None:
    """Remove an idea with its conditions and states."""
    with _connect() as db:
        db.execute("DELETE FROM ideas WHERE id=?", (idea_id,))


# ---------------------------------------------------------------------------
# After a report
# ---------------------------------------------------------------------------
def states_now(conditions: Sequence[Condition], figures: Figures, today: Mapping[str, Any]) -> List[State]:
    """States after the last report, with the price of today."""
    reports = figures.reports(1)
    if not reports:
        nothing = Report(pd.Timestamp(date.today()), "", "No report")
        return thesis.check_report(conditions, nothing, [], today)
    return thesis.check_report(conditions, reports[0], figures.years(reports[0]), today)


def _market_after(symbol: str, report: Report, following: Optional[Report], today: Mapping[str, Any]) -> Mapping[str, Any]:
    """Price and our value on the first day the company was opened after a report and before the next one."""
    if not report.filed:
        return {} if following else today
    days = history_store.history(symbol)
    if len(days):
        days = days[days.index >= pd.Timestamp(report.filed)]
    if following and len(days):
        days = days[days.index < pd.Timestamp(following.filed)]
    if len(days):
        return days.iloc[0][["price", "fair_value"]].to_dict()
    return {} if following else today


def update(idea_id: str, figures: Figures, today: Optional[Mapping[str, Any]] = None) -> int:
    """
    Add the states after reports that came since each condition was written. A report is judged once; only "no data" is tried
    again, and the earlier line stays. Returns the number of new states.
    """
    idea = get(idea_id)
    if idea is None or not idea.open:
        return 0
    table = states(idea_id)
    reports = figures.reports(REPORTS)
    new: List[State] = []
    for position, report in reversed(list(enumerate(reports))):  # oldest first
        due = []
        for condition in idea.conditions:
            known = table[table["condition"] == condition.id]
            periods = pd.to_datetime(known["period"])
            if known.empty or report.end < periods.min() - pd.Timedelta(days=SAME_REPORT_DAYS):
                continue
            same = known[((periods - report.end).abs() <= pd.Timedelta(days=SAME_REPORT_DAYS)).to_numpy()]
            if same.empty or same["state"].iloc[-1] == thesis.NO_DATA:
                due.append((condition, not same.empty))
        if not due:
            continue
        market = _market_after(idea.symbol, report, reports[position - 1] if position else None, today or {})
        found = thesis.check_report([c for c, _ in due], report, figures.years(report), market)
        new += [s for s, (_, again) in zip(found, due) if not (again and s.state == thesis.NO_DATA)]
    if new:
        with _connect() as db:
            _insert_states(db, new)
    return len(new)


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SavedScenarios:
    """
    Bear, base and bull case as they were on one day. ``rows``: ``{"name", "values": three numbers, "past": [least, middle, most]
    or None}``; ``values`` per share; ``chances`` in percent when the user gave all three.
    """

    id: str
    symbol: str
    created: str
    price: Optional[float]
    fair_value: Optional[float]
    method: str
    rows: Tuple[Mapping[str, Any], ...]
    values: Tuple[Optional[float], ...]
    chances: Optional[Tuple[float, ...]] = None


_SCENARIO_COLUMNS = ("id", "symbol", "created", "price", "fair_value", "content")


def _three(row: Mapping[str, Any], key: str, gaps: bool = False) -> List[Optional[float]]:
    numbers = row.get(key)
    if not isinstance(numbers, list) or len(numbers) != 3:
        raise ValueError(f"the field “{key}” needs three numbers")
    return [_number({key: n}, key, needed=not gaps) for n in numbers]


def _read_scenarios(content: Any) -> Dict[str, Any]:
    """Content of a saved scenario, checked; ``ValueError`` when a part is missing."""
    if not isinstance(content, dict) or not isinstance(content.get("rows"), list) or len(content["rows"]) > 20:
        raise ValueError("a scenario without assumptions")
    rows = []
    for row in content["rows"]:
        if not isinstance(row, dict):
            raise ValueError("an assumption that can not be read")
        rows.append({"name": _field(row, "name"), "values": _three(row, "values"),
                     "past": None if row.get("past") is None else _three(row, "past")})
    return {"method": _field(content, "method"), "rows": rows, "values": _three(content, "values", gaps=True),
            "chances": None if content.get("chances") is None else _three(content, "chances")}


def save_scenarios(symbol: str, price: Any, fair_value: Any, content: Mapping[str, Any]) -> str:
    """Store the three cases with the price and our value of the day. Returns the id."""
    checked, key = _read_scenarios(content), _new_id()
    with _connect() as db:
        db.execute("INSERT INTO scenarios (id, symbol, created, price, fair_value, content) VALUES (?,?,?,?,?,?)",
                   (key, symbol.strip().upper(), _now(), to_float(price), to_float(fair_value), json.dumps(checked)))
    return key


def scenarios(symbol: str) -> List[SavedScenarios]:
    """Saved cases of a company, newest first."""
    if not path().exists():
        return []
    with _connect() as db:
        rows = db.execute("SELECT id, symbol, created, price, fair_value, content FROM scenarios WHERE symbol=? ORDER BY created DESC, rowid DESC",
                          (symbol.strip().upper(),)).fetchall()
    out = []
    for *head, content in rows:
        read = json.loads(content)
        out.append(SavedScenarios(*head, read["method"], tuple(read["rows"]), tuple(read["values"]),
                                  tuple(read["chances"]) if read["chances"] else None))
    return out


def delete_scenarios(key: str) -> None:
    with _connect() as db:
        db.execute("DELETE FROM scenarios WHERE id=?", (key,))


# ---------------------------------------------------------------------------
# Own words about the advantages of a company
# ---------------------------------------------------------------------------
_ADVANTAGE_COLUMNS = ("symbol", "changed", "text")


def advantages(symbol: str) -> Optional[Tuple[str, str]]:
    """When it was written and the text; None when there is none."""
    if not path().exists():
        return None
    with _connect() as db:
        return db.execute("SELECT changed, text FROM advantages WHERE symbol=?", (symbol.strip().upper(),)).fetchone()


def save_advantages(symbol: str, text: str) -> None:
    """Replace the text of a company; an empty one removes it."""
    key, words = symbol.strip().upper(), text.strip()[:MAX_TEXT]
    if not words and not path().exists():
        return
    with _connect() as db:
        if words:
            db.execute("INSERT OR REPLACE INTO advantages (symbol, changed, text) VALUES (?,?,?)", (key, _now(), words))
        else:
            db.execute("DELETE FROM advantages WHERE symbol=?", (key,))


# ---------------------------------------------------------------------------
# Export and import
# ---------------------------------------------------------------------------
_IDEA_COLUMNS = ("id", "symbol", "name", "created", "price", "fair_value", "text", "closed", "outcome", "lesson")
_CONDITION_COLUMNS = ("id", "idea", "place", "metric", "direction", "bound", "disproves", "added", "ended")


def export_json() -> str:
    """The whole journal, also closed ideas, ended conditions, every state, the saved scenarios and the words about advantages."""
    out: Dict[str, Any] = {"format": FORMAT, "version": FORMAT_VERSION, "exported": _now(), "ideas": [], "scenarios": [], "advantages": []}
    if path().exists():
        with _connect() as db:
            def rows(table: str, columns: Sequence[str], order: str) -> List[Dict[str, Any]]:
                return [dict(zip(columns, r)) for r in db.execute(f"SELECT {', '.join(columns)} FROM {table} ORDER BY {order}")]

            conditions, checks = rows("conditions", _CONDITION_COLUMNS, "place"), rows("states", _STATE_COLUMNS, "number")
            for idea in rows("ideas", _IDEA_COLUMNS, "created"):
                own = [c for c in conditions if c["idea"] == idea["id"]]
                out["ideas"].append({**idea, "conditions": [
                    {**{k: v for k, v in c.items() if k != "idea"},
                     "states": [{k: v for k, v in s.items() if k != "condition"} for s in checks if s["condition"] == c["id"]]}
                    for c in own]})
            out["scenarios"] = [{**row, "content": json.loads(row["content"])} for row in rows("scenarios", _SCENARIO_COLUMNS, "created")]
            out["advantages"] = rows("advantages", _ADVANTAGE_COLUMNS, "symbol")
    return json.dumps(out, indent=2, ensure_ascii=False)


def _field(row: Mapping[str, Any], key: str, pattern: str = "", empty: bool = False) -> str:
    value = row.get(key)
    if value is None and empty:
        return ""
    if not isinstance(value, str) or len(value) > MAX_TEXT or (pattern and not re.fullmatch(pattern, value) and not (empty and not value)):
        raise ValueError(f"the field “{key}” is not valid")
    return value


def _moment(row: Mapping[str, Any], key: str, empty: bool = False) -> Optional[str]:
    """A date or a time as the journal writes them."""
    value = _field(row, key, _TIME, empty)
    if value:
        datetime.fromisoformat(value)
    return value or None


def _number(row: Mapping[str, Any], key: str, needed: bool = False) -> Optional[float]:
    value = to_float(row.get(key))
    if (value is None and (needed or row.get(key) is not None)) or isinstance(row.get(key), bool):
        raise ValueError(f"the field “{key}” is not a number")
    return value


def _one_of(row: Mapping[str, Any], key: str, allowed: Sequence[str]) -> str:
    if row.get(key) not in allowed:
        raise ValueError(f"the field “{key}” is not known")
    return row[key]


_ID, _TIME = r"[0-9a-f]{32}", r"\d{4}-\d\d-\d\d(T\d\d:\d\d:\d\d)?"
_TICKER, _URL = r"[A-Z0-9.\-^=]{1,15}", r"https://www\.sec\.gov/[\w./-]*"


def _read_idea(row: Mapping[str, Any]) -> Tuple[tuple, List[tuple], List[tuple]]:
    """Rows of the three tables for an idea from a file; ``ValueError`` when anything in it is not as the export writes it."""
    if not isinstance(row, dict) or not isinstance(row.get("conditions"), list):
        raise ValueError("an idea without conditions")
    idea_id, closed = _field(row, "id", _ID), _moment(row, "closed", empty=True)
    idea = (idea_id, _field(row, "symbol", _TICKER), _field(row, "name"), _moment(row, "created"), _number(row, "price"),
            _number(row, "fair_value"), _field(row, "text", empty=True), closed,
            _one_of(row, "outcome", OUTCOMES) if closed else None, _field(row, "lesson", empty=True))
    conditions, checks = [], []
    for place, c in enumerate(row["conditions"]):
        if not isinstance(c, dict) or not isinstance(c.get("states"), list):
            raise ValueError("a condition without states")
        key = _field(c, "id", _ID)
        conditions.append((key, idea_id, place, _one_of(c, "metric", tuple(thesis.METRIC)), _one_of(c, "direction", thesis.DIRECTIONS),
                           _number(c, "bound", needed=True), int(bool(c.get("disproves"))), _moment(c, "added"),
                           _moment(c, "ended", empty=True)))
        for s in c["states"]:
            if not isinstance(s, dict):
                raise ValueError("a state that can not be read")
            checks.append((key, _moment(s, "checked"), _moment(s, "period")[:10], (_moment(s, "filed", empty=True) or "")[:10], _field(s, "form"),
                           _field(s, "url", _URL, empty=True), _one_of(s, "state", thesis.STATES), _number(s, "value"),
                           _field(s, "figure"), _field(s, "detail", empty=True), _field(s, "source", empty=True)))
    return idea, conditions, checks


def _read_saved(row: Any) -> tuple:
    """Row of the table ``scenarios`` from a file."""
    if not isinstance(row, dict):
        raise ValueError("a scenario that can not be read")
    return (_field(row, "id", _ID), _field(row, "symbol", _TICKER), _moment(row, "created"), _number(row, "price"),
            _number(row, "fair_value"), json.dumps(_read_scenarios(row.get("content"))))


def _read_advantage(row: Any) -> tuple:
    if not isinstance(row, dict):
        raise ValueError("a text that can not be read")
    return _field(row, "symbol", _TICKER), _moment(row, "changed"), _field(row, "text")


def import_json(content: str) -> Dict[str, int]:
    """
    Add the ideas of an exported file: ``added`` and ``skipped`` (already here; they are left as they are), and its saved
    scenarios and texts about advantages (a text that is already here stays). ``ValueError`` when any part of the file is damaged; then nothing is added.
    """
    if len(content.encode("utf-8")) > MAX_IMPORT_BYTES:
        raise ValueError("The file is too large for a journal.")
    try:
        data = json.loads(content)
    except ValueError:
        raise ValueError("This is not a JSON file.") from None
    if not isinstance(data, dict) or data.get("format") != FORMAT or not isinstance(data.get("ideas"), list):
        raise ValueError("This file was not exported from the idea journal.")
    if data.get("version") != FORMAT_VERSION:
        raise ValueError("The file comes from another version of the journal.")
    try:
        rows = [_read_idea(row) for row in data["ideas"]]
        saved = [_read_saved(row) for row in data.get("scenarios") or []]  # files of earlier versions have none
        words = [_read_advantage(row) for row in data.get("advantages") or []]
    except ValueError as exc:
        raise ValueError(f"The file is damaged: {exc}. Nothing was imported.") from None
    known = {i.id for i in ideas()}
    fresh = [r for r in rows if r[0][0] not in known]
    tables: List[Tuple[str, List[tuple]]] = []
    try:
        for table, columns, part in (("ideas", _IDEA_COLUMNS, [i for i, _, _ in fresh]),
                                     ("conditions", _CONDITION_COLUMNS, [c for _, own, _ in fresh for c in own]),
                                     ("states", _STATE_COLUMNS, [s for _, _, own in fresh for s in own])):
            tables.append((f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})", part))
        if fresh or saved or words:
            with _connect() as db:
                for statement, part in tables:
                    db.executemany(statement, part)
                here = {key for (key,) in db.execute("SELECT id FROM scenarios")}
                db.executemany(f"INSERT INTO scenarios ({', '.join(_SCENARIO_COLUMNS)}) VALUES (?,?,?,?,?,?)", [r for r in saved if r[0] not in here])
                db.executemany("INSERT OR IGNORE INTO advantages (symbol, changed, text) VALUES (?,?,?)", words)
    except sqlite3.IntegrityError:
        raise ValueError("The file is damaged: something stands in it twice. Nothing was imported.") from None
    return {"added": len(fresh), "skipped": len(rows) - len(fresh)}
