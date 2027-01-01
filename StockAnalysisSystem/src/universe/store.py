"""
Local SQLite store of the wide universe (ADR-009).

* ``frames``      - which SEC XBRL frames are already stored (makes a refresh resumable)
* ``facts``       - annual and year-end values by company (CIK), line item and period end
* ``price_stats`` - return and risk statistics per symbol and day
* ``snapshot``    - one JSON row per company and as-of date; pages read only this table

The file is safe to delete: the refresh command rebuilds it.
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

import pandas as pd

from StockAnalysisSystem.src.config import DATA_DIR
from StockAnalysisSystem.src.universe import fact_checks

#: Not inside the cache folder: "Clear cached data" must not delete the snapshot history.
DB_FILE = DATA_DIR / "universe" / "universe.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (
    concept TEXT, period TEXT, fetched_at REAL, rows INTEGER, PRIMARY KEY (concept, period));
CREATE TABLE IF NOT EXISTS facts (
    cik INTEGER, item TEXT, priority INTEGER, period_end TEXT, value REAL,
    PRIMARY KEY (cik, item, priority, period_end)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS price_stats (
    symbol TEXT, as_of TEXT, payload TEXT, PRIMARY KEY (symbol, as_of));
CREATE TABLE IF NOT EXISTS snapshot (
    as_of TEXT, symbol TEXT, payload TEXT, PRIMARY KEY (as_of, symbol));
"""


def _clean(value: Any) -> Any:
    """JSON-safe scalar: NaN and infinities become None, numpy scalars become Python ones."""
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _dumps(row: Mapping[str, Any]) -> str:
    return json.dumps({k: _clean(v) for k, v in row.items()}, separators=(",", ":"))


def tidy_facts(raw: pd.DataFrame) -> pd.DataFrame:
    """``cik, item, period_end, value`` out of :meth:`UniverseStore.raw_facts`: one checked figure per company, item and day."""
    found = fact_checks.clean(raw).drop(columns="priority")
    found["period_end"] = pd.to_datetime(found["period_end"])
    return found.reset_index(drop=True)


class UniverseStore:
    """Thin wrapper around the snapshot database. Every method opens its own short-lived connection."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else Path(DB_FILE)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            connection.executescript(_SCHEMA)
            with connection:  # commit or roll back
                yield connection
        finally:
            connection.close()

    # -- SEC frames ---------------------------------------------------------
    def frame_age_days(self, concept: str, period: str) -> Optional[float]:
        """Days since the frame was stored, or None when it never was."""
        with self._connect() as db:
            row = db.execute("SELECT fetched_at FROM frames WHERE concept=? AND period=?", (concept, period)).fetchone()
        return None if row is None else (time.time() - row[0]) / 86400

    def save_facts(self, item: str, priority: int, rows: Iterable[Tuple[int, str, float]]) -> None:
        """Store ``(cik, period_end, value)`` rows that come from elsewhere than a frame."""
        with self._connect() as db:
            db.executemany("INSERT OR REPLACE INTO facts VALUES (?,?,?,?,?)", [(int(cik), item, priority, end, float(value)) for cik, end, value in rows])

    def save_frame(self, concept: str, period: str, item: str, priority: int,
                   rows: Iterable[Tuple[int, str, float]]) -> int:
        """Store the ``(cik, period_end, value)`` rows of one frame and mark it done, in one transaction."""
        values = [(int(cik), item, priority, end, float(value)) for cik, end, value in rows]
        with self._connect() as db:
            db.executemany("INSERT OR REPLACE INTO facts VALUES (?,?,?,?,?)", values)
            db.execute("INSERT OR REPLACE INTO frames VALUES (?,?,?,?)", (concept, period, time.time(), len(values)))
        return len(values)

    def raw_facts(self, condition: str = "", params: Sequence[Any] = ()) -> pd.DataFrame:
        """Everything filed, with ``priority`` (0 = the preferred concept)."""
        if not self.path.exists():
            return pd.DataFrame(columns=["cik", "item", "priority", "period_end", "value"])
        with self._connect() as db:
            return pd.read_sql_query(f"SELECT cik, item, priority, period_end, value FROM facts {condition} "
                                     "ORDER BY cik, item, period_end, priority", db, params=list(params))

    def load_facts(self) -> pd.DataFrame:
        """``cik, item, period_end, value``: the preferred concept only when several were filed, without known errors of the frames."""
        return tidy_facts(self.raw_facts())

    def facts_of(self, ciks: Iterable[int], items: Iterable[str]) -> pd.DataFrame:
        """The rows of :meth:`load_facts` for some companies and items, without reading the whole store."""
        ciks, items = [int(c) for c in ciks], list(items)
        read = sorted({*items, *fact_checks.NEEDED})
        found = tidy_facts(self.raw_facts(f"WHERE cik IN ({','.join('?' * len(ciks))}) AND item IN ({','.join('?' * len(read))})", [*ciks, *read]))
        return found[found["item"].isin(items)].reset_index(drop=True)

    # -- Price statistics ---------------------------------------------------
    def save_price_stats(self, as_of: str, stats: Mapping[str, Mapping[str, Any]]) -> None:
        with self._connect() as db:
            db.executemany("INSERT OR REPLACE INTO price_stats VALUES (?,?,?)",
                           [(symbol, as_of, _dumps(row)) for symbol, row in stats.items()])

    def price_stat_symbols(self, as_of: str) -> Set[str]:
        with self._connect() as db:
            return {r[0] for r in db.execute("SELECT symbol FROM price_stats WHERE as_of=?", (as_of,))}

    def load_price_stats(self, as_of: str) -> Dict[str, Dict[str, Any]]:
        with self._connect() as db:
            return {s: json.loads(p) for s, p in
                    db.execute("SELECT symbol, payload FROM price_stats WHERE as_of=?", (as_of,))}

    # -- Snapshots ----------------------------------------------------------
    def save_snapshot(self, as_of: str, rows: Sequence[Mapping[str, Any]]) -> int:
        """Replace the snapshot of ``as_of``. Price statistics of other days are no longer needed."""
        with self._connect() as db:
            db.execute("DELETE FROM snapshot WHERE as_of=?", (as_of,))
            db.executemany("INSERT INTO snapshot VALUES (?,?,?)", [(as_of, r["symbol"], _dumps(r)) for r in rows])
            db.execute("DELETE FROM price_stats WHERE as_of<>?", (as_of,))
        return len(rows)

    def snapshot_dates(self) -> List[str]:
        """Stored as-of dates, newest first."""
        if not self.path.exists():
            return []
        with self._connect() as db:
            return [r[0] for r in db.execute("SELECT DISTINCT as_of FROM snapshot ORDER BY as_of DESC")]

    def load_snapshot(self, as_of: Optional[str] = None) -> pd.DataFrame:
        """Snapshot rows indexed by symbol (latest date by default); empty when nothing was built yet."""
        dates = self.snapshot_dates()
        as_of = as_of or (dates[0] if dates else None)
        if as_of is None or as_of not in dates:
            return pd.DataFrame()
        with self._connect() as db:
            rows = [json.loads(r[0]) for r in db.execute("SELECT payload FROM snapshot WHERE as_of=?", (as_of,))]
        frame = pd.DataFrame(rows).set_index("symbol")
        frame.attrs["as_of"] = as_of
        return frame
