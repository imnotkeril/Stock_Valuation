"""
What the application showed for a company on each day: price, fair value, range, label (SPEC F52).

One SQLite file in the git-ignored ``data/user`` folder, one row per company and day. It is the user's own record and
cannot be rebuilt, so nothing here deletes or replaces a file that cannot be read; ``PRAGMA user_version`` holds the
schema version.
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any, Iterator, List, Mapping, Optional, Set

import pandas as pd

from StockAnalysisSystem.src.utils import user_store
from StockAnalysisSystem.src.utils.financial_data import to_float
from StockAnalysisSystem.src.valuation.base_valuation import METHOD_VERSION

FILE = "history.db"
COLUMNS = ("symbol", "day", "price", "fair_value", "low", "high", "label", "confidence", "model", "risk_free_rate",
           "method_version")

#: ``MIGRATIONS[n]`` takes the file from version n to n + 1. Append only: files of users went through the old ones.
MIGRATIONS = (
    """
    CREATE TABLE company_values (
        symbol TEXT NOT NULL, day TEXT NOT NULL, price REAL, fair_value REAL, low REAL, high REAL, label TEXT,
        confidence TEXT, model TEXT, risk_free_rate REAL, method_version TEXT NOT NULL, PRIMARY KEY (symbol, day));
    """,
)


_MIGRATION_LOCK = threading.Lock()


class NewerHistoryFile(RuntimeError):
    """The file was written by a later version of the application."""


def path() -> Path:
    return Path(user_store.USER_DIR) / FILE


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    path().parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path(), timeout=10)
    try:
        with _MIGRATION_LOCK:  # the S&P 500 run writes from several threads
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version > len(MIGRATIONS):
                raise NewerHistoryFile("The value history was written by a newer version of this application.")
            for number, script in enumerate(MIGRATIONS[version:], start=version + 1):
                connection.executescript(f"BEGIN; {script} PRAGMA user_version = {number}; COMMIT;")
        with connection:  # commit or roll back
            yield connection
    finally:
        connection.close()


def missing_data(financial_data: Mapping[str, Any], prices: Any) -> List[str]:
    """
    Inputs that did not arrive. Such a value must not be stored: it would look like any other day in the history.
    """
    inputs = {name: financial_data.get(name) for name in ("income_statement", "balance_sheet", "cash_flow")}
    return [name for name, data in {**inputs, "prices": prices}.items() if data is None or data.empty]


def value_row(symbol: str, result: Mapping[str, Any], day: Optional[str] = None) -> Optional[dict]:
    """Row for a valuation result (``BaseValuation.build_valuation_result``), or None when it has no price."""
    price = to_float(result.get("current_price"))
    if not price:
        return None
    summary, label = result.get("valuation_summary") or {}, result.get("recommendation") or {}
    return {
        "symbol": symbol.strip().upper(), "day": day or date.today().isoformat(), "price": price,
        "fair_value": to_float(result.get("value_per_share")), "low": to_float(summary.get("min")),
        "high": to_float(summary.get("max")), "label": label.get("label"), "confidence": label.get("confidence"),
        "model": result.get("model"),
        "risk_free_rate": to_float((result.get("assumptions") or {}).get("risk_free_rate")),
        "method_version": METHOD_VERSION,
    }


def record(symbol: str, result: Mapping[str, Any], day: Optional[str] = None) -> bool:
    """Store the valuation of the day; a later one on the same day replaces it. False when there is no price."""
    row = value_row(symbol, result, day)
    if row is None:
        return False
    with _connect() as db:
        db.execute(f"INSERT OR REPLACE INTO company_values ({', '.join(COLUMNS)}) "
                   f"VALUES ({', '.join('?' * len(COLUMNS))})", [row[c] for c in COLUMNS])
    return True


def history(symbol: str) -> pd.DataFrame:
    """Stored days of a company, oldest first, indexed by date; empty when there are none."""
    if not path().exists():
        return pd.DataFrame(columns=list(COLUMNS[2:]))
    with _connect() as db:
        frame = pd.read_sql_query("SELECT * FROM company_values WHERE symbol=? ORDER BY day", db,
                                  params=(symbol.strip().upper(),))
    frame["day"] = pd.to_datetime(frame["day"])
    return frame.set_index("day").drop(columns="symbol")


def symbols(day: Optional[str] = None) -> Set[str]:
    """Companies with a stored value, on ``day`` when given."""
    if not path().exists():
        return set()
    where, params = ("WHERE day=?", (day,)) if day else ("", ())
    with _connect() as db:
        return {r[0] for r in db.execute(f"SELECT DISTINCT symbol FROM company_values {where}", params)}


def method_changes(frame: pd.DataFrame) -> List[pd.Timestamp]:
    """Days from which a different version of the method was in use."""
    version = frame["method_version"]
    return list(frame.index[(version != version.shift()) & version.shift().notna()])


def delete(symbol: Optional[str] = None) -> int:
    """Delete the rows of one company, or of all when no symbol is given. Returns how many."""
    if not path().exists():
        return 0
    with _connect() as db:
        if symbol:
            return db.execute("DELETE FROM company_values WHERE symbol=?", (symbol.strip().upper(),)).rowcount
        return db.execute("DELETE FROM company_values").rowcount
