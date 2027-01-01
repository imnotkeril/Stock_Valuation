"""
Sector figures without a free source, typed in by the user with a day and a source (SPEC AC67.1).

They stay on this computer in ``data/user/sector_inputs.json``, are marked as typed in wherever they are shown, and feed nothing.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from StockAnalysisSystem.src.utils import user_store
from StockAnalysisSystem.src.utils.financial_data import to_float

USER_FILE = "sector_inputs"
MAX_TEXT = 200
MARK = "typed in by hand"


@dataclass(frozen=True)
class Field:
    """``unit`` is shown after the figure; ``low`` and ``high`` catch slips of the pen."""

    key: str
    name: str
    unit: str
    low: float = 0.0
    high: float = 1e9


_SHARE = (0.0, 100.0)
FIELDS: Dict[str, Tuple[Field, ...]] = {
    "Technology": (Field("retention", "Net revenue retention", "%", 0, 500), Field("recurring", "Annual recurring revenue", "$ million")),
    "Healthcare": (Field("patent_end", "Year the main patent ends", "year", 1990, 2100), Field("trials", "Drugs in late trials", "drugs", 0, 1000)),
    "Banks": (Field("tier1", "Common equity Tier 1 ratio", "%", *_SHARE), Field("bad_loans", "Bad loans to loans", "%", *_SHARE)),
    "Insurers": (Field("catastrophes", "Catastrophe losses to premiums", "%", 0, 1000),
                 Field("reserve_change", "Change of reserves of earlier years to premiums", "%", -500, 500)),
    "Other Financials": (Field("managed", "Assets under management", "$ billion"),),
    "Consumer Discretionary": (Field("same_store", "Same-store sales growth", "%", -100, 1000), Field("stores", "Number of stores", "stores")),
    "Consumer Staples": (Field("volume", "Volume growth", "%", -100, 1000), Field("price", "Price growth", "%", -100, 1000)),
    "Communication Services": (Field("subscribers", "Subscribers", "million"), Field("churn", "Monthly churn", "%", *_SHARE),
                               Field("arpu", "Revenue per user and month", "$")),
    "Industrials": (Field("utilisation", "Capacity used", "%", 0, 200),),
    "Energy": (Field("break_even", "Oil price at which costs are covered", "$ per barrel", 0, 1000),
               Field("reserves", "Proved reserves", "million barrels of oil equivalent")),
    "Materials": (Field("unit_cost", "Cost of production", "$ per unit"),),
    "Utilities": (Field("allowed_roe", "Allowed ROE", "%", *_SHARE),),
    "Real Estate": (Field("occupancy", "Occupancy", "%", *_SHARE), Field("cap_rate", "Capitalisation rate", "%", *_SHARE)),
}


def field_of(scheme: str, key: str) -> Field:
    found = next((f for f in FIELDS.get(scheme, ()) if f.key == key), None)
    if found is None:
        raise ValueError("Unknown figure.")
    return found


def _all() -> List[Dict[str, Any]]:
    return [r for r in user_store.load(USER_FILE).get("entries") or [] if isinstance(r, dict) and r.get("id")]


def entries(ticker: str) -> List[Dict[str, Any]]:
    """Figures of one company, newest day first."""
    return sorted((r for r in _all() if r.get("ticker") == ticker.upper()), key=lambda r: str(r.get("date")), reverse=True)


def latest(ticker: str) -> Dict[str, Dict[str, Any]]:
    """Newest entry of every figure."""
    found: Dict[str, Dict[str, Any]] = {}
    for row in entries(ticker):
        found.setdefault(str(row.get("key")), row)
    return found


def add(ticker: str, scheme: str, key: str, value: Any, day: date, source: str) -> Dict[str, Any]:
    """Save a figure; the same figure of the same day is replaced. ``ValueError`` says what is wrong, then nothing is stored."""
    wanted, amount = field_of(scheme, key), to_float(value)
    source = " ".join(str(source or "").split())[:MAX_TEXT]
    if amount is None:
        raise ValueError("Enter a number.")
    if not wanted.low <= amount <= wanted.high:
        raise ValueError(f"{wanted.name} must lie between {wanted.low:g} and {wanted.high:g}.")
    if day > date.today():
        raise ValueError("The date lies in the future.")
    if not source:
        raise ValueError("Enter where the figure comes from.")
    row = {"id": uuid.uuid4().hex, "ticker": ticker.upper(), "key": key, "name": wanted.name, "unit": wanted.unit, "value": amount,
           "date": day.isoformat(), "source": source}
    same = ("ticker", "key", "date")
    kept = [r for r in _all() if any(r.get(k) != row[k] for k in same)]
    user_store.save(USER_FILE, {"entries": [*kept, row]})
    return row


def delete(entry_id: str) -> None:
    user_store.save(USER_FILE, {"entries": [r for r in _all() if r["id"] != entry_id]})


def text(row: Optional[Dict[str, Any]]) -> str:
    """The figure with its unit, as it is shown next to the filed ones."""
    if not row:
        return "No data"
    value, unit = float(row["value"]), str(row.get("unit") or "")
    if unit == "%":
        return f"{value:g}%"
    if unit == "year":
        return f"{value:.0f}"
    if unit.startswith("$"):
        return f"${value:,.10g}{unit[1:]}"
    return f"{value:,.10g} {unit}".strip()
