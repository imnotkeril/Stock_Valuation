"""
Scorecard export, schema 1.0 (SPEC F26): the interface for tools that build on the ratings.

One record per company. A missing value is ``null`` (JSON) or empty (CSV), never zero.
``fair_value``, ``upside`` and ``confidence`` are part of the schema and stay empty for companies
that were not valued: the universe refresh does not run valuations.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List

import pandas as pd

from StockAnalysisSystem.src.scoring.scorecard import BLOCKS, DEFAULT_WEIGHTS, PROFILES, SCHEMA_VERSION

DISCLAIMER = "Research and educational use only, not investment advice. Ratings rank companies against each other."
FLAGS = ("illiquid", "no_fundamentals")
SOURCES = {
    "quotes_prices": "Yahoo Finance",
    "fundamentals": "SEC XBRL frames (latest filed values, not point-in-time)",
    "sp500_membership": "Wikipedia (CC BY-SA)",
}


def profile_key(name: str) -> str:
    """``"Long-term quality"`` -> ``"long_term_quality"``."""
    return name.lower().replace("-", "_").replace(" ", "_")


def _value(value: Any, digits: int = 2) -> Any:
    if value is None or value is pd.NaT or (isinstance(value, float) and not math.isfinite(value)):
        return None
    if hasattr(value, "item"):
        return _value(value.item(), digits)
    return round(value, digits) if isinstance(value, float) else value


def scorecard_records(scorecard: pd.DataFrame) -> List[Dict[str, Any]]:
    """Flat export records in the row order of ``scorecard``."""
    as_of = scorecard.attrs.get("as_of")
    records = []
    for symbol, row in scorecard.iterrows():
        records.append({
            "schema_version": SCHEMA_VERSION, "as_of": as_of, "ticker": symbol, "name": _value(row.get("name")),
            "sector": row.get("sector"), "price": _value(row.get("price")), "market_cap": _value(row.get("market_cap"), 0),
            "fiscal_year_end": _value(row.get("fiscal_year_end")),
            "rating": _value(row.get("rating")), "sector_rating": _value(row.get("sector_rating")),
            **{f"block_{block}": _value(row.get(block)) for block in BLOCKS},
            **{f"profile_{profile_key(name)}": _value(row.get(f"profile_{name}")) for name in PROFILES},
            "coverage": _value(row.get("coverage"), 3),
            "fair_value": None, "upside": None, "confidence": None,
            "flags": [flag for flag in FLAGS if row.get(flag) is True or row.get(flag) == 1],
        })
    return records


def to_json(scorecard: pd.DataFrame) -> bytes:
    """Document with metadata (schema, date, weights, sources) and the records."""
    return json.dumps({
        "schema_version": SCHEMA_VERSION, "as_of": scorecard.attrs.get("as_of"), "disclaimer": DISCLAIMER,
        "weights": DEFAULT_WEIGHTS, "sources": SOURCES, "companies": scorecard_records(scorecard),
    }, indent=1, allow_nan=False).encode("utf-8")


def to_csv(scorecard: pd.DataFrame) -> bytes:
    """The same records as a table; flags are joined with ``|``."""
    records = [{**r, "flags": "|".join(r["flags"])} for r in scorecard_records(scorecard)]
    return pd.DataFrame(records).to_csv(index=False).encode("utf-8")
