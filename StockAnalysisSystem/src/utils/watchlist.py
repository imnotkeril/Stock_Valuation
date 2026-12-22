"""Watchlist and recently viewed companies, stored locally (SPEC F28)."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional

from StockAnalysisSystem.src.utils import user_store

FILE = "watchlist"
MAX_RECENT = 10


def _entries(key: str) -> List[Dict[str, Any]]:
    items = user_store.load(FILE).get(key)
    return [i for i in items if isinstance(i, dict) and i.get("symbol")] if isinstance(items, list) else []


def _save(key: str, entries: List[Dict[str, Any]]) -> None:
    user_store.save(FILE, {**user_store.load(FILE), key: entries})


def _entry(symbol: str, name: Optional[str]) -> Dict[str, Any]:
    symbol = symbol.strip().upper()
    return {"symbol": symbol, "name": name or symbol, "date": date.today().isoformat()}


def watched() -> List[Dict[str, Any]]:
    """Starred companies in the order they were added: ``symbol``, ``name``, ``date``."""
    return _entries("watchlist")


def is_watched(symbol: str) -> bool:
    return symbol.strip().upper() in {e["symbol"] for e in watched()}


def add(symbol: str, name: Optional[str] = None) -> None:
    if not is_watched(symbol):
        _save("watchlist", [*watched(), _entry(symbol, name)])


def remove(symbol: str) -> None:
    _save("watchlist", [e for e in watched() if e["symbol"] != symbol.strip().upper()])


def toggle(symbol: str, name: Optional[str] = None) -> None:
    """Add the company, or remove it when it is on the list."""
    if is_watched(symbol):
        remove(symbol)
    else:
        add(symbol, name)


def recent() -> List[Dict[str, Any]]:
    """Last viewed companies, newest first."""
    return _entries("recent")[:MAX_RECENT]


def record_view(symbol: str, name: Optional[str] = None) -> None:
    """Move the company to the top of the recent list."""
    entry = _entry(symbol, name)
    _save("recent", [entry, *(e for e in recent() if e["symbol"] != entry["symbol"])][:MAX_RECENT])
