"""
Values every S&P 500 company and stores the results in the value history (SPEC F52).

Finished companies are stored one by one, so a stopped run loses nothing and the next one continues with the rest.
"""

from __future__ import annotations

import logging
import threading
from datetime import date, timedelta
from typing import Any, Callable, Dict, List, Optional

from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.src.utils import history_store
from StockAnalysisSystem.src.utils.financial_data import build_financial_data
from StockAnalysisSystem.src.utils.parallel import RateLimiter, parallel_map
from StockAnalysisSystem.src.valuation.sector_factor import ValuationFactory

logger = logging.getLogger(__name__)

PRICE_DAYS = 400
#: Seconds between two companies: about five requests each, and Yahoo refuses after some 2,500 requests in two minutes
MIN_INTERVAL = 0.4
#: So many failures in a row mean that the provider refuses requests, not that these companies lack data
MAX_FAILURES_IN_A_ROW = 6


class ProviderRefuses(RuntimeError):
    """Too many companies failed one after another; what was finished is stored."""


def members(store: Optional[UniverseStore] = None) -> List[str]:
    """S&P 500 symbols of the latest snapshot; empty when nothing was downloaded yet."""
    snapshot = (store or UniverseStore()).load_snapshot()
    if snapshot.empty or "in_sp500" not in snapshot:
        return []
    return sorted(snapshot.index[snapshot["in_sp500"].fillna(False).astype(bool)])


def pending(symbols: List[str], day: Optional[str] = None) -> List[str]:
    """Those without a stored value of the day."""
    done = history_store.symbols(day or date.today().isoformat())
    return [s for s in symbols if s not in done]


def company_data(symbol: str, loader: Any) -> Dict[str, Any]:
    """Profile, prices and annual statements as the valuation takes them. Raises when the data is incomplete."""
    today = date.today()
    info = loader.get_company_info(symbol) or {}
    if not info:
        raise ValueError(f"No company profile for {symbol}")
    prices = loader.get_historical_prices(symbol, (today - timedelta(days=PRICE_DAYS)).isoformat(), today.isoformat())
    statements = {name: loader.get_financial_statements(symbol, kind, "annual") for name, kind in
                  (("income_statement", "income"), ("balance_sheet", "balance"), ("cash_flow", "cash"))}
    if missing := history_store.missing_data(statements, prices):
        raise ValueError(f"No {', '.join(missing)} for {symbol}")
    return build_financial_data(company_info=info, price_data=prices, **statements)


def value_company(symbol: str, loader: Any, factory: ValuationFactory, data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The same valuation the company page shows before any change. Raises when the data is incomplete."""
    data = data or company_data(symbol, loader)
    return factory.get_company_valuation(symbol, sector=data["company_info"].get("sector"), financial_data=data)


def run(symbols: List[str], loader: Any, progress: Optional[Callable[[int, int, str], None]] = None) -> List[str]:
    """
    Value and store ``symbols``; returns those that could not be valued.

    Raises :class:`ProviderRefuses` after a series of failures, without asking for the remaining companies.
    """
    factory, day = ValuationFactory(loader), date.today().isoformat()
    lock, failures = threading.Lock(), 0

    def one(symbol: str) -> bool:
        nonlocal failures
        if failures >= MAX_FAILURES_IN_A_ROW:
            return False
        try:
            stored = history_store.record(symbol, value_company(symbol, loader, factory), day)
        except Exception as exc:  # noqa: BLE001 - one company must not stop the run
            logger.warning("%s was not valued: %s", symbol, exc)
            stored = False
        with lock:
            if failures < MAX_FAILURES_IN_A_ROW:  # stay stopped when a request sent earlier succeeds
                failures = 0 if stored else failures + 1
        return stored

    stored = parallel_map(one, symbols, progress_callback=progress, limiter=RateLimiter(MIN_INTERVAL))
    if failures >= MAX_FAILURES_IN_A_ROW:
        raise ProviderRefuses("Yahoo Finance does not answer at the moment, often because of too many requests. "
                              "Finished companies are stored. Continue in 10 to 15 minutes.")
    return [s for s, ok in zip(symbols, stored) if not ok]
