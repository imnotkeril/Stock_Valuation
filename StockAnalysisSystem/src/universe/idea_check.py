"""Brings the open ideas of the journal up to date after new reports, company by company (SPEC AC60.2)."""

from __future__ import annotations

import logging
from datetime import date
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from StockAnalysisSystem.src.models.trailing import Figures, load_figures
from StockAnalysisSystem.src.universe.value_run import company_data, value_company
from StockAnalysisSystem.src.utils import history_store, journal
from StockAnalysisSystem.src.utils.data_loader import DataLoader
from StockAnalysisSystem.src.valuation.sector_factor import ValuationFactory

logger = logging.getLogger(__name__)


def value_today(symbol: str, loader: Any, factory: ValuationFactory) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Data and valuation of a company; the value of the day is stored. Raises when the data is incomplete."""
    data = company_data(symbol, loader)
    result = value_company(symbol, loader, factory, data)
    history_store.record(symbol, result, date.today().isoformat())
    return data, result


def judge_ideas(symbol: str, figures: Figures, result: Dict[str, Any]) -> int:
    """Judge the open ideas about a company after reports that came since; the number of new states."""
    today = {"price": result.get("current_price"), "fair_value": result.get("value_per_share")}
    return sum(journal.update(idea.id, figures, today) for idea in journal.ideas(symbol, only_open=True))


def check_company(symbol: str, loader: Any, factory: ValuationFactory) -> int:
    """Store the value of the day and judge the open ideas about a company; the number of new states."""
    data, result = value_today(symbol, loader, factory)
    return judge_ideas(symbol, load_figures(symbol, data, data["company_info"]), result)


def check_ideas(symbols: Sequence[str], loader: Any = None, progress: Optional[Callable[[int, int, str], None]] = None
                ) -> Tuple[int, List[str]]:
    """New states and the companies that could not be read; they are tried again next time."""
    loader = loader or DataLoader()
    factory, new, failed = ValuationFactory(loader), 0, []
    for done, symbol in enumerate(symbols):
        if progress:
            progress(done, len(symbols), symbol)
        try:
            new += check_company(symbol, loader, factory)
        except Exception as exc:  # noqa: BLE001 - one company must not stop the others
            logger.warning("%s was not checked: %s", symbol, exc)
            failed.append(symbol)
    return new, failed
