"""
The date a DCF value refers to, and the investments that operating profit does not contain (ADR-011).

* **Valuation date.** Cash arrives through the year and the value is as of today, not as of the last
  fiscal year end.
* **Non-operating investments.** Equity-method stakes and long-term securities at book value.
"""

from __future__ import annotations

from contextvars import ContextVar
from datetime import date
from typing import Any, List, Optional, Tuple

import pandas as pd

from StockAnalysisSystem.src.config import normalize_sector
from StockAnalysisSystem.src.utils.financial_data import get_series

#: Long-term securities here back insurance liabilities or nuclear decommissioning, or are the business itself
SECTORS_WITHOUT_FREE_SECURITIES = frozenset({"Industrials", "Utilities", "Financials", "Real Estate"})
#: The property models use EBITDA, which already contains the income of equity-method stakes
SECTORS_WITHOUT_INVESTMENTS = frozenset({"Financials", "Real Estate"})

#: The day a past value refers to (valuation/past_values.py); empty for every value of today
PAST_DAY: ContextVar[Optional[date]] = ContextVar("past_day", default=None)


def years_since(period_end: Any) -> float:
    """Part of the first forecast year that has already passed, 0 to 1 (0 when the date is unknown)."""
    end = pd.to_datetime(period_end, errors="coerce")
    if pd.isna(end):
        return 0.0
    return min(max(((PAST_DAY.get() or date.today()) - end.date()).days / 365.25, 0.0), 1.0)


def elapsed_since_report(income: Optional[pd.DataFrame]) -> float:
    """``years_since`` the fiscal year end of the latest revenue."""
    revenue = get_series(income, "revenue")
    return 0.0 if revenue.empty else years_since(revenue.index[0])


def flow_timing(years: int, elapsed: Optional[float]) -> List[Tuple[float, float]]:
    """
    (share still to come, years from today) of each forecast year's cash flow. Flows arrive in the
    middle of the year. ``elapsed=None`` gives plain year-end discounting from the fiscal year end.
    """
    if elapsed is None:
        return [(1.0, float(year)) for year in range(1, years + 1)]
    first = (1.0 - elapsed, (1.0 - elapsed) / 2)
    return [first] + [(1.0, year - 0.5 - elapsed) for year in range(2, years + 1)]


def terminal_time(years: int, elapsed: Optional[float]) -> float:
    """Discounting time of the Gordon value; its flows also arrive in the middle of the year."""
    return float(years) if elapsed is None else years - 0.5 - elapsed


def _current(balance: Optional[pd.DataFrame], item: str) -> float:
    """Positive value in the latest balance sheet; an older one may have been sold since."""
    series, assets = get_series(balance, item), get_series(balance, "total_assets")
    if series.empty or (not assets.empty and series.index[0] != assets.index[0]):
        return 0.0
    return max(float(series.iloc[0]), 0.0)


def non_operating_investments(balance: Optional[pd.DataFrame], sector: Optional[str]) -> float:
    """Equity-method stakes and, where they are free to use, long-term securities, at book value."""
    sector = normalize_sector(sector)
    if sector in SECTORS_WITHOUT_INVESTMENTS:
        return 0.0
    stakes = _current(balance, "equity_method_investments")
    if sector in SECTORS_WITHOUT_FREE_SECURITIES:
        return stakes
    return stakes + _current(balance, "long_term_securities")
