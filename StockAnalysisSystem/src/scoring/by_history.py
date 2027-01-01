"""
Screening by what a company did in every one of the last years (SPEC AC68.2).

A year without a figure never counts as met: the company is left out and named with the years that are missing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from StockAnalysisSystem.src.scoring.styles import Market

MIN_YEARS, MAX_YEARS = 3, 10
MET, FAILED, GAP = "Met", "Not met", "Gap"


@dataclass(frozen=True)
class Condition:
    """``figure(market, n)`` of the year n years back has to be above the limit; ``adjustable`` conditions take another limit."""

    key: str
    name: str
    how: str
    figure: Callable[[Market, int], pd.Series]
    limit: float = 0.0
    adjustable: bool = False
    at_least: bool = False


def _dividend(t: Market, back: int) -> pd.Series:
    """1 when the dividend of the calendar year was not lower than that of the year before, as far as prices reach."""
    years, listed = t("dividend_years", None), t("price_years", None)
    return (years > back).astype(float).where((listed >= back + 2) | (years > back))


CONDITIONS: Dict[str, Condition] = {c.key: c for c in (
    Condition("revenue_up", "Revenue grew", "Revenue above the year before", lambda t, n: t.growth("revenue", n)),
    Condition("revenue_growth", "Revenue grew by more than", "Growth of revenue", lambda t, n: t.growth("revenue", n), 0.05, True),
    Condition("profit", "Made a profit", "Net income above zero", lambda t, n: t("net_income", n)),
    Condition("eps_up", "Earnings per share grew", "Net income per diluted share above the year before, splits taken out; a year after a loss is a gap",
              lambda t, n: t.earnings(n) / t.earnings(n + 1).where(lambda s: s > 0) - 1),
    Condition("free_cash", "Free cash flow above zero", "Operating cash flow - capital expenditure", lambda t, n: t.cash_left(n)),
    Condition("capital", "Return on capital above", "ROIC; for banks and insurers use the return on equity", lambda t, n: t.return_on_capital(n), 0.15, True),
    Condition("equity", "Return on equity above", "Profit for common shares / average equity", lambda t, n: t.return_on_equity(n), 0.15, True),
    Condition("margin", "Operating margin above", "Operating income / revenue", lambda t, n: t.margin(n), 0.15, True),
    Condition("no_cut", "Dividend not cut", "Last regular payment of each calendar year, splits taken out", _dividend),
    Condition("shares", "No more shares than the year before", "Diluted shares, splits taken out", lambda t, n: 1 - t("shares", n) / t.positive("shares", n + 1),
              at_least=True),
)}


@dataclass(frozen=True)
class Chosen:
    """A condition with its limit and the number of years."""

    key: str
    years: int
    limit: Optional[float] = None

    @property
    def text(self) -> str:
        condition = CONDITIONS[self.key]
        limit = f" {condition.limit if self.limit is None else self.limit:.0%}" if condition.adjustable else ""
        return f"{condition.name}{limit}, {self.years} years in a row"


def by_year(market: Market, chosen: Chosen) -> pd.DataFrame:
    """1, 0 or missing for every company; columns are years back, 0 is the last one."""
    condition = CONDITIONS[chosen.key]
    limit = condition.limit if chosen.limit is None or not condition.adjustable else chosen.limit
    years = {}
    for n in range(chosen.years):
        figure = condition.figure(market, n)
        years[n] = (figure >= limit if condition.at_least else figure > limit).astype(float).where(figure.notna())
    return pd.DataFrame(years, index=market.data.index)


def screen(table: pd.DataFrame, chosen: Sequence[Chosen]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    ``state`` of every company over all conditions, and the years that are missing where only a gap stands in the way.

    A year that failed decides; a gap counts only when no known year failed.
    """
    market = Market(table)
    failed, missing = pd.Series(False, index=table.index), pd.Series("", index=table.index)
    for one in chosen:
        years = by_year(market, one)
        failed |= (years == 0).any(axis=1)
        open_years = years.isna()
        for symbol in open_years.index[open_years.any(axis=1)]:
            names = _year_names(table.at[symbol, "fiscal_year_end"], [n for n in years if open_years.at[symbol, n]])
            missing[symbol] += f"{'; ' if missing[symbol] else ''}{CONDITIONS[one.key].name}: {names}"
    state = pd.Series(np.where(failed, FAILED, np.where(missing != "", GAP, MET)), index=table.index)
    return state.to_frame("state"), missing[state == GAP].to_frame("missing")


def _year_names(end: object, back: List[int]) -> str:
    """``2017, 2016`` from the last fiscal year end."""
    newest = pd.Timestamp(end).year if end else None
    return ", ".join(str(newest - n) if newest else f"{n} years back" for n in back)
