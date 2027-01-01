"""
Red flags of every company from the market table (SPEC AC68.1): the checks of ``models.red_flags`` on the figures that the
market data has. Receivables, inventory, filings and insiders are not in it, so the company page knows more.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from StockAnalysisSystem.src.industry import sector_metrics as sm
from StockAnalysisSystem.src.models import red_flags as rf

#: Item of the checks -> column of the market table
COLUMNS = {
    "revenue": "revenue", "cost_of_revenue": "cost_of_revenue", "gross_profit": "gross_profit", "operating_income": "operating_income",
    "tax_provision": "income_tax", "net_income": "net_income", "net_income_common": "net_common", "interest_expense": "interest_expense",
    "depreciation": "depreciation", "operating_cash_flow": "operating_cash_flow", "capital_expenditure": "capex", "dividends_paid": "dividends_paid",
    "share_repurchases": "buybacks", "diluted_shares": "shares", "total_assets": "total_assets", "total_equity": "equity", "debt": "debt",
    "current_assets": "current_assets", "current_liabilities": "current_liabilities", "cash": "cash",
    "short_term_investments": "short_term_investments", "goodwill": "goodwill", "current_borrowings": "current_debt",
}
#: Checks that the market data can answer
KEYS = ("net_debt", "coverage", "maturities", "debt_equity", "current_ratio", "cash_burn", "operating_margin", "gross_margin", "profit_cash",
        "goodwill", "accruals", "underinvestment", "dilution")
CHECKS: Tuple[rf.Check, ...] = tuple(c for c in rf.CHECKS if c.key in KEYS)
#: The checks look back three years at most
YEARS = 5
_KINDS = {sm.BANKS: "Banks", sm.INSURERS: "Insurance"}


class MarketYears:
    """One company of the market table as a source of fiscal years."""

    name = rf.SEC

    def __init__(self, row: np.ndarray, places: Dict[str, List[Optional[int]]], ends: List[pd.Timestamp]):
        self._row, self._places, self._newest = row, places, ends[::-1]
        self.ends = ends

    def level(self, item: str, end: pd.Timestamp) -> Optional[float]:
        places = self._places.get(item)
        if places is None or end not in self._newest:
            return None
        place = places[self._newest.index(end)]
        value = None if place is None else self._row[place]
        return None if value is None or np.isnan(value) else float(value)

    def pair(self, item: str, end: pd.Timestamp) -> Optional[Tuple[float, float]]:
        back = self._newest.index(end) + 1
        now, before = self.level(item, end), self.level(item, self._newest[back]) if back < len(self._newest) else None
        return None if now is None or before is None else (now, before)


def count_flags(table: pd.DataFrame) -> pd.DataFrame:
    """``serious`` and ``known`` checks of every company and the ``names`` of the serious ones."""
    wanted = [f"{column}_{n}" for column in COLUMNS.values() for n in range(YEARS) if f"{column}_{n}" in table]
    place = {name: i for i, name in enumerate(dict.fromkeys(wanted))}
    places = {item: [place.get(f"{column}_{n}") for n in range(YEARS)] for item, column in COLUMNS.items()}
    figures = table[list(place)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    ends = pd.to_datetime(table["fiscal_year_end"])
    rows = []
    for row, end, sector, scheme in zip(figures, ends, table["sector"], table["scheme"]):
        serious, known = [], 0
        if pd.notna(end):
            kinds = rf.company_kinds(sector, _KINDS.get(scheme, ""))
            source = MarketYears(row, places, [end - pd.DateOffset(years=n) for n in reversed(range(YEARS))])
            year = rf.year_of(source, end, kinds)
            for check in CHECKS:
                if not rf._applies(check, kinds):
                    continue
                state = rf._statement_cell(check, [year], lambda _: "").state
                known += state != rf.NO_DATA
                if state == rf.SERIOUS:
                    serious.append(check.name)
        rows.append({"serious": len(serious), "known": known, "names": ", ".join(serious)})
    return pd.DataFrame(rows, index=table.index)
