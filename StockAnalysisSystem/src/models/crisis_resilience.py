"""
How a company's own results held up in past crises (SPEC F46): worst crisis year against the year before.

Context only: never feeds a fair value, a rating or the badge.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd


@dataclass(frozen=True)
class Crisis:
    name: str
    base_year: int
    years: Tuple[int, ...]


CRISES = (
    Crisis("Global financial crisis", 2007, (2008, 2009)),
    Crisis("COVID-19", 2019, (2020, 2021)),
    Crisis("Inflation and rate shock", 2021, (2022, 2023)),
)
ITEMS = ("Revenue", "Operating income", "Net income", "Operating cash flow", "Dividends paid")


def by_fiscal_year(series: pd.Series) -> pd.Series:
    """Values by fiscal year; a year that ends in January to May belongs to the year before."""
    ends = pd.DatetimeIndex(series.index)
    out = pd.Series(series.to_numpy(dtype=float), index=[e.year if e.month >= 6 else e.year - 1 for e in ends])
    return out[~out.index.duplicated(keep="last")].sort_index()


def crisis_effect(candidates: Sequence[pd.Series], crisis: Crisis) -> Optional[Dict[str, Any]]:
    """
    Worst crisis year against the base year, from the first series that covers all of them.

    One reporting concept is used throughout, so a change of definition does not look like a fall.
    ``change`` is None when the base is not positive. ``recovered`` is the first year after the worst one
    back at the base level, None when that has not happened by ``last_year``.
    """
    needed = [crisis.base_year, *crisis.years]
    for series in candidates:
        values = by_fiscal_year(series.dropna())
        if not all(year in values.index for year in needed):
            continue
        base = float(values[crisis.base_year])
        worst_year = int(values[list(crisis.years)].idxmin())
        worst = float(values[worst_year])
        later = values[(values.index > worst_year) & (values >= base)]
        return {"base": base, "worst": worst, "worst_year": worst_year,
                "change": worst / base - 1 if base > 0 else None, "fell": worst < base,
                "recovered": int(later.index[0]) if worst < base and len(later) else None,
                "last_year": int(values.index[-1])}
    return None


def crisis_table(history: Mapping[str, Sequence[pd.Series]]) -> List[Dict[str, Any]]:
    """One row per crisis with data: ``{"crisis": Crisis, "effects": {item: effect}}``."""
    rows = []
    for crisis in CRISES:
        effects = {item: crisis_effect(history.get(item, ()), crisis) for item in ITEMS}
        effects = {item: effect for item, effect in effects.items() if effect}
        if effects:
            rows.append({"crisis": crisis, "effects": effects})
    return rows
