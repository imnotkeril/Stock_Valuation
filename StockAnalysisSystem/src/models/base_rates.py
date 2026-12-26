"""
How often companies of a size grew that fast (SPEC AC53.3).

The table ``data/reference/base_rates.csv`` ships with the app and is built by ``tools/build_base_rates.py`` from annual
revenue in SEC filings. Rules:

* one observation = one company and start year with revenue of at least 1 billion dollars; growth is the yearly rate to
  the revenue 3, 5 or 10 years later (fiscal year ends within 45 days of that distance);
* revenue as first filed for each fiscal year; zero and negative revenue is left out;
* an observation is dropped when revenue changed more than five times within one year on the way: those are errors of
  units, reverse mergers or changes of the reporting company;
* acquisitions are not removed, so growth that was bought counts as growth;
* only companies listed today are in the sample, so the true shares are lower;
* start years of one company overlap, so observations are not independent.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from StockAnalysisSystem.src.config import DATA_DIR
from StockAnalysisSystem.src.utils.financial_data import to_float

FILE = DATA_DIR / "reference" / "base_rates.csv"
HORIZONS = (3, 5, 10)
#: Lower bounds of the revenue groups, in dollars
SIZES = (1e9, 5e9, 25e9, 100e9)
SIZE_LABELS = ("$1-5 billion", "$5-25 billion", "$25-100 billion", "over $100 billion")
#: Yearly growth rates of the table
THRESHOLDS = tuple(np.round(np.arange(-0.10, 0.501, 0.01), 2))
MIN_OBSERVATIONS = 100
TOLERANCE_DAYS = 45
MAX_YEARLY_CHANGE = 5.0


def growth_observations(revenue: pd.DataFrame) -> pd.DataFrame:
    """``cik, years, start, size, growth`` from rows of ``cik, period_end, value`` (one per company and fiscal year)."""
    rows = []
    for cik, company in revenue[revenue["value"] > 0].sort_values("period_end").groupby("cik"):
        days = company["period_end"].to_numpy("datetime64[D]").astype(int)
        value = company["value"].to_numpy(float)
        for i in np.flatnonzero(value >= SIZES[0]):
            for years in HORIZONS:
                distance = np.abs(days - days[i] - years * 365.25)
                j = int(distance.argmin())
                if distance[j] > TOLERANCE_DAYS:
                    continue
                steps = np.abs(np.log(value[i + 1:j + 1] / value[i:j]))
                if steps.max() <= np.log(MAX_YEARLY_CHANGE):
                    rows.append((cik, years, company["period_end"].iloc[i].year, value[i],
                                 (value[j] / value[i]) ** (1 / years) - 1))
    return pd.DataFrame(rows, columns=["cik", "years", "start", "size", "growth"])


def build_table(observations: pd.DataFrame) -> pd.DataFrame:
    """Share of observations growing at least at each threshold, by horizon and revenue group."""
    group = np.digitize(observations["size"], SIZES) - 1
    rows = []
    for (years, size), part in observations.groupby(["years", group]):
        for threshold in THRESHOLDS:
            rows.append({"years": years, "size_from": int(SIZES[size]), "growth": threshold,
                         "share": round(float((part["growth"] >= threshold).mean()), 4), "observations": len(part),
                         "companies": part["cik"].nunique(), "first_start": part["start"].min(),
                         "last_start": part["start"].max()})
    return pd.DataFrame(rows)


@lru_cache(maxsize=2)
def _table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, comment="#")


def as_of(path: Optional[Path] = None) -> str:
    """Date the table was built, from its first line."""
    with open(path or FILE, encoding="utf-8") as file:
        return file.readline().split("built ")[1][:10]


def lookup(revenue: Any, growth: Any, years: int, path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """
    Share of companies with revenue like ``revenue`` (dollars) that grew at least ``growth`` a year over ``years``.

    ``{share, observations, companies, size, first_start, last_start, beyond}``; ``beyond`` is True when the growth lies
    outside the table and the share of its edge is given. None without revenue or growth, below 1 billion dollars of
    revenue, or with fewer than 100 observations.
    """
    revenue, growth = to_float(revenue), to_float(growth)
    if revenue is None or growth is None or revenue < SIZES[0]:
        return None
    size = int(np.digitize(revenue, SIZES)) - 1
    table = _table(path or FILE)
    part = table[(table["years"] == years) & (table["size_from"] == int(SIZES[size]))].sort_values("growth")
    if part.empty or part["observations"].iloc[0] < MIN_OBSERVATIONS:
        return None
    first = part.iloc[0]
    return {"share": float(np.interp(growth, part["growth"], part["share"])), "size": SIZE_LABELS[size],
            "observations": int(first["observations"]), "companies": int(first["companies"]),
            "first_start": int(first["first_start"]), "last_start": int(first["last_start"]),
            "beyond": not THRESHOLDS[0] <= growth <= THRESHOLDS[-1]}
