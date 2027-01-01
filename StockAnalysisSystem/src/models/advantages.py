"""
Traces of a lasting advantage in the figures (SPEC F66): margins, place and share in the industry, bad years, spending on the
future. Context only: nothing here is scored, and figures can not prove a brand or a patent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import pandas as pd

from StockAnalysisSystem.src.models.crisis_resilience import CRISES, Crisis, by_fiscal_year
from StockAnalysisSystem.src.models.returns_on_capital import fiscal_years
from StockAnalysisSystem.src.models.trailing import Figures

YEARS = 10
#: With fewer years a spread says nothing
MIN_YEARS = 5
#: With fewer companies a share or a place says nothing
MIN_COMPANIES = 5
#: The newest year counts once so many of the companies of the year before have reported it
REPORTED = 0.8

MARGIN_COLUMNS = ("gross_margin", "operating_margin", "net_margin", "research", "capex")


def margins_by_year(figures: Figures, count: int = YEARS) -> pd.DataFrame:
    """Margins and spending to revenue by fiscal year, oldest first; a year comes whole from one source."""
    rows: Dict[pd.Timestamp, Dict[str, Optional[float]]] = {}
    for end, years in fiscal_years(figures):
        for y in years:
            revenue = y("revenue")
            if not revenue or revenue <= 0:
                continue
            gross, cost = y("gross_profit"), y("cost_of_revenue")
            gross = gross if gross is not None else None if cost is None else revenue - cost
            capex, research = y("capital_expenditure"), y("rd_expense")
            amounts = (gross, y("operating_income"), y("net_income"), research, None if capex is None else abs(capex))
            rows[end] = {name: None if v is None else v / revenue for name, v in zip(MARGIN_COLUMNS, amounts)}
            break
        if len(rows) == count:
            break
    return pd.DataFrame.from_dict(rows, orient="index", columns=list(MARGIN_COLUMNS)).astype(float).sort_index()


@dataclass(frozen=True)
class Spread:
    years: int
    low: float
    middle: float
    high: float
    last: float


def spread(series: pd.Series) -> Optional[Spread]:
    known = series.dropna()
    if len(known) < MIN_YEARS:
        return None
    return Spread(len(known), float(known.min()), float(known.median()), float(known.max()), float(known.iloc[-1]))


# ---------------------------------------------------------------------------
# Bad years
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BadYears:
    crisis: Crisis
    before: float
    worst: float
    worst_year: int


def margin_in_crises(history: Mapping[str, Sequence[pd.Series]], profit: str = "Operating income") -> List[BadYears]:
    """Margin of the year before each crisis and the lowest one in it; a crisis without all its years is left out."""
    out = []
    for crisis in CRISES:
        needed = [crisis.base_year, *crisis.years]
        revenue = _covering(history.get("Revenue", ()), needed)
        earned = _covering(history.get(profit, ()), needed)
        if revenue is None or earned is None or (revenue[needed] <= 0).any():
            continue
        margin = earned[needed] / revenue[needed]
        worst_year = int(margin[list(crisis.years)].idxmin())
        out.append(BadYears(crisis, float(margin[crisis.base_year]), float(margin[worst_year]), worst_year))
    return out


def _covering(candidates: Iterable[pd.Series], years: Sequence[int]) -> Optional[pd.Series]:
    values = (by_fiscal_year(series.dropna()) for series in candidates)
    return next((v for v in values if all(year in v.index for year in years)), None)


# ---------------------------------------------------------------------------
# Industry
# ---------------------------------------------------------------------------
def by_company_and_year(facts: pd.DataFrame, item: str) -> pd.DataFrame:
    """One item of the universe store: fiscal years as rows, companies (CIK) as columns."""
    own = facts[facts["item"] == item]
    if own.empty:
        return pd.DataFrame()
    return pd.DataFrame({cik: by_fiscal_year(rows.set_index("period_end")["value"].sort_index()) for cik, rows in own.groupby("cik")}).sort_index()


def revenue_share(facts: pd.DataFrame, own: int) -> pd.DataFrame:
    """
    Revenue of the company in the revenue of all companies of ``facts`` by fiscal year: ``own``, ``all``, ``companies``, ``share``.

    A year that many companies have not reported yet, or that is not in the store for them, would overstate the share and is left out.
    """
    revenue = by_company_and_year(facts, "revenue")
    columns = ["own", "all", "companies", "share"]
    if revenue.empty or own not in revenue.columns:
        return pd.DataFrame(columns=columns)
    revenue = revenue.where(revenue > 0)
    count = revenue.notna().sum(axis=1)
    table = pd.DataFrame({"own": revenue[own], "all": revenue.sum(axis=1), "companies": count})
    table = table[(count >= MIN_COMPANIES) & (count >= REPORTED * count.max())].dropna()
    table["share"] = table["own"] / table["all"]
    return table[columns]


@dataclass(frozen=True)
class Place:
    """Where a ratio of the company stands among the companies of its industry in one fiscal year."""

    year: int
    value: float
    middle: float
    above: int  # companies with a lower ratio
    companies: int  # others


def place(facts: pd.DataFrame, own: int, item: str) -> Optional[Place]:
    """``item`` to revenue of the newest year most companies have reported; None when the company or the others lack it."""
    revenue, amounts = by_company_and_year(facts, "revenue"), by_company_and_year(facts, item)
    if revenue.empty or amounts.empty or own not in amounts.columns or own not in revenue.columns:
        return None
    ratio = (amounts / revenue.where(revenue > 0)).dropna(how="all")
    count = ratio.notna().sum(axis=1)
    usable = ratio[(count >= MIN_COMPANIES + 1) & (count >= REPORTED * count.max()) & ratio[own].notna()]
    if usable.empty:
        return None
    last = usable.iloc[-1].dropna()
    others = last.drop(own)
    return Place(int(usable.index[-1]), float(last[own]), float(others.median()), int((others < last[own]).sum()), len(others))


def with_gross_profit(facts: pd.DataFrame) -> pd.DataFrame:
    """Gross profit as revenue less its cost for the companies that do not file it."""
    keys = ["cik", "period_end"]
    wide = facts[facts["item"].isin(["revenue", "cost_of_revenue", "gross_profit"])].pivot_table(index=keys, columns="item", values="value")
    if not {"revenue", "cost_of_revenue"} <= set(wide.columns):
        return facts
    filed = wide["gross_profit"] if "gross_profit" in wide.columns else pd.Series(index=wide.index, dtype=float)
    added = (wide["revenue"] - wide["cost_of_revenue"])[filed.isna()].dropna().rename("value").reset_index()
    return pd.concat([facts, added.assign(item="gross_profit")], ignore_index=True)


def ten_years_apart(share: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """First and last year of the share, for a sentence; None with one year."""
    if len(share) < 2:
        return None
    return {"first": int(share.index[0]), "last": int(share.index[-1]), "then": float(share["share"].iloc[0]), "now": float(share["share"].iloc[-1])}
