"""
Returns on capital, multiples against the company's own past, repayment of debt and financial stability (SPEC F62).

Context only: nothing here feeds the fair value, the rating or the label.

* ROIC = operating profit after tax / average of the capital at the start and the end of the year. Capital is debt without
  leases plus equity less cash and short-term investments. Banks, insurers and other lenders borrow as their business, so
  they get ROTCE: profit for common shares / average equity without preferred stock, goodwill and other intangible assets.
* Multiples follow rule R3: the market value of a day against the twelve months known on that day (``point_in_time``).
* Financial stability compares own working capital with inventories (Sheremet, Negashev, "Metodika finansovogo analiza").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Iterator, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.models.trailing import Figures, TrailingYears
from StockAnalysisSystem.src.utils import point_in_time as pit
from StockAnalysisSystem.src.utils.financial_data import get_latest
from StockAnalysisSystem.src.valuation.capital import DEFAULT_TAX_RATE, MAX_TAX_RATE

ALL = 10 ** 6
DEBT_ITEMS = ("long_term_borrowings", "debt_total", "current_borrowings", "long_term_debt_due", "short_term_borrowings")
#: Capital has to grow by this share before the profit on the new part says anything
MIN_NEW_CAPITAL = 0.05
RETURN_COLUMNS = ["profit", "capital", "revenue", "return", "margin", "turnover"]


# ---------------------------------------------------------------------------
# 1. Return on capital by fiscal year
# ---------------------------------------------------------------------------
def is_lender(kinds: FrozenSet[str]) -> bool:
    """Banks, insurers and other financial companies: ROTCE instead of ROIC."""
    return rf._FINANCIAL in kinds


def _never(source: Any, items: Sequence[str]) -> bool:
    """True when the company has not named any of ``items`` in any report: a company without debt does not write "debt 0"."""
    if isinstance(source, TrailingYears):
        return not any(c in source.points or c in source.spans for item in items for c in rf.CONCEPTS[item])
    return all(source.level(item, end) is None for item in ("debt", *items) for end in source.ends)


def _debt(y: rf.Year) -> Optional[float]:
    found = y("debt")
    return 0.0 if found is None and _never(y.source, DEBT_ITEMS) else found


def _tax_rate(y: rf.Year) -> float:
    tax, pretax = y("tax_provision"), y("pretax_income")
    rate = tax / pretax if tax is not None and pretax is not None and pretax > 0 else None
    return DEFAULT_TAX_RATE if rate is None or not 0 <= rate <= 0.5 else min(rate, MAX_TAX_RATE)


def _invested(y: rf.Year) -> Optional[float]:
    debt, equity, cash = _debt(y), y("total_equity"), rf._liquid(y)
    return None if None in (debt, equity, cash) else debt + equity - cash


def _tangible(y: rf.Year) -> Optional[float]:
    equity = y("total_equity")
    if equity is None:
        return None
    return equity - sum(y(item) or 0.0 for item in ("preferred_stock", "goodwill", "intangible_assets"))


def _operating_after_tax(y: rf.Year) -> Optional[float]:
    profit = rf._ebit(y)
    return None if profit is None else profit * (1 - _tax_rate(y)) if profit > 0 else profit


def _for_common(y: rf.Year) -> Optional[float]:
    found = y("net_income_common")
    return y("net_income") if found is None else found


def _row(y: rf.Year) -> Optional[Dict[str, float]]:
    lender, before = is_lender(y.kinds), y.before()
    capital, profit = (_tangible, _for_common) if lender else (_invested, _operating_after_tax)
    now, then, earned = capital(y), capital(before) if before else None, profit(y)
    if None in (now, then, earned):
        return None
    average, revenue = (now + then) / 2, y("revenue")
    usable = average > 0
    return {"profit": earned, "capital": average, "revenue": revenue, "return": earned / average if usable else None,
            "margin": earned / revenue if revenue and revenue > 0 else None,
            "turnover": revenue / average if usable and revenue else None}


def fiscal_years(figures: Figures) -> Iterator[Tuple[pd.Timestamp, List[rf.Year]]]:
    """Every fiscal year, newest first, with its figures from the filings and from the annual statements (in this order)."""
    ends = [r.end for r in figures.sec.reports(ALL) if r.annual]
    ends += [e for e in figures.yahoo.ends if rf._nearest(ends, e) is None]
    for end in sorted(ends, reverse=True):
        years = [figures.sec.year(end, figures.kinds)] if end in figures.sec.ends else []
        years.append(rf.year_of(figures.yahoo, end, figures.kinds))
        yield end, [y for y in years if y]


def returns_by_year(figures: Figures, count: int = 10) -> pd.DataFrame:
    """
    One row per fiscal year, oldest first. A year comes whole from one source: the filings, else the annual statements.
    ``return`` is missing when the average capital is not positive (more cash than debt and equity together).
    """
    rows = {}
    for end, years in fiscal_years(figures):
        if row := next((r for y in years if (r := _row(y))), None):
            rows[end] = row
        if len(rows) == count:
            break
    return pd.DataFrame.from_dict(rows, orient="index", columns=RETURN_COLUMNS).astype(float).sort_index()


def economic_profit(table: pd.DataFrame, cost: float) -> pd.Series:
    """Dollars earned above what the capital costs: profit less ``cost`` x average capital."""
    return table["profit"] - cost * table["capital"]


@dataclass(frozen=True)
class NewCapital:
    """What the capital added over ``years`` earned; ``rate`` is empty with the reason in ``why``."""

    years: int
    capital: Optional[float] = None
    profit: Optional[float] = None
    rate: Optional[float] = None
    why: str = ""


def return_on_new_capital(table: pd.DataFrame, years: int) -> NewCapital:
    """Growth of the profit over ``years`` / growth of the average capital over the same years."""
    if table.empty:
        return NewCapital(years, why="no figures")
    last = table.index[-1]
    before = [end for end in table.index if abs((last - end).days - 365.25 * years) <= 35]
    if not before:
        return NewCapital(years, why=f"fewer than {years + 1} years of figures")
    now, then = table.loc[last], table.loc[before[-1]]
    capital, profit = now["capital"] - then["capital"], now["profit"] - then["profit"]
    if capital <= MIN_NEW_CAPITAL * abs(then["capital"]):
        return NewCapital(years, capital, profit, why="the capital did not grow" if capital <= 0 else "the capital hardly grew")
    return NewCapital(years, capital, profit, profit / capital)


# ---------------------------------------------------------------------------
# 2. Multiples against the own past
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Multiple:
    key: str
    name: str
    meaning: str


MULTIPLES = {m.key: m for m in (
    Multiple("pe", "P/E", "Market value / net income"),
    Multiple("ev_ebitda", "EV/EBITDA", "(Market value + debt - cash) / (operating profit + depreciation)"),
    Multiple("ps", "P/S", "Market value / revenue"),
    Multiple("pb", "P/B", "Market value / equity"),
    Multiple("ptbv", "P/TBV", "Market value / equity without goodwill and other intangible assets"),
    Multiple("pfcf", "P/FCF", "Market value / (cash from operations - capital expenditure)"),
    Multiple("pffo", "P/FFO", "Market value / (net income + depreciation), a simple form of funds from operations"),
)}
HISTORY_ITEMS = ("revenue", "operating_income", "pretax_income", "interest_expense", "net_income", "net_income_common", "depreciation",
                 "operating_cash_flow", "capital_expenditure", "total_equity", "cash", "short_term_investments", "debt", "goodwill",
                 "intangible_assets", "preferred_stock", "minority_interest", pit.SHARES)
WINDOWS = (5, 10)
#: Weeks with a multiple before a band and a place in it mean anything
MIN_WEEKS = 104


def multiples_for(kinds: FrozenSet[str]) -> List[Multiple]:
    """Multiples that fit the kind of company, the most telling first."""
    keys = (("pb", "ptbv", "pe") if is_lender(kinds) else ("pffo", "ev_ebitda", "ps", "pb") if rf._REIT in kinds else
            ("pe", "ev_ebitda", "ps", "pb", "pfcf"))
    return [MULTIPLES[key] for key in keys]


def multiples_by_week(figures: Figures, close: pd.Series, splits: Optional[Sequence[Sequence[Any]]],
                      market_cap: Optional[float]) -> pd.DataFrame:
    """Every multiple at the end of each week; a denominator of zero or less is a gap. Empty without SEC figures."""
    keys = [m.key for m in multiples_for(figures.kinds)]
    days = close.dropna().resample("W-FRI").last().dropna()
    if days.empty or not figures.sec.filing_days:
        return pd.DataFrame(columns=keys, dtype=float)
    days.index = days.index.where(days.index <= close.index[-1], close.index[-1])
    known = pit.on_days(pit.known_figures(figures.sec, HISTORY_ITEMS, splits), days.index, HISTORY_ITEMS).astype(float)
    value = pit.market_value(known, days, market_cap).reindex(days.index)
    if value.isna().all():
        return pd.DataFrame(columns=keys, dtype=float)
    extras = known[["goodwill", "intangible_assets", "preferred_stock", "minority_interest", "short_term_investments"]].fillna(0.0)
    debt = known["debt"].fillna(0.0) if _never(figures.sec, DEBT_ITEMS) else known["debt"]
    operating = known["operating_income"].fillna(known["pretax_income"] + known["interest_expense"].fillna(0.0).abs())
    common = known["total_equity"] - extras["preferred_stock"]
    enterprise = value + debt + extras["preferred_stock"] + extras["minority_interest"] - known["cash"] - extras["short_term_investments"]
    below = {"pe": known["net_income_common"].fillna(known["net_income"]), "ps": known["revenue"], "pb": common,
             "ptbv": common - extras["goodwill"] - extras["intangible_assets"],
             "pfcf": known["operating_cash_flow"] - known["capital_expenditure"].abs(),
             "pffo": known["net_income"] + known["depreciation"].abs(), "ev_ebitda": operating + known["depreciation"].abs()}
    return pd.DataFrame({key: (enterprise.where(enterprise > 0) if key == "ev_ebitda" else value) / below[key].where(below[key] > 0)
                         for key in keys})


@dataclass(frozen=True)
class Band:
    """Place of today's multiple among the weeks of the last ``years`` years."""

    years: int
    weeks: int
    now: Optional[float]
    low: Optional[float] = None     # quarter of the weeks below
    median: Optional[float] = None
    high: Optional[float] = None    # quarter of the weeks above
    place: Optional[float] = None   # share of the weeks with a lower multiple


def band(series: pd.Series, years: int) -> Band:
    """The band needs two years of weeks; for 10 years also more history than the 5 years already show."""
    if series.empty:
        return Band(years, 0, None)
    last = series.index[-1]
    now = None if pd.isna(series.iloc[-1]) else float(series.iloc[-1])
    found = series[series.index > last - pd.DateOffset(years=years)].dropna()
    reach = (last - found.index[0]).days / 365.25 if len(found) else 0.0
    if len(found) < MIN_WEEKS or (years > WINDOWS[0] and reach <= WINDOWS[0]):
        return Band(years, len(found), now)
    low, median, high = (float(found.quantile(q)) for q in (0.25, 0.5, 0.75))
    return Band(years, len(found), now, low, median, high, None if now is None else float((found < now).mean()))


# ---------------------------------------------------------------------------
# 3. Repayment of debt
# ---------------------------------------------------------------------------
DUE_YEARS = tuple(f"due_year_{n}" for n in range(1, 6))


@dataclass(frozen=True)
class DebtWall:
    """Long-term debt to repay by year after ``end``, out of the annual report."""

    end: pd.Timestamp
    due: Tuple[Optional[float], ...]
    later: Optional[float]
    url: str = ""

    def covered(self, cash: Optional[float]) -> Optional[int]:
        """How many of the coming years the cash covers in a row; a year without a figure ends the count."""
        if cash is None or self.due[0] is None:
            return None
        total, years = 0.0, 0
        for amount in self.due:
            if amount is None or total + amount > cash:
                break
            total, years = total + amount, years + 1
        return years


def debt_wall(sec: TrailingYears) -> Optional[DebtWall]:
    """Repayments in the last annual report; None when that report does not tag at least two of the five years."""
    end = next((r.end for r in sec.reports(ALL) if r.annual), None)
    due = tuple(sec.level(item, end) for item in DUE_YEARS) if end is not None else ()
    if sum(v is not None for v in due) < 2:
        return None
    return DebtWall(end, due, sec.level("due_later", end), sec.link(end))


# ---------------------------------------------------------------------------
# 4. Type of financial stability
# ---------------------------------------------------------------------------
STABILITY = {
    "absolute": "Own working capital covers the inventories.",
    "normal": "Own working capital together with long-term liabilities covers the inventories.",
    "strained": "Short-term loans are needed as well to cover the inventories.",
    "critical": "Inventories are larger than all these sources: part of them rests on unpaid suppliers and other current liabilities.",
}


@dataclass(frozen=True)
class Stability:
    kind: str
    inventory: float
    own: float          # equity less non-current assets
    long_term: float    # own + long-term liabilities
    all_sources: float  # long_term + short-term loans


def financial_stability(balance: Optional[pd.DataFrame]) -> Optional[Stability]:
    """Type of the latest balance sheet; None without inventories or without a current / non-current split."""
    names = ("total_assets", "current_assets", "total_liabilities", "current_liabilities", "total_equity", "inventory")
    found: Mapping[str, Optional[float]] = {name: get_latest(balance, name) for name in names}
    if any(v is None for v in found.values()) or found["inventory"] <= 0:
        return None
    own = found["total_equity"] - (found["total_assets"] - found["current_assets"])
    long_term = own + found["total_liabilities"] - found["current_liabilities"]
    sources = (own, long_term, long_term + (get_latest(balance, "current_borrowings") or 0.0))
    kind = next((k for k, source in zip(STABILITY, sources) if source >= found["inventory"]), "critical")
    return Stability(kind, found["inventory"], *sources)
