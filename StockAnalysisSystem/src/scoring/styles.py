"""
Five investment styles as lists of checks: value, quality, growth, dividends, turnaround (SPEC F65).

Every check is one figure against one limit, for all companies at once. Banks, other financial companies and real estate have
their own checks where the usual ones mean nothing. The limits are rules of thumb and were not tested on history. Nothing here
enters a fair value, a rating or a label.

A figure that is not known leaves the check open; it never counts as zero. A style is judged only with data for
:data:`MIN_COVERAGE` of its checks. An infinite figure means that there is nothing to divide by: a loss below a price, or no debt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from StockAnalysisSystem.src.config import SECTOR_DCF_PARAMETERS, normalize_sector
from StockAnalysisSystem.src.industry import sector_metrics as sm
from StockAnalysisSystem.src.scoring import metrics as rating
from StockAnalysisSystem.src.universe import industry
from StockAnalysisSystem.src.universe.history import LAGS
from StockAnalysisSystem.src.valuation.accuracy import ALL_SECTORS_MISS, TYPICAL_MISS
from StockAnalysisSystem.src.valuation.capital import DEFAULT_TAX_RATE, MAX_TAX_RATE

MIN_COVERAGE = 0.7
#: Share of all checks of a style a company passes before the style is named next to it
FITS = 0.7
PASSED, FAILED, NO_DATA = "Passed", "Not passed", "No data"
RULE = "The limits are rules of thumb, not tested on history."
GENERAL, BANKS, FINANCIALS, REAL_ESTATE = "general", "banks", "financials", "real estate"
PERCENT, POINTS, TIMES, YEARS, QUARTERS, SCORE, COUNT = "percent", "points", "times", "years", "quarters", "score", "count"
DEFAULT_RATE = 0.10
MIN_MIDDLE = sm.MIN_COMPANIES
Series = pd.Series


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _over(top: Series, bottom: Series) -> Series:
    """A ratio whose denominator can be a loss: infinite then, missing when either figure is unknown."""
    found = top / bottom.where(bottom > 0)
    return found.mask((bottom <= 0) & top.notna(), np.inf)


class Market(sm.Table):
    """All companies with ten years of figures (``universe.history.table``) and ``scheme``, the set of their sector."""

    def __init__(self, data: pd.DataFrame):
        self.data = data  # debt and gross profit are in it already

    def years(self, figure: Callable[[int], Series], count: int) -> pd.DataFrame:
        return pd.concat([figure(n).rename(n) for n in range(count)], axis=1)

    def debt(self, back: int = 0) -> Series:
        """Debt; zero for a company that names neither debt nor interest in any year."""
        silent = self.years(lambda n: self("debt", n), LAGS).isna().all(axis=1) & self.years(
            lambda n: self("interest_expense", n), LAGS).isna().all(axis=1)
        return self("debt", back).mask(silent, 0.0)

    def due(self) -> Series:
        """
        Debt due within a year; zero when there is debt but no such line in any year. That says something only about a company
        that splits its balance sheet into current and other lines; property owners and banks do not.
        """
        def short(n: int) -> Series:
            return self("current_debt", n).fillna(self("short_term_borrowings", n))

        split = self.years(lambda n: self("current_liabilities", n), 4).notna().any(axis=1)
        never = self.years(short, LAGS).isna().all(axis=1) & self.debt().notna() & split
        return short(0).mask(never, 0.0)

    def liquid(self, back: int = 0) -> Series:
        return self("cash", back) + self("short_term_investments", back).fillna(0)

    def cash_left(self, back: int = 0) -> Series:
        """Free cash flow."""
        return self("operating_cash_flow", back) - self("capex", back)

    @property
    def cap(self) -> Series:
        return self.positive("market_cap", None)

    def enterprise(self, back: Optional[int] = None) -> Series:
        """Market value plus debt less cash: today's with the last annual balance, or that of an earlier year end."""
        value = self.cap if back is None else self("shares", back) * self("year_price", back)
        found = value + self.debt(back or 0) - self.liquid(back or 0)
        return found.where(found > 0)

    def margin(self, back: int = 0) -> Series:
        return self.ebit(back) / self.positive("revenue", back)

    def growth(self, item: str, back: int = 0) -> Series:
        return self(item, back) / self.positive(item, back + 1) - 1

    def per_year(self, now: Series, before: Series, count: int) -> Series:
        """Growth a year. A loss now is the worst there is; from a loss in the past there is no rate."""
        found = (now.where(now > 0) / before.where(before > 0)) ** (1 / count) - 1
        return found.mask((now <= 0) & before.notna(), -np.inf)

    def earnings(self, back: int = 0) -> Series:
        return self("net_income", back) / self.positive("shares", back)

    def own_ffo(self, back: int = 0) -> Series:
        return self.ffo(back) / self.positive("shares", back)

    def return_on_capital(self, back: int = 0) -> Series:
        """Operating profit after tax / average of debt and equity less cash, as on the company page."""
        def capital(n: int) -> Series:
            return self.debt(n) + self("equity", n) - self.liquid(n)

        profit, tax = self.ebit(back), self("income_tax", back)
        rate = tax / (self("net_income", back) + tax).where(lambda s: s > 0)
        rate = rate.where(rate.between(0, 0.5)).clip(upper=MAX_TAX_RATE).fillna(DEFAULT_TAX_RATE)
        average = (capital(back) + capital(back + 1)) / 2
        return (profit * (1 - rate)).where(profit > 0, profit) / average.where(average > 0)

    def owners(self, back: int = 0) -> Series:
        """Equity of the owners: tangible for banks and insurers, as reported for other financial companies."""
        return self.tangible(back).where(self.data["scheme"] != sm.OTHER_FINANCIALS, self("equity", back))

    def return_on_equity(self, back: int = 0) -> Series:
        average = (self.owners(back) + self.owners(back + 1)) / 2
        return self("net_common", back).fillna(self("net_income", back)) / average.where(average > 0)

    def sector_rate(self) -> Series:
        rates = {s: float(p.get("default_discount_rate", DEFAULT_RATE)) for s, p in SECTOR_DCF_PARAMETERS.items()}
        return self.data["sector"].map(lambda s: rates.get(normalize_sector(s), DEFAULT_RATE)).astype(float)

    def middle(self, values: Series) -> Series:
        """The middle company of the sector, from five companies on."""
        known = values.where(np.isfinite(values))
        groups = known.groupby(self.data["scheme"])
        return groups.transform("median").where(groups.transform("count") >= MIN_MIDDLE)

    @cached_property
    def piotroski(self) -> Series:
        return rating.compute_metrics(self.data)["piotroski"]


def _good_years(years: pd.DataFrame, needed: int) -> Series:
    """
    How many years meet a condition (1, 0 or missing); missing while the open years could still decide the matter.
    """
    good, bad = (years == 1).sum(axis=1), (years == 0).sum(axis=1)
    return good.astype(float).where((good >= needed) | (bad > years.shape[1] - needed))


def _flag(values: Series, limit: Union[float, Series]) -> Series:
    return (values > limit).astype(float).where(values.notna())


def _spread(years: pd.DataFrame) -> Series:
    return years.std(axis=1).where(years.notna().all(axis=1))


def _steady(t: Market, figure: Callable[[int], Series]) -> Series:
    return _spread(t.years(figure, 5))


def _pe(t: Market) -> Series:
    return _over(t.cap, t("net_income"))


def _price_to_ffo(t: Market) -> Series:
    return _over(t.cap, t.ffo())


def _price_to_book(t: Market) -> Series:
    return _over(t.cap, t.owners())


def _multiple(t: Market) -> Series:
    return _over(t.enterprise(), t.ebitda())


def _usual_multiple(t: Market) -> Series:
    """Median EV/EBITDA at the last five fiscal year ends, from four known ones on."""
    years = t.years(lambda n: t.enterprise(n) / t.ebitda(n).where(lambda s: s > 0), 5)
    return years.median(axis=1).where(years.notna().sum(axis=1) >= 4)


def _debt_years(t: Market) -> Series:
    """Debt / EBITDA; no debt is zero even with a loss."""
    return _over(t.debt(), t.ebitda()).mask(t.debt() == 0, 0.0)


def _covered(profit: Callable[[Market], Series]) -> Callable[[Market], Series]:
    """Times the profit pays the interest; without debt there is nothing to pay."""
    return lambda t: (profit(t) / t.positive("interest_expense")).mask(t.debt() == 0, np.inf)


def _weakest_growth(t: Market) -> Series:
    years = t.years(lambda n: t.growth("revenue", n), 3)
    return years.min(axis=1).where(years.notna().all(axis=1))


def _revenue_3y(t: Market) -> Series:
    return t.per_year(t("revenue"), t("revenue", 3), 3)


def _eps_3y(t: Market) -> Series:
    return t.per_year(t.earnings(), t.earnings(3), 3)


def _peg(t: Market) -> Series:
    growth = _eps_3y(t) * 100
    return _over(_pe(t), growth).mask(np.isinf(_pe(t)), np.inf)


def _dilution(t: Market) -> Series:
    return t.per_year(t("shares"), t("shares", 3), 3)


def _from_peak(*figures: Callable[[Market, int], Series]) -> Callable[[Market], Series]:
    """The deepest fall of any of the figures from its best year; five years are needed."""
    def run(t: Market) -> Series:
        falls = []
        for figure in figures:
            years = t.years(lambda n, f=figure: f(t, n), LAGS)
            best = years.max(axis=1).where(years.notna().sum(axis=1) >= 5)
            falls.append(years[0] / best.where(best > 0) - 1)
        return pd.concat(falls, axis=1).min(axis=1)
    return run


def _better_quarters(t: Market) -> Series:
    return t("better_operating_income", None).fillna(t("better_net_income", None))


def _repayments(t: Market) -> Series:
    return ((t.liquid() + t.cash_left()) / t.due().where(t.due() > 0)).mask(t.due() == 0, np.inf)


def _payout(base: Callable[[Market], Series]) -> Callable[[Market], Series]:
    return lambda t: _over(t("dividends_paid"), base(t))


def _yield(t: Market) -> Series:
    return t.positive("dividend_rate", None) / t.positive("price", None)


def _model_gap(t: Market) -> Series:
    return t.positive("fair_value", None) / t.positive("price", None) - 1


def _usual_miss(t: Market) -> Series:
    return t.data["sector"].map(lambda s: TYPICAL_MISS.get(normalize_sector(s), ALL_SECTORS_MISS)).astype(float)


def _equity_share(t: Market) -> Series:
    return t("equity") / t.positive("total_assets")


def _allowance(t: Market) -> Series:
    return t("allowance") / t.positive("loans")


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Check:
    """``figure`` has to reach the limit (``above``) or stay below it."""

    key: str
    name: str
    kind: str
    above: bool
    figure: Callable[[Market], Series]
    limit: Union[float, Callable[[Market], Series]]
    how: str
    #: Words for an infinite figure
    endless: str = "a loss"
    #: Years or points the figure is counted out of
    of: int = 0

    def text(self, value: Optional[float]) -> str:
        if value is None or pd.isna(value):
            return NO_DATA
        if math.isinf(value):
            return self.endless
        if self.kind in (PERCENT, POINTS):
            return f"{value * 100:+.1f} points" if self.kind == POINTS else f"{value * 100:,.1f}%"
        if self.kind == TIMES:
            return f"{value:,.1f}x"
        if self.kind == SCORE:
            return f"{value:.0f} of 9"
        if self.kind == COUNT:
            return f"{value:,.0f}"
        return f"{value:.0f} of {self.of} {self.kind}" if self.of else f"{value:.0f} {self.kind}"

    def limit_text(self, limit: Optional[float]) -> str:
        if limit is None or pd.isna(limit):
            return NO_DATA
        shown = f"{limit:.0f}" if self.kind in (YEARS, QUARTERS, SCORE, COUNT) else self.text(limit)
        return f"{'at least' if self.above else 'below'} {shown}"


@dataclass(frozen=True)
class Style:
    name: str
    looks_for: str
    checks: Mapping[str, Tuple[Check, ...]]
    applies: Optional[Callable[[Market], Series]] = None
    otherwise: str = ""


MODEL, INSIDERS = "model", "insiders"
_PE = Check("pe", "P/E below the middle company of the sector", TIMES, False, _pe, lambda t: t.middle(_pe(t)), "Market value / net income of the last fiscal year")
_PRICE_BOOK = Check("price_to_book", "Price to tangible book value below the sector", TIMES, False, _price_to_book, lambda t: t.middle(_price_to_book(t)),
                    "Market value / equity without goodwill and intangible assets; plain equity for financial companies that are neither banks nor insurers", "no tangible equity")
_OWN_MULTIPLE = Check("own_multiple", "EV/EBITDA below its own usual", TIMES, False, _multiple, _usual_multiple,
                      "Against the median at the last five fiscal year ends")
_MODEL = Check(MODEL, "Our value above the price by more than the usual miss", PERCENT, True, _model_gap, _usual_miss,
               "Our fair value / price - 1, against the usual miss of our values in this sector")
_NOT_FALLING = Check("not_falling", "Revenue did not fall in any of 3 years", PERCENT, True, _weakest_growth, 0.0, "Growth in the weakest of the last three years")
_PIOTROSKI = Check("piotroski", "Piotroski score of 5 or more", SCORE, True, lambda t: t.piotroski, 5, "Nine yes or no checks of the annual report")
_RETURN_EQUITY = Check("return_years", "Return on equity above its cost in 4 of 5 years", YEARS, True,
                       lambda t: _good_years(t.years(lambda n: _flag(t.return_on_equity(n), t.sector_rate()), 5), 4), 4,
                       "Profit for common shares / average equity, tangible for banks and insurers; cost: 10%", of=5)
_PROFIT_YEARS = Check("profit_years", "A profit in each of 5 years", YEARS, True,
                      lambda t: _good_years(t.years(lambda n: _flag(t("net_income", n), 0.0), 5), 5), 5, "Net income above zero", of=5)
_EQUITY = Check("equity_share", "More equity than the middle company of the sector", PERCENT, True, _equity_share, lambda t: t.middle(_equity_share(t)), "Equity / total assets")
_STEADY_RETURN = Check("steady_return", "Return on equity steadier than in the sector", PERCENT, False, lambda t: _steady(t, t.return_on_equity),
                       lambda t: t.middle(_steady(t, t.return_on_equity)), "Standard deviation over five years")
_DILUTION = Check("dilution", "Fewer than 2% new shares a year", PERCENT, False, _dilution, 0.02, "Change of diluted shares a year over three years, splits taken out")
_ALLOWANCE = Check("allowance", "Allowance for bad loans not below the sector", PERCENT, True, _allowance, lambda t: t.middle(_allowance(t)), "Allowance for credit losses / loans")
_REVENUE = Check("revenue", "Revenue grows 10% a year or more", PERCENT, True, _revenue_3y, 0.10, "Growth a year over three years")
_NOT_SLOWING = Check("not_slowing", "Growth does not slow down", POINTS, True, lambda t: t.growth("revenue") - _revenue_3y(t), 0.0,
                     "Revenue growth of the last year less that of three years")
_EPS = Check("eps", "Earnings per share grow 10% a year or more", PERCENT, True, _eps_3y, 0.10, "Growth a year over three years, splits taken out")
_PEG = Check("peg", "P/E to growth below 2", TIMES, False, _peg, 2.0, "P/E / growth of earnings per share a year over three years, in percent", "no growth of earnings")
_MARGIN = Check("margin", "Operating margin is rising", POINTS, True, lambda t: t.margin() - t.margin(3), 0.0, "Against three years before")
_NO_CUT = Check("no_cut", "10 years without a lower dividend", YEARS, True, lambda t: t("dividend_years", None), 10,
                "Last regular payment of each calendar year against the year before, splits taken out", of=10)
_YIELD = Check("yield", "Yield above the middle payer of the sector", PERCENT, True, _yield, lambda t: t.middle(_yield(t)), "Dividend of a year / price")
_RAISES = Check("raises", "Dividend grew faster than prices over 5 years", PERCENT, True, lambda t: t("dividend_growth_5y", None), lambda t: t("inflation_5y", None),
                "Growth a year, against consumer prices (FRED)")
_QUARTERS = Check("quarters", "Both last quarters better than a year before", QUARTERS, True, _better_quarters, 2,
                  "Operating income, or net income where there is no such line", of=2)
_INSIDERS = Check(INSIDERS, "Insiders bought with their own money", COUNT, True, lambda t: t("insider_purchases", None), 1,
                  "Purchases on the market in twelve months; read only for one company at a time")
_FAR_BELOW = Check("below_high", "Price 30% below its 3-year high", PERCENT, False, lambda t: t.positive("price", None) / t.positive("high_3y", None) - 1, -0.30,
                   "Against the highest month-end price")


def _debt_check(limit: Union[float, Callable[[Market], Series]], name: str) -> Check:
    return Check("debt", name, TIMES, False, _debt_years, limit, "Debt without leases / EBITDA")


def _payout_limit(t: Market) -> Series:
    return pd.Series(np.where(t.data["scheme"] == "Utilities", 0.80, 0.70), index=t.data.index)


_DEBT_SECTOR = _debt_check(lambda t: t.middle(_debt_years(t)), "Less debt than the middle company of the sector")

STYLES: Dict[str, Style] = {s.name: s for s in (
    Style("Value", "Cheap against earnings, cash and its own past, without a shrinking business.", {
        GENERAL: (_PE, _OWN_MULTIPLE, Check("cash_yield", "Free cash flow above 5% of the market value", PERCENT, True, lambda t: t.cash_left() / t.cap, 0.05,
                                            "(Operating cash flow - capital expenditure) / market value"), _MODEL, _NOT_FALLING, _PIOTROSKI),
        BANKS: (_PE, _PRICE_BOOK, _MODEL, _NOT_FALLING, _RETURN_EQUITY, _EQUITY),
        REAL_ESTATE: (Check("price_to_ffo", "Price to FFO below the middle company of the sector", TIMES, False, _price_to_ffo, lambda t: t.middle(_price_to_ffo(t)),
                            "Market value / (net income + depreciation - gains on sales of property)"), _OWN_MULTIPLE, _MODEL, _NOT_FALLING,
                      Check("ffo_kept", "FFO per share did not fall over 3 years", PERCENT, True, lambda t: t.per_year(t.own_ffo(), t.own_ffo(3), 3), 0.0, "Growth a year")),
    }),
    Style("Quality", "High and steady returns, paid in cash, with little debt.", {
        GENERAL: (Check("return_years", "Return on capital above its cost in 4 of 5 years", YEARS, True,
                        lambda t: _good_years(t.years(lambda n: _flag(t.return_on_capital(n), t.sector_rate()), 5), 4), 4,
                        "ROIC of each year against the usual cost of capital of the sector", of=5),
                  Check("cash_years", "Free cash flow above zero in each of 5 years", YEARS, True,
                        lambda t: _good_years(t.years(lambda n: _flag(t.cash_left(n), 0.0), 5), 5), 5, "Operating cash flow - capital expenditure", of=5),
                  _debt_check(2.0, "Debt below 2 years of EBITDA"),
                  Check("interest", "Interest covered 8 times", TIMES, True, _covered(lambda t: t.ebit()), 8.0, "Operating income / interest", "no debt"),
                  Check("gross_margin", "Gross margin kept within 2 points over 5 years", POINTS, True, lambda t: sm._gross_margin(t) - sm._gross_margin(t, 5), -0.02,
                        "Against five years before"),
                  Check("steady_margin", "Operating margin steadier than in the sector", PERCENT, False, lambda t: _steady(t, t.margin),
                        lambda t: t.middle(_steady(t, t.margin)), "Standard deviation over five years"),
                  Check("piotroski", "Piotroski score of 6 or more", SCORE, True, lambda t: t.piotroski, 6, _PIOTROSKI.how)),
        BANKS: (_RETURN_EQUITY, _PROFIT_YEARS, _EQUITY, _STEADY_RETURN, _DILUTION, _ALLOWANCE),
        FINANCIALS: (_RETURN_EQUITY, _PROFIT_YEARS, _EQUITY, _STEADY_RETURN, _DILUTION),
        REAL_ESTATE: (Check("ffo_years", "FFO above zero in each of 5 years", YEARS, True, lambda t: _good_years(t.years(lambda n: _flag(t.ffo(n), 0.0), 5), 5), 5,
                            "Net income + depreciation - gains on sales of property", of=5),
                      _DEBT_SECTOR, Check("interest", "Interest covered 3 times by EBITDA", TIMES, True, _covered(lambda t: t.ebitda()), 3.0, "EBITDA / interest", "no debt"),
                      Check("steady_margin", "Operating margin steadier than in the sector", PERCENT, False, lambda t: _steady(t, t.margin),
                            lambda t: t.middle(_steady(t, t.margin)), "Standard deviation over five years"),
                      Check("ffo_kept", "FFO per share did not fall over 3 years", PERCENT, True, lambda t: t.per_year(t.own_ffo(), t.own_ffo(3), 3), 0.0, "Growth a year")),
    }),
    Style("Growth", "Sales and earnings that grow fast without many new shares.", {
        GENERAL: (_REVENUE, _NOT_SLOWING, _EPS, _MARGIN, _DILUTION, _PEG),
        BANKS: (_REVENUE, _NOT_SLOWING, _EPS, Check("return_rising", "Return on equity is rising", POINTS, True, lambda t: t.return_on_equity() - t.return_on_equity(3), 0.0,
                                                    "Against three years before"), _DILUTION, _PEG),
        REAL_ESTATE: (_REVENUE, _NOT_SLOWING, Check("ffo_growth", "FFO per share grows 5% a year or more", PERCENT, True,
                                                    lambda t: t.per_year(t.own_ffo(), t.own_ffo(3), 3), 0.05, "Growth a year over three years"), _MARGIN),
    }),
    Style("Dividends", "A dividend that was never cut, is earned and keeps growing.", {
        GENERAL: (_NO_CUT, Check("payout", "Dividend below 70% of profit (utilities 80%)", PERCENT, False, _payout(lambda t: t("net_income")), _payout_limit, "Dividends paid / net income"),
                  Check("cash_cover", "Free cash flow pays the dividend 1.2 times", TIMES, True, lambda t: t.cash_left() / t.positive("dividends_paid"), 1.2,
                        "Free cash flow / dividends paid"), _YIELD, _RAISES, _DEBT_SECTOR),
        BANKS: (_NO_CUT, Check("payout", "Dividend below 70% of profit", PERCENT, False, _payout(lambda t: t("net_income")), 0.70, "Dividends paid / net income"), _YIELD, _RAISES, _EQUITY),
        REAL_ESTATE: (_NO_CUT, Check("payout", "Dividend below 85% of FFO", PERCENT, False, _payout(lambda t: t.ffo()), 0.85, "Dividends paid / FFO"),
                      Check("cash_cover", "Operating cash flow pays the dividend 1.2 times", TIMES, True, lambda t: t("operating_cash_flow") / t.positive("dividends_paid"), 1.2,
                            "Operating cash flow / dividends paid"), _YIELD, _RAISES, _DEBT_SECTOR),
    }, applies=lambda t: (t("dividend_rate", None) > 0) | (t("dividend_years", None) > 0), otherwise="Pays no dividend"),
    Style("Turnaround", "A business far below its best years that shows the first signs of repair.", {
        GENERAL: (Check("fallen", "Revenue or margin a fifth below the peak", PERCENT, False, _from_peak(lambda t, n: t("revenue", n), lambda t, n: t.margin(n)), -0.20,
                        "The deeper fall of the two from the best of up to ten years"), _QUARTERS,
                  Check("repayments", "Cash covers the debt due within a year", TIMES, True, _repayments, 1.0, "(Cash + short-term investments + free cash flow) / debt due", "nothing due"),
                  _debt_check(4.0, "Debt below 4 years of EBITDA"), _INSIDERS, _FAR_BELOW),
        BANKS: (Check("fallen", "Profit or return a fifth below the peak", PERCENT, False, _from_peak(lambda t, n: t("net_income", n), lambda t, n: t.return_on_equity(n)), -0.20,
                      "The deeper fall of the two from the best of up to ten years"), _QUARTERS, _EQUITY,
                Check("below_book", "Price below tangible book value", TIMES, False, _price_to_book, 1.0, _PRICE_BOOK.how, "no tangible equity"), _INSIDERS, _FAR_BELOW),
        REAL_ESTATE: (Check("fallen", "FFO per share or margin a fifth below the peak", PERCENT, False, _from_peak(lambda t, n: t.own_ffo(n), lambda t, n: t.margin(n)), -0.20,
                            "The deeper fall of the two from the best of up to ten years"), _QUARTERS,
                      Check("interest", "Interest covered 2 times by EBITDA", TIMES, True, _covered(lambda t: t.ebitda()), 2.0, "EBITDA / interest", "no debt"),
                      _DEBT_SECTOR, _INSIDERS, _FAR_BELOW),
    }),
)}


def group_of(scheme: str) -> str:
    """The set of checks for a sector of the sector guide."""
    return {sm.BANKS: BANKS, sm.INSURERS: FINANCIALS, sm.OTHER_FINANCIALS: FINANCIALS, "Real Estate": REAL_ESTATE}.get(scheme, GENERAL)


def checks_of(style: str, scheme: str) -> Tuple[Check, ...]:
    """Financial companies without a list of their own use that of the banks."""
    lists, group = STYLES[style].checks, group_of(scheme)
    return lists.get(group) or lists[BANKS if group == FINANCIALS else GENERAL]


def with_scheme(table: pd.DataFrame) -> pd.DataFrame:
    """``scheme`` of every company: its sector, with the financial companies split by the industry lists."""
    lists = {name: {s for i in names for s in industry.symbols(i)} for name, names in sm.INDUSTRIES.items()}
    scheme = table["sector"].where(table["sector"] != "Financials", sm.OTHER_FINANCIALS)
    for name, symbols in lists.items():
        scheme = scheme.mask((table["sector"] == "Financials") & table.index.isin(symbols), name)
    return table.assign(scheme=scheme)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Line:
    """One check of one company."""

    check: Check
    value: Optional[float]
    limit: Optional[float]

    @property
    def state(self) -> str:
        if self.value is None or self.limit is None or pd.isna(self.value) or pd.isna(self.limit):
            return NO_DATA
        return PASSED if (self.value >= self.limit if self.check.above else self.value < self.limit) else FAILED

    @property
    def text(self) -> str:
        return f"{self.check.text(self.value)}, {self.check.limit_text(self.limit)} needed" if self.state != NO_DATA else NO_DATA


@dataclass(frozen=True)
class Verdict:
    """One style of one company."""

    style: str
    applies: bool
    lines: Tuple[Line, ...]

    def count(self, state: str) -> int:
        return sum(line.state == state for line in self.lines)

    @property
    def enough(self) -> bool:
        """Data for enough checks to say anything."""
        return self.applies and len(self.lines) - self.count(NO_DATA) >= MIN_COVERAGE * len(self.lines) - 1e-9

    @property
    def fits(self) -> bool:
        return self.enough and self.count(PASSED) >= FITS * len(self.lines) - 1e-9


@dataclass
class Results:
    """Figures and limits of all companies: one table per style, columns ``<check>`` and ``<check>_limit``."""

    schemes: Series
    figures: Dict[str, pd.DataFrame]
    applies: pd.DataFrame

    def company(self, symbol: str, own: Optional[Mapping[str, Optional[float]]] = None) -> List[Verdict]:
        """Every style of one company; ``own`` replaces figures that are known better for it, such as today's fair value."""
        found = []
        for style, table in self.figures.items():
            row, lines = table.loc[symbol], []
            for check in checks_of(style, self.schemes[symbol]):
                value = (own or {}).get(check.key, row[check.key])
                lines.append(Line(check, None if value is None or pd.isna(value) else float(value),
                                  None if pd.isna(row[f"{check.key}_limit"]) else float(row[f"{check.key}_limit"])))
            found.append(Verdict(style, bool(self.applies.at[symbol, style]), tuple(lines)))
        return found

    def summary(self, style: str) -> pd.DataFrame:
        """``passed``, ``known``, ``checks``, ``enough`` and ``fits`` of every company, without a loop over companies."""
        table, parts = self.figures[style], []
        for _, members in self.schemes.groupby(self.schemes.map(group_of)).groups.items():
            checks, part = checks_of(style, self.schemes[members[0]]), table.loc[members]
            passed, known = pd.Series(0, index=members), pd.Series(0, index=members)
            for check in checks:
                value, limit = part[check.key], part[f"{check.key}_limit"]
                there = value.notna() & limit.notna()
                known += there
                passed += there & (value >= limit if check.above else value < limit)
            parts.append(pd.DataFrame({"passed": passed, "known": known, "checks": len(checks)}))
        found = pd.concat(parts).reindex(table.index)
        found["enough"] = (found["known"] >= MIN_COVERAGE * found["checks"] - 1e-9) & self.applies[style]
        found["fits"] = found["enough"] & (found["passed"] >= FITS * found["checks"] - 1e-9)
        return found


def evaluate(table: pd.DataFrame) -> Results:
    """All styles of all companies of :func:`universe.history.table` after :func:`with_scheme`."""
    groups = table["scheme"].map(group_of)
    figures, applies = {}, {}
    for name, style in STYLES.items():
        parts = []
        for _, members in groups.groupby(groups).groups.items():
            part = Market(table.loc[members])
            row = {}
            for check in checks_of(name, table.at[members[0], "scheme"]):
                row[check.key] = check.figure(part)
                row[f"{check.key}_limit"] = check.limit(part) if callable(check.limit) else pd.Series(float(check.limit), index=members)
            parts.append(pd.DataFrame(row, index=members))
        figures[name] = pd.concat(parts).reindex(table.index)
        applies[name] = style.applies(Market(table)) if style.applies else pd.Series(True, index=table.index)
    return Results(table["scheme"], figures, pd.DataFrame(applies))


def names_of(fits: Mapping[str, bool]) -> Sequence[str]:
    return [name for name in STYLES if fits.get(name)]
