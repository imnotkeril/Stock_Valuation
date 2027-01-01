"""
Price and fair value at the end of every year since 2015 (SPEC AC62.3).

Today's method on what was known then (rule R3): annual reports filed before the day, the price of the day, the ten-year
Treasury yield of the day, and a beta from the five years before. The application did not publish these values at the time.
Method, multiples of the sectors and growth limits are those of today, so the values carry some hindsight.

The statements are put together the same way as in the historical accuracy test (docs/review/VALUATION_ACCURACY.md). The
result is stored in a file of its own: it can always be counted again, unlike the days in ``history_store``.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from StockAnalysisSystem.src.config import normalize_sector
from StockAnalysisSystem.src.models.red_flags import CONCEPTS
from StockAnalysisSystem.src.scoring import validation as v
from StockAnalysisSystem.src.utils import rates, report_facts, user_store
from StockAnalysisSystem.src.utils.financial_data import build_financial_data, to_float
from StockAnalysisSystem.src.utils.point_in_time import split_series
from StockAnalysisSystem.src.valuation import timing
from StockAnalysisSystem.src.valuation.base_valuation import METHOD_VERSION
from StockAnalysisSystem.src.valuation.sector_factor import ValuationFactory

logger = logging.getLogger(__name__)

FIRST_YEAR = 2015
BENCHMARK = "SPY"
BETA_MONTHS, MIN_BETA_MONTHS = 60, 24
#: The last fiscal year may have ended this long ago: a year, plus the months a report takes
MAX_REPORT_AGE = 500
#: Interest above this share of the market value means there is debt the company tags in some other way
NOTICEABLE_INTEREST = 0.002
FILE = "past_values.db"
MIGRATIONS = (
    """
    CREATE TABLE past_values (
        symbol TEXT NOT NULL, day TEXT NOT NULL, price REAL, fair_value REAL, low REAL, high REAL, risk_free_rate REAL, beta REAL,
        fiscal_year_end TEXT, why TEXT NOT NULL, counted TEXT NOT NULL, method_version TEXT NOT NULL, PRIMARY KEY (symbol, day));
    """,
)

_SAME = ("cost_of_revenue", "gross_profit", "sga_expense", "operating_income", "pretax_income", "net_income", "net_interest_income",
         "depreciation", "operating_cash_flow", "dividends_paid", "share_repurchases", "rd_expense", "diluted_shares")
DURATIONS: Dict[str, Sequence[str]] = {
    **{item: CONCEPTS[item] for item in _SAME},
    "revenue": (*(c for c in CONCEPTS["revenue"]), "RealEstateRevenueNet"),
    "interest_expense": (*CONCEPTS["interest_expense"], "InterestPaidNet"),
    "tax": ("IncomeTaxExpenseBenefit",), "net_income_common": ("NetIncomeLossAvailableToCommonStockholdersBasic",),
    "amortisation": ("AmortizationOfIntangibleAssets",), "impairment": ("AssetImpairmentCharges", "ImpairmentOfRealEstate"),
    "property_gain": ("GainLossOnSaleOfProperties", "GainsLossesOnSalesOfInvestmentRealEstate", "GainLossOnSaleOfPropertyPlantEquipment"),
    "capital_expenditure": (
        "PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets", "PaymentsToAcquireOilAndGasPropertyAndEquipment",
        "PaymentsForCapitalImprovements", "PaymentsToAcquireRealEstateHeldForInvestment", "PaymentsToAcquireRealEstate",
        "PaymentsToAcquireAndDevelopRealEstate", "PaymentsToDevelopRealEstateAssets", "PaymentsToAcquireOtherPropertyPlantAndEquipment"),
    "stock_pay": ("ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"),
}
INSTANTS: Dict[str, Sequence[str]] = {
    **{item: CONCEPTS[item] for item in ("total_assets", "total_equity", "preferred_stock", "minority_interest", "current_assets",
                                         "current_liabilities", "short_term_investments", "short_term_borrowings", "goodwill", "intangible_assets")},
    "liabilities": ("Liabilities",), "cash": (*CONCEPTS["cash"], "CashAndDueFromBanks"),
    "securities": ("MarketableSecuritiesNoncurrent", "AvailableForSaleSecuritiesDebtSecuritiesNoncurrent", "AvailableForSaleSecuritiesNoncurrent"),
    "stakes": ("EquityMethodInvestments",),
    "long_term_debt": ("LongTermDebtNoncurrent",), "long_term_debt_and_leases": ("LongTermDebtAndCapitalLeaseObligations",),
    "debt_total": ("LongTermDebt", "DebtInstrumentCarryingAmount", "SeniorNotes", "UnsecuredDebt", "NotesPayable"),
    "debt_current": ("DebtCurrent",), "debt_due": ("LongTermDebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent"),
    "inventory": ("InventoryNet",), "receivables": ("AccountsReceivableNetCurrent", "ReceivablesNetCurrent"),
    "retained": ("RetainedEarningsAccumulatedDeficit",),
    "property": ("PropertyPlantAndEquipmentNet", "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetAfterAccumulatedDepreciationAndAmortization",
                 "RealEstateInvestmentPropertyNet", "PublicUtilitiesPropertyPlantAndEquipmentNet"),
    "deferred_tax": ("DeferredIncomeTaxLiabilitiesNet", "DeferredTaxLiabilitiesNoncurrent"),
}


class NotKnown(ValueError):
    """Why a year can not be valued, in words for the page."""


@dataclass(frozen=True)
class PastValue:
    """One year end. ``why`` says what is missing when there is no fair value."""

    day: str
    price: Optional[float] = None
    fair_value: Optional[float] = None
    low: Optional[float] = None
    high: Optional[float] = None
    risk_free_rate: Optional[float] = None
    beta: Optional[float] = None
    fiscal_year_end: Optional[str] = None
    why: str = ""


# ---------------------------------------------------------------------------
# Statements as filed by a day
# ---------------------------------------------------------------------------
def filed_facts(companies: Sequence[Mapping[str, Any]], splits: pd.Series) -> pd.DataFrame:
    """Annual facts with filing dates, share counts on today's split basis. Registrants of one company are read as one."""
    rows = [row for company in companies for row in v.extract_facts(0, company, DURATIONS, INSTANTS)]
    facts = pd.DataFrame(rows, columns=v.FACT_COLUMNS)
    facts = facts.assign(period_end=pd.to_datetime(facts["period_end"]), filed=pd.to_datetime(facts["filed"]))
    return v.shares_on_todays_basis(facts, splits.to_frame("splits"), {0: "splits"}) if len(facts) else facts


def statements_on(facts: pd.DataFrame, day: pd.Timestamp, sector: str, market_value: Callable[[float], float]) -> Tuple[pd.DataFrame, ...]:
    """
    Income statement, balance sheet and cash flow of the last four fiscal years in the shape of Yahoo Finance, out of reports
    filed before ``day``. ``market_value`` turns the share count into dollars. Raises :class:`NotKnown`.
    """
    known = v.known_facts(facts, day).pivot(index="item", columns="period_end", values="value")
    results = known.loc[known.index.intersection(["net_income", "revenue"])].dropna(axis=1, how="all").columns
    years = sorted(results, reverse=True)[:4]
    if not years:
        raise NotKnown("no annual report had been filed yet")
    if (day - years[0]).days > MAX_REPORT_AGE:
        raise NotKnown(f"the last annual report known then was for the year to {years[0]:%b %Y}")
    known = known.reindex(columns=years)

    def x(item: str) -> pd.Series:
        return known.loc[item] if item in known.index else pd.Series(np.nan, index=years)

    lender = normalize_sector(sector) == "Financials"
    shares = x("diluted_shares")
    if pd.isna(shares.iloc[0]):
        raise NotKnown("the report gives no share count")
    spent = x("capital_expenditure")
    if not lender and pd.isna(spent.iloc[0]):
        raise NotKnown("the capital expenditure of the last year was not found")
    interest = x("interest_expense")
    short = x("debt_current").fillna(x("debt_due").fillna(0) + x("short_term_borrowings").fillna(0))
    long = x("long_term_debt").fillna(x("long_term_debt_and_leases"))
    long = long.fillna((x("debt_total") - x("debt_due").fillna(0)).clip(lower=0))
    if not lender and pd.isna(long.iloc[0]) and not short.iloc[0] and interest.iloc[0] > NOTICEABLE_INTEREST * market_value(shares.iloc[0]):
        raise NotKnown("the company paid interest, but its debt was not found")
    profit = x("operating_income").fillna(x("pretax_income") + interest.fillna(0))
    common = x("net_income_common").fillna(x("net_income"))
    equity, preferred, cash = x("total_equity"), x("preferred_stock").fillna(0), x("cash")
    goodwill, intangibles = x("goodwill"), x("intangible_assets")
    income = {
        "Total Revenue": x("revenue"), "Cost Of Revenue": x("cost_of_revenue"),
        "Gross Profit": x("gross_profit").fillna(x("revenue") - x("cost_of_revenue")), "Research And Development": x("rd_expense"),
        "Selling General And Administration": x("sga_expense"), "Operating Income": profit, "EBIT": profit, "EBITDA": profit + x("depreciation"),
        "Interest Expense": interest, "Net Interest Income": x("net_interest_income") if lender else shares * np.nan,
        "Pretax Income": x("pretax_income"), "Tax Provision": x("tax"), "Net Income": x("net_income"), "Net Income Common Stockholders": common,
        "Diluted Average Shares": shares, "Diluted EPS": common / shares, "Reconciled Depreciation": x("depreciation"),
        "Gain On Sale Of Ppe": x("property_gain")}
    balance = {
        "Total Assets": x("total_assets"),
        "Total Liabilities Net Minority Interest": x("liabilities").fillna(x("total_assets") - equity - x("minority_interest").fillna(0)),
        "Stockholders Equity": equity, "Common Stock Equity": equity - preferred, "Preferred Stock": preferred.where(preferred > 0),
        "Minority Interest": x("minority_interest"), "Current Assets": x("current_assets"), "Current Liabilities": x("current_liabilities"),
        "Working Capital": x("current_assets") - x("current_liabilities"), "Cash And Cash Equivalents": cash,
        "Cash Cash Equivalents And Short Term Investments": cash + x("short_term_investments").fillna(0),
        "Long Term Debt": long, "Current Debt": short.where((short > 0) | long.notna()), "Total Debt": long.fillna(0) + short,
        "Inventory": x("inventory"), "Accounts Receivable": x("receivables"), "Retained Earnings": x("retained"), "Net PPE": x("property"),
        "Goodwill": goodwill, "Other Intangible Assets": intangibles,
        "Goodwill And Other Intangible Assets": (goodwill.fillna(0) + intangibles.fillna(0)).where(goodwill.notna() | intangibles.notna()),
        "Tangible Book Value": equity - preferred - goodwill.fillna(0) - intangibles.fillna(0), "Ordinary Shares Number": shares,
        # without an operating profit of its own the profit above already contains the income of these stakes
        "Long Term Equity Investment": x("stakes").where(x("operating_income").notna()), "Investmentin Financial Assets": x("securities"),
        "Non Current Deferred Taxes Liabilities": x("deferred_tax")}
    cash_flow = {
        "Operating Cash Flow": x("operating_cash_flow"), "Capital Expenditure": -spent,
        "Free Cash Flow": x("operating_cash_flow") - spent.fillna(0), "Depreciation And Amortization": x("depreciation"),
        "Amortization Of Intangibles": x("amortisation"), "Cash Dividends Paid": -x("dividends_paid"),
        "Repurchase Of Capital Stock": -x("share_repurchases"), "Stock Based Compensation": x("stock_pay"),
        "Asset Impairment Charge": x("impairment")}
    return tuple(pd.DataFrame(rows).T.dropna(how="all") for rows in (income, balance, cash_flow))


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------
@contextmanager
def as_of(day: pd.Timestamp, rate: float) -> Iterator[None]:
    """Valuations inside refer to ``day`` and use its risk-free rate; other sessions of the application do not notice."""
    one = timing.PAST_DAY.set(day.date())
    two = rates.PAST_RATE.set(rates.RiskFreeRate(rate, "FRED DGS10", f"{day:%Y-%m-%d}"))
    try:
        yield
    finally:
        rates.PAST_RATE.reset(two)
        timing.PAST_DAY.reset(one)


def year_ends(today: Optional[date] = None) -> List[pd.Timestamp]:
    """December 31 of every full year since 2015."""
    return [pd.Timestamp(year, 12, 31) for year in range(FIRST_YEAR, (today or date.today()).year)]


def last_before(series: pd.Series, day: pd.Timestamp, days: int = 10) -> Optional[float]:
    found = series.loc[day - pd.Timedelta(days=days):day].dropna()
    return float(found.iloc[-1]) if len(found) else None


def beta_on(returns: pd.DataFrame, day: pd.Timestamp) -> Optional[float]:
    """Monthly returns of the five years before ``day`` against the S&P 500 (columns ``own`` and ``market``)."""
    window = returns.loc[:day].iloc[-BETA_MONTHS:].dropna()
    return float(window.cov().iloc[0, 1] / window["market"].var()) if len(window) >= MIN_BETA_MONTHS else None


def _total_return(prices: pd.DataFrame) -> pd.Series:
    if prices.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    series = prices["Adj Close" if "Adj Close" in prices else "Close"].astype(float)
    return series.set_axis(_days(series.index))


def _days(index: Any) -> pd.DatetimeIndex:
    days = pd.DatetimeIndex(index)
    return (days.tz_localize(None) if days.tz is not None else days).normalize()


def count(ticker: str, loader: Any, progress: Callable[[float, str], None] = lambda share, text: None) -> List[PastValue]:
    """Every year end since 2015. Needs the network once for prices of eleven years, rates and SEC facts."""
    days = year_ends()
    start, end = f"{FIRST_YEAR - 5}-01-01", days[-1].strftime("%Y-%m-%d")
    progress(0.05, "Reading reports and prices")
    info, extras = loader.get_company_info(ticker) or {}, loader.get_company_extras(ticker) or {}
    splits = split_series(extras.get("splits"))
    facts = filed_facts(report_facts.get_facts(ticker), splits)
    prices, market = (loader.get_historical_prices(symbol, start, end) for symbol in (ticker, BENCHMARK))
    if prices.empty:
        return [PastValue(f"{day:%Y-%m-%d}", why="no price") for day in days]
    close = prices["Close"].astype(float).set_axis(_days(prices.index))
    monthly = pd.DataFrame({"own": _total_return(prices), "market": _total_return(market)}).resample("ME").last().pct_change(fill_method=None)
    yields = loader.get_macro_indicators(["TREASURY_10Y"], start, end)["TREASURY_10Y"]
    yields = yields.iloc[:, 0].dropna() / 100 if not yields.empty else pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    paid = pd.Series({pd.Timestamp(day).tz_localize(None): float(amount) for day, amount in extras.get("dividends") or []}, dtype=float).sort_index()
    wrong_class = _wrong_class(facts, close, to_float(info.get("market_cap")))
    factory, found = ValuationFactory(loader), []
    for number, day in enumerate(days):
        progress(0.15 + 0.85 * number / len(days), f"Counting {day.year}")
        price, rate, beta = last_before(close, day), last_before(yields, day), beta_on(monthly, day)
        row = PastValue(f"{day:%Y-%m-%d}", price, risk_free_rate=rate, beta=beta)
        dividends = float(paid.loc[day - pd.DateOffset(years=1):day].sum()) if len(paid) else 0.0
        try:
            if price is None:
                raise NotKnown("the shares were not traded yet")
            if rate is None:
                raise NotKnown("the Treasury yield of the day could not be loaded")
            if wrong_class:
                raise NotKnown(wrong_class)
            row = _value(ticker, row, facts, day, info, dividends, factory)
        except NotKnown as reason:
            row = PastValue(**{**asdict(row), "why": str(reason)})
        found.append(row)
    return found


def _wrong_class(facts: pd.DataFrame, close: pd.Series, market_cap: Optional[float]) -> str:
    """Reason when the share count of the last report does not fit today's market value (another class or unit)."""
    if facts.empty:
        return "SEC has no annual reports with figures in US dollars"
    counts = facts[facts["item"] == "diluted_shares"].sort_values(["period_end", "filed"])
    if counts.empty or not market_cap:
        return "" if len(counts) else "the reports give no share count"
    ratio = counts["value"].iloc[-1] * float(close.dropna().iloc[-1]) / market_cap
    return "" if v.UNIT_CHECK[0] < ratio < v.UNIT_CHECK[1] else "the reports count another class of shares than the one traded"


def _value(ticker: str, row: PastValue, facts: pd.DataFrame, day: pd.Timestamp, info: Mapping[str, Any], dividends: float,
           factory: ValuationFactory) -> PastValue:
    sector, price = str(info.get("sector") or ""), row.price
    statements = statements_on(facts, day, sector, lambda shares: shares * price)
    shares = float(statements[0].loc["Diluted Average Shares"].iloc[0])
    profile = {"symbol": ticker, "sector": sector, "industry": info.get("industry") or "", "current_price": price, "market_cap": shares * price,
               "shares_outstanding": shares, "beta": row.beta, "dividend_rate": dividends or None, "dividend_yield": dividends / price if dividends else None}
    with as_of(day, row.risk_free_rate):
        result = factory.get_company_valuation(ticker, sector=sector, financial_data=build_financial_data(*statements, profile))
    summary, fair = result.get("valuation_summary") or {}, to_float(result.get("value_per_share"))
    return PastValue(row.day, price, fair, to_float(summary.get("min")), to_float(summary.get("max")), row.risk_free_rate, row.beta,
                     f"{statements[0].columns[0]:%Y-%m-%d}", "" if fair is not None else "the models of the sector gave no value")


# ---------------------------------------------------------------------------
# Stored results
# ---------------------------------------------------------------------------
def path() -> Path:
    return Path(user_store.USER_DIR) / FILE


def save(ticker: str, values: Sequence[PastValue]) -> None:
    """Replaces everything stored for the company."""
    names = [f.name for f in fields(PastValue)]
    with user_store.database(path(), MIGRATIONS) as db:
        db.execute("DELETE FROM past_values WHERE symbol=?", (ticker.upper(),))
        db.executemany(f"INSERT INTO past_values (symbol, {', '.join(names)}, counted, method_version) VALUES ({', '.join('?' * (len(names) + 3))})",
                       [(ticker.upper(), *asdict(value).values(), date.today().isoformat(), METHOD_VERSION) for value in values])


def load(ticker: str) -> pd.DataFrame:
    """Stored year ends by day, oldest first; empty when nothing was counted yet."""
    if not path().exists():
        return pd.DataFrame()
    with user_store.database(path(), MIGRATIONS) as db:
        table = pd.read_sql_query("SELECT * FROM past_values WHERE symbol=? ORDER BY day", db, params=(ticker.upper(),))
    return table.assign(day=pd.to_datetime(table["day"])).set_index("day").drop(columns="symbol")


def out_of_date(table: pd.DataFrame, today: Optional[date] = None) -> str:
    """Why the stored result should be counted again; empty when it is fine."""
    if table["method_version"].iloc[-1] != METHOD_VERSION:
        return "the valuation method has changed since"
    return "a year has ended since" if table.index[-1] < year_ends(today)[-1] else ""
