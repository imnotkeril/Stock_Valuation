"""
Metrics that matter in one sector, by fiscal year and against the sector (SPEC F67). Context only: fair values do not use them.

One formula serves both sides. A company is a table with a row per fiscal year (annual reports), a sector a table with a row
per company (universe snapshot plus the SEC frames named in :data:`EXTRA`). Columns are ``<item>_<years back>``.

Not taken from filings because SEC data carries it without a usable total: proved oil and gas reserves (tagged by region and
product only), bad loans, Tier 1 capital. Those are typed in by hand (``utils/sector_inputs.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from StockAnalysisSystem.src.config import DATA_DIR, normalize_sector
from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.models.capital_allocation import AnnualFacts
from StockAnalysisSystem.src.scoring import metrics as rating
from StockAnalysisSystem.src.universe import build, industry, sources
from StockAnalysisSystem.src.universe.store import UniverseStore

BANKS, INSURERS, OTHER_FINANCIALS = "Banks", "Insurers", "Other Financials"
FINANCIALS = (BANKS, INSURERS, OTHER_FINANCIALS)
SCHEMES = ("Technology", "Healthcare", BANKS, INSURERS, OTHER_FINANCIALS, "Consumer Discretionary", "Consumer Staples",
           "Communication Services", "Industrials", "Energy", "Materials", "Utilities", "Real Estate")
INDUSTRIES = {
    BANKS: ("Banks - Diversified", "Banks - Regional"),
    INSURERS: ("Insurance - Property & Casualty", "Insurance - Life", "Insurance - Diversified", "Insurance - Reinsurance",
               "Insurance - Specialty"),
}
#: A median of fewer companies says nothing
MIN_COMPANIES = 5
#: Years of the company behind a figure "over the cycle"
CYCLE, MIN_CYCLE = 10, 5
LAGS = 4
#: A period that ends the fiscal year of a smaller share of the companies is not worth a request
RARE = 0.03
#: Debt below this share of both the year before and the year after is a slip in the filing
SLIP = 0.1


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Item:
    """A figure outside the universe snapshot: names tried in order, and how many years back a formula needs it."""

    concepts: Tuple[str, ...]
    point: bool = False
    lags: int = 0


ITEMS: Dict[str, Item] = {
    "research": Item(("ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"), lags=3),
    "stock_pay": Item(("ShareBasedCompensation", "AllocatedShareBasedCompensationExpense")),
    "orders": Item(("RevenueRemainingPerformanceObligation",), True, 1),
    "deferred_revenue": Item(("ContractWithCustomerLiability", "ContractWithCustomerLiabilityCurrent"), True),
    "goodwill": Item(("Goodwill",), True, 1),
    "intangibles": Item(("IntangibleAssetsNetExcludingGoodwill", "FiniteLivedIntangibleAssetsNet"), True, 1),
    "preferred": Item(("PreferredStockValue",), True, 1),
    "net_common": Item(("NetIncomeLossAvailableToCommonStockholdersBasic",)),
    "net_interest": Item(("InterestIncomeExpenseNet",)),
    "other_income": Item(("NoninterestIncome",)),
    "running_costs": Item(("NoninterestExpense",)),
    "loans": Item(("FinancingReceivableExcludingAccruedInterestBeforeAllowanceForCreditLoss", "NotesReceivableGross",
                   "FinancingReceivableExcludingAccruedInterestAfterAllowanceForCreditLoss", "NotesReceivableNet"), True),
    "allowance": Item(("FinancingReceivableAllowanceForCreditLossExcludingAccruedInterest", "FinancingReceivableAllowanceForCreditLosses"), True),
    "deposits": Item(("Deposits",), True),
    "premiums": Item(("PremiumsEarnedNet",)),
    "claims": Item(("PolicyholderBenefitsAndClaimsIncurredNet",)),
    "insurance_costs": Item(("BenefitsLossesAndExpenses",)),
    "investment_income": Item(("NetInvestmentIncome",)),
    "inventory": Item(("InventoryNet",), True, 1),
    "receivables": Item(("AccountsReceivableNetCurrent", "ReceivablesNetCurrent"), True),
    "leases": Item(("OperatingLeaseLiability",), True),
    "leases_long": Item(("OperatingLeaseLiabilityNoncurrent",), True),
    "leases_due": Item(("OperatingLeaseLiabilityCurrent",), True),
    "sga": Item(("SellingGeneralAndAdministrativeExpense",)),
    "net_ppe": Item(("PropertyPlantAndEquipmentNet", "PublicUtilitiesPropertyPlantAndEquipmentNet",
                     "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetAfterAccumulatedDepreciationAndAmortization"), True, 1),
    "property_gains": Item(("GainLossOnSaleOfProperties", "GainsLossesOnSalesOfInvestmentRealEstate", "GainLossOnSaleOfPropertyPlantEquipment"), lags=1),
    # investment of companies that do not use the usual names, such as Verizon and some oil producers
    "spending": Item(("PaymentsToAcquireOtherProductiveAssets", "PaymentsToAcquireOilAndGasPropertyAndEquipment")),
}
EXTRA: Dict[str, Tuple[str, ...]] = {
    "Technology": ("research", "stock_pay", "orders", "deferred_revenue"),
    "Healthcare": ("research", "goodwill"),
    BANKS: ("net_interest", "other_income", "running_costs", "net_common", "loans", "allowance", "deposits", "goodwill", "intangibles", "preferred"),
    INSURERS: ("premiums", "claims", "insurance_costs", "investment_income"),
    "Consumer Discretionary": ("inventory", "leases", "leases_long", "leases_due"),
    "Consumer Staples": ("sga",),
    "Communication Services": ("spending",),
    "Industrials": ("orders", "inventory", "receivables"),
    "Energy": ("spending",),
    "Utilities": ("net_ppe",),
    "Real Estate": ("property_gains",),
}


class Table:
    """Columns of a table as numbers; a column nobody filled is missing, never zero."""

    def __init__(self, data: pd.DataFrame):
        self.data = rating.with_debt_and_gross_profit(data)

    def __call__(self, item: str, back: Optional[int] = 0) -> pd.Series:
        column = item if back is None else f"{item}_{back}"
        if column not in self.data.columns:
            return pd.Series(np.nan, index=self.data.index, dtype=float)
        return pd.to_numeric(self.data[column], errors="coerce").astype(float)

    def positive(self, item: str, back: Optional[int] = 0) -> pd.Series:
        found = self(item, back)
        return found.where(found > 0)

    def average(self, item: str) -> pd.Series:
        """Mean of the start and the end of the year; missing without both."""
        found = (self(item) + self(item, 1)) / 2
        return found.where(found > 0)

    def ebit(self, back: int = 0) -> pd.Series:
        """Operating income, else profit before interest and tax (oil companies and trusts have no operating line)."""
        built = self("net_income", back) + self("income_tax", back).fillna(0) + self("interest_expense", back)
        return self("operating_income", back).fillna(built)

    def ebitda(self, back: int = 0) -> pd.Series:
        return self.ebit(back) + self("depreciation", back)

    def invested(self) -> pd.Series:
        """Capital expenditure."""
        return self("capex").fillna(self("spending"))

    def free_cash(self) -> pd.Series:
        return self("operating_cash_flow") - self("capex")

    def ffo(self, back: int = 0) -> pd.Series:
        return self("net_income", back) + self("depreciation", back) - self("property_gains", back).fillna(0)

    def tangible(self, back: int = 0) -> pd.Series:
        """Common equity without goodwill and other intangible assets."""
        parts = [self(item, back).fillna(0) for item in ("preferred", "goodwill", "intangibles")]
        return self("equity", back) - sum(parts)


# ---------------------------------------------------------------------------
# Formulas
# ---------------------------------------------------------------------------
Formula = Callable[[Table], pd.Series]


def _share(part: str, whole: str = "revenue") -> Formula:
    return lambda t: t(part) / t.positive(whole)


def _positive(series: pd.Series) -> pd.Series:
    return series.where(series > 0)


def _change(t: Table, item: str) -> pd.Series:
    return t(item) / t.positive(item, 1) - 1


def _gross_margin(t: Table, back: int = 0) -> pd.Series:
    return t("gross_profit", back) / t.positive("revenue", back)


def _swing(t: Table) -> pd.Series:
    years = pd.concat([_gross_margin(t, back) for back in range(LAGS)], axis=1)
    return (years.max(axis=1) - years.min(axis=1)).where(years.notna().all(axis=1))


def _growth_per_research(t: Table) -> pd.Series:
    spent = t("research", 1) + t("research", 2) + t("research", 3)
    return (t("revenue") - t("revenue", 3)) / _positive(spent)


def _rotce(t: Table) -> pd.Series:
    capital = (t.tangible() + t.tangible(1)) / 2
    return t("net_common").fillna(t("net_income")) / _positive(capital)


def _debt_with_leases(t: Table) -> pd.Series:
    leases = t("leases").fillna(t("leases_long") + t("leases_due").fillna(0))
    return t("debt").add(leases, fill_value=0) / _positive(t.ebitda())


def _ffo_growth(t: Table) -> pd.Series:
    shares = t("diluted_shares") / t.positive("diluted_shares", 1)
    change = t.ffo() / _positive(t.ffo(1)) / shares - 1
    return change.where(shares.between(0.55, 1.9))  # larger moves are splits or mergers


def _worst_year(t: Table) -> pd.Series:
    worst = t.ebitda().rolling(CYCLE, min_periods=MIN_CYCLE).min()
    return t("debt") / _positive(worst)


def _against_cycle(t: Table) -> pd.Series:
    margin = t.ebit() / t.positive("revenue")
    return margin - margin.rolling(CYCLE, min_periods=MIN_CYCLE).mean()


PERCENT, POINTS, TIMES = "percent", "points", "multiple"


@dataclass(frozen=True)
class Metric:
    """
    ``better``: True higher, False lower, None neither. ``run`` is None for a figure that comes from elsewhere (``given``).
    ``own``: it needs ten years of one company, so there is no sector median. ``priced``: known for today only.
    """

    key: str
    name: str
    kind: str
    better: Optional[bool]
    formula: str
    why: str
    run: Optional[Formula] = None
    own: bool = False
    priced: bool = False

    def text(self, value: Optional[float]) -> str:
        if value is None or pd.isna(value):
            return "No data"
        if self.kind == PERCENT:
            return f"{value * 100:.1f}%"
        return f"{value * 100:+.1f} points" if self.kind == POINTS else f"{value:.2f}x"


def _of_rating(key: str, why: str, name: str = "") -> Metric:
    label, kind, better, formula = rating.METRIC_INFO[key]
    return Metric(key, name or label, PERCENT if kind == "percent" else TIMES, better, formula, why,
                  lambda t: rating.compute_metrics(t.data)[key], priced=key == "fcf_yield")


GROSS_MARGIN = Metric("gross_margin", "Gross margin", PERCENT, True, "(Revenue - cost of what was sold) / revenue",
                      "What is left of a sale before running costs; a high and steady one shows power over prices.", _gross_margin)
OPERATING_MARGIN = Metric("operating_margin", "Operating margin", PERCENT, True, "Operating income / revenue",
                          "What the business itself keeps of every dollar sold.", lambda t: t.ebit() / t.positive("revenue"))
ROIC = _of_rating("roic", "Growth is worth something only when the money in the business earns more than it costs.")
ROE = _of_rating("roe", "What the owners' money earned in the year.")
GROWTH = _of_rating("revenue_growth_3y", "Three years together hide one good or bad year.", "Revenue growth, 3 years")
PAYOUT = Metric("payout", "Dividends to net income", PERCENT, None, "Dividends paid / net income",
                "A high share leaves little to invest and little room in a bad year.", lambda t: t("dividends_paid") / t.positive("net_income"))
DEBT = Metric("debt_to_ebitda", "Debt / EBITDA", TIMES, False, "Interest-bearing debt / (operating income + depreciation)",
              "Years of cash profit needed to repay the debt.", lambda t: t("debt") / _positive(t.ebitda()))
COVERAGE = Metric("coverage", "Interest coverage", TIMES, True, "Operating income / interest expense",
                  "How many times the profit covers the interest.", lambda t: t.ebit() / t.positive("interest_expense"))
RENEWAL = Metric("capex_to_depreciation", "Investment / depreciation", TIMES, None, "Capital expenditure / depreciation",
                 "Below 1 the equipment gets older, well above 1 the company grows or prices rose.",
                 lambda t: t.invested() / t.positive("depreciation"))
RESEARCH = Metric("research", "Research to revenue", PERCENT, None, "Research and development / revenue",
                  "New products come from here; the money is spent long before it earns.", _share("research"))
ORDERS = Metric("orders", "Orders not delivered yet to revenue", TIMES, True, "Remaining performance obligations / revenue",
                "Years of revenue that are already under contract.", _share("orders"))
LARGEST = Metric("largest_line", "Largest product or segment", PERCENT, False, "Revenue of the largest line / revenue",
                 "Trouble of one product hits the whole company. Needs the annual report: Business > Products and Regions.")
BOOK = Metric("price_to_book", "Price / book value", TIMES, None, "Market value / equity",
              "What the market pays for a dollar of equity; fair only together with the return on it.",
              lambda t: t.positive("market_cap", None) / t.positive("equity"), priced=True)
CAPITAL = _of_rating("equity_to_assets", "The cushion that takes losses before anyone else does.")
WORST_YEAR = Metric("debt_in_worst_year", "Debt / EBITDA of the worst year", TIMES, False, "Debt now / lowest EBITDA of ten years",
                    "Prices of raw materials fall sooner or later; debt has to be bearable then, not today.", _worst_year, own=True)

METRICS: Dict[str, Tuple[Metric, ...]] = {
    "Technology": (
        GROWTH,
        Metric("rule_of_40", "Rule of 40", PERCENT, True, "Revenue growth + free cash flow / revenue",
               "Growth may cost money, but both together should be high. 40% is a rule of thumb, not tested on history.",
               lambda t: _change(t, "revenue") + t.free_cash() / t.positive("revenue")),
        GROSS_MARGIN, RESEARCH, ORDERS,
        Metric("deferred_revenue", "Deferred revenue to revenue", PERCENT, True, "Paid by customers, not delivered yet / revenue",
               "Customers pay in advance: cash today and revenue tomorrow.", _share("deferred_revenue")),
        Metric("stock_pay", "Pay in shares to revenue", PERCENT, False, "Share-based compensation / revenue",
               "A real cost that owners bear by dilution instead of cash.", _share("stock_pay")),
        ROIC),
    "Healthcare": (
        RESEARCH,
        Metric("growth_per_research", "Revenue growth per dollar of research", TIMES, True,
               "Change of revenue over 3 years / research of the 3 years before the last one",
               "Shows whether research turns into sales; bought companies count as growth too.", _growth_per_research),
        GROSS_MARGIN, OPERATING_MARGIN,
        Metric("goodwill", "Goodwill to assets", PERCENT, False, "Goodwill / total assets",
               "The price paid above net assets for bought companies; it is written off when they disappoint.", _share("goodwill", "total_assets")),
        LARGEST, DEBT),
    BANKS: (
        Metric("interest_margin", "Net interest income to assets", PERCENT, True, "Net interest income / average total assets",
               "Close to the net interest margin, which counts only assets that earn interest.",
               lambda t: t("net_interest") / t.average("total_assets")),
        Metric("efficiency", "Costs to income", PERCENT, False, "Running costs / (net interest income + other income)",
               "Cents spent to earn a dollar.", lambda t: t("running_costs") / _positive(t("net_interest") + t("other_income"))),
        Metric("rotce", "ROTCE", PERCENT, True, "Profit for common shares / average tangible common equity",
               "The return that pays for the price above tangible book value.", _rotce),
        Metric("price_to_tangible", "Price / tangible book value", TIMES, None, "Market value / tangible common equity",
               "Expensive is fair when ROTCE is high, so look at both together.",
               lambda t: t.positive("market_cap", None) / _positive(t.tangible()), priced=True),
        Metric("allowance", "Allowance to loans", PERCENT, None, "Allowance for credit losses / loans",
               "Set aside for loans that may not come back; card lenders need far more than mortgage lenders.", _share("allowance", "loans")),
        Metric("loans_to_deposits", "Loans to deposits", PERCENT, None, "Loans / deposits",
               "Above 100% the bank lends more than customers bring and depends on markets for money.", _share("loans", "deposits")),
        CAPITAL),
    INSURERS: (
        Metric("claims", "Claims to premiums", PERCENT, False, "Claims and benefits / premiums earned",
               "What goes back to customers. Life insurers pay from investment income too, so they can be above 100%.", _share("claims", "premiums")),
        Metric("insurance_costs", "Other costs to premiums", PERCENT, False, "(All costs - claims) / premiums earned",
               "Sales, staff and interest per dollar of premium.",
               lambda t: (t("insurance_costs") - t("claims")) / t.positive("premiums")),
        Metric("investment_income", "Investment income to revenue", PERCENT, None, "Net investment income / revenue",
               "Shows how much the result depends on interest rates and markets.", _share("investment_income")),
        BOOK, ROE, CAPITAL, GROWTH),
    OTHER_FINANCIALS: (GROWTH, OPERATING_MARGIN, _of_rating("net_margin", "What is left for the owners of every dollar earned."), ROE, BOOK, PAYOUT),
    "Consumer Discretionary": (
        Metric("inventory_turnover", "Inventory turnover", TIMES, True, "Cost of what was sold / average inventory",
               "How many times a year the goods are sold; slow goods end in discounts.",
               lambda t: t("cost_of_revenue").fillna(t("revenue") - t("gross_profit")) / t.average("inventory")),
        Metric("inventory_growth", "Inventory growth less revenue growth", POINTS, False, "Change of inventory - change of revenue",
               "Goods that pile up faster than they sell often come before discounts.",
               lambda t: _change(t, "inventory") - _change(t, "revenue")),
        Metric("debt_with_leases", "Debt with leases / EBITDA", TIMES, False, "(Debt + operating leases) / EBITDA",
               "Rent of shops is a debt in all but name.", _debt_with_leases),
        GROSS_MARGIN, OPERATING_MARGIN, ROIC),
    "Consumer Staples": (
        GROSS_MARGIN,
        Metric("gross_margin_swing", "Swing of the gross margin, 4 years", PERCENT, False, "Highest less lowest gross margin of 4 years",
               "A strong brand passes higher costs on, so its margin hardly moves.", _swing),
        Metric("sga", "Sales and administration to revenue", PERCENT, None, "Selling, general and administrative costs / revenue",
               "Advertising keeps the brand alive, but the costs must not outgrow sales.", _share("sga")),
        PAYOUT, OPERATING_MARGIN, ROIC),
    "Communication Services": (
        Metric("capex", "Investment to revenue", PERCENT, None, "Capital expenditure / revenue",
               "Networks and data centres take cash every year before the owners see any.",
               lambda t: t.invested() / t.positive("revenue")),
        DEBT, LARGEST, OPERATING_MARGIN, GROWTH, ROIC),
    "Industrials": (
        ORDERS,
        Metric("new_orders", "New orders to revenue, estimate", TIMES, True, "(Revenue + change of orders not delivered yet) / revenue",
               "Above 1 more work comes in than goes out. Estimated from the change of orders.",
               lambda t: 1 + (t("orders") - t("orders", 1)) / t.positive("revenue")),
        RENEWAL,
        Metric("working_capital", "Working capital to revenue", PERCENT, False, "(Receivables + inventory) / revenue",
               "Money tied up in goods and unpaid bills.", lambda t: (t("receivables") + t("inventory").fillna(0)) / t.positive("revenue")),
        OPERATING_MARGIN, ROIC),
    "Energy": (
        _of_rating("fcf_yield", "Cash left after investment for each dollar of the price; one year depends on the oil price.", "Free cash flow to price"),
        RENEWAL, DEBT, WORST_YEAR, OPERATING_MARGIN, ROIC),
    "Materials": (
        OPERATING_MARGIN,
        Metric("margin_to_cycle", "Operating margin against its ten-year mean", POINTS, None, "Margin of the year - mean of up to ten years",
               "A margin far above its mean seldom lasts when prices of raw materials turn.", _against_cycle, own=True),
        DEBT, WORST_YEAR, RENEWAL, ROIC),
    "Utilities": (
        Metric("asset_growth", "Growth of plants and networks", PERCENT, True, "Change of net property, plant and equipment",
               "Stands in for the rate base, on which the regulator allows a return.", lambda t: _change(t, "net_ppe")),
        ROE, DEBT,
        Metric("dividend_cover", "Dividend cover", TIMES, True, "Net income / dividends paid",
               "Below 1 the dividend is not earned.", lambda t: t("net_income") / t.positive("dividends_paid")),
        COVERAGE, RENEWAL),
    "Real Estate": (
        Metric("ffo_margin", "FFO to revenue", PERCENT, True, "FFO / revenue; FFO = net income + depreciation - gains on sales of property",
               "Buildings seldom lose value as fast as they are written down, so FFO replaces profit. Our estimate, not the company's figure.",
               # revenue below depreciation is one line of the revenue tagged as all of it (Camden)
               lambda t: t.ffo() / t.positive("revenue").where(~(t("revenue") < t("depreciation")))),
        Metric("ffo_growth", "FFO per share growth", PERCENT, True, "FFO per diluted share against the year before",
               "Trusts grow by issuing shares, so only growth per share counts.", _ffo_growth),
        Metric("price_to_ffo", "Price / FFO", TIMES, None, "Market value / FFO",
               "The price / earnings ratio of a trust.", lambda t: t.positive("market_cap", None) / _positive(t.ffo()), priced=True),
        Metric("ffo_payout", "Dividends to FFO", PERCENT, False, "Dividends paid / FFO",
               "Trusts must pay out most of their taxable profit; a share near 100% leaves nothing for repairs.",
               lambda t: t("dividends_paid") / _positive(t.ffo())),
        DEBT, COVERAGE),
}


def scheme_of(sector: Optional[str], industry_name: Optional[str]) -> Optional[str]:
    """Which set of metrics fits a company; None for an unknown sector."""
    name = normalize_sector(sector)
    if name == "Financials":
        kinds = rf.company_kinds(sector, industry_name)
        return BANKS if rf._BANK in kinds else INSURERS if rf._INSURER in kinds else OTHER_FINANCIALS
    return name if name in METRICS else None


def compute(data: pd.DataFrame, scheme: str) -> pd.DataFrame:
    """Every metric of the scheme for every row; figures given from elsewhere are left out."""
    table = Table(data)
    found = {m.key: m.run(table) for m in METRICS[scheme] if m.run}
    return pd.DataFrame(found, index=data.index).replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------------------
# One company
# ---------------------------------------------------------------------------
def reason_missing(metric: Metric, newest: bool = True) -> str:
    """Why a figure reads "No data"."""
    if metric.run is None:
        return "Needs the annual report."
    if metric.priced and not newest:
        return "The price of that day is not used here."
    if metric.own:
        return f"Needs {MIN_CYCLE} annual reports, and a year with negative EBITDA leaves nothing to divide by."
    return "The annual report does not name a figure it needs, or the figure it is divided by is zero or negative."


_BASIC = {**{item: (tuple(names), False) for item, names in sources.DURATION_CONCEPTS.items()},
          **{item: (tuple(names), True) for item, names in sources.INSTANT_CONCEPTS.items()}}


def company_table(facts: AnnualFacts, scheme: str, market_cap: Optional[float] = None, count: int = CYCLE) -> pd.DataFrame:
    """One row per fiscal year, oldest first. The market value belongs to the newest year alone."""
    names = {**_BASIC, **{item: (ITEMS[item].concepts, ITEMS[item].point) for item in EXTRA.get(scheme, ())}}
    ends = facts.ends()
    rows: Dict[pd.Timestamp, Dict[str, Optional[float]]] = {}
    for end in ends[-count:]:
        row: Dict[str, Optional[float]] = {}
        day: Optional[pd.Timestamp] = end
        for back in range(LAGS):
            if day is None:
                break
            row.update({f"{item}_{back}": facts.value(concepts, day, point) for item, (concepts, point) in names.items()})
            day = next((e for e in reversed(ends) if rf._full_year_apart(day, e)), None)
        rows[end] = row
    table = pd.DataFrame.from_dict(rows, orient="index")
    for column in ("long_term_debt_0", "long_term_debt_total_0"):  # a part of the debt tagged as all of it (Prologis 2021)
        if column in table:
            debt = pd.to_numeric(table[column], errors="coerce").astype(float)
            table[column] = debt.mask((debt < debt.shift(1) * SLIP) & (debt < debt.shift(-1) * SLIP))
    if market_cap and len(table):
        table.loc[table.index[-1], "market_cap"] = float(market_cap)
    return table


def company_metrics(facts: AnnualFacts, scheme: str, market_cap: Optional[float] = None) -> pd.DataFrame:
    """Metrics of the scheme by fiscal year, oldest first; empty without annual reports at SEC."""
    table = company_table(facts, scheme, market_cap)
    return compute(table, scheme) if len(table) else pd.DataFrame()


# ---------------------------------------------------------------------------
# The sector
# ---------------------------------------------------------------------------
def store() -> UniverseStore:
    """Frames of the sector items, apart from the universe so that its snapshot stays as it is."""
    return UniverseStore(DATA_DIR / "universe" / "sectors.db")


def members(snapshot: pd.DataFrame, scheme: str) -> pd.DataFrame:
    """Companies of the scheme with annual figures: one share class each, traded often enough. ``snapshot`` is indexed by symbol."""
    def flag(column: str) -> pd.Series:
        return snapshot[column].fillna(False).astype(bool)

    usable = snapshot[~flag("secondary_class") & ~flag("illiquid") & ~flag("no_fundamentals") & snapshot["cik"].notna()]
    if scheme not in FINANCIALS:
        return usable[usable["sector"] == scheme].copy()
    usable = usable[usable["sector"] == "Financials"]
    lists = {name: {s for i in names for s in industry.symbols(i)} for name, names in INDUSTRIES.items()}
    if scheme in lists:
        return usable[usable.index.isin(lists[scheme])].copy()
    if not all(lists.values()):  # without the lists banks would count as other financials
        return usable.iloc[:0].copy()
    return usable[~usable.index.isin(set().union(*lists.values()))].copy()


def _frame_of(end: pd.Timestamp, point: bool) -> Tuple[str, date]:
    """SEC frame that holds a fiscal year or a balance sheet day: the year of its middle, the nearest end of a quarter."""
    if not point:
        year = (end - pd.Timedelta(days=180)).year
        return f"CY{year}", date(year, 12, 31)
    quarters = [sources._quarter_end(year, q) for year in (end.year - 1, end.year) for q in range(1, 5)]
    near = min(quarters, key=lambda day: abs((end.date() - day).days))
    return f"CY{near.year}Q{(near.month - 1) // 3 + 1}I", near


def frame_specs(companies: pd.DataFrame, scheme: str) -> List[sources.FrameSpec]:
    """Frames the scheme needs, only for periods in which enough of its companies end their year."""
    ends = pd.to_datetime(companies["fiscal_year_end"]).dropna()
    specs: Dict[Tuple[str, str], sources.FrameSpec] = {}
    for item in EXTRA.get(scheme, ()):
        wanted = ITEMS[item]
        for back in range(wanted.lags + 1):
            periods = pd.Series([_frame_of(end, wanted.point) for end in ends - pd.DateOffset(years=back)], dtype=object)
            shares = periods.value_counts(normalize=True)
            for period, day in shares[shares >= RARE].index:
                for priority, concept in enumerate(wanted.concepts):
                    specs[concept, period] = sources.FrameSpec(item, concept, priority, period, "USD", day)
    return list(specs.values())


def missing_frames(companies: pd.DataFrame, scheme: str, today: Optional[date] = None) -> int:
    """How many requests to SEC a download would take now."""
    return len(build.due_frames(store(), frame_specs(companies, scheme), today or date.today()))


def refresh(companies: pd.DataFrame, scheme: str, today: Optional[date] = None, progress: build.Progress = build._silent) -> Dict[str, int]:
    """Download what is missing; a failed request is tried again by the next run."""
    return build.refresh_frames(store(), today or date.today(), progress, frame_specs(companies, scheme))


def sector_table(companies: pd.DataFrame, scheme: str) -> pd.DataFrame:
    """Rows of ``companies`` with the sector items next to the universe figures."""
    table = companies.copy()
    items = EXTRA.get(scheme, ())
    if not items or table.empty:
        return table
    earlier = {old: new for new, old in sources.PREDECESSOR_CIKS.items()}
    ciks = table["cik"].astype(int)
    facts = store().facts_of([*ciks, *earlier], items)
    facts["cik"] = facts["cik"].replace(earlier)
    facts = facts.drop_duplicates(["cik", "item", "period_end"])
    anchors = pd.to_datetime(pd.Series(table["fiscal_year_end"].to_numpy(), index=ciks.to_numpy())).dropna()
    extra = build.by_years_back(facts, anchors)
    return table.join(extra.reindex(ciks.to_numpy()).set_axis(table.index))


def sector_metrics(companies: pd.DataFrame, scheme: str) -> pd.DataFrame:
    """Metrics of every company for its last fiscal year; those that need ten years of one company are left out."""
    found = compute(sector_table(companies, scheme), scheme)
    return found.drop(columns=[m.key for m in METRICS[scheme] if m.own])


@dataclass(frozen=True)
class Spread:
    """Middle half of the companies that report a metric."""

    companies: int
    low: float
    median: float
    high: float


def spread(values: Optional[pd.Series]) -> Optional[Spread]:
    """None with fewer than :data:`MIN_COMPANIES` companies."""
    known = values.dropna() if values is not None else pd.Series(dtype=float)
    if len(known) < MIN_COMPANIES:
        return None
    return Spread(len(known), *(float(known.quantile(q)) for q in (0.25, 0.5, 0.75)))


def spreads(table: pd.DataFrame) -> Mapping[str, Spread]:
    return {key: found for key in table.columns if (found := spread(table[key]))}


def by_key(scheme: str, keys: Optional[Sequence[str]] = None) -> Dict[str, Metric]:
    return {m.key: m for m in METRICS[scheme] if keys is None or m.key in keys}
