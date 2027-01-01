"""
Red flags by fiscal year (SPEC F58, AC58.1 and AC58.3).

Every check of ``CHECKS`` gives one cell per fiscal year: clear, watch, serious, not applicable or no data, with the
figure, the sentence behind it and the source. Checks of the share, of insiders and of the price have only a "now" cell.

Where the figures come from, in this order: annual statements of Yahoo Finance (the figures of the other pages), then the
figures companies tag for SEC, which reach further back. One cell never mixes the two. A comparison with the year before
takes both years from one filing when it comes from SEC, so share splits, restatements and new definitions do not look
like growth, and only years of the same length are compared.

A flag is a reason to read further, not a verdict. The result never changes the fair value, the rating or the label.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from StockAnalysisSystem.src.config import normalize_sector
from StockAnalysisSystem.src.models.earnings_quality import BENEISH_THRESHOLD, beneish_m_score
from StockAnalysisSystem.src.utils import financial_data as fd
from StockAnalysisSystem.src.utils import sec_edgar

CLEAR, WATCH, SERIOUS, NOT_APPLICABLE, NO_DATA = "clear", "watch", "serious", "not applicable", "no data"
#: Column of the time after the last fiscal year
NOW = "now"
YEARS = 10
YAHOO, SEC = "Yahoo Finance", "SEC"

# ---------------------------------------------------------------------------
# Annual figures
# ---------------------------------------------------------------------------
#: Item of ``financial_data`` -> US-GAAP concepts tried in order
FLOWS: Dict[str, Sequence[str]] = {
    "revenue": ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "RevenuesNetOfInterestExpense",
                "SalesRevenueNet", "RegulatedAndUnregulatedOperatingRevenue",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet"),
    "cost_of_revenue": ("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"),
    "gross_profit": ("GrossProfit",),
    "sga_expense": ("SellingGeneralAndAdministrativeExpense", "GeneralAndAdministrativeExpense"),
    "operating_income": ("OperatingIncomeLoss",),
    "pretax_income": (
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"),
    "tax_provision": ("IncomeTaxExpenseBenefit", "IncomeTaxExpenseBenefitContinuingOperations"),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "net_income_common": ("NetIncomeLossAvailableToCommonStockholdersBasic", "NetIncomeLossAvailableToCommonStockholdersDiluted"),
    "interest_expense": ("InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt", "InterestAndDebtExpense"),
    "net_interest_income": ("InterestIncomeExpenseNet",),
    "noninterest_income": ("NoninterestIncome",),
    "noninterest_expense": ("NoninterestExpense",),
    "loan_provision": ("ProvisionForLoanLeaseAndOtherLosses", "ProvisionForLoanAndLeaseLosses",
                       "FinancingReceivableExcludingAccruedInterestCreditLossExpenseReversal",
                       "ProvisionForLoanLossesExpensed"),
    "depreciation": ("DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet",
                     "DepreciationAndAmortization", "DepreciationAmortizationAndOther", "Depreciation"),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",
                            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"),
    "capital_expenditure": ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
                            "PaymentsToAcquireOilAndGasPropertyAndEquipment", "PaymentsForCapitalImprovements",
                            "PaymentsToDevelopRealEstateAssets", "PaymentsToAcquireAndDevelopRealEstate"),
    "share_repurchases": ("PaymentsForRepurchaseOfCommonStock",),
    "dividends_paid": ("PaymentsOfDividendsCommonStock", "PaymentsOfDividends"),
    "rd_expense": ("ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"),
    "diluted_shares": ("WeightedAverageNumberOfDilutedSharesOutstanding",
                       "WeightedAverageNumberOfShareOutstandingBasicAndDiluted",
                       "WeightedAverageNumberOfSharesOutstandingBasic"),
}
BALANCES: Dict[str, Sequence[str]] = {
    "total_assets": ("Assets",),
    "total_equity": ("StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
    "current_assets": ("AssetsCurrent",),
    "current_liabilities": ("LiabilitiesCurrent",),
    "cash": ("CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"),
    "short_term_investments": ("ShortTermInvestments", "MarketableSecuritiesCurrent",
                               "AvailableForSaleSecuritiesDebtSecuritiesCurrent", "AvailableForSaleSecuritiesCurrent"),
    "receivables": ("AccountsReceivableNetCurrent", "ReceivablesNetCurrent", "AccountsReceivableNet",
                    "AccountsNotesAndLoansReceivableNetCurrent"),
    "inventory": ("InventoryNet", "EnergyRelatedInventory"),
    "goodwill": ("Goodwill",),
    "net_ppe": ("PropertyPlantAndEquipmentNet",
                "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetAfterAccumulatedDepreciationAndAmortization"),
    "treasury_stock": ("TreasuryStockValue", "TreasuryStockCommonValue"),
    "long_term_borrowings": ("LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations"),
    "debt_total": ("LongTermDebt", "DebtInstrumentCarryingAmount"),
    "current_borrowings": ("DebtCurrent",),
    "long_term_debt_due": ("LongTermDebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent",
                           "LongTermDebtMaturitiesRepaymentsOfPrincipalInNextTwelveMonths"),
    "short_term_borrowings": ("ShortTermBorrowings", "CommercialPaper"),
    "intangible_assets": ("IntangibleAssetsNetExcludingGoodwill", "FiniteLivedIntangibleAssetsNet"),
    "preferred_stock": ("PreferredStockValue", "PreferredStockValueOutstanding",
                        "PreferredStockIncludingAdditionalPaidInCapitalNetOfDiscount"),
    "minority_interest": ("MinorityInterest",),
    "due_year_1": ("LongTermDebtMaturitiesRepaymentsOfPrincipalInNextTwelveMonths", "LongTermDebtCurrent"),
    "due_year_2": ("LongTermDebtMaturitiesRepaymentsOfPrincipalInYearTwo",),
    "due_year_3": ("LongTermDebtMaturitiesRepaymentsOfPrincipalInYearThree",),
    "due_year_4": ("LongTermDebtMaturitiesRepaymentsOfPrincipalInYearFour",),
    "due_year_5": ("LongTermDebtMaturitiesRepaymentsOfPrincipalInYearFive",),
    "due_later": ("LongTermDebtMaturitiesRepaymentsOfPrincipalAfterYearFive",),
}
CONCEPTS = {**FLOWS, **BALANCES}
#: Labels of Yahoo rows that have no name in ``financial_data``
YAHOO_ROWS: Dict[str, Tuple[str, fd.ItemSpec]] = {
    "noninterest_expense": ("income_statement", ["Non Interest Expense"]),
    "noninterest_income": ("income_statement", ["Non Interest Income"]),
    "treasury_stock": ("balance_sheet", ["Treasury Stock"]),
    "loan_provision": ("income_statement", ["Credit Losses Provision", "Provision For Loan Lease And Other Losses"]),
}
_CASH_ITEMS = ("operating_cash_flow", "capital_expenditure", "share_repurchases", "dividends_paid")
SAME_YEAR_DAYS = 15
FULL_YEAR_DAYS = (330, 400)


def _ends(columns: Any) -> List[pd.Timestamp]:
    return sorted(pd.Timestamp(c) for c in columns)


def _full_year_apart(now: pd.Timestamp, before: pd.Timestamp) -> bool:
    return FULL_YEAR_DAYS[0] <= (now - before).days <= FULL_YEAR_DAYS[1]


def _nearest(ends: Sequence[pd.Timestamp], end: pd.Timestamp) -> Optional[pd.Timestamp]:
    close = [e for e in ends if abs((e - end).days) <= SAME_YEAR_DAYS]
    return min(close, key=lambda e: abs((e - end).days)) if close else None


class YahooYears:
    """Annual statements of ``financial_data``; empty when they are quarterly."""

    name = YAHOO

    def __init__(self, financial_data: Mapping[str, Any]):
        self.frames = {}
        self._levels: Dict[Tuple[str, pd.Timestamp], Optional[float]] = {}  # several checks read the same rows
        for key in ("income_statement", "balance_sheet", "cash_flow"):
            frame = (financial_data or {}).get(key)
            if fd.is_empty(frame):
                continue
            columns = _ends(frame.columns)
            if all(_full_year_apart(b, a) or (b - a).days > FULL_YEAR_DAYS[1] for a, b in zip(columns, columns[1:])):
                self.frames[key] = frame
        self.ends = _ends(self.frames["income_statement"].columns) if "income_statement" in self.frames else []

    def level(self, item: str, end: pd.Timestamp) -> Optional[float]:
        if (item, end) not in self._levels:
            self._levels[item, end] = self._look_up(item, end)
        return self._levels[item, end]

    def _look_up(self, item: str, end: pd.Timestamp) -> Optional[float]:
        if item == "debt":
            balance = self.frames.get("balance_sheet")
            column = self._column(balance, end)
            return fd.debt_excluding_leases(balance[[column]]) if column is not None else None
        kind, rows = YAHOO_ROWS.get(item) or (
            "balance_sheet" if item in BALANCES else "cash_flow" if item in _CASH_ITEMS else "income_statement", item)
        frame = self.frames.get(kind)
        column = self._column(frame, end)
        if column is None:
            return None
        value = fd.get_value(frame[[column]], rows)
        if value is None and item == "depreciation" and (cash := self.frames.get("cash_flow")) is not None:
            column = self._column(cash, end)
            value = fd.get_value(cash[[column]], "cash_flow_depreciation") if column is not None else None
        return value

    def pair(self, item: str, end: pd.Timestamp) -> Optional[Tuple[float, float]]:
        """Values of the year and of the year before."""
        earlier = [e for e in self.ends if _full_year_apart(end, e)]
        now, before = self.level(item, end), self.level(item, earlier[-1]) if earlier else None
        return None if now is None or before is None else (now, before)

    @staticmethod
    def _column(frame: Optional[pd.DataFrame], end: pd.Timestamp) -> Any:
        if frame is None:
            return None
        by_end = {pd.Timestamp(c): c for c in frame.columns}
        found = _nearest(list(by_end), end)
        return by_end[found] if found is not None else None


class SecYears:
    """Annual figures tagged in 10-K reports, by the filing they stand in."""

    name = SEC

    def __init__(self, facts: Sequence[Mapping[str, Any]]):
        #: concept -> fiscal year end -> filing -> (filed, value)
        self.values: Dict[str, Dict[pd.Timestamp, Dict[str, Tuple[str, float]]]] = {}
        self._registrants: Dict[str, int] = {}  # filing -> CIK
        for company in facts:
            self._cik = int(company.get("cik") or 0)
            tagged = company.get("facts", {}).get("us-gaap", {})
            for concepts in CONCEPTS.values():
                for concept in concepts:
                    self._read(concept, tagged.get(concept, {}).get("units", {}))
        ends = {e for item in ("net_income", "operating_cash_flow") for c in FLOWS[item] for e in self.values.get(c, {})}
        self.ends = sorted(ends)

    def _read(self, concept: str, units: Mapping[str, Any]) -> None:
        store = self.values.setdefault(concept, {})
        for row in units.get("USD") or units.get("shares") or []:
            if row.get("form") not in sec_edgar.ANNUAL_FORMS or row.get("fp") != "FY" or not row.get("end"):
                continue
            end = pd.Timestamp(row["end"])
            if "start" in row and not _full_year_apart(end, pd.Timestamp(row["start"])):
                continue
            self._registrants.setdefault(str(row.get("accn")), self._cik)
            store.setdefault(end, {})[str(row.get("accn"))] = (str(row.get("filed") or ""), float(row["val"]))

    def level(self, item: str, end: pd.Timestamp) -> Optional[float]:
        if item == "debt":
            return self._debt(lambda name: self.level(name, end))
        if item == "current_borrowings":
            return self._due(lambda name: self._tagged(name, end))
        return self._tagged(item, end)

    def _tagged(self, item: str, end: pd.Timestamp) -> Optional[float]:
        for concept in CONCEPTS.get(item, ()):
            if found := self.values.get(concept, {}).get(end):
                return max(found.values())[1]  # the latest filing
        return None

    @staticmethod
    def _due(get: Callable[[str], Optional[float]]) -> Optional[float]:
        """Borrowings to repay within a year."""
        whole = get("current_borrowings")
        parts = [v for v in (get("long_term_debt_due"), get("short_term_borrowings")) if v is not None]
        return whole if whole is not None else sum(parts) if parts else None

    def _debt(self, get: Callable[[str], Optional[float]]) -> Optional[float]:
        long_term, due = get("long_term_borrowings"), get("current_borrowings")
        if long_term is not None:
            return long_term + (due or 0.0)
        total = get("debt_total")
        return None if total is None else total + (get("short_term_borrowings") or 0.0)

    def pair(self, item: str, end: pd.Timestamp) -> Optional[Tuple[float, float]]:
        """Values of the year and of the year before out of one filing, the latest that has both."""
        for concept in CONCEPTS.get(item, ()):
            years = self.values.get(concept, {})
            now = years.get(end, {})
            for before in sorted((e for e in years if _full_year_apart(end, e)), reverse=True):
                both = [(now[a][0], now[a][1], years[before][a][1]) for a in now if a in years[before]]
                if both:
                    return max(both)[1:]
        return None

    def link(self, end: pd.Timestamp) -> str:
        """Page of the first annual report about this year; empty when it is not known."""
        found = [(filed, accession) for concept in (*FLOWS["net_income"], *BALANCES["total_assets"])
                 for accession, (filed, _) in self.values.get(concept, {}).get(end, {}).items()]
        accession = min(found)[1] if found else ""
        registrant = self._registrants.get(accession)
        return (f"https://www.sec.gov/Archives/edgar/data/{registrant}/{accession.replace('-', '')}/{accession}-index.htm"
                if registrant else "")


# ---------------------------------------------------------------------------
# Kinds of companies
# ---------------------------------------------------------------------------
_BANK, _INSURER, _FINANCIAL, _REIT, _UTILITY, _SHOP, _RAW, _BIOTECH = (
    "bank", "insurer", "financial", "real estate", "utility", "shops and restaurants", "raw materials", "biotech")


def company_kinds(sector: Optional[str], industry: Optional[str]) -> FrozenSet[str]:
    """What a company is as far as the checks differ. Data and exchange companies count as ordinary ones."""
    name, detail = normalize_sector(sector), str(industry or "").lower()
    kinds = set()
    if name == "Financials" and "financial data" not in detail:
        kinds.add(_FINANCIAL)
        kinds |= {kind for kind, word in ((_BANK, "bank"), (_INSURER, "insurance")) if word in detail}
    if name == "Real Estate":
        kinds.add(_REIT)
    if name == "Utilities":
        kinds.add(_UTILITY)
    if name in ("Energy", "Materials"):
        kinds.add(_RAW)
    if "biotech" in detail:
        kinds.add(_BIOTECH)
    if any(word in detail for word in ("retail", "restaurant", "store", "grocery")):
        kinds.add(_SHOP)
    return frozenset(kinds)


# ---------------------------------------------------------------------------
# Cells and checks
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Cell:
    """State of one check in one year with the figure and where it comes from."""

    state: str
    figure: str = ""
    detail: str = ""
    source: str = ""
    url: str = ""


@dataclass(frozen=True)
class Year:
    """One fiscal year seen through one source; ``history`` are the years before it, newest first."""

    source: Any
    end: pd.Timestamp
    kinds: FrozenSet[str]
    history: Tuple[pd.Timestamp, ...] = ()

    def __call__(self, item: str) -> Optional[float]:
        return self.source.level(item, self.end)

    def pair(self, item: str) -> Optional[Tuple[float, float]]:
        return self.source.pair(item, self.end)

    def growth(self, item: str) -> Optional[float]:
        found = self.pair(item)
        return round(found[0] / found[1] - 1, 9) if found and found[1] > 0 else None

    def before(self, years: int = 1) -> Optional["Year"]:
        """The year ``years`` earlier; None when one in between is missing."""
        chain = (self.end, *self.history)
        if len(chain) <= years or not all(_full_year_apart(a, b) for a, b in zip(chain[:years], chain[1:years + 1])):
            return None
        return Year(self.source, chain[years], self.kinds, chain[years + 1:])


def year_of(source: Any, end: pd.Timestamp, kinds: FrozenSet[str]) -> Optional[Year]:
    """The fiscal year of ``source`` that ends around ``end``."""
    own = _nearest(source.ends, end)
    return None if own is None else Year(source, own, kinds, tuple(e for e in reversed(source.ends) if e < own))


Outcome = Optional[Tuple[str, str, str]]  # state, figure, detail


@dataclass(frozen=True)
class Check:
    """``run`` gives (state, figure, detail) for a year, None without data."""

    key: str
    group: str
    name: str
    rule: str
    run: Optional[Callable[[Year], Outcome]] = None
    skip: FrozenSet[str] = field(default_factory=frozenset)  # not applicable to these kinds
    only: FrozenSet[str] = field(default_factory=frozenset)  # applies to these kinds alone
    soft: FrozenSet[str] = field(default_factory=frozenset)  # serious counts as watch for these kinds
    note: str = ""
    #: (item, state, sentence) when the balance sheet is known but the item stands in no year of any source
    absent: Optional[Tuple[str, str, str]] = None


def _money(value: float) -> str:
    """In the currency of the statements: US dollars unless the company is foreign."""
    size = abs(value)
    for limit, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if size >= limit:
            return f"{value / limit:,.1f}{unit}"
    return f"{value:,.0f}"


def _pct(value: float) -> str:
    return f"{value:+.1%}"


def _ebit(y: Year) -> Optional[float]:
    operating = y("operating_income")
    if operating is not None:
        return operating
    pretax, interest = y("pretax_income"), y("interest_expense")
    return None if pretax is None else pretax + abs(interest or 0.0)


def _liquid(y: Year) -> Optional[float]:
    cash = y("cash")
    return None if cash is None else cash + (y("short_term_investments") or 0.0)


def _free_cash(y: Year) -> Optional[float]:
    cash, spent = y("operating_cash_flow"), y("capital_expenditure")
    return None if None in (cash, spent) else cash - abs(spent)


def _net_debt(y: Year) -> Outcome:
    limit = 7.0 if _UTILITY in y.kinds else 6.0
    debt, cash, ebit, charge = y("debt"), _liquid(y), _ebit(y), y("depreciation")
    if None in (debt, cash):
        return None
    if debt <= cash:
        return CLEAR, "net cash", f"Cash {_money(cash)} covers debt {_money(debt)}"
    if None in (ebit, charge):
        return None
    ebitda, net = ebit + abs(charge), debt - cash
    if ebitda <= 0:
        return SERIOUS, "no EBITDA", f"Net debt {_money(net)}, EBITDA {_money(ebitda)}"
    return (SERIOUS if net / ebitda > limit else CLEAR, f"{net / ebitda:.1f}x",
            f"Net debt {_money(net)} / EBITDA {_money(ebitda)}, limit {limit:.0f}")


def _coverage(y: Year) -> Outcome:
    ebit, interest = _ebit(y), y("interest_expense")
    if None in (ebit, interest):
        return (CLEAR, "no debt", "The company has no debt") if y("debt") == 0 else None
    if abs(interest) == 0:
        return CLEAR, "no interest", "No interest expense"
    times = ebit / abs(interest)
    return (SERIOUS if times < 2 else CLEAR, f"{times:.1f}x",
            f"Operating profit {_money(ebit)} / interest {_money(abs(interest))}, limit 2")


def _maturities(y: Year) -> Outcome:
    due, cash, free = y("current_borrowings"), _liquid(y), _free_cash(y)
    if due is None and y("debt") == 0:
        return CLEAR, "no debt", "The company has no debt"
    if None in (due, cash, free):
        return None
    return (SERIOUS if due > cash + free else CLEAR, _money(due),
            f"Debt due within a year {_money(due)}; cash {_money(cash)} plus free cash flow {_money(free)}")


def _debt_to_equity(y: Year) -> Outcome:
    debt, equity = y("debt"), y("total_equity")
    if None in (debt, equity):
        return None
    figure = f"{debt / equity:.1f}x" if equity > 0 else "equity below zero"
    detail = f"Debt {_money(debt)}, equity {_money(equity)}, limit 3"
    if equity > 0 and debt <= 3 * equity:
        return CLEAR, figure, detail
    if debt == 0:
        return WATCH, figure, detail
    # Little equity is no sign of trouble when a company that earns money has paid it out to its shareholders
    ends = (y.end, *y.history)
    bought = sum(abs(y.source.level("share_repurchases", e) or 0.0) for e in ends)
    returned = max(abs(y("treasury_stock") or 0.0), bought)
    earned = sum(y.source.level("net_income", e) or 0.0 for e in ends)
    if earned > 0 and equity + returned > 0 and debt <= 3 * (equity + returned):
        return WATCH, figure, f"{detail}. This comes from share buybacks of at least {_money(returned)}"
    return SERIOUS, figure, detail


def _current_ratio(y: Year) -> Outcome:
    assets, owed = y("current_assets"), y("current_liabilities")
    if None in (assets, owed) or owed <= 0:
        return None
    return (SERIOUS if assets / owed < 0.8 else CLEAR, f"{assets / owed:.2f}",
            f"Current assets {_money(assets)} / current liabilities {_money(owed)}, limit 0.8")


def _two_years(y: Year, bad: Callable[[Year], Optional[bool]], first: str = WATCH) -> Optional[str]:
    """Serious when ``bad`` holds this year and the year before, ``first`` when only this year."""
    now = bad(y)
    if now is None or not now:
        return None if now is None else CLEAR
    earlier = y.before()
    before = bad(earlier) if earlier else None
    return SERIOUS if before else first


def _cash_burn(y: Year) -> Outcome:
    cash = y("operating_cash_flow")
    state = _two_years(y, lambda v: None if v("operating_cash_flow") is None else v("operating_cash_flow") < 0)
    return None if state is None else (state, _money(cash), f"Operating cash flow {_money(cash)}")


def _operating_margin(y: Year) -> Outcome:
    def margin(v: Year) -> Optional[float]:
        income, revenue = _ebit(v), v("revenue")
        return None if None in (income, revenue) or revenue <= 0 else income / revenue

    state = _two_years(y, lambda v: None if margin(v) is None else margin(v) < -0.05)
    return None if state is None else (state, f"{margin(y):.1%}", f"Operating profit {_money(_ebit(y))} "
                                                                  f"on revenue {_money(y('revenue'))}, limit -5%")


def _gross_margin(y: Year) -> Outcome:
    revenue, gross, cost = y.pair("revenue"), y.pair("gross_profit"), y.pair("cost_of_revenue")
    if not revenue or min(revenue) <= 0 or not (gross or cost):
        return None
    now, before = [(gross[i] if gross else revenue[i] - cost[i]) / revenue[i] for i in (0, 1)]
    return (SERIOUS if now - before < -0.05 else CLEAR, f"{100 * (now - before):+.1f} pts",
            f"Gross margin {now:.1%}, a year before {before:.1%}")


def _profit_without_cash(y: Year) -> Outcome:
    def apart(v: Year) -> Optional[bool]:
        income, cash = v.pair("net_income"), v.pair("operating_cash_flow")
        return None if not income or not cash else income[0] > income[1] and cash[0] < cash[1]

    # one such year is common, so only the second one counts
    state = _two_years(y, apart, first=CLEAR)
    if state is None:
        return None
    income, cash = y.pair("net_income"), y.pair("operating_cash_flow")
    return state, "apart" if apart(y) else "together", (f"Net income {_money(income[1])} to {_money(income[0])}, operating cash "
                                                        f"flow {_money(cash[1])} to {_money(cash[0])}")


#: Balances below this share of revenue are too small for a comparison of growth rates
SMALL_BALANCE = 0.01


def _outgrows(item: str, label: str) -> Callable[[Year], Outcome]:
    def run(y: Year) -> Outcome:
        balance, sales = y.pair(item), y.pair("revenue")
        if not balance or not sales or min(sales) <= 0:
            return None
        if max(balance) < SMALL_BALANCE * sales[0]:
            return CLEAR, "small", f"{label} {_money(balance[0])}, below 1% of revenue"
        if balance[1] <= 0:
            return None
        gap = round(balance[0] / balance[1] - sales[0] / sales[1], 9)
        return (SERIOUS if gap > 0.10 else CLEAR, f"{100 * gap:+.0f} pts",
                f"{label} {_pct(balance[0] / balance[1] - 1)}, revenue {_pct(sales[0] / sales[1] - 1)}, limit 10 points")

    return run


def _goodwill(y: Year) -> Outcome:
    goodwill, assets = y("goodwill"), y("total_assets")
    if None in (goodwill, assets) or assets <= 0:
        return None
    return (SERIOUS if goodwill / assets > 0.5 else CLEAR, f"{goodwill / assets:.0%}",
            f"Goodwill {_money(goodwill)} of assets {_money(assets)}, limit 50%")


_BENEISH_ITEMS = {
    "income_statement": ("revenue", "cost_of_revenue", "gross_profit", "sga_expense", "depreciation", "net_income"),
    "balance_sheet": ("receivables", "current_assets", "net_ppe", "total_assets", "current_liabilities", "long_term_debt"),
    "cash_flow": ("operating_cash_flow",),
}


def _beneish(y: Year) -> Outcome:
    frames = {}
    for statement, items in _BENEISH_ITEMS.items():
        rows = {fd.LINE_ITEM_ALIASES[i][0]: y.pair("long_term_borrowings" if i == "long_term_debt" else i) for i in items}
        frames[statement] = pd.DataFrame({k: v for k, v in rows.items() if v}, index=[y.end, y.end - pd.DateOffset(years=1)]).T
    result = beneish_m_score(frames)
    if result["score"] is None:
        return None
    return (SERIOUS if result["flagged"] else CLEAR, f"{result['score']:.2f}",
            f"Beneish M-Score {result['score']:.2f}, limit {BENEISH_THRESHOLD}. Fast growers and buyers of companies often pass it "
            "without any wrongdoing")


def _accruals(y: Year) -> Outcome:
    income, cash, assets = y("net_income"), y("operating_cash_flow"), y.pair("total_assets")
    if None in (income, cash) or not assets or sum(assets) <= 0:
        return None
    ratio = (income - cash) / (sum(assets) / 2)
    return (SERIOUS if ratio > 0.10 else CLEAR, f"{ratio:.1%}",
            f"Net income {_money(income)} less operating cash flow {_money(cash)}, of average assets; limit 10%")


def _underinvestment(y: Year) -> Outcome:
    def below(v: Optional[Year]) -> Optional[bool]:
        spent, charge = (v("capital_expenditure"), v("depreciation")) if v else (None, None)
        return None if None in (spent, charge) or not charge else abs(spent) < abs(charge)

    years = [below(y), below(y.before()), below(y.before(2))]
    if years[0] is None or (all(v is not False for v in years) and None in years):
        return None
    return (WATCH if all(years) else CLEAR, f"{abs(y('capital_expenditure')) / abs(y('depreciation')):.1f}x",
            f"Capital spending {_money(abs(y('capital_expenditure')))}, depreciation {_money(abs(y('depreciation')))}; "
            "watched after 3 years below")


def _dilution(y: Year) -> Outcome:
    shares, growth = y.pair("diluted_shares"), y.growth("diluted_shares")
    if growth is None:
        return None
    return (SERIOUS if growth > 0.05 else CLEAR, _pct(growth),
            f"Average diluted shares {shares[1] / 1e6:,.0f}M to {shares[0] / 1e6:,.0f}M, limit +5%")


def _bank_costs(y: Year) -> Outcome:
    costs, interest, other = y("noninterest_expense"), y("net_interest_income"), y("noninterest_income")
    income = interest + other if None not in (interest, other) else y("revenue")
    if None in (costs, income) or income <= 0:
        return None
    return (SERIOUS if costs / income > 0.70 else CLEAR, f"{costs / income:.0%}",
            f"Costs {_money(costs)} of income {_money(income)}, limit 70%")


def _interest_margin(y: Year) -> Outcome:
    interest, assets, earlier = y("net_interest_income"), y.pair("total_assets"), y.before()
    interest_before, assets_before = (earlier("net_interest_income"), earlier.pair("total_assets")) if earlier else (None, None)
    if None in (interest, interest_before) or not assets or not assets_before:
        return None
    now, before = interest / (sum(assets) / 2), interest_before / (sum(assets_before) / 2)
    return (SERIOUS if now - before < -0.01 else CLEAR, f"{now:.2%}",
            f"Net interest income of average assets {now:.2%}, a year before {before:.2%}; limit -1 point")


def _provisions(y: Year) -> Outcome:
    provision, interest = y.pair("loan_provision"), y("net_interest_income")
    if not provision or interest is None or interest <= 0:
        return None
    grown = provision[0] > 0 and provision[0] >= 2 * provision[1]
    # after a release of reserves any provision is "doubled": it must also matter
    return (WATCH if grown and provision[0] > 0.05 * interest else CLEAR, _money(provision[0]),
            f"Provision for loan losses {_money(provision[1])} to {_money(provision[0])}; watched when doubled and above 5% of net "
            "interest income")


def _set(*kinds: str) -> FrozenSet[str]:
    return frozenset(kinds)


DEBT, LIQUIDITY, PROFIT, QUALITY, DILUTION, DOCUMENTS, MARKET, PRICE, BANKS = (
    "Debt", "Liquidity", "Profitability", "Earnings quality", "Dilution", "Documents", "Market", "Price", "Banks")

CHECKS: Tuple[Check, ...] = (
    Check("net_debt", DEBT, "Net debt / EBITDA", "Serious above 6, utilities 7", _net_debt, skip=_set(_FINANCIAL, _REIT)),
    Check("coverage", DEBT, "Profit covers interest", "Serious below 2 times", _coverage, skip=_set(_FINANCIAL)),
    # regulated utilities renew their debt all the time: Duke Energy passed both limits in each of ten years
    Check("maturities", DEBT, "Debt due within a year", "Serious above cash plus free cash flow; utilities: watch",
          _maturities, skip=_set(_FINANCIAL), soft=_set(_UTILITY)),
    Check("debt_equity", DEBT, "Debt / equity", "Serious above 3 or equity below zero; only because of buybacks: watch",
          _debt_to_equity, skip=_set(_FINANCIAL, _REIT)),
    Check("current_ratio", LIQUIDITY, "Current ratio", "Serious below 0.8; shops, restaurants and utilities: watch", _current_ratio,
          skip=_set(_FINANCIAL, _REIT), soft=_set(_SHOP, _UTILITY)),
    Check("cash_burn", LIQUIDITY, "Operating cash flow", "Watch when negative, serious in the second year", _cash_burn,
          skip=_set(_FINANCIAL)),
    Check("operating_margin", PROFIT, "Operating margin", "Watch below -5%, serious in the second year; biotech: watch",
          _operating_margin, skip=_set(_FINANCIAL), soft=_set(_BIOTECH)),
    Check("gross_margin", PROFIT, "Gross margin", "Serious when down by more than 5 points; raw materials: watch",
          _gross_margin, skip=_set(_FINANCIAL), soft=_set(_RAW)),
    Check("profit_cash", QUALITY, "Profit up, cash down", "Serious in the second year in a row", _profit_without_cash,
          skip=_set(_FINANCIAL)),
    Check("receivables", QUALITY, "Receivables against revenue", "Serious when they grow faster by more than 10 points",
          _outgrows("receivables", "Receivables"), skip=_set(_FINANCIAL)),
    Check("inventory", QUALITY, "Inventory against revenue", "Serious when it grows faster by more than 10 points",
          _outgrows("inventory", "Inventory"), skip=_set(_FINANCIAL, _REIT),
          absent=("inventory", NOT_APPLICABLE, "No inventory in the figures")),
    Check("goodwill", QUALITY, "Goodwill in assets", "Serious above 50%", _goodwill,
          absent=("goodwill", CLEAR, "No goodwill in the figures; a large one has to be shown")),
    Check("beneish", QUALITY, "Beneish M-Score", f"Serious above {BENEISH_THRESHOLD}", _beneish, skip=_set(_FINANCIAL, _REIT)),
    Check("accruals", QUALITY, "Profit not backed by cash", "Serious above 10% of assets", _accruals, skip=_set(_FINANCIAL)),
    Check("underinvestment", QUALITY, "Capital spending / depreciation", "Watch after 3 years below depreciation",
          _underinvestment, skip=_set(_FINANCIAL, _REIT)),
    Check("dilution", DILUTION, "Number of shares", "Serious when up by more than 5%; banks and real estate: watch",
          _dilution, soft=_set(_FINANCIAL, _REIT)),
    Check("auditor", DOCUMENTS, "Change of the auditor", "Always serious"),
    Check("unreliable", DOCUMENTS, "Earlier statements withdrawn", "Always serious"),
    Check("late", DOCUMENTS, "Late annual report", "Always serious"),
    Check("officers", DOCUMENTS, "Changes of CEO and CFO", "Serious when more than 2 in 3 years"),
    Check("letters", DOCUMENTS, "Letters with SEC staff", "Always watch",
          note="The list of filings does not tell whether a letter is about the accounts or about an offering."),
    Check("short", MARKET, "Bets against the share", "Serious above 20% of the free float"),
    Check("insiders", MARKET, "Insiders only sell", "Watch when they sold by own decision in both halves of the last year "
                                                     "and nobody bought"),
    Check("price", PRICE, "Price against growth", "Watch when P/E is above 40 and revenue grew by less than 10%"),
    Check("bank_costs", BANKS, "Costs / income", "Serious above 70%", _bank_costs, only=_set(_BANK)),
    Check("interest_margin", BANKS, "Net interest margin", "Serious when down by more than 1 point", _interest_margin,
          only=_set(_BANK)),
    Check("provisions", BANKS, "Provision for loan losses", "Watch when doubled", _provisions, only=_set(_BANK)),
    Check("bad_loans", BANKS, "Bad loans", "No free structured data", only=_set(_BANK)),
    Check("tier1", BANKS, "Capital ratio (Tier 1)", "No free structured data", only=_set(_BANK)),
)
_EVENT_CHECKS = {
    "auditor": lambda e: e["code"] == "4.01",
    "unreliable": lambda e: e["code"] == "4.02",
    "late": lambda e: e["form"].isin(["NT 10-K", "NT 20-F"]),
    "letters": lambda e: e["form"].isin(["UPLOAD", "CORRESP"]),
}
#: Items of form 8-K, which foreign companies do not file
_ITEM_CHECKS = ("auditor", "unreliable")


def _applies(check: Check, kinds: FrozenSet[str]) -> bool:
    return not (check.skip & kinds) and (not check.only or bool(check.only & kinds))


def _statement_cell(check: Check, years: Sequence[Year], link: Callable[[pd.Timestamp], str]) -> Cell:
    """The first source that has all figures of a check answers."""
    for year in years:
        found = check.run(year)
        if found:
            state, figure, detail = found
            if state == SERIOUS and check.soft & year.kinds:
                state, detail = WATCH, f"{detail}. Usual for {', '.join(sorted(check.soft & year.kinds))}, so watch only"
            return Cell(state, figure, detail, f"{year.source.name}, fiscal year to {year.end:%Y-%m-%d}", link(year.end))
    balances = [y for y in years if y("total_assets") is not None]
    if check.absent and balances and all(y.source.level(check.absent[0], e) is None for y in years for e in y.source.ends):
        year, (_, state, detail) = balances[0], check.absent
        return Cell(state, "none", detail, f"{year.source.name}, fiscal year to {year.end:%Y-%m-%d}", link(year.end))
    return Cell(NO_DATA, detail="The figures for this check are missing")


def _event_cells(key: str, events: Optional[pd.DataFrame], ends: Sequence[pd.Timestamp]) -> Dict[Any, Cell]:
    """One cell per fiscal year (events filed within it) and one for the time since."""
    since = events.attrs.get("since") if events is not None else None
    foreign = events is not None and events.attrs.get("foreign") and key in _ITEM_CHECKS
    cells = {}
    starts = [end - pd.DateOffset(years=1) for end in ends[:1]] + list(ends)
    for start, stop, column in zip(starts, [*ends, pd.Timestamp.max], [*ends, NOW]):
        if foreign:
            cells[column] = Cell(NO_DATA, detail="Foreign companies do not report this event to SEC")
            continue
        if not since or start < pd.Timestamp(since) - pd.Timedelta(days=1):
            cells[column] = Cell(NO_DATA, detail="The list of SEC filings does not cover this year")
            continue
        found = events[_EVENT_CHECKS[key](events) & (events["filed"] > start) & (events["filed"] <= stop)]
        if found.empty:
            cells[column] = Cell(CLEAR, "none", "Nothing filed", "SEC, list of filings")
            continue
        first = found.iloc[0]
        dates = ", ".join(f"{d:%Y-%m-%d}" for d in found["filed"].head(5))
        cells[column] = Cell(WATCH if key == "letters" else SERIOUS, str(len(found)), f"{first['event']}: filed {dates}",
                             "SEC, list of filings", first["url"])
    return cells


def _officer_cell(officers: Optional[Mapping[str, Any]], today: date) -> Cell:
    if not officers:
        return Cell(NO_DATA, detail="The signatures under the reports could not be read")
    found = officers["changes"]
    names = "; ".join(f"{c['role']} {c['before']} to {c['after']} ({c['filed']})" for c in found) or "No change"
    source = f"SEC, signatures under {officers['reports']} reports since {officers['since']}"
    if len(found) <= 2 and (pd.Timestamp(today) - pd.Timestamp(officers["since"])).days < 2.5 * 365:
        return Cell(NO_DATA, str(len(found)), f"{names}. Reports of less than 3 years could be read", source)
    return Cell(SERIOUS if len(found) > 2 else CLEAR, str(len(found)), names, source, found[-1]["url"] if found else "")


def _short_cell(short: Optional[Mapping[str, Any]]) -> Cell:
    share = fd.to_float((short or {}).get("of_float"))
    if not share:  # Yahoo sometimes gives about a thousand shares for a large company, which rounds to zero
        return Cell(NO_DATA, detail="No usable figure for short positions")
    return Cell(SERIOUS if share > 0.20 else CLEAR, f"{share:.1%}", f"{share:.1%} of the free float is sold short, limit 20%",
                f"{YAHOO}, {short.get('date') or 'date unknown'}")


def _insider_cell(trades: Optional[pd.DataFrame], today: date) -> Cell:
    if trades is None or (trades.empty and not trades.attrs.get("filings")):
        return Cell(NO_DATA, detail="No insider reports could be read")
    day = pd.Timestamp(today)
    recent = trades[pd.to_datetime(trades["date"]) >= day - pd.DateOffset(years=1)] if len(trades) else trades
    if recent.empty:
        return Cell(CLEAR, "no trades", "No trades in the last 12 months", "SEC Form 4")
    bought = int((recent["code"] == "P").sum())
    sold = recent[(recent["code"] == "S") & ~recent["plan"].astype(bool)]
    late = pd.to_datetime(sold["date"]) >= day - pd.DateOffset(months=6)
    only = not bought and late.any() and (~late).any()
    return Cell(WATCH if only else CLEAR, f"{len(sold)} sales, {bought} purchases",
                f"Last 12 months: {len(sold)} sales outside a trading plan, {bought} purchases on the market", "SEC Form 4")


def _price_cell(price: Any, last: Sequence[Year], shares: Any, foreign: bool) -> Cell:
    if foreign:
        return Cell(NO_DATA, detail="The statements of a foreign company can be in another currency than the price")
    price, shares = fd.to_float(price), fd.to_float(shares)
    for year in last:
        income, growth = year("net_income"), year.growth("revenue")
        count = shares or year("diluted_shares")
        if None in (price, income, growth) or not count:
            continue
        source = f"{year.source.name}, fiscal year to {year.end:%Y-%m-%d}"
        if income <= 0:
            return Cell(NOT_APPLICABLE, "loss", "There is no P/E without a profit", source)
        ratio = price * count / income
        return Cell(WATCH if ratio > 40 and growth < 0.10 else CLEAR, f"P/E {ratio:.0f}",
                    f"P/E {ratio:.1f}, revenue {_pct(growth)}; limits 40 and +10%", source)
    return Cell(NO_DATA, detail="Price, profit or growth is missing")


@dataclass
class RedFlags:
    """``cells[check key][column]``; columns are fiscal year ends, oldest first, and ``NOW``."""

    ends: List[pd.Timestamp]
    cells: Dict[str, Dict[Any, Cell]]
    kinds: FrozenSet[str]
    revenue_falls: Optional[int]  # latest years in a row with lower revenue than the year before

    def current(self, key: str) -> Cell:
        """
        What holds today: the last fiscal year for statements. For events the worse of that year and the time since,
        so that an auditor who left before the year end is still seen.
        """
        cells = self.cells[key]
        latest = [cells[c] for c in (self.ends[-1:] + [NOW]) if c in cells]
        order = (SERIOUS, WATCH, NO_DATA, CLEAR, NOT_APPLICABLE)
        return min(reversed(latest), key=lambda c: order.index(c.state)) if latest else Cell(NO_DATA)

    def summary(self) -> Dict[str, List[str]]:
        """State -> keys of the checks that are in it today."""
        found: Dict[str, List[str]] = {state: [] for state in (SERIOUS, WATCH, NO_DATA, CLEAR, NOT_APPLICABLE)}
        for check in CHECKS:
            found[self.current(check.key).state].append(check.key)
        return found


def assess(financial_data: Optional[Mapping[str, Any]] = None, facts: Sequence[Mapping[str, Any]] = (),
           sector: Optional[str] = None, industry: Optional[str] = None, events: Optional[pd.DataFrame] = None,
           officers: Optional[Mapping[str, Any]] = None, short: Optional[Mapping[str, Any]] = None,
           insiders: Optional[pd.DataFrame] = None, price: Any = None, shares: Any = None,
           years: int = YEARS, today: Optional[date] = None) -> RedFlags:
    """
    All checks of a company.

    Args:
        financial_data: annual statements (quarterly ones are not used).
        facts: tagged figures of the registrant and of its predecessor (:func:`sec_edgar.get_company_facts`).
        events: :func:`sec_events.get_events`. officers: :func:`officers.get_officer_changes`.
        short: :func:`ownership.short_interest`. insiders: :func:`insider.get_insider_transactions`.
        price: share price. shares: shares outstanding, for P/E.
    """
    today = today or date.today()
    kinds = company_kinds(sector, industry)
    sources = [YahooYears(financial_data or {}), SecYears([f for f in facts if f])]
    sec = sources[1]
    ends = list(sec.ends)
    ends = sorted(ends + [e for e in sources[0].ends if _nearest(ends, e) is None])[-years:]

    def views(end: pd.Timestamp) -> List[Year]:
        return [y for y in (year_of(source, end, kinds) for source in sources) if y]

    def link(end: pd.Timestamp) -> str:
        own = _nearest(sec.ends, end)
        return sec.link(own) if own is not None else ""

    cells: Dict[str, Dict[Any, Cell]] = {}
    for check in CHECKS:
        if not _applies(check, kinds):
            cells[check.key] = {end: Cell(NOT_APPLICABLE, detail="Has no meaning for this kind of company") for end in ends}
        elif check.run:
            cells[check.key] = {end: _statement_cell(check, views(end), link) for end in ends}
        elif check.key in _EVENT_CHECKS:
            cells[check.key] = _event_cells(check.key, events, ends)
        elif check.key == "officers":
            cells[check.key] = {NOW: _officer_cell(officers, today)}
        elif check.key == "short":
            cells[check.key] = {NOW: _short_cell(short)}
        elif check.key == "insiders":
            cells[check.key] = {NOW: _insider_cell(insiders, today)}
        elif check.key == "price":
            cells[check.key] = {NOW: _price_cell(price, views(ends[-1]) if ends else [], shares,
                                                     bool(events is not None and events.attrs.get("foreign")))}
        else:
            cells[check.key] = {end: Cell(NO_DATA, detail=check.rule) for end in ends}
    return RedFlags(ends, cells, kinds, _falling_years(ends, views))


def _falling_years(ends: Sequence[pd.Timestamp], views: Callable[[pd.Timestamp], List[Year]]) -> Optional[int]:
    count = 0
    for end in reversed(ends):
        growth = next((g for y in views(end) if (g := y.growth("revenue")) is not None), None)
        if growth is None:
            return count or None
        if growth >= 0:
            break
        count += 1
    return count


TRAP_FLAGS, TRAP_YEARS = 2, 3


def value_trap(flags: RedFlags, fair_value: Any, price: Any) -> Optional[str]:
    """
    Why a price below the model value can be deserved, or None: at least two serious flags or three years of falling
    revenue (AC58.3). It names the reasons and gives no advice.
    """
    fair, price = fd.to_float(fair_value), fd.to_float(price)
    if not fair or not price or price >= fair:
        return None
    serious = flags.summary()[SERIOUS]
    reasons = []
    if len(serious) >= TRAP_FLAGS:
        names = {check.key: check.name for check in CHECKS}
        reasons.append(f"{len(serious)} serious flags ({', '.join(names[key] for key in serious)})")
    if (flags.revenue_falls or 0) >= TRAP_YEARS:
        reasons.append(f"revenue has fallen for {flags.revenue_falls} years in a row")
    return f"Possible value trap: the price is below the model value, but there are {' and '.join(reasons)}." if reasons else None


def get_red_flags(ticker: str, financial_data: Optional[Mapping[str, Any]] = None,
                  company_info: Optional[Mapping[str, Any]] = None, **known: Any) -> RedFlags:
    """:func:`assess` with the SEC data of ``ticker``; ``known`` are its other arguments (short, insiders, price ...)."""
    from StockAnalysisSystem.src.utils.officers import get_officer_changes
    from StockAnalysisSystem.src.utils.sec_events import get_events

    info = company_info or {}
    return assess(financial_data, sec_edgar.get_facts(ticker), info.get("sector"), info.get("industry"), get_events(ticker),
                  get_officer_changes(ticker), **known)
