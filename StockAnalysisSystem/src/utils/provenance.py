"""
How a figure of the application is calculated (SPEC F72): formula, inputs, concept in the report, period, filing.

A formula here is built out of the same rows that ``FinancialRatioAnalyzer`` reads and holds its text and its result
together (:class:`sheet_math.X`), so what the reader sees is what was calculated. Tests compare every record with the
figure on the page. Rows come from Yahoo Finance; :func:`find_source` looks for the same figure among the concepts a
company tagged in its annual report at SEC.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import pandas as pd

from StockAnalysisSystem.src.models import ratio_analysis as ra
from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.utils import financial_data as fd
from StockAnalysisSystem.src.utils.sec_edgar import ANNUAL_FORMS
from StockAnalysisSystem.src.utils.sheet_math import ERROR, X

INCOME, BALANCE, CASH = "income_statement", "balance_sheet", "cash_flow"
MONEY, PER_SHARE, SHARES, PCT, TIMES, DAYS, NUMBER = "money", "per share", "shares", "pct", "x", "days", "number"
QUOTE = "Yahoo Finance, latest quote"
#: The report and Yahoo Finance tell the same figure when they differ by no more than this
SAME = 0.005
_EXACT = 1e-9

NAMES: Dict[str, str] = {
    "revenue": "Revenue", "cost_of_revenue": "Cost of revenue", "gross_profit": "Gross profit", "operating_income": "Operating income",
    "ebit": "Profit before interest and tax", "ebitda": "EBITDA", "pretax_income": "Profit before tax", "net_income": "Net income",
    "interest_expense": "Interest expense", "tax_provision": "Income tax", "tax_rate": "Tax rate", "diluted_eps": "Diluted earnings per share",
    "diluted_shares": "Diluted shares", "rd_expense": "Research and development", "net_interest_income": "Net interest income",
    "depreciation": "Depreciation and amortization", "cash_flow_depreciation": "Depreciation and amortization",
    "total_equity": "Shareholders' equity", "common_equity": "Equity of common shareholders", "total_assets": "Total assets",
    "current_assets": "Current assets", "current_liabilities": "Current liabilities", "inventory": "Inventory", "receivables": "Receivables",
    "cash_and_short_term_investments": "Cash and short-term investments", "total_debt": "Debt", "long_term_debt": "Long-term debt",
    "short_term_debt": "Short-term debt", "long_term_debt_and_leases": "Long-term debt", "current_debt_and_leases": "Short-term debt",
    "long_term_borrowings": "Long-term borrowings", "current_borrowings": "Short-term borrowings",
    "minority_interest": "Minority interest", "invested_capital": "Invested capital", "operating_cash_flow": "Operating cash flow",
    "capital_expenditure": "Capital expenditure", "free_cash_flow": "Free cash flow", "dividends_paid": "Dividends paid",
}
_KINDS = {"diluted_eps": PER_SHARE, "diluted_shares": SHARES, "tax_rate": PCT}

_LONG = (*rf.CONCEPTS["long_term_borrowings"], *rf.CONCEPTS["debt_total"])
_DUE = (*rf.CONCEPTS["current_borrowings"], *rf.CONCEPTS["long_term_debt_due"], *rf.CONCEPTS["short_term_borrowings"])
_LONG_LEASES = ("OperatingLeaseLiabilityNoncurrent", "FinanceLeaseLiabilityNoncurrent")
_DUE_LEASES = ("OperatingLeaseLiabilityCurrent", "FinanceLeaseLiabilityCurrent")
CONCEPTS: Dict[str, Sequence[str]] = {
    **rf.CONCEPTS,
    "ebit": rf.CONCEPTS["operating_income"],
    "cash_flow_depreciation": rf.CONCEPTS["depreciation"],
    "diluted_eps": ("EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"),
    "tax_rate": ("EffectiveIncomeTaxRateContinuingOperations",),
    "common_equity": rf.CONCEPTS["total_equity"],
    "cash_and_short_term_investments": ("CashCashEquivalentsAndShortTermInvestments", *rf.CONCEPTS["cash"], *rf.CONCEPTS["short_term_investments"]),
    "total_debt": (*_LONG, *_DUE, "OperatingLeaseLiability"),
    "inventory": (*rf.CONCEPTS["inventory"], "InventoryPartsAndComponentsNetOfReserves"),
    "long_term_debt": _LONG, "long_term_borrowings": _LONG, "long_term_debt_and_leases": (*_LONG, *_LONG_LEASES),
    "short_term_debt": _DUE, "current_borrowings": _DUE, "current_debt_and_leases": (*_DUE, *_DUE_LEASES),
}
#: Rows that a report splits: two concepts together can be the figure
_SPLIT = {"inventory", "cash_and_short_term_investments", "total_debt", "long_term_debt", "long_term_borrowings", "long_term_debt_and_leases",
          "short_term_debt", "current_borrowings", "current_debt_and_leases"}


class _Gap(Exception):
    """A figure the formula needs is missing or has no meaning."""


# ---------------------------------------------------------------------------
# Record
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Input:
    name: str
    value: float
    kind: str = MONEY
    end: Optional[pd.Timestamp] = None
    source: str = QUOTE
    item: str = ""
    point: bool = False  # a balance of a day, not a flow of a year


@dataclass(frozen=True)
class Step:
    name: str
    x: X
    kind: str = MONEY
    note: str = ""

    @property
    def value(self) -> float:
        return self.x.value


Symbol = Union[Input, Step]
_SYMBOL = re.compile(r"\[(\d+)\]")


@dataclass
class Record:
    """Steps in the order of calculation; the last one is the figure."""

    key: str
    steps: List[Step]
    symbols: List[Symbol] = field(repr=False, default_factory=list)

    @property
    def value(self) -> float:
        return self.steps[-1].value

    @property
    def inputs(self) -> List[Input]:
        used = {int(i) for step in self.steps for i in _SYMBOL.findall(step.x.text)}
        return [s for i, s in enumerate(self.symbols) if i in used and isinstance(s, Input)]

    def text(self, step: Step, show: Optional[Callable[[Symbol], str]] = None) -> str:
        """The formula in words, or with what ``show`` gives for every figure."""
        out = []
        for i, piece in enumerate(_SYMBOL.split(step.x.text)):
            if i % 2:
                symbol = self.symbols[int(piece)]
                out.append(show(symbol) if show else symbol.name)
            else:
                out.append(re.sub(r"(?<=[\])\d ])([-+/])|^([-+/])(?=.|$)", r" \1\2 ", piece.replace("*", " × ")).replace("  ", " "))
        return "".join(out).strip()


# ---------------------------------------------------------------------------
# Rows of the statements
# ---------------------------------------------------------------------------
class _Book:
    """Figures of one company; every figure used becomes a symbol ``[n]`` of the formulas."""

    def __init__(self, data: Mapping[str, Any]):
        self.data = data
        self.symbols: List[Symbol] = []
        self.steps: List[Step] = []
        self.market = data.get("market_data") or {}
        self.info = data.get("company_info") or {}

    def _symbol(self, symbol: Symbol) -> X:
        known = next((i for i, s in enumerate(self.symbols) if isinstance(symbol, Input) and s == symbol), None)
        if known is None:
            self.symbols.append(symbol)
            known = len(self.symbols) - 1
        return X(f"[{known}]", symbol.value)

    def step(self, name: str, x: X, kind: str = MONEY, note: str = "") -> X:
        if x.value is ERROR:
            raise _Gap(name)
        known = next((s for s in self.steps if s.name == name), None)
        if known is not None:
            return X(f"[{self.symbols.index(known)}]", known.value)
        self.steps.append(Step(name, x, kind, note))
        return self._symbol(self.steps[-1])

    def quote(self, name: str, value: Any, kind: str) -> X:
        number = fd.to_float(value)
        if number is None:
            raise _Gap(name)
        return self._symbol(Input(name, number, kind))

    def _take(self, statement: str, item: str, position: int, name: str, size: bool) -> X:
        frame = self.data.get(statement)
        series = fd.get_series(frame, item, ascending=False, dropna=False) if not fd.is_empty(frame) else pd.Series(dtype=float)
        value = fd.to_float(series.iloc[position]) if 0 <= position < len(series) else None
        if value is None:
            raise _Gap(item)
        end = pd.Timestamp(series.index[position])
        return self._symbol(Input(name, abs(value) if size else value, _KINDS.get(item, MONEY), end, f"Yahoo Finance: {fd.find_row(frame, item)}",
                                  item, statement == BALANCE))

    def row(self, statement: str, item: str, back: int = 0, size: bool = False) -> X:
        """Row of the last year or of a year before; ``size``: without the sign the statement gives it."""
        frame = self.data.get(statement)
        position = ra._reference_position(frame) + back if not fd.is_empty(frame) else -1
        return self._take(statement, item, position, NAMES[item] + (" the year before" if back else ""), size)

    def ends(self, item: str) -> Tuple[X, X, X]:
        """First and last figure of the row and the years between them."""
        series = fd.get_series(self.data.get(INCOME), item, ascending=False, dropna=False)
        filled = [i for i, v in enumerate(series) if fd.to_float(v) is not None]
        if len(filled) < 2:
            raise _Gap(item)
        last, first = (self._take(INCOME, item, i, f"{NAMES[item]}, {word}", False) for i, word in ((filled[0], "last year"), (filled[-1], "first year")))
        years = (pd.Timestamp(series.index[filled[0]]) - pd.Timestamp(series.index[filled[-1]])).days / 365.25
        return last, first, self._symbol(Input("Years between them", years, NUMBER, source="Days between the two dates / 365.25"))


def _or(*ways: Callable[[], X]) -> X:
    """The first way that has its figures."""
    for way in ways:
        try:
            return way()
        except _Gap:
            continue
    raise _Gap("none")


def _maybe(way: Callable[[], X]) -> Optional[X]:
    try:
        return way()
    except _Gap:
        return None


def _positive(x: X) -> X:
    if x.value is ERROR or x.value <= 0:
        raise _Gap("not positive")
    return x


def _by_parts(book: _Book, name: str, whole: X, *ways: Tuple[Callable[[], X], str]) -> X:
    """A total of Yahoo Finance by its parts, where the parts add up to it exactly; else the total as it is."""
    for way, note in ways:
        parts = _maybe(way)
        if parts is not None and parts.value is not ERROR and abs(parts.value - whole.value) <= _EXACT * max(abs(whole.value), 1.0):
            return book.step(name, parts, note=note)
    return whole


# ---------------------------------------------------------------------------
# Figures that several ratios use
# ---------------------------------------------------------------------------
def _name(item: str, back: int) -> str:
    return NAMES[item] + (" the year before" if back else "")


def _depreciation(b: _Book, back: int = 0) -> X:
    return _or(lambda: b.row(INCOME, "depreciation", back, True), lambda: b.row(CASH, "cash_flow_depreciation", back, True))


def _ebit(b: _Book, back: int = 0) -> X:
    def whole() -> X:
        return _by_parts(b, _name("ebit", back), b.row(INCOME, "ebit", back), (
            lambda: b.row(INCOME, "pretax_income", back) + b.row(INCOME, "interest_expense", back, True), ""))
    return _or(whole, lambda: b.row(INCOME, "operating_income", back))


def _ebitda(b: _Book, back: int = 0) -> X:
    name = _name("ebitda", back)

    def parts() -> X:
        return b.row(INCOME, "operating_income", back) + _depreciation(b, back)
    return _or(lambda: _by_parts(b, name, b.row(INCOME, "ebitda", back), (parts, ""), (lambda: _ebit(b, back) + _depreciation(b, back), "")),
               lambda: b.step(name, parts()))


def _free_cash_flow(b: _Book, back: int = 0) -> X:
    name = _name("free_cash_flow", back)

    def flow() -> X:
        return b.row(CASH, "operating_cash_flow", back)

    def parts() -> X:
        return flow() - b.row(CASH, "capital_expenditure", back, True)
    return _or(lambda: _by_parts(b, name, b.row(CASH, "free_cash_flow", back), (parts, ""),
                                 (flow, "Yahoo Finance has no capital expenditure for this company, so nothing is taken away.")),
               lambda: b.step(name, parts()))


def _debt(b: _Book) -> X:
    def leases() -> X:
        return b.row(BALANCE, "long_term_debt_and_leases") + b.row(BALANCE, "current_debt_and_leases")

    def either() -> X:
        long_term, due = _maybe(lambda: b.row(BALANCE, "long_term_debt")), _maybe(lambda: b.row(BALANCE, "short_term_debt"))
        if long_term is not None and due is not None:
            return b.step("Debt", long_term + due)
        return _or(lambda: b.row(BALANCE, "long_term_debt"), lambda: b.row(BALANCE, "short_term_debt"))
    return _or(lambda: _by_parts(b, "Debt", b.row(BALANCE, "total_debt"), (leases, "")), either)


def _average(b: _Book, item: str) -> X:
    now = b.row(BALANCE, item)
    return _or(lambda: b.step(f"Average {NAMES[item][0].lower()}{NAMES[item][1:]}", (now + b.row(BALANCE, item, 1)) / 2), lambda: now)


def _invested(b: _Book) -> X:
    def at(back: int) -> X:
        return _by_parts(b, _name("invested_capital", back), b.row(BALANCE, "invested_capital", back), (
            lambda: b.row(BALANCE, "common_equity", back) + b.row(BALANCE, "long_term_borrowings", back) + b.row(BALANCE, "current_borrowings", back), ""))

    def average() -> X:
        now = at(0)
        return _or(lambda: b.step("Average invested capital", (now + at(1)) / 2), lambda: now)
    return _or(average, lambda: b.step(NAMES["invested_capital"], _debt(b) + b.row(BALANCE, "total_equity")))


def _after_tax(b: _Book) -> X:
    """Operating income after tax at the rate of the year, between 0 and 50 %."""
    income = b.row(INCOME, "operating_income")
    rate = ra.effective_tax_rate(b.data.get(INCOME))
    told = _maybe(lambda: b.row(INCOME, "tax_rate"))
    if told is None or told.value != rate:
        told = b._symbol(Input("Tax rate", rate, PCT, source="Income tax / profit before tax, from 0 to 50 %; 21 % when there is none"))
    return b.step("Operating income after tax", income * (1 - told))


def _eps(b: _Book) -> X:
    return _or(lambda: b.row(INCOME, "diluted_eps"),
               lambda: b.step(NAMES["diluted_eps"], b.row(INCOME, "net_income") / _positive(b.row(INCOME, "diluted_shares")), PER_SHARE))


def _price(b: _Book) -> X:
    return _positive(b.quote("Share price", b.market.get("share_price"), PER_SHARE))


def _shares(b: _Book) -> X:
    return _positive(b.quote("Shares outstanding", b.market.get("shares_outstanding"), SHARES))


def _market_cap(b: _Book) -> X:
    return _or(lambda: _positive(b.quote("Market value", b.market.get("market_cap"), MONEY)), lambda: b.step("Market value", _price(b) * _shares(b)))


def _business_value(b: _Book) -> X:
    """Market value with debt and minority holders, without cash; a missing part is left out."""
    value = _market_cap(b)
    debt, minority, cash = (_maybe(way) for way in (
        lambda: _debt(b), lambda: b.row(BALANCE, "minority_interest"), lambda: b.row(BALANCE, "cash_and_short_term_investments")))
    if debt is None and cash is None:
        raise _Gap("neither debt nor cash")
    for more in (debt, minority):
        value = value if more is None else value + more
    return _positive(b.step("Enterprise value", value if cash is None else value - cash))


def _growth(now: X, before: X) -> X:
    return (now - before) / (before if before.value >= 0 else -before)


def _per_year(b: _Book, item: str) -> X:
    last, first, years = b.ends(item)
    if first.value <= 0 or last.value <= 0 or years.value < 0.9:
        raise _Gap("no growth rate")
    return (last / first) ** (1 / years) - 1


def _turnover(b: _Book, above: X, item: str, name: str) -> X:
    return b.step(name, above / _positive(_average(b, item)), TIMES)


def _peg(b: _Book) -> X:
    price = b.step("P/E", _pe(b), TIMES)
    growth = _or(lambda: b.step("Growth of earnings per share a year", _per_year(b, "diluted_eps"), PCT),
                 lambda: b.step("Growth of earnings per share", _growth(_eps(b), b.row(INCOME, "diluted_eps", 1)), PCT))
    return price / (_positive(growth) * 100)


def _pe(b: _Book) -> X:
    return _or(lambda: _price(b) / _positive(_eps(b)), lambda: _market_cap(b) / _positive(b.row(INCOME, "net_income")))


def _forward_pe(b: _Book) -> X:
    return b.quote("Forward P/E of Yahoo Finance: price / expected earnings per share of the next year", b.info.get("forward_pe"), TIMES)


def _dividend_yield(b: _Book) -> X:
    return _or(lambda: b.quote("Dividend yield of Yahoo Finance: dividends of a year / price", b.market.get("dividend_yield"), PCT),
               lambda: b.row(CASH, "dividends_paid", size=True) / _market_cap(b))


def _gross(b: _Book) -> X:
    return _or(lambda: b.row(INCOME, "gross_profit"),
               lambda: b.step(NAMES["gross_profit"], b.row(INCOME, "revenue") - b.row(INCOME, "cost_of_revenue", size=True)))


def _quick(b: _Book) -> X:
    assets = b.row(BALANCE, "current_assets")
    return _or(lambda: b.step("Current assets without inventory", assets - b.row(BALANCE, "inventory")), lambda: assets)


def _net_debt(b: _Book) -> X:
    debt = _debt(b)
    return _or(lambda: b.step("Debt less cash", debt - b.row(BALANCE, "cash_and_short_term_investments")), lambda: debt)


def _sales(b: _Book) -> X:
    return _positive(b.row(INCOME, "revenue"))


def _due(b: _Book) -> X:
    return _positive(b.row(BALANCE, "current_liabilities"))


def _profit(b: _Book) -> X:
    return b.row(INCOME, "net_income")


def _equity(b: _Book) -> X:
    return _positive(b.row(BALANCE, "total_equity"))


def _year(statement: str, item: str, size: bool = False) -> Callable[[_Book], X]:
    return lambda b: _growth(b.row(statement, item, size=size), b.row(statement, item, 1, size))


#: Ratio -> formula. Keys of ``FinancialRatioAnalyzer.calculate_ratios`` and, at the end, figures of the statement pages.
FORMULAS: Dict[str, Callable[[_Book], X]] = {
    "pe_ratio": _pe, "forward_pe": _forward_pe, "peg_ratio": _peg,
    "ps_ratio": lambda b: _market_cap(b) / _sales(b), "pb_ratio": lambda b: _market_cap(b) / _equity(b),
    "ev_ebitda": lambda b: _business_value(b) / _positive(_ebitda(b)), "ev_revenue": lambda b: _business_value(b) / _sales(b),
    "price_to_fcf": lambda b: _market_cap(b) / _positive(_free_cash_flow(b)),
    "price_to_cash_flow": lambda b: _market_cap(b) / _positive(b.row(CASH, "operating_cash_flow")),
    "dividend_yield": _dividend_yield, "payout_ratio": lambda b: b.row(CASH, "dividends_paid", size=True) / _positive(_profit(b)),
    "price_to_ffo": lambda b: _market_cap(b) / _positive(b.step("Funds from operations", _profit(b) + _or(
        lambda: _positive(b.row(CASH, "cash_flow_depreciation", size=True)), lambda: b.row(INCOME, "depreciation", size=True)))),
    "gross_margin": lambda b: _gross(b) / _sales(b), "operating_margin": lambda b: b.row(INCOME, "operating_income") / _sales(b),
    "ebitda_margin": lambda b: _ebitda(b) / _sales(b), "net_margin": lambda b: _profit(b) / _sales(b),
    "fcf_margin": lambda b: _free_cash_flow(b) / _sales(b), "roe": lambda b: _profit(b) / _positive(_average(b, "total_equity")),
    "roa": lambda b: _profit(b) / _positive(_average(b, "total_assets")), "roic": lambda b: _after_tax(b) / _positive(_invested(b)),
    "net_interest_margin": lambda b: b.row(INCOME, "net_interest_income") / _positive(_average(b, "total_assets")),
    "current_ratio": lambda b: b.row(BALANCE, "current_assets") / _due(b), "quick_ratio": lambda b: _quick(b) / _due(b),
    "cash_ratio": lambda b: b.row(BALANCE, "cash_and_short_term_investments") / _due(b),
    "operating_cash_flow_ratio": lambda b: b.row(CASH, "operating_cash_flow") / _due(b),
    "debt_to_equity": lambda b: _debt(b) / _equity(b), "debt_to_assets": lambda b: _debt(b) / _positive(b.row(BALANCE, "total_assets")),
    "debt_to_ebitda": lambda b: _debt(b) / _positive(_ebitda(b)), "net_debt_to_ebitda": lambda b: _net_debt(b) / _positive(_ebitda(b)),
    "interest_coverage": lambda b: _ebit(b) / _positive(b.row(INCOME, "interest_expense", size=True)),
    "cash_to_debt": lambda b: b.row(BALANCE, "cash_and_short_term_investments") / _positive(_debt(b)),
    "asset_turnover": lambda b: b.row(INCOME, "revenue") / _positive(_average(b, "total_assets")),
    "inventory_turnover": lambda b: _positive(b.row(INCOME, "cost_of_revenue", size=True)) / _positive(_average(b, "inventory")),
    "receivables_turnover": lambda b: _sales(b) / _positive(_average(b, "receivables")),
    "days_inventory_outstanding": lambda b: ra.DAYS_PER_YEAR / _turnover(
        b, _positive(b.row(INCOME, "cost_of_revenue", size=True)), "inventory", "Inventory turnover"),
    "days_sales_outstanding": lambda b: ra.DAYS_PER_YEAR / _turnover(b, _sales(b), "receivables", "Receivables turnover"),
    "rnd_to_revenue": lambda b: b.row(INCOME, "rd_expense", size=True) / _sales(b),
    "revenue_growth": _year(INCOME, "revenue"), "net_income_growth": _year(INCOME, "net_income"),
    "eps_growth": lambda b: _growth(_eps(b), b.row(INCOME, "diluted_eps", 1)), "operating_income_growth": _year(INCOME, "operating_income"),
    "ebitda_growth": lambda b: _growth(_ebitda(b), _ebitda(b, 1)), "fcf_growth": lambda b: _growth(_free_cash_flow(b), _free_cash_flow(b, 1)),
    "dividend_growth": _year(CASH, "dividends_paid", True), "revenue_cagr": lambda b: _per_year(b, "revenue"),
    "net_income_cagr": lambda b: _per_year(b, "net_income"), "eps_cagr": lambda b: _per_year(b, "diluted_eps"),
    "fcf_yield": lambda b: _free_cash_flow(b) / _market_cap(b),
    "cash_conversion": lambda b: b.row(CASH, "operating_cash_flow") / _positive(_profit(b)),
    "capex_to_revenue": lambda b: b.row(CASH, "capital_expenditure", size=True) / _sales(b),
    "book_value_per_share": lambda b: b.row(BALANCE, "total_equity") / _shares(b),
}


def record(key: str, financial_data: Optional[Mapping[str, Any]], company_info: Optional[Mapping[str, Any]] = None,
           name: str = "", kind: str = TIMES) -> Optional[Record]:
    """How the figure ``key`` is calculated for this company; None when a figure it needs is missing."""
    formula = FORMULAS.get(key)
    if formula is None or not financial_data:
        return None
    data = dict(financial_data)
    data["company_info"] = data.get("company_info") or company_info or {}
    book = _Book(data)
    try:
        x = formula(book)
    except _Gap:
        return None
    if x.value is ERROR:
        return None
    return Record(key, _needed(book, Step(name or key, x, kind)), book.symbols)


def _needed(book: _Book, last: Step) -> List[Step]:
    """The steps the last one rests on, in the order of calculation."""
    wanted, queue = [], [last]
    while queue:
        for i in _SYMBOL.findall(queue.pop().x.text):
            symbol = book.symbols[int(i)]
            if isinstance(symbol, Step) and symbol not in wanted:
                wanted.append(symbol)
                queue.append(symbol)
    return [s for s in book.steps if any(s is w for w in wanted)] + [last]


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Source:
    """What a company tagged in its annual report; ``same`` is False when Yahoo Finance tells another figure."""

    concept: str
    value: float
    form: str
    filed: str
    url: str
    same: bool


def _entries(facts: Sequence[Mapping[str, Any]], concept: str, wanted: Input) -> List[Tuple[str, str, str, float, int]]:
    """``(filed, accession, form, value, CIK)`` of the annual reports about the fiscal year of the input, first report first."""
    found = []
    for company in facts:
        units = company.get("facts", {}).get("us-gaap", {}).get(concept, {}).get("units", {})
        for rows in units.values():
            for row in rows:
                if row.get("form") not in ANNUAL_FORMS or not row.get("end") or bool(row.get("start")) == wanted.point:
                    continue
                end = pd.Timestamp(row["end"])
                if abs((end - wanted.end).days) > rf.SAME_YEAR_DAYS or (
                        not wanted.point and not rf._full_year_apart(end, pd.Timestamp(row["start"]))):
                    continue
                found.append((str(row.get("filed") or ""), str(row.get("accn") or ""), row["form"], float(row["val"]), int(company.get("cik") or 0)))
    return sorted(found)


def _agree(a: float, b: float) -> bool:
    return abs(abs(a) - abs(b)) <= SAME * abs(b)


def _source(concept: str, value: float, entry: Tuple[str, str, str, float, int], same: bool) -> Source:
    filed, accession, form, _, cik = entry
    url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{accession}-index.htm" if cik and accession else ""
    return Source(concept, value, form, filed, url, same)


def find_source(facts: Sequence[Mapping[str, Any]], wanted: Input) -> Optional[Source]:
    """
    The concept under which the annual report gives this figure and the first report with it. Where only other figures are
    tagged, the first of them with ``same=False``; None for quotes and for totals that reports do not tag.
    """
    if wanted.end is None or wanted.item not in CONCEPTS:
        return None
    tagged = {c: entries for c in dict.fromkeys(CONCEPTS[wanted.item]) if (entries := _entries(facts, c, wanted))}
    for concept, entries in tagged.items():
        if (same := next((e for e in entries if _agree(e[3], wanted.value)), None)) is not None:
            return _source(concept, same[3], same, True)
    if wanted.item in _SPLIT:
        for (one, first), (two, second) in combinations(tagged.items(), 2):
            other = {e[1]: e[3] for e in second}
            for entry in first:
                if entry[1] in other and _agree(entry[3] + other[entry[1]], wanted.value):
                    return _source(f"{one} + {two}", entry[3] + other[entry[1]], entry, True)
    for concept, entries in tagged.items():
        return _source(concept, entries[-1][3], entries[-1], False)
    return None
