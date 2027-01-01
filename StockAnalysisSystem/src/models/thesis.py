"""
Conditions of an investment idea: figures that can prove it right or wrong (SPEC F60, AC60.1 and AC60.2).

A condition is a metric with a limit: "Operating margin at least 28%". :func:`draft` proposes a few of them from the
company's own past, :func:`check_report` tells after a report whether each one is holding, weakening (beyond the limit by at most a
tenth of it), broken or without data.

Sums are over the last twelve months, so a condition is judged after quarterly reports too. Formulas are those of the
red flags. Nothing here changes the fair value, the rating or the label.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from statistics import median
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.models.trailing import Report
from StockAnalysisSystem.src.scoring.metrics import DEFAULT_TAX_RATE
from StockAnalysisSystem.src.utils.financial_data import to_float

HOLDING, WEAKENING, BROKEN, NO_DATA = "holding", "weakening", "broken", "no data"
STATES = (HOLDING, WEAKENING, BROKEN, NO_DATA)
LEAST, MOST = "at least", "at most"
DIRECTIONS = (LEAST, MOST)
#: Beyond the limit by at most this part of it, a condition weakens; further it is broken
BAND = 0.10
PERCENT, TIMES, NUMBER = "percent", "times", "number"
MIN_DRAFT, MAX_DRAFT = 3, 5
OWN_YEARS = 5  # the last years a proposed limit is taken from


@dataclass(frozen=True)
class Reading:
    """A figure with the sentence behind it. ``value`` can be infinite, e.g. debt without earnings; ``text`` then names it."""

    value: float
    detail: str
    text: str = ""


@dataclass(frozen=True)
class Metric:
    """``run`` reads a year of the red flags; without it the figure comes from the market (:func:`_market_reading`)."""

    key: str
    group: str
    name: str
    formula: str
    unit: str
    direction: str
    step: float  # proposed limits are round numbers
    run: Optional[Callable[[rf.Year], Optional[Reading]]] = None
    skip: FrozenSet[str] = field(default_factory=frozenset)
    only: FrozenSet[str] = field(default_factory=frozenset)
    #: Loosest sensible limit of a proposal: a company with no debt need not promise to stay that way
    bound: Optional[float] = None
    #: A looser limit than this says nothing, so it is not proposed
    useless: Optional[float] = None

    def show(self, value: Optional[float]) -> str:
        if value is None or not math.isfinite(value):
            return "no figure"
        if self.unit == PERCENT:
            return f"{value:.{2 if self.step < 0.005 else 1}%}"
        return f"{value:.1f}x" if self.unit == TIMES else f"{value:.2f}"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
_m = rf._money


def _share(top: Optional[float], bottom: Optional[float], first: str, second: str) -> Optional[Reading]:
    """``top / bottom`` when both are known and the lower one is positive."""
    if top is None or bottom is None or bottom <= 0:
        return None
    return Reading(top / bottom, f"{first} {_m(top)}, {second} {_m(bottom)}")


def _growth(item: str, label: str) -> Callable[[rf.Year], Optional[Reading]]:
    def run(y: rf.Year) -> Optional[Reading]:
        found = y.pair(item)
        if not found or found[1] <= 0:
            return None
        return Reading(found[0] / found[1] - 1, f"{label} {_m(found[1])} to {_m(found[0])}")
    return run


def _revenue_growth_3y(y: rf.Year) -> Optional[Reading]:
    earlier = y.before(3)
    now, before = y("revenue"), earlier("revenue") if earlier else None
    if now is None or not before or before <= 0 or now <= 0:
        return None
    return Reading((now / before) ** (1 / 3) - 1, f"Revenue {_m(before)} three years earlier, now {_m(now)}")


def _per_share_growth(total: Callable[[rf.Year], Optional[Tuple[float, float]]], label: str) -> Callable[[rf.Year], Optional[Reading]]:
    def run(y: rf.Year) -> Optional[Reading]:
        money, shares = total(y), y.pair("diluted_shares")
        if not money or not shares or min(shares) <= 0 or money[1] <= 0:
            return None
        now, before = money[0] / shares[0], money[1] / shares[1]
        return Reading(now / before - 1, f"{label} per share {before:.2f} to {now:.2f}")
    return run


def _ffo(y: rf.Year) -> Optional[float]:
    income, charge = y("net_income"), y("depreciation")
    return None if None in (income, charge) else income + abs(charge)


def _ffo_pair(y: rf.Year) -> Optional[Tuple[float, float]]:
    income, charge = y.pair("net_income"), y.pair("depreciation")
    return (income[0] + abs(charge[0]), income[1] + abs(charge[1])) if income and charge else None


def _gross_margin(y: rf.Year) -> Optional[Reading]:
    gross, revenue, cost = y("gross_profit"), y("revenue"), y("cost_of_revenue")
    if gross is None and None not in (revenue, cost):
        gross = revenue - abs(cost)
    return _share(gross, revenue, "Gross profit", "revenue")


def _roic(y: rf.Year) -> Optional[Reading]:
    profit, debt, equity, cash = rf._ebit(y), y("debt"), y("total_equity"), rf._liquid(y)
    if None in (profit, debt, equity, cash):  # a debt that is not known is not zero: Caterpillar tags it by division only
        return None
    return _share(profit * (1 - DEFAULT_TAX_RATE), debt + equity - cash, "Operating profit after 21% tax",
                  "debt plus equity less cash")


def _net_debt(y: rf.Year) -> Optional[Reading]:
    debt, cash, profit, charge = y("debt"), rf._liquid(y), rf._ebit(y), y("depreciation")
    if None in (debt, cash):
        return None
    if debt <= cash:
        return Reading(0.0, f"Cash {_m(cash)} covers debt {_m(debt)}", "net cash")
    if None in (profit, charge):
        return None
    ebitda = profit + abs(charge)
    detail = f"Net debt {_m(debt - cash)}, EBITDA {_m(ebitda)}"
    return Reading((debt - cash) / ebitda, detail) if ebitda > 0 else Reading(math.inf, detail, "no EBITDA")


def _coverage(y: rf.Year) -> Optional[Reading]:
    profit, interest = rf._ebit(y), y("interest_expense")
    if None in (profit, interest):
        return Reading(math.inf, "The company has no debt", "no debt") if y("debt") == 0 else None
    if not interest:
        return Reading(math.inf, "No interest expense", "no interest")
    return Reading(profit / abs(interest), f"Operating profit {_m(profit)}, interest {_m(abs(interest))}")


def _debt_equity(y: rf.Year) -> Optional[Reading]:
    debt, equity = y("debt"), y("total_equity")
    if None in (debt, equity):
        return None
    detail = f"Debt {_m(debt)}, equity {_m(equity)}"
    return Reading(debt / equity, detail) if equity > 0 else Reading(math.inf, detail, "equity below zero")


def _returned(y: rf.Year) -> Optional[Reading]:
    paid, bought, free = y("dividends_paid"), y("share_repurchases"), rf._free_cash(y)
    if free is None or (paid is None and bought is None):
        return None
    total = abs(paid or 0.0) + abs(bought or 0.0)
    detail = f"Dividends and buybacks {_m(total)}, free cash flow {_m(free)}"
    return Reading(total / free, detail) if free > 0 else Reading(math.inf, detail, "no free cash flow")


def _payout(base: Callable[[rf.Year], Optional[float]], label: str) -> Callable[[rf.Year], Optional[Reading]]:
    def run(y: rf.Year) -> Optional[Reading]:
        paid, earned = y("dividends_paid"), base(y)
        if None in (paid, earned) or not paid:
            return None
        detail = f"Dividends {_m(abs(paid))}, {label} {_m(earned)}"
        return Reading(abs(paid) / earned, detail) if earned > 0 else Reading(math.inf, detail, f"no {label}")
    return run


def _bank_costs(y: rf.Year) -> Optional[Reading]:
    interest, other = y("net_interest_income"), y("noninterest_income")
    return _share(y("noninterest_expense"), interest + other if None not in (interest, other) else y("revenue"), "Costs", "income")


def _interest_margin(y: rf.Year) -> Optional[Reading]:
    assets = y.pair("total_assets")
    return _share(y("net_interest_income"), sum(assets) / 2 if assets else None, "Net interest income", "average assets")


def _item(name: str) -> Callable[[rf.Year], Optional[float]]:
    return lambda y: y(name)


def _ratio(top: Callable[[rf.Year], Optional[float]], bottom: str, first: str, second: str) -> Callable[[rf.Year], Optional[Reading]]:
    return lambda y: _share(top(y), y(bottom), first, second)


_set = rf._set
_MONEY_MEN = _set(rf._FINANCIAL)
_NOT_PLAIN = _set(rf._FINANCIAL, rf._REIT)
GROWTH, MARGINS, RETURNS, DEBT, CASH, OWNERS, BANKS, ESTATE, PRICE = (
    "Growth", "Margins", "Return on capital", "Debt and safety", "Cash", "Shareholders", "Banks", "Real estate", "Price")

METRICS: Tuple[Metric, ...] = (
    Metric("revenue_growth", GROWTH, "Revenue growth", "Twelve months against the twelve before", PERCENT, LEAST, 0.01,
           _growth("revenue", "Revenue")),
    Metric("revenue_growth_3y", GROWTH, "Revenue growth a year over 3 years", "Yearly rate over three years", PERCENT, LEAST, 0.01,
           _revenue_growth_3y),
    Metric("profit_growth", GROWTH, "Net income growth", "Twelve months against the twelve before; needs a profit before", PERCENT,
           LEAST, 0.01, _growth("net_income", "Net income")),
    Metric("eps_growth", GROWTH, "Earnings per share growth", "Net income / diluted shares, against a year before", PERCENT, LEAST,
           0.01, _per_share_growth(lambda y: y.pair("net_income"), "Earnings")),
    Metric("gross_margin", MARGINS, "Gross margin", "Gross profit / revenue", PERCENT, LEAST, 0.01, _gross_margin, skip=_MONEY_MEN),
    Metric("operating_margin", MARGINS, "Operating margin", "Operating profit / revenue", PERCENT, LEAST, 0.01,
           _ratio(rf._ebit, "revenue", "Operating profit", "revenue"), skip=_MONEY_MEN),
    Metric("net_margin", MARGINS, "Net margin", "Net income / revenue", PERCENT, LEAST, 0.01,
           _ratio(_item("net_income"), "revenue", "Net income", "revenue")),
    Metric("rd_share", MARGINS, "Research spending / revenue", "Research and development / revenue", PERCENT, LEAST, 0.01,
           _ratio(_item("rd_expense"), "revenue", "Research and development", "revenue"), skip=_NOT_PLAIN),
    Metric("roic", RETURNS, "Return on invested capital", "Operating profit after 21% tax / (debt + equity - cash)", PERCENT, LEAST,
           0.01, _roic, skip=_MONEY_MEN),
    Metric("roe", RETURNS, "Return on equity", "Net income / equity", PERCENT, LEAST, 0.01,
           _ratio(_item("net_income"), "total_equity", "Net income", "equity")),
    Metric("roa", RETURNS, "Return on assets", "Net income / assets", PERCENT, LEAST, 0.001,
           _ratio(_item("net_income"), "total_assets", "Net income", "assets")),
    Metric("net_debt_ebitda", DEBT, "Net debt / EBITDA", "(Debt - cash) / (operating profit + depreciation)", TIMES, MOST, 0.5,
           _net_debt, skip=_MONEY_MEN, bound=1.0, useless=8.0),
    Metric("interest_coverage", DEBT, "Operating profit / interest", "How many times the profit covers interest", TIMES, LEAST, 0.5,
           _coverage, skip=_MONEY_MEN, bound=5.0),
    Metric("debt_equity", DEBT, "Debt / equity", "Borrowings without leases / equity", NUMBER, MOST, 0.1, _debt_equity,
           skip=_MONEY_MEN, bound=0.5),
    Metric("current_ratio", DEBT, "Current ratio", "Current assets / current liabilities", NUMBER, LEAST, 0.1,
           _ratio(_item("current_assets"), "current_liabilities", "Current assets", "current liabilities"), skip=_NOT_PLAIN, bound=1.5),
    Metric("equity_to_assets", DEBT, "Equity / assets", "Own capital in all assets", PERCENT, LEAST, 0.005,
           _ratio(_item("total_equity"), "total_assets", "Equity", "assets")),
    Metric("fcf_margin", CASH, "Free cash flow / revenue", "(Operating cash flow - capital spending) / revenue", PERCENT, LEAST, 0.01,
           _ratio(rf._free_cash, "revenue", "Free cash flow", "revenue"), skip=_MONEY_MEN),
    Metric("cash_conversion", CASH, "Operating cash flow / net income", "Whether the profit arrives as cash", NUMBER, LEAST, 0.1,
           _ratio(_item("operating_cash_flow"), "net_income", "Operating cash flow", "net income"), skip=_NOT_PLAIN, bound=1.0),
    Metric("share_change", OWNERS, "Growth of the number of shares", "Average diluted shares against a year before", PERCENT, MOST,
           0.01, _growth("diluted_shares", "Diluted shares"), bound=0.0, useless=0.10),
    Metric("dividend_growth", OWNERS, "Growth of dividends paid", "Twelve months against the twelve before", PERCENT, LEAST, 0.01,
           _growth("dividends_paid", "Dividends")),
    Metric("payout_ratio", OWNERS, "Dividends / net income", "Share of the profit paid out", PERCENT, MOST, 0.05,
           _payout(_item("net_income"), "net income"), skip=_set(rf._REIT), useless=1.0),
    Metric("returned", OWNERS, "Dividends and buybacks / free cash flow", "Above 100% they are paid from debt or savings", PERCENT,
           MOST, 0.05, _returned, skip=_NOT_PLAIN, bound=1.0),
    Metric("cost_income", BANKS, "Costs / income", "Costs / (net interest income + other income)", PERCENT, MOST, 0.01, _bank_costs,
           only=_set(rf._BANK)),
    Metric("interest_margin", BANKS, "Net interest margin", "Net interest income / average assets", PERCENT, LEAST, 0.001,
           _interest_margin, only=_set(rf._BANK)),
    Metric("provisions", BANKS, "Loan loss provision / net interest income", "Share of the interest income set aside for bad loans",
           PERCENT, MOST, 0.01, _ratio(_item("loan_provision"), "net_interest_income", "Provision", "net interest income"),
           only=_set(rf._BANK)),
    Metric("ffo_growth", ESTATE, "FFO per share growth", "(Net income + depreciation) / shares, against a year before", PERCENT, LEAST,
           0.01, _per_share_growth(_ffo_pair, "FFO"), only=_set(rf._REIT)),
    Metric("ffo_payout", ESTATE, "Dividends / FFO", "Dividends / (net income + depreciation)", PERCENT, MOST, 0.05,
           _payout(_ffo, "FFO"), only=_set(rf._REIT)),
    Metric("price_to_value", PRICE, "Price / our fair value", "Price / fair value of the model on that day", PERCENT, MOST, 0.05),
    Metric("pe", PRICE, "P/E", "Price / earnings per share of twelve months", TIMES, MOST, 1.0, skip=_set(rf._REIT)),
)
METRIC: Dict[str, Metric] = {m.key: m for m in METRICS}


def applicable(kinds: FrozenSet[str]) -> List[Metric]:
    """Metrics with a meaning for this kind of company."""
    return [m for m in METRICS if not (m.skip & kinds) and (not m.only or m.only & kinds)]


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Condition:
    """``disproves``: when it breaks, the idea was wrong. ``id`` is given by the journal."""

    metric: str
    direction: str
    limit: float
    disproves: bool = False
    id: str = ""

    @property
    def text(self) -> str:
        metric = METRIC[self.metric]
        return f"{metric.name} {self.direction} {limit_text(metric, self.limit)}"


def limit_text(metric: Metric, limit: float) -> str:
    """The limit as it was typed: 28%, 0.5%, 2x, 1.5."""
    number = f"{round(limit * (100 if metric.unit == PERCENT else 1), 4):g}"
    return number + {PERCENT: "%", TIMES: "x", NUMBER: ""}[metric.unit]


@dataclass(frozen=True)
class State:
    """How a condition stood after a report."""

    condition: Condition
    report: Report
    state: str
    value: Optional[float]
    figure: str
    detail: str
    source: str = ""


def judge(condition: Condition, value: Optional[float]) -> str:
    """State of a condition for a figure (AC60.2)."""
    if value is None or math.isnan(value):
        return NO_DATA
    beyond = condition.limit - value if condition.direction == LEAST else value - condition.limit
    beyond = beyond if math.isinf(beyond) else round(beyond, 9)
    if beyond <= 0:
        return HOLDING
    return WEAKENING if beyond <= round(BAND * abs(condition.limit), 9) else BROKEN


def _market_reading(key: str, market: Mapping[str, Any], years: Sequence[rf.Year]) -> Optional[Reading]:
    price, fair = to_float(market.get("price")), to_float(market.get("fair_value"))
    if not price:
        return None
    if key == "price_to_value":
        return Reading(price / fair, f"Price {price:,.2f}, fair value {fair:,.2f}") if fair and fair > 0 else None
    for y in years:
        income, shares = y("net_income"), y("diluted_shares")
        if income is None or not shares:
            continue
        earned = income / shares
        detail = f"Price {price:,.2f}, earnings per share {earned:,.2f}"
        return Reading(price / earned, detail) if earned > 0 else Reading(math.inf, detail, "no profit")
    return None


def read(key: str, years: Sequence[rf.Year], market: Optional[Mapping[str, Any]] = None) -> Tuple[Optional[Reading], str]:
    """Figure of a metric and the name of its source; the first source that has all of it answers."""
    metric = METRIC[key]
    if metric.run is None:
        return _market_reading(key, market or {}, years), "price of the day"
    for y in years:
        if found := metric.run(y):
            return found, y.source.name
    return None, ""


def check_report(conditions: Sequence[Condition], report: Report, years: Sequence[rf.Year],
                 market: Optional[Mapping[str, Any]] = None) -> List[State]:
    """
    States after ``report``. ``years`` are the twelve months to its end seen through each source, ``market`` the ``price`` and
    ``fair_value`` of a day after it.
    """
    out = []
    for condition in conditions:
        metric = METRIC[condition.metric]
        found, source = read(condition.metric, years, market)
        if found is None:
            reason = ("No price or fair value was stored after this report" if metric.run is None
                      else "The figures are missing, or were restated so that they can not be compared")
            out.append(State(condition, report, NO_DATA, None, "no data", reason))
            continue
        out.append(State(condition, report, judge(condition, found.value), found.value if math.isfinite(found.value) else None,
                         found.text or metric.show(found.value), found.detail, source))
    return out


def problems(conditions: Sequence[Condition], states: Sequence[State]) -> List[str]:
    """Why these conditions can not be stored; empty when they can (AC60.1). ``states`` are those of today."""
    found = []
    seen = [(c.metric, c.direction) for c in conditions]
    if len(set(seen)) < len(seen):
        found.append("Two conditions limit the same figure from the same side: keep one.")
    if not any(c.disproves for c in conditions):
        found.append("Mark at least one condition that would prove you wrong if it broke.")
    for state in states:
        if state.condition.disproves and state.state == NO_DATA:
            found.append(f"“{state.condition.text}” can not prove anything: there is no figure for it now.")
        if state.condition.disproves and state.state == BROKEN:
            found.append(f"“{state.condition.text}” is broken already ({state.figure}), so it can not prove you wrong later.")
    return found


# ---------------------------------------------------------------------------
# Proposal
# ---------------------------------------------------------------------------
_ANY = ("revenue_growth", "operating_margin", "roic", "net_debt_ebitda", "share_change")
_REST = ("fcf_margin", "gross_margin", "interest_coverage", "equity_to_assets", "net_margin", "current_ratio")
#: What matters most by kind of company, the first that fits; the rest fills the gaps
PROPOSALS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    (rf._BANK, ("roe", "cost_income", "interest_margin", "equity_to_assets", "revenue_growth")),
    (rf._FINANCIAL, ("roe", "net_margin", "revenue_growth", "equity_to_assets", "share_change")),
    (rf._REIT, ("ffo_growth", "net_debt_ebitda", "ffo_payout", "revenue_growth", "interest_coverage")),
    (rf._UTILITY, ("roe", "interest_coverage", "net_debt_ebitda", "payout_ratio", "revenue_growth")),
    (rf._RAW, ("net_debt_ebitda", "fcf_margin", "roic", "interest_coverage", "share_change")),
)
_LOSS = ("revenue_growth", "gross_margin", "current_ratio", "equity_to_assets", "share_change")
#: These rise and fall with prices of raw materials: their limit is the worst own year, not the middle one
_CYCLICAL = _set(rf._RAW)


def _own_past(metric: Metric, years: Sequence[rf.Year]) -> List[float]:
    """Values now and at the same day of up to four earlier years, newest first, all from one source."""
    for y in years:
        values = [r.value for back in range(OWN_YEARS) if (at := y.before(back) if back else y) and (r := metric.run(at))]
        now = metric.run(y)
        if now and values:
            return [v for v in values if math.isfinite(v)] if math.isfinite(now.value) else []
    return []


def propose_limit(metric: Metric, past: Sequence[float], cyclical: bool = False) -> Optional[float]:
    """
    A round number the company meets today and met in at least half of its own last years; for growth half of that, because
    growth slows down as a company gets larger. None when the past gives no sensible one.
    """
    if not past:
        return None
    least = metric.direction == LEAST
    middle = (min(past) if least else max(past)) if cyclical and metric.group != OWNERS else median(past)
    raw = min(past[0], middle) if least else max(past[0], middle)
    if metric.group == GROWTH or metric.key == "ffo_growth":
        raw /= 2
    steps = round(raw / metric.step, 6)
    limit = (math.floor(steps) if least else math.ceil(steps)) * metric.step
    if metric.bound is not None:
        limit = min(limit, metric.bound) if least else max(limit, metric.bound)
    if limit < 0 if least else metric.useless is not None and limit > metric.useless:
        return None
    return round(limit, 6)


def propose(key: str, years: Sequence[rf.Year], kinds: FrozenSet[str]) -> Optional[Condition]:
    """A condition for one metric with the limit taken from the own past; None when the data gives no sensible one."""
    metric = METRIC[key]
    limit = propose_limit(metric, _own_past(metric, years), bool(kinds & _CYCLICAL)) if metric.run else None
    return None if limit is None else Condition(key, metric.direction, limit)


def draft(years: Sequence[rf.Year], kinds: FrozenSet[str]) -> List[Condition]:
    """
    Three to five conditions from own figures, most important first; fewer when the data does not give them. None is
    marked as the one that disproves the idea: that choice is the user's.
    """
    allowed = {m.key for m in applicable(kinds)}
    income = next((v for y in years if (v := y("net_income")) is not None), None)
    chosen = next((keys for kind, keys in PROPOSALS if kind in kinds), _ANY)
    if income is not None and income < 0 and not kinds & _set(rf._FINANCIAL, rf._REIT, rf._RAW):
        chosen = _LOSS
    out = []
    for key in dict.fromkeys((*chosen, *_REST)):
        if key not in allowed:
            continue
        # beyond the list of the kind only up to the smallest useful number
        if len(out) >= (MAX_DRAFT if key in chosen else MIN_DRAFT):
            continue
        if found := propose(key, years, kinds):
            out.append(found)
    return out


def with_ids(conditions: Sequence[Condition], new_id: Callable[[], str]) -> List[Condition]:
    return [c if c.id else replace(c, id=new_id()) for c in conditions]
