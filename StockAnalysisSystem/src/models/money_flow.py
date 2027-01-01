"""
How revenue becomes net income in one period (SPEC F66): the lines of the income statement as a flow. Context only.

The named lines never cover a whole statement, so every step closes with its own rest: the parts always add up to the net
income the company reports. Banks and insurers have their own lines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.utils import financial_data as fd

REVENUE, GROSS, OPERATING, PRETAX, NET = "Revenue", "Gross profit", "Operating profit", "Profit before tax", "Net income"
PROFITS = (GROSS, OPERATING, PRETAX, NET)
LOSS, ALL_MONEY = "Net loss", "All money in"
OTHER_LINES = "Other products"
OTHER_COSTS, OTHER_INCOME = "Other costs, net", "Other income, net"
#: Part of revenue below which a rest is rounding
SMALL = 0.0005

Line = Tuple[str, float]

_COSTS: Dict[str, Tuple[str, ...]] = {
    "Research and development": ("Research And Development",),
    "Sales and administration": ("Selling General And Administration",),
    "Depreciation": ("Depreciation And Amortization In Income Statement",),
}
_STAFF = ("Salaries And Wages",)
_CLAIMS = ("Net Policyholder Benefits And Claims", "Loss Adjustment Expense")
#: Exact rows only: the name of the application falls back to EBIT, which is counted before interest
_OPERATING = ("Operating Income", "Total Operating Income As Reported")
_INTEREST = ("Interest Expense Non Operating",)
_WITH_MINORITY = ("Net Income Including Noncontrolling Interests",)


@dataclass(frozen=True)
class Step:
    """From one result to the next: ``lines`` above zero take money away, below zero they add some."""

    result: str
    lines: Tuple[Line, ...]
    left: float


@dataclass(frozen=True)
class Flow:
    end: pd.Timestamp
    revenue: float
    parts: Tuple[Line, ...]  # of revenue; empty when it has none
    steps: Tuple[Step, ...]
    #: Interest a bank earned and paid; their difference is a part of its revenue
    interest: Optional[Tuple[float, float]] = None

    @property
    def net(self) -> float:
        return self.steps[-1].left


@dataclass(frozen=True)
class Link:
    source: str
    target: str
    value: float


def _at(frame: pd.DataFrame, names: Any, column: Any) -> Optional[float]:
    """The first of the rows with a figure in the column."""
    for name in names:
        if name in frame.index:
            row = frame.loc[name]
            value = fd.to_float((row.iloc[0] if isinstance(row, pd.DataFrame) else row)[column])
            if value is not None:
                return value
    return None


def _step(result: str, before: float, left: float, lines: Sequence[Tuple[str, Optional[float]]], rest: str, revenue: float) -> Step:
    """Lines with a figure, then what they do not explain."""
    kept = [(name, value) for name, value in lines if value]
    gap = before - left - sum(value for _, value in kept)
    if abs(gap) > SMALL * abs(revenue):
        kept.append((OTHER_INCOME if rest == OTHER_COSTS and gap < 0 else rest, gap))
    elif kept:
        kept[-1] = (kept[-1][0], kept[-1][1] + gap)
    return Step(result, tuple(kept), left)


def _after_tax(frame: pd.DataFrame, column: Any, pretax: float, net: float, revenue: float) -> Step:
    tax = _at(frame, fd.LINE_ITEM_ALIASES["tax_provision"], column)
    whole = _at(frame, _WITH_MINORITY, column)
    minority = None if whole is None else whole - net
    return _step(NET, pretax, net, [("Income tax", tax), ("Share of other owners", minority)], "Sold business and other", revenue)


def flow_of(income: Optional[pd.DataFrame], column: Any, kinds: FrozenSet[str] = frozenset(), provision: Optional[float] = None) -> Optional[Flow]:
    """
    The flow of one period (a column of the income statement); None without revenue, profit before tax or net income.

    ``provision``: what a bank set aside for bad loans in the period, from its filings.
    """
    if fd.is_empty(income) or column not in income.columns:
        return None
    revenue, pretax, net = (_at(income, fd.LINE_ITEM_ALIASES[key], column) for key in ("revenue", "pretax_income", "net_income"))
    if revenue is None or revenue <= 0 or pretax is None or net is None:
        return None
    last = _after_tax(income, column, pretax, net, revenue)
    lends = rf._FINANCIAL in kinds and "Gross Profit" not in income.index and (_at(income, fd.LINE_ITEM_ALIASES["net_interest_income"], column) or 0) > 0
    if rf._BANK in kinds or (lends and rf._INSURER not in kinds):
        return _bank(income, column, revenue, pretax, provision, last)
    if rf._INSURER in kinds and (claims := _at(income, _CLAIMS, column)):
        return Flow(pd.Timestamp(column), revenue, (), (
            _step(PRETAX, revenue, pretax, [("Claims of customers", claims), ("Interest on debt", _at(income, _INTEREST, column))],
                  "Running costs and other", revenue), last))
    steps: List[Step] = []
    before = revenue
    cost, gross = _at(income, fd.LINE_ITEM_ALIASES["cost_of_revenue"], column), _at(income, ("Gross Profit",), column)
    if gross is None and cost is not None:
        gross = revenue - cost
    if gross is not None:
        steps.append(_step(GROSS, before, gross, [("Cost of what was sold", revenue - gross if cost is None else cost)], "Other direct costs", revenue))
        before = gross
    costs = [(name, _at(income, rows, column)) for name, rows in _COSTS.items()]
    operating = _at(income, _OPERATING, column)
    if operating is not None:
        steps.append(_step(OPERATING, before, operating, costs, "Other running costs", revenue))
        before, costs = operating, []
    steps.append(_step(PRETAX, before, pretax, [*costs, ("Interest on debt", _at(income, _INTEREST, column))],
                       OTHER_COSTS, revenue))
    return Flow(pd.Timestamp(column), revenue, (), (*steps, last))


def _bank(income: pd.DataFrame, column: Any, revenue: float, pretax: float, provision: Optional[float], last: Step) -> Flow:
    earned, paid, net_interest = (_at(income, fd.LINE_ITEM_ALIASES[key], column) for key in ("interest_income", "interest_expense", "net_interest_income"))
    parts: Tuple[Line, ...] = ()
    if net_interest is not None and 0 < net_interest < revenue:
        parts = (("Net interest income", net_interest), ("Fees and other income", revenue - net_interest))
    whole = parts and None not in (earned, paid) and paid > 0 and abs(earned - paid - net_interest) <= SMALL * revenue
    rest = "Other running costs" if provision is not None else "Other running costs and credit losses"
    lines = [("Credit losses", provision), ("Staff", _at(income, _STAFF, column))]
    return Flow(pd.Timestamp(column), revenue, parts, (_step(PRETAX, revenue, pretax, lines, rest, revenue), last),
                (earned, paid) if whole else None)


def with_products(flow: Flow, products: Mapping[str, float]) -> Flow:
    """Revenue by product in front of the flow; unchanged when the products do not fit into the revenue."""
    if flow.parts or len(products) < 2 or min(products.values()) <= 0:
        return flow
    rest = flow.revenue - sum(products.values())
    if rest < -0.01 * flow.revenue or rest > 0.5 * flow.revenue:
        return flow
    parts = sorted(products.items(), key=lambda item: -item[1])
    if rest > 0.01 * flow.revenue:
        parts.append((OTHER_LINES, rest))
    else:  # the two sources round differently
        parts = [(name, value * flow.revenue / (flow.revenue - rest)) for name, value in parts]
    return Flow(flow.end, flow.revenue, tuple(parts), flow.steps, flow.interest)


def _drawn(flow: Flow) -> List[Step]:
    """The steps of the picture: profit before tax has no point of its own there, which leaves room for the names."""
    *first, pretax, last = flow.steps
    return [*first, Step(last.result, (*pretax.lines, *last.lines), last.left)]


def in_steps(flow: Flow) -> bool:
    """Whether every result is a profit that pays for the next step; a loss is shown as money in against money out."""
    before = flow.revenue
    for step in _drawn(flow):
        if step.left <= 0 or before - sum(value for _, value in step.lines if value > 0) <= 0:
            return False
        before = step.left
    return True


def links(flow: Flow) -> List[Link]:
    """The arrows of the picture. At every point between, as much goes out as came in."""
    out: List[Link] = []
    if flow.interest:
        out += [Link("Interest earned", "Interest paid", flow.interest[1]), Link("Interest earned", flow.parts[0][0], flow.parts[0][1])]
    target = REVENUE
    out += [Link(name, target, value) for name, value in flow.parts]
    if in_steps(flow):
        before, name = flow.revenue, REVENUE
        for step in _drawn(flow):
            costs = [(n, v) for n, v in step.lines if v > 0]
            out += [Link(name, step.result, before - sum(v for _, v in costs))]
            out += [Link(name, n, v) for n, v in costs]
            out += [Link(n, step.result, -v) for n, v in step.lines if v < 0]
            before, name = step.left, step.result
        return out
    every = [line for step in flow.steps for line in step.lines]
    out.append(Link(REVENUE, ALL_MONEY, flow.revenue))
    out += [Link(n, ALL_MONEY, -v) for n, v in every if v < 0]
    if flow.net < 0:
        out.append(Link(LOSS, ALL_MONEY, -flow.net))
    out += [Link(ALL_MONEY, n, v) for n, v in every if v > 0]
    if flow.net > 0:
        out.append(Link(ALL_MONEY, NET, flow.net))
    return out


def rows(flow: Flow) -> List[Tuple[str, float, bool]]:
    """Lines of the statement from top to bottom: name, amount (costs below zero), and whether it is a result."""
    out: List[Tuple[str, float, bool]] = [(name, value, False) for name, value in flow.parts]
    out.append((REVENUE, flow.revenue, True))
    for step in flow.steps:
        out += [(name, -value, False) for name, value in step.lines]
        out.append((step.result, step.left, True))
    return out


def same_period_before(columns: Sequence[Any], column: Any) -> Optional[Any]:
    """The column one year earlier: the quarter of the year before, not the last one."""
    day = pd.Timestamp(column)
    return next((c for c in columns if rf._full_year_apart(day, pd.Timestamp(c))), None)


def filed_amount(companies: Sequence[Mapping[str, Any]], names: Sequence[str], end: Any, months: int) -> Optional[float]:
    """
    An amount of the filings for the ``months`` (3 or 12) up to ``end``, from the newest filing. The last quarter of a year is not
    filed on its own: it is the year less the nine months before.
    """
    day = pd.Timestamp(end)
    for name in names:
        found: Dict[Tuple[pd.Timestamp, pd.Timestamp], Tuple[str, float]] = {}
        for company in companies:
            for row in company.get("facts", {}).get("us-gaap", {}).get(name, {}).get("units", {}).get("USD", []):
                if row.get("start") and row.get("end"):
                    key = (pd.Timestamp(row["start"]), pd.Timestamp(row["end"]))
                    found[key] = max(found.get(key, ("", 0.0)), (str(row.get("filed") or ""), float(row["val"])))
        near = {key: value for key, (_, value) in found.items() if abs((key[1] - day).days) <= rf.SAME_YEAR_DAYS}
        for (start, to), value in near.items():
            if abs((to - start).days - months * 30.4) <= 20:
                return value
        for (start, to), value in near.items():  # from the start of the year
            shorter = [v for (s, e), (_, v) in found.items() if s == start and 75 <= (to - e).days <= 110]
            if months == 3 and shorter:
                return value - shorter[0]
    return None
