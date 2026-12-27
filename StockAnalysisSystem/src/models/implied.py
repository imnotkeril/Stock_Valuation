"""
What the market price implies (SPEC F53): the growth, margin or return at which a model gives exactly the price.

One assumption is changed and all others stay as in our valuation. Growth and margin are solved on the cash flow method
of the sector model, because multiples do not depend on them; regulated utilities on the growth of the rate base; banks,
insurers and diversified financials on the long-run return on equity of the excess return method; real estate trusts on
the price per dollar of FFO and on the cap rate, because depreciation of buildings makes a cash flow model misleading there.

:func:`expectations` returns one :class:`Implied` per question. :func:`durations` answers another one: how many years must
growth at a given pace last. Neither changes the fair value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from StockAnalysisSystem.src.utils.financial_data import get_series, to_float

#: Accepted distance between the model value at the solution and the price
TOLERANCE = 0.005
#: Points of the search grid; a crossing between two of them is refined by bisection
GRID = 25
#: Growth range where the model declares none
GROWTH_RANGE = (-0.10, 0.30)
#: Highest free cash flow margin that is still searched
MAX_CASH_MARGIN = 0.70
HORIZONS = (5, 10)
PAST_YEARS = (3, 5, 10)
#: Fiscal year ends may lie this far from the wanted distance
TOLERANCE_DAYS = 45

#: Cash flow methods in the order they are looked for
CASH_FLOW_METHODS = ("dcf", "rd_adjusted_dcf", "revenue_dcf", "fcf_dcf")
ROE_SUBSECTORS = ("bank", "insurance", "diversified")
#: Longest period of growth that is still searched, in years
MAX_YEARS = 40
#: A growth rate must be this much above the long-run rate, or lasting longer means nothing
MIN_ABOVE_TERMINAL = 0.005

ValueOf = Callable[[float], Optional[float]]


@dataclass
class Implied:
    """The assumption the price needs. ``needed`` is None when ``problem`` says why there is none."""

    kind: str  # growth | rate_base | margin | roe | ffo | cap_rate
    label: str
    method: str
    base: Optional[float]
    base_value: Optional[float]
    price: float
    low: float
    high: float
    needed: Optional[float] = None
    value: Optional[float] = None
    problem: Optional[str] = None
    note: Optional[str] = None
    #: Average yearly growth over 5 and 10 years: of our forecast and of the one the price needs
    base_average: Dict[int, float] = field(default_factory=dict)
    needed_average: Dict[int, float] = field(default_factory=dict)
    unit: str = "percent"  # percent | multiple


@dataclass
class Duration:
    """Years of growth at ``rate`` the price needs. ``needed`` is None when even ``MAX_YEARS`` are too few."""

    source: str
    rate: float
    price: float
    #: Years at this pace in the forecast of our model before growth slows down
    ours: int
    #: Value per share when growth lasts ``ours``, ``ours + 1``, ... ``MAX_YEARS`` years
    values: List[float]
    needed: Optional[int] = None

    @property
    def highest(self) -> float:
        return max(self.values)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------
def solve(value_of: ValueOf, low: float, high: float, start: float, price: float) -> Dict[str, Any]:
    """
    The point of ``[low, high]`` nearest to ``start`` where ``value_of`` equals ``price``.

    Returns ``{needed, value, count, reason, lowest, highest}``. ``count`` is the number of solutions found on the grid.
    ``reason`` is None or one of ``below`` (the value stays below the price in the whole range), ``above``, ``jump`` (the
    value jumps over the price) and ``none`` (no value at all). ``lowest``/``highest`` are the values reached.
    """
    points = np.unique(np.append(np.linspace(low, high, GRID), np.clip(start, low, high)))
    known = [(float(x), v) for x in points if (v := to_float(value_of(float(x)))) is not None]
    out: Dict[str, Any] = {"needed": None, "value": None, "count": 0, "reason": "none", "lowest": None, "highest": None}
    if not known:
        return out
    values = [v for _, v in known]
    out.update(lowest=min(values), highest=max(values))
    found = []
    for (a, va), (b, vb) in zip(known, known[1:]):
        if (va - price) * (vb - price) <= 0 and va != vb:
            found.append(_bisect(value_of, a, va, b, vb, price))
    exact = [(x, v) for x, v in filter(None, found) if abs(v / price - 1) <= TOLERANCE]
    if exact:
        out["needed"], out["value"] = min(exact, key=lambda pair: abs(pair[0] - start))
        out.update(count=len({round(x, 6) for x, _ in exact}), reason=None)
    else:
        out["reason"] = "jump" if found else "below" if max(values) < price else "above"
    return out


def _bisect(value_of: ValueOf, a: float, va: float, b: float, vb: float, price: float) -> Optional[Tuple[float, float]]:
    best = min(((a, va), (b, vb)), key=lambda pair: abs(pair[1] - price))
    for _ in range(40):
        if abs(best[1] / price - 1) <= TOLERANCE / 50:
            break
        middle = (a + b) / 2
        value = to_float(value_of(middle))
        if value is None:
            break
        best = min((best, (middle, value)), key=lambda pair: abs(pair[1] - price))
        if (va - price) * (value - price) <= 0:
            b = middle
        else:
            a, va = middle, value
    return best


def average_growth(rates: Sequence[float], terminal: float, years: int) -> Optional[float]:
    """Yearly average over ``years``; after the forecast the business grows at ``terminal``."""
    path = (list(rates) + [terminal] * years)[:years]
    total = float(np.prod([1 + r for r in path]))
    return total ** (1 / years) - 1 if total > 0 else None


# ---------------------------------------------------------------------------
# Reading a valuation
# ---------------------------------------------------------------------------
def method_value(result: Optional[Mapping[str, Any]]) -> Optional[float]:
    """Value per share of one method, also outside the plausible range; 0 when debt exceeds the value of the business."""
    result = result or {}
    for key in ("value_per_share", "implausible_value"):
        if (value := to_float(result.get(key))) is not None:
            return value
    equity = to_float(result.get("equity_value"))
    return 0.0 if equity is not None and equity <= 0 else None


def _averages(result: Mapping[str, Any]) -> Dict[int, float]:
    rates = [to_float(p.get("growth")) for p in result.get("projections") or []]
    terminal = to_float(result.get("terminal_growth"))
    if not rates or terminal is None or None in rates:
        return {}
    return {years: average_growth(rates, terminal, years) for years in HORIZONS}


def _why_missing(result: Mapping[str, Any]) -> str:
    return str(result.get("error") or result.get("note") or "The method gave no value for this company.")


def _describe(answer: Implied, found: Mapping[str, Any]) -> Implied:
    """Copy the outcome of :func:`solve` and put a failure into words."""
    answer.needed, answer.value = found["needed"], found["value"]
    show = "{:.0f}x" if answer.unit == "multiple" else "{:.0%}"
    span = f"between {show.format(answer.low)} and {show.format(answer.high)}"
    if found["reason"] == "below" and found["highest"] <= 0:
        answer.problem = f"The model does not reach the price: it gives no positive value per share at any value {span}."
    elif found["reason"] == "below":
        answer.problem = (f"The model does not reach the price: at any value {span} it gives at most "
                          f"${found['highest']:,.2f} per share.")
    elif found["reason"] == "above":
        answer.problem = (f"The model stays above the price: at any value {span} it gives at least "
                          f"${found['lowest']:,.2f} per share.")
    elif found["reason"] == "jump":
        answer.problem = "The model value jumps over the price, so no single value explains it."
    elif found["reason"] == "none":
        answer.problem = "The model gives no value for this question."
    elif found["count"] > 1:
        answer.note = "More than one value gives this price; the one nearest to our forecast is shown."
    return answer


def _limits(spec: Optional[Mapping[str, Any]], default: Tuple[float, float]) -> Tuple[float, float]:
    spec = spec or {}
    return to_float(spec.get("min"), default[0]), to_float(spec.get("max"), default[1])


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------
def expectations(factory: Any, model: Any, ticker: str, sector: str, subsector: Optional[str],
                 financial_data: Dict[str, Any], base: Mapping[str, Any]) -> List[Implied]:
    """
    What the price of ``base`` (the valuation the page shows) implies. Empty without a price or a suitable method.
    """
    price = to_float(base.get("current_price"))
    methods = base.get("valuation_methods") or {}
    if not price or price <= 0:
        return []
    parameters = model.get_parameters(subsector)

    def rerun(key: str, **overrides: float) -> Dict[str, Any]:
        result = factory.get_company_valuation(ticker, sector=sector, subsector=subsector, methods=[key],
                                               financial_data=financial_data, **overrides) or {}
        return (result.get("valuation_methods") or {}).get(key) or {}

    if subsector in ROE_SUBSECTORS and "excess_return" in methods:
        return [_solved("roe", "Long-run return on equity", "excess_return", "sustainable_roe", methods, parameters,
                        rerun, price)]
    if "regulated_asset_base" in methods:
        return [_solved("rate_base", "Growth of the regulated assets", "regulated_asset_base", "rate_base_growth",
                        methods, parameters, rerun, price)]
    if "ffo_multiple" in methods:
        return [_solved("ffo", "Price per dollar of FFO", "ffo_multiple", "ffo_multiple", methods, parameters, rerun, price,
                        unit="multiple"),
                _solved("cap_rate", "Cap rate", "nav", "cap_rate", methods, parameters, rerun, price)]
    key = next((k for k in CASH_FLOW_METHODS if k in methods), None)
    if key is None:
        return []
    if "revenue_growth" in parameters:
        growth = _solved("growth", "Revenue growth in the first year", key, "revenue_growth", methods, parameters,
                         rerun, price)
    else:
        growth = _growth_of_plain_dcf(model, ticker, sector, financial_data, key, methods[key], price)
    margin = _margin(key, methods, parameters, rerun, financial_data, price)
    if growth.problem and margin.problem == growth.problem:  # the method itself gives no value: say it once
        return [growth]
    return [growth, margin]


def _solved(kind: str, label: str, key: str, name: str, methods: Mapping[str, Any], parameters: Mapping[str, Any],
            rerun: Callable[..., Dict[str, Any]], price: float, unit: str = "percent") -> Implied:
    """Solve a declared parameter of the model on one method."""
    used = methods.get(key) or {}
    base = to_float(used.get(name), to_float(used.get("growth_rate")) if kind == "growth" else None)
    low, high = _limits(parameters.get(name), GROWTH_RANGE)
    answer = Implied(kind, label, used.get("method") or key, base, method_value(used), price, low, high, unit=unit)
    if answer.base_value is None or base is None:
        answer.problem = _why_missing(used)
        return answer
    _describe(answer, solve(lambda x: method_value(rerun(key, **{name: x})), low, high, base, price))
    if kind == "growth":
        answer.base_average = _averages(used)
        if answer.needed is not None:
            answer.needed_average = _averages(rerun(key, **{name: answer.needed}))
    return answer


def _growth_of_plain_dcf(model: Any, ticker: str, sector: str, financial_data: Dict[str, Any], key: str,
                         used: Mapping[str, Any], price: float) -> Implied:
    """Models without a growth parameter (payments, asset managers, general model) take the rate directly."""
    base, (low, high) = to_float(used.get("growth_rate")), GROWTH_RANGE
    answer = Implied("growth", "Revenue growth in the first year", used.get("method") or key, base, method_value(used),
                     price, low, high)
    if answer.base_value is None or base is None:
        answer.problem = _why_missing(used)
        return answer

    run = _plain_dcf(model, ticker, sector, financial_data, used)
    _describe(answer, solve(lambda x: method_value(run(x)), low, high, base, price))
    answer.base_average = _averages(used)
    if answer.needed is not None:
        answer.needed_average = _averages(run(answer.needed))
    return answer


def _plain_dcf(model: Any, ticker: str, sector: str, financial_data: Dict[str, Any],
               used: Mapping[str, Any]) -> Callable[[float], Dict[str, Any]]:
    def run(rate: float) -> Dict[str, Any]:
        return model.discounted_cash_flow_valuation(
            ticker, financial_data, sector, discount_rate=used["discount_rate"], growth_rate=rate,
            terminal_growth=used["terminal_growth"], forecast_years=used["forecast_years"])
    return run


def _margin(key: str, methods: Mapping[str, Any], parameters: Mapping[str, Any], rerun: Callable[..., Dict[str, Any]],
            financial_data: Dict[str, Any], price: float) -> Implied:
    """
    The margin the price needs at our growth.

    Where the model takes an operating margin it is solved like growth. Otherwise the cash flows, and so the value of the
    business, are proportional to the free cash flow margin and the answer is exact.
    """
    used = methods[key]
    for name, result_key, label in (("target_operating_margin", "target_operating_margin", "Operating margin at the end"),
                                    ("normalized_margin", "normalized_margin", "Operating margin")):
        if name in parameters and used.get(result_key) is not None:
            return _solved("margin", label, key, name, methods, parameters, rerun, price)
    margin = to_float(used.get("fcf_margin"))
    if margin is None:
        revenue, flow = latest_revenue(financial_data), to_float(used.get("base_fcf"))
        margin = flow / revenue if flow is not None and revenue else None
    answer = Implied("margin", "Free cash flow margin", used.get("method") or key, margin, method_value(used), price,
                     0.0, MAX_CASH_MARGIN)
    business, equity = to_float(used.get("enterprise_value")), to_float(used.get("equity_value"))
    value = to_float(used.get("value_per_share"), to_float(used.get("implausible_value")))
    if margin is None or margin <= 0 or not business or business <= 0 or not equity or not value:
        answer.problem = _why_missing(used)
        return answer
    shares = equity / value
    needed = margin * (business + price * shares - equity) / business
    if 0 < needed <= MAX_CASH_MARGIN:
        answer.needed, answer.value = needed, price
    elif needed <= 0:
        answer.problem = "Cash and investments alone are worth more than the price."
    else:
        answer.problem = (f"The model does not reach the price: it would need a margin of {needed:.0%}, "
                          f"more than {MAX_CASH_MARGIN:.0%} of revenue.")
    return answer


# ---------------------------------------------------------------------------
# How long growth must last
# ---------------------------------------------------------------------------
def longer_growth(result: Mapping[str, Any]) -> Optional[Tuple[int, List[float]]]:
    """
    Value per share of a cash flow method when its first-year growth lasts longer: ``(years in the forecast, values)``.

    ``values[k]`` is the value with ``k`` more years at the first-year rate; the slowdown and the terminal value of the
    model follow after them. One more year multiplies every later cash flow by (1 + growth) and moves it one year away.
    Margins stay those of the last year at that pace. None when the method gives no positive cash flow or value.
    """
    flows = result.get("projections") or []
    rate = to_float(result.get("discount_rate"))
    business, equity = to_float(result.get("enterprise_value")), to_float(result.get("equity_value"))
    value = to_float(result.get("value_per_share"), to_float(result.get("implausible_value")))
    if len(flows) < 2 or rate is None or business is None or not equity or not value or not to_float(flows[0].get("growth")):
        return None
    growth = to_float(flows[0]["growth"])
    pace = 0
    while pace < len(flows) - 1 and abs(to_float(flows[pace].get("growth"), 9.0) - growth) < 1e-9:
        pace += 1
    flow, factor = to_float(flows[pace - 1].get("fcf")), to_float(flows[pace].get("discount_factor"))
    if flow is None or flow <= 0 or factor is None:
        return None
    counted = sum(to_float(f.get("present_value"), 0.0) for f in flows[:pace])
    later, step, shares = business - counted, (1 + growth) / (1 + rate), equity / value
    values, extra = [value], 0.0
    for k in range(1, max(MAX_YEARS - pace, 0) + 1):
        extra += flow * (1 + growth) * factor * step ** (k - 1)
        # Shareholders cannot lose more than the shares
        values.append(max((equity + extra + later * (step ** k - 1)) / shares, 0.0))
    return pace, values


def durations(factory: Any, model: Any, ticker: str, sector: str, subsector: Optional[str], financial_data: Dict[str, Any],
              base: Mapping[str, Any], rates: Mapping[str, Optional[float]]) -> List[Duration]:
    """
    How many years growth must last at our first-year rate and at each of ``rates`` (name: rate).

    Empty for companies that are not valued on revenue and cash flows. A rate near or below the long-run rate, outside
    the range of the model or equal to an earlier one is left out.
    """
    price, methods = to_float(base.get("current_price")), base.get("valuation_methods") or {}
    key = next((k for k in CASH_FLOW_METHODS if k in methods), None)
    if (not price or price <= 0 or key is None or "ffo_multiple" in methods or "regulated_asset_base" in methods
            or (subsector in ROE_SUBSECTORS and "excess_return" in methods)):
        return []
    used, parameters = methods[key], model.get_parameters(subsector)
    ours = to_float(used.get("revenue_growth"), to_float(used.get("growth_rate")))
    terminal = to_float(used.get("terminal_growth"))
    if ours is None or terminal is None:
        return []
    if "revenue_growth" in parameters:
        low, high = _limits(parameters["revenue_growth"], GROWTH_RANGE)

        def run(rate: float) -> Dict[str, Any]:
            result = factory.get_company_valuation(ticker, sector=sector, subsector=subsector, methods=[key],
                                                   financial_data=financial_data, revenue_growth=rate) or {}
            return (result.get("valuation_methods") or {}).get(key) or {}
    else:
        (low, high), run = GROWTH_RANGE, _plain_dcf(model, ticker, sector, financial_data, used)
    out: List[Duration] = []
    for source, rate in {"Our model": ours, **rates}.items():
        if (rate is None or rate < terminal + MIN_ABOVE_TERMINAL or not low <= rate <= high
                or any(abs(rate - d.rate) < 0.0025 for d in out)):
            continue
        longer = longer_growth(used if source == "Our model" else run(rate))
        if longer:
            pace, values = longer
            needed = next((pace + k for k, v in enumerate(values) if v >= price * (1 - TOLERANCE)), None)
            out.append(Duration(source, rate, price, pace, values, needed))
    return out


# ---------------------------------------------------------------------------
# Growth of somebody else in our model
# ---------------------------------------------------------------------------
def value_with_growth(base: Mapping[str, Any], rates: Sequence[float]) -> Optional[Dict[str, Any]]:
    """
    The weighted fair value when revenue grows by ``rates`` in the first years and by our own rates afterwards.

    Margins, discount rate and the other methods stay. Cash flows are proportional to revenue, so every later flow and the
    terminal value move with the revenue level reached. None when no weighted method depends on revenue growth (banks,
    insurers, regulated utilities) or the cash flow method gives no value.
    """
    methods = base.get("valuation_methods") or {}
    weights = (base.get("valuation_summary") or {}).get("weights") or {}
    key = next((k for k in CASH_FLOW_METHODS if k in methods and weights.get(k)), None)
    fair = to_float(base.get("value_per_share"))
    if key is None or fair is None or not rates or "regulated_asset_base" in methods:
        return None
    used = methods[key]
    flows = used.get("projections") or []
    business, equity, value = (to_float(used.get(k)) for k in ("enterprise_value", "equity_value", "value_per_share"))
    if len(flows) <= len(rates) or not business or not equity or not value:
        return None
    level, new_business, counted = 1.0, 0.0, 0.0
    ours = [to_float(flow.get("growth")) for flow in flows[:len(rates)]]
    if None in ours:
        return None
    for flow, theirs, own in zip(flows, rates, ours):
        level *= (1 + theirs) / (1 + own)
        present = to_float(flow.get("present_value"), 0.0)
        new_business += present * level
        counted += present
    new_business += (business - counted) * level
    changed = value * (equity + new_business - business) / equity
    return {"value": fair + weights[key] * (changed - value), "ours": ours, "method": used.get("method") or key,
            "method_value": changed}


# ---------------------------------------------------------------------------
# The company's own record
# ---------------------------------------------------------------------------
def latest_revenue(financial_data: Mapping[str, Any]) -> Optional[float]:
    revenue = get_series((financial_data or {}).get("income_statement"), "revenue", ascending=True).dropna()
    return float(revenue.iloc[-1]) if len(revenue) else None


def past_growth(*sources: Optional[pd.Series]) -> Dict[int, Optional[float]]:
    """Yearly revenue growth over the last 3, 5 and 10 years, each from the first source that reaches back so far."""
    out: Dict[int, Optional[float]] = {years: None for years in PAST_YEARS}
    for series in sources:
        if series is None or len(series) < 2:
            continue
        values = pd.Series(series.to_numpy(float), index=pd.to_datetime(series.index)).dropna().sort_index()
        values = values[values > 0]
        if len(values) < 2:
            continue
        for years in PAST_YEARS:
            distance = np.abs((values.index[-1] - values.index).days.to_numpy() - years * 365.25)
            i = int(distance.argmin())
            if out[years] is None and distance[i] <= TOLERANCE_DAYS:
                out[years] = float((values.iloc[-1] / values.iloc[i]) ** (1 / years) - 1)
    return out
