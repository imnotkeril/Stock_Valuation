"""
Bear, base and bull case of the cash flow method (SPEC F63).

The base case is our own model with nothing changed, so its value is the value the page shows. The other two start from the
lower and upper quarter of the company's own fiscal years; every figure can be changed by hand. Growth, rate and long-run
growth go back into the same model. Where the model has no operating margin or capital expenditure of its own, each
percentage point of them changes the cash flow of every forecast year by that share of revenue (margin after tax).

Banks and insurers use the excess return method (return on equity, growth, payout, cost of equity); regulated utilities the
method of regulated assets. Nothing here feeds the fair value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.models.implied import CASH_FLOW_METHODS, ROE_SUBSECTORS, latest_revenue, method_value
from StockAnalysisSystem.src.models.returns_on_capital import fiscal_years
from StockAnalysisSystem.src.models.trailing import Figures
from StockAnalysisSystem.src.utils.financial_data import get_series, to_float
from StockAnalysisSystem.src.valuation.capital import effective_tax_rate

BEAR, BASE, BULL = "Bear", "Base", "Bull"
CASES = (BEAR, BASE, BULL)
YEARS = 10
#: Fewer fiscal years than this give no quarters
MIN_YEARS = 5
#: Yahoo and SEC can name the end of one fiscal year by different days
SAME_YEAR_DAYS = 15
HISTORY_COLUMNS = ["growth", "margin", "capex", "roe", "payout", "equity_growth"]
#: Operating margin the model works with, when it has one of its own
MARGIN_PARAMETERS = ("target_operating_margin", "normalized_margin")

Case = Dict[str, float]


@dataclass(frozen=True)
class Past:
    """The company's own fiscal years."""

    low: float
    lower: float
    middle: float
    upper: float
    high: float
    years: int


@dataclass(frozen=True)
class Assumption:
    """One row. ``better`` is 1 when more is better for shareholders, -1 when less is, 0 when it depends or there is no past."""

    key: str
    name: str
    base: float
    better: int
    past: Optional[Past] = None
    note: str = ""

    def start(self, case: str) -> float:
        """Quarter of the own past; never on the better side of the base for the bear case or on the worse one for the bull."""
        if case == BASE or not self.better or self.past is None:
            return self.base
        quarter = self.past.lower if (case == BEAR) == (self.better > 0) else self.past.upper
        return min(quarter, self.base) if (case == BEAR) == (self.better > 0) else max(quarter, self.base)

    def outside(self, value: float) -> bool:
        """Never seen in the company's own years (to the hundredth of a percent the page shows)."""
        return self.past is not None and not self.past.low - 5e-5 <= value <= self.past.high + 5e-5


@dataclass
class Scenarios:
    """Rows of the table and the function that values a case. ``problem`` says why there is none."""

    method: str = ""
    price: Optional[float] = None
    fair_value: Optional[float] = None
    assumptions: List[Assumption] = field(default_factory=list)
    problem: str = ""
    _run: Callable[[Case], Optional[float]] = lambda case: None

    def start(self, case: str) -> Case:
        return {a.key: a.start(case) for a in self.assumptions}

    def value(self, case: Mapping[str, float]) -> Optional[float]:
        """Value per share; 0 when debt exceeds the value of the business, None when the model has no answer."""
        return self._run({a.key: to_float(case.get(a.key), a.base) for a in self.assumptions})


# ---------------------------------------------------------------------------
# The company's own years
# ---------------------------------------------------------------------------
def _share(top: Optional[float], bottom: Optional[float]) -> Optional[float]:
    return top / bottom if top is not None and bottom is not None and bottom > 0 else None


def _common_equity(y: Optional[rf.Year]) -> Optional[float]:
    equity = y("total_equity") if y else None
    return None if equity is None else equity - (y("preferred_stock") or 0.0)


def _figures_of_year(y: rf.Year) -> Dict[str, Optional[float]]:
    before, revenue = y.before(), y("revenue")
    earned = y("net_income_common")
    earned = y("net_income") if earned is None else earned
    equity, equity_before = _common_equity(y), _common_equity(before)
    growth = _share(revenue, before("revenue") if before else None)
    equity_growth = _share(equity, equity_before)
    average = None if equity is None or equity_before is None else (equity + equity_before) / 2
    spent, paid = y("capital_expenditure"), y("dividends_paid")
    return {"growth": None if growth is None else growth - 1, "margin": _share(rf._ebit(y), revenue),
            "capex": _share(None if spent is None else abs(spent), revenue), "roe": _share(earned, average),
            "payout": _share(None if paid is None else abs(paid), earned),
            "equity_growth": None if equity_growth is None else equity_growth - 1}


def own_years(figures: Figures, count: int = YEARS) -> pd.DataFrame:
    """One row per fiscal year, oldest first; each figure from the filings, else from the annual statements."""
    rows: Dict[pd.Timestamp, Dict[str, Optional[float]]] = {}
    for end, sources in fiscal_years(figures):
        found = [_figures_of_year(y) for y in sources]
        row = {key: next((f[key] for f in found if f[key] is not None), None) for key in HISTORY_COLUMNS}
        if any(value is not None for value in row.values()):
            rows[end] = row
        if len(rows) == count:
            break
    return pd.DataFrame.from_dict(rows, orient="index", columns=HISTORY_COLUMNS).astype(float).sort_index()


def past_of(values: Optional[Sequence[float]]) -> Optional[Past]:
    """Least, quarters, middle and most; None with fewer than :data:`MIN_YEARS` years."""
    series = pd.Series(list(values) if values is not None else [], dtype=float).dropna()
    if len(series) < MIN_YEARS:
        return None
    low, lower, middle, upper, high = (float(series.quantile(q)) for q in (0.0, 0.25, 0.5, 0.75, 1.0))
    return Past(low, lower, middle, upper, high, len(series))


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------
def build(factory: Any, model: Any, ticker: str, sector: str, subsector: Optional[str], financial_data: Dict[str, Any],
          base: Mapping[str, Any], years: pd.DataFrame, rates: Optional[Sequence[float]] = None) -> Scenarios:
    """
    Args:
        base: The valuation the page shows.
        years: :func:`own_years`.
        rates: Cost of capital (of equity for banks, insurers and utilities) at the Treasury yields of earlier years.
    """
    methods = base.get("valuation_methods") or {}
    out = Scenarios(price=to_float(base.get("current_price")), fair_value=to_float(base.get("value_per_share")))
    parameters = model.get_parameters(subsector)
    if subsector in ROE_SUBSECTORS and "excess_return" in methods:
        key, build_rows = "excess_return", _equity_rows
    elif "regulated_asset_base" in methods:
        key, build_rows = "regulated_asset_base", _utility_rows
    else:
        key, build_rows = next((k for k in CASH_FLOW_METHODS if k in methods), ""), _cash_flow_rows
    used = methods.get(key) or {}
    out.method = str(used.get("method") or key)
    own = method_value(used)
    if own is None:
        out.problem = str(used.get("error") or used.get("note") or "No cash flow method of the sector model gives a value for this company.")
        return out

    def rerun(overrides: Case) -> Mapping[str, Any]:
        if not overrides:
            return used
        if key != "excess_return" and "revenue_growth" not in parameters:  # payments, asset managers, general model
            return model.discounted_cash_flow_valuation(
                ticker, financial_data, sector, discount_rate=overrides.get("discount_rate", used["discount_rate"]),
                growth_rate=overrides.get("revenue_growth", used["growth_rate"]),
                terminal_growth=overrides.get("terminal_growth", used["terminal_growth"]), forecast_years=used["forecast_years"])
        result = factory.get_company_valuation(ticker, sector=sector, subsector=subsector, methods=[key],
                                               financial_data=financial_data, **overrides) or {}
        return (result.get("valuation_methods") or {}).get(key) or {}

    rows, added = build_rows(used, parameters, base, financial_data, years, past_of(rates))
    if not rows:
        out.problem = "The method does not say which assumptions it used."
        return out
    equity = to_float(used.get("equity_value"))
    shares = equity / own if equity and own else to_float((financial_data.get("market_data") or {}).get("shares_outstanding"))
    defaults = {row.key: row.base for row in rows}

    def run(case: Case) -> Optional[float]:
        changed = {k: v for k, v in case.items() if abs(v - defaults[k]) > 1e-12}
        extra = {k: changed.pop(k) - defaults[k] for k in added if k in changed}
        rate, terminal = (case.get(k) for k in ("discount_rate", "terminal_growth"))
        rate = case.get("cost_of_equity") if rate is None else rate
        if rate is not None and terminal is not None and rate <= terminal:
            return None
        result = rerun(changed)
        value = method_value(result)
        if not extra or value is None:
            return value
        more = _added_value(result, sum(extra[k] * added[k] for k in extra), financial_data)
        found = to_float(result.get("equity_value"))
        return None if more is None or found is None or not shares else max((found + more) / shares, 0.0)

    out.assumptions, out._run = rows, run
    return out


def _added_value(result: Mapping[str, Any], share: float, financial_data: Mapping[str, Any]) -> Optional[float]:
    """Present value of ``share`` of the revenue of every forecast year and of all years after them."""
    flows = result.get("projections") or []
    revenue = to_float(result.get("base_revenue"), latest_revenue(financial_data))
    rate, terminal = to_float(result.get("discount_rate")), to_float(result.get("terminal_growth"))
    later = to_float(result.get("pv_terminal"), to_float(result.get("present_value_terminal")))
    worth = to_float(result.get("terminal_value"))
    if not flows or not revenue or rate is None or terminal is None or later is None or not worth:
        return None
    total = 0.0
    for flow in flows:
        revenue *= 1 + to_float(flow.get("growth"), 0.0)
        total += revenue * share * to_float(flow.get("discount_factor"), 0.0)
    return total + revenue * share * (1 + terminal) / (rate - terminal) * later / worth


def _mean_ratio(financial_data: Mapping[str, Any], top: Tuple[str, str], window: int, own: Optional[pd.Series] = None) -> Optional[float]:
    """
    Average share of revenue over the last ``window`` fiscal years the model read. Taken from ``own`` (the years the quarters
    come from) when it reaches as far, so that a step from one to the other is not a difference between two sources.
    """
    revenue = get_series((financial_data or {}).get("income_statement"), "revenue")
    values = get_series((financial_data or {}).get(top[0]), top[1])
    share = ((values if top[1] == "operating_income" else values.abs()) / revenue.where(revenue > 0)).dropna()
    share = share.sort_index(ascending=False).head(max(window, 1))
    last = own.dropna().tail(len(share)) if own is not None else pd.Series(dtype=float)
    if len(share) and len(last) == len(share) and abs((last.index[-1] - pd.Timestamp(share.index[0])).days) <= SAME_YEAR_DAYS:
        return float(last.mean())
    return float(share.mean()) if len(share) else None


def _cash_flow_rows(used: Mapping[str, Any], parameters: Mapping[str, Any], base: Mapping[str, Any], financial_data: Mapping[str, Any],
                    years: pd.DataFrame, rates: Optional[Past]) -> Tuple[List[Assumption], Dict[str, float]]:
    growth = to_float(used.get("revenue_growth"), to_float(used.get("growth_rate")))
    rate, terminal = to_float(used.get("discount_rate")), to_float(used.get("terminal_growth"))
    if None in (growth, rate, terminal):
        return [], {}
    window = int(to_float(used.get("margin_years"), 1))
    told = "" if window == 1 else f"average of the last {window} years, as in our model"
    rows, added = [Assumption("revenue_growth", "Revenue growth in the first year", growth, 1, past_of(years["growth"]),
                              "slows down evenly to the growth after the forecast")], {}
    name = next((n for n in MARGIN_PARAMETERS if n in parameters and to_float(used.get(n)) is not None), None)
    if name:
        rows.append(Assumption(name, "Operating margin", to_float(used[name]), 1, past_of(years["margin"]),
                               "reached at the end of the forecast" if name == MARGIN_PARAMETERS[0] else "average of all years, as in our model"))
    elif (margin := _mean_ratio(financial_data, ("income_statement", "operating_income"), window, years["margin"])) is not None:
        rows.append(Assumption("margin", "Operating margin", margin, 1, past_of(years["margin"]), told))
        added["margin"] = 1 - effective_tax_rate((financial_data or {}).get("income_statement"))
    # the model of cyclical industries takes the spending to be equal to depreciation
    spending = ("income_statement", "depreciation") if used.get("price_swing") is not None else ("cash_flow", "capital_expenditure")
    if name != MARGIN_PARAMETERS[0] and (capex := _mean_ratio(
            financial_data, spending, window, None if spending[1] == "depreciation" else years["capex"])) is not None:
        rows.append(Assumption("capex", "Capital expenditure to revenue", capex, -1, past_of(years["capex"]),
                               "equal to depreciation in our model" if spending[1] == "depreciation" else told))
        added["capex"] = -1.0
    rows.append(Assumption("discount_rate", "Cost of capital (WACC)", rate, -1, rates,
                           "past: today's company at the Treasury yields of earlier year ends"))
    rows.append(Assumption("terminal_growth", "Growth after the forecast", terminal, 0))
    return rows, added


def _equity_rows(used: Mapping[str, Any], parameters: Mapping[str, Any], base: Mapping[str, Any], financial_data: Mapping[str, Any],
                 years: pd.DataFrame, rates: Optional[Past]) -> Tuple[List[Assumption], Dict[str, float]]:
    values = [to_float(used.get(k)) for k in ("sustainable_roe", "terminal_growth", "payout_ratio", "cost_of_equity")]
    if None in values:
        return [], {}
    roe, growth, payout, cost = values
    return [Assumption("sustainable_roe", "Return on equity in the long run", roe, 1, past_of(years["roe"])),
            Assumption("terminal_growth", "Growth after the forecast", growth, 0, past_of(years["equity_growth"]),
                       "past: yearly growth of common equity"),
            Assumption("payout_ratio", "Share of profit paid as dividends", payout, 0, past_of(years["payout"])),
            Assumption("cost_of_equity", "Cost of equity", cost, -1, rates,
                       "past: today's company at the Treasury yields of earlier year ends")], {}


def _utility_rows(used: Mapping[str, Any], parameters: Mapping[str, Any], base: Mapping[str, Any], financial_data: Mapping[str, Any],
                  years: pd.DataFrame, rates: Optional[Past]) -> Tuple[List[Assumption], Dict[str, float]]:
    told = base.get("assumptions") or {}
    values = [to_float(used.get(k), to_float(told.get(k))) for k in ("allowed_roe", "rate_base_growth", "cost_of_equity", "terminal_growth")]
    if None in values:
        return [], {}
    roe, growth, cost, terminal = values
    return [Assumption("allowed_roe", "Return on equity the regulator allows", roe, 1, past_of(years["roe"]), "past: return the company earned"),
            Assumption("rate_base_growth", "Growth of the regulated assets", growth, 1, past_of(years["equity_growth"]),
                       "past: yearly growth of common equity"),
            Assumption("cost_of_equity", "Cost of equity", cost, -1, rates,
                       "past: today's company at the Treasury yields of earlier year ends"),
            Assumption("terminal_growth", "Growth after the forecast", terminal, 0)], {}


def weighted(values: Sequence[Optional[float]], chances: Sequence[Optional[float]]) -> Optional[float]:
    """Value by the user's own probabilities in percent; None unless all three are given and make 100."""
    if None in chances or None in values or abs(sum(chances) - 100) > 1e-6 or min(chances) < 0:
        return None
    return sum(v * c for v, c in zip(values, chances)) / 100
