"""
Earnings quality and productivity from annual statements (SPEC AC27.5-27.6).

* Beneish (1999) M-Score, eight variables:
  M = -4.84 + 0.920 DSRI + 0.528 GMI + 0.404 AQI + 0.892 SGI + 0.115 DEPI - 0.172 SGAI + 4.679 TATA - 0.327 LVGI;
  above -1.78 the figures resemble those of known manipulators. It is a screen with many false alarms, above all
  for fast growers and companies after a large acquisition.
* Piotroski (2000) F-Score: nine yes/no checks of profitability, funding and efficiency.
* Accruals: (net income - operating cash flow) / average assets. High accruals tend to reverse.
* Productivity: revenue and profit per employee, asset turnover.

A missing input gives a missing result. None of these models applies to banks and insurers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from StockAnalysisSystem.src.models.ratio_analysis import average_value, period_value
from StockAnalysisSystem.src.utils import financial_data as fd

BENEISH_THRESHOLD = -1.78
BENEISH_INTERCEPT = -4.84
#: Index -> (weight, what a value above 1 means)
BENEISH_WEIGHTS = {
    "DSRI": (0.920, "Receivables grew faster than sales"),
    "GMI": (0.528, "Gross margin fell"),
    "AQI": (0.404, "A larger share of assets is intangible or other"),
    "SGI": (0.892, "Sales growth"),
    "DEPI": (0.115, "Assets are depreciated more slowly"),
    "SGAI": (-0.172, "Overhead grew faster than sales"),
    "LVGI": (-0.327, "Debt grew relative to assets"),
    "TATA": (4.679, "Profit not backed by cash, relative to assets"),
}
#: Small weights: neutral (1.0) when the company does not report the line
OPTIONAL_INDICES = ("DEPI", "SGAI")
SHARE_TOLERANCE = 1.001


def _ratio(numerator: Optional[float], denominator: Optional[float]) -> Optional[float]:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator


def _change(now: Optional[float], before: Optional[float]) -> Optional[float]:
    """Index of this year to last year; both must be positive."""
    return now / before if now is not None and before is not None and now > 0 and before > 0 else None


def _reader(financial_data: Dict[str, Any]):
    """``get(item, year)`` over the three statements; year 1 = the year before."""
    sources = {key: (financial_data or {}).get(key) for key in ("income_statement", "balance_sheet", "cash_flow")}

    def get(statement: str, item: str, year: int = 0) -> Optional[float]:
        return period_value(sources[statement], item, year)

    return get


def _gross_profit(get, year: int) -> Optional[float]:
    reported = get("income_statement", "gross_profit", year)
    revenue, cost = get("income_statement", "revenue", year), get("income_statement", "cost_of_revenue", year)
    return reported if reported is not None else (revenue - cost if None not in (revenue, cost) else None)


def beneish_m_score(financial_data: Dict[str, Any]) -> Dict[str, Any]:
    """``{score, flagged, components, assumed, missing}``; ``score`` is None when a main index is missing."""
    get = _reader(financial_data)

    def by_year(build) -> List[Optional[float]]:
        return [build(0), build(1)]

    def receivables(y):
        return _ratio(get("balance_sheet", "receivables", y), get("income_statement", "revenue", y))

    def margin(y):
        return _ratio(_gross_profit(get, y), get("income_statement", "revenue", y))

    def soft_assets(y):
        current, plant = get("balance_sheet", "current_assets", y), get("balance_sheet", "net_ppe", y)
        hard = _ratio(None if None in (current, plant) else current + plant, get("balance_sheet", "total_assets", y))
        return None if hard is None else 1 - hard

    def depreciation_rate(y):
        charge = get("income_statement", "depreciation", y) or get("cash_flow", "cash_flow_depreciation", y)
        plant = get("balance_sheet", "net_ppe", y)
        return _ratio(charge, None if None in (charge, plant) else charge + plant)

    def overhead(y):
        return _ratio(get("income_statement", "sga_expense", y), get("income_statement", "revenue", y))

    def leverage(y):
        current = get("balance_sheet", "current_liabilities", y)
        return _ratio(None if current is None else current + (get("balance_sheet", "long_term_debt", y) or 0.0),
                      get("balance_sheet", "total_assets", y))

    margins, rates = by_year(margin), by_year(depreciation_rate)
    income, cash = get("income_statement", "net_income"), get("cash_flow", "operating_cash_flow")
    components = {
        "DSRI": _change(*by_year(receivables)),
        "GMI": _change(margins[1], margins[0]),
        "AQI": _change(*by_year(soft_assets)),
        "SGI": _change(*by_year(lambda y: get("income_statement", "revenue", y))),
        "DEPI": _change(rates[1], rates[0]),
        "SGAI": _change(*by_year(overhead)),
        "LVGI": _change(*by_year(leverage)),
        "TATA": _ratio(None if None in (income, cash) else income - cash, get("balance_sheet", "total_assets")),
    }
    assumed = [name for name in OPTIONAL_INDICES if components[name] is None]
    missing = [name for name, value in components.items() if value is None and name not in OPTIONAL_INDICES]
    result = {"score": None, "flagged": None, "components": components, "assumed": assumed, "missing": missing,
              "threshold": BENEISH_THRESHOLD}
    if not missing:
        score = BENEISH_INTERCEPT + sum(weight * (1.0 if components[name] is None else components[name])
                                        for name, (weight, _) in BENEISH_WEIGHTS.items())
        result.update(score=score, flagged=score > BENEISH_THRESHOLD)
    return result


def piotroski_f_score(financial_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    ``{score, known, checks}``: each check has ``group``, ``name``, ``passed`` (None = no data), ``now`` and
    ``before``. The score counts passed checks and is None unless all nine can be computed.
    """
    get = _reader(financial_data)

    def pair(build) -> List[Optional[float]]:
        return [build(0), build(1)]

    def assets(y):
        return get("balance_sheet", "total_assets", y)

    def debt(y):
        long_term = get("balance_sheet", "long_term_debt", y)
        total = get("balance_sheet", "total_debt", y)
        return _ratio(long_term if long_term is not None else total, assets(y))

    def shares(y):
        diluted = pair(lambda k: get("income_statement", "diluted_shares", k))
        source = diluted if None not in diluted else pair(lambda k: get("balance_sheet", "shares_outstanding", k))
        return source[y]

    income = get("income_statement", "net_income")
    cash = get("cash_flow", "operating_cash_flow")
    roa = pair(lambda y: _ratio(get("income_statement", "net_income", y), assets(y)))
    cash_roa = _ratio(cash, assets(0))
    leverage, count = pair(debt), pair(shares)
    liquidity = pair(lambda y: _ratio(get("balance_sheet", "current_assets", y),
                                      get("balance_sheet", "current_liabilities", y)))
    margin = pair(lambda y: _ratio(_gross_profit(get, y), get("income_statement", "revenue", y)))
    turnover = pair(lambda y: _ratio(get("income_statement", "revenue", y), assets(y)))

    def check(group, name, now, before, passed):
        known = now is not None and before is not None
        return {"group": group, "name": name, "now": now, "before": before,
                "passed": bool(passed(now, before)) if known else None}

    def higher(now, before):
        return now > before

    checks = [
        check("Profitability", "Net income is positive", income, 0.0, higher),
        check("Profitability", "Operating cash flow is positive", cash, 0.0, higher),
        check("Profitability", "Return on assets improved", *roa, higher),
        check("Profitability", "Cash flow exceeds net income", cash_roa, roa[0], higher),
        check("Funding", "Debt relative to assets did not rise", *leverage, lambda now, before: now <= before),
        check("Funding", "Current ratio improved", *liquidity, higher),
        check("Funding", "No new shares were issued", *count, lambda now, before: now <= before * SHARE_TOLERANCE),
        check("Efficiency", "Gross margin improved", *margin, higher),
        check("Efficiency", "Asset turnover improved", *turnover, higher),
    ]
    known = [c for c in checks if c["passed"] is not None]
    return {"score": sum(c["passed"] for c in known) if len(known) == len(checks) else None,
            "passed": sum(c["passed"] for c in known), "known": len(known), "checks": checks}


def accruals_ratio(financial_data: Dict[str, Any]) -> Optional[float]:
    """(Net income - operating cash flow) / average assets; negative means profit is more than covered by cash."""
    get = _reader(financial_data)
    income, cash = get("income_statement", "net_income"), get("cash_flow", "operating_cash_flow")
    assets = average_value((financial_data or {}).get("balance_sheet"), "total_assets")
    return _ratio(None if None in (income, cash) else income - cash, assets)


def productivity(financial_data: Dict[str, Any], employees: Optional[float]) -> Dict[str, Optional[float]]:
    """Latest-year output per employee (the headcount is the current one) and per dollar of assets."""
    get = _reader(financial_data)
    balance = (financial_data or {}).get("balance_sheet")
    revenue = get("income_statement", "revenue")
    staff = fd.to_float(employees)
    return {
        "revenue_per_employee": _ratio(revenue, staff),
        "income_per_employee": _ratio(get("income_statement", "net_income"), staff),
        "asset_turnover": _ratio(revenue, average_value(balance, "total_assets")),
        "fixed_asset_turnover": _ratio(revenue, average_value(balance, "net_ppe")),
        "employees": staff,
    }


def turnover_history(financial_data: Dict[str, Any]) -> Dict[str, pd.Series]:
    """Asset and fixed-asset turnover per year (year-end balances), oldest first."""
    data = financial_data or {}
    revenue = fd.get_series(data.get("income_statement"), "revenue", ascending=True)
    history = {}
    for name, item in (("Revenue / assets", "total_assets"), ("Revenue / fixed assets", "net_ppe")):
        base = fd.get_series(data.get("balance_sheet"), item, ascending=True)
        both = pd.concat([revenue, base], axis=1, join="inner").dropna()
        both = both[both.iloc[:, 1] > 0] if not both.empty else both
        if not both.empty:
            history[name] = both.iloc[:, 0] / both.iloc[:, 1]
    return history
