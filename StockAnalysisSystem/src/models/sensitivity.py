"""
Sensitivity of a fair value to its assumptions, and break-even points (SPEC AC27.7).

* :func:`analyse` - one assumption at a time is moved down and up; the rows sorted by effect
  make a tornado chart. For the strongest assumptions it also finds the value at which the
  model gives exactly the market price ("what the price needs").
* :func:`operating_break_even` - how far revenue can fall before operating income reaches zero
  or no longer covers interest.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Mapping, Optional

import pandas as pd

from StockAnalysisSystem.src.utils.financial_data import to_float

#: Moves used for the tornado: percentage assumptions by one point, all others by a tenth
PERCENT_STEP = 0.01
RELATIVE_STEP = 0.10
#: Effects below this share of the fair value are not shown
MIN_EFFECT = 0.001
#: The market-implied value is searched for this many assumptions with the largest effect
SOLVED = 3
#: Accepted distance of the found point from the price; a larger one means the model jumps there
SOLVE_TOLERANCE = 0.01

ValueOf = Callable[[Dict[str, Any]], Optional[float]]


def _moved(spec: Mapping[str, Any], base: float, sign: int) -> float:
    kind = spec.get("kind", "number")
    if kind == "percent":
        value = base + sign * PERCENT_STEP
    elif kind == "int":
        value = base + sign * max(1, round(abs(base) * RELATIVE_STEP))
    else:
        value = base * (1 + sign * RELATIVE_STEP)
    low, high = to_float(spec.get("min"), -math.inf), to_float(spec.get("max"), math.inf)
    return min(max(value, low), high)


def market_implied(value_of: ValueOf, name: str, spec: Mapping[str, Any], base: float, base_value: float,
                   price: float) -> Optional[float]:
    """The assumption at which the model value equals ``price``; None when its range does not reach it."""
    for end in (to_float(spec.get("min")), to_float(spec.get("max"))):
        reached = value_of({name: end}) if end is not None and end != base else None
        if reached is None or (reached - price) * (base_value - price) > 0:
            continue
        near, far = base, end
        for _ in range(12):
            middle = (near + far) / 2
            value = value_of({name: middle})
            if value is None:
                return None
            if (value - price) * (base_value - price) > 0:
                near = middle
            else:
                far = middle
            if abs(value / price - 1) <= SOLVE_TOLERANCE / 4:
                return middle
        value = value_of({name: far})
        return far if value is not None and abs(value / price - 1) <= SOLVE_TOLERANCE else None
    return None


def analyse(value_of: ValueOf, parameters: Mapping[str, Mapping[str, Any]], used: Mapping[str, Any],
            base_value: float, price: Optional[float] = None) -> pd.DataFrame:
    """
    Move every assumption the model used, one at a time.

    Args:
        value_of: Fair value per share for ``{assumption: value}`` with all others unchanged.
        parameters: Specs of the model (``label``, ``kind``, ``min``, ``max``).
        used: Values the model used in the base run; assumptions without one are skipped.
        base_value: Fair value of the base run.
        price: Market price; enables the ``needed`` column.

    Returns:
        Rows sorted by effect: ``name``, ``label``, ``kind``, ``base``, ``low``, ``high`` (moved
        assumption), ``value_low``, ``value_high`` (fair value there), ``effect``, ``needed``.
    """
    rows = []
    for name, spec in parameters.items():
        base = to_float(used.get(name))
        if base is None:
            continue
        low, high = _moved(spec, base, -1), _moved(spec, base, 1)
        value_low = value_of({name: low}) if low != base else base_value
        value_high = value_of({name: high}) if high != base else base_value
        if value_low is None or value_high is None:
            continue
        effect = max(value_low, value_high, base_value) - min(value_low, value_high, base_value)
        if effect >= MIN_EFFECT * abs(base_value):
            rows.append({"name": name, "label": spec.get("label", name), "kind": spec.get("kind", "number"),
                         "base": base, "low": low, "high": high, "value_low": value_low, "value_high": value_high,
                         "effect": effect, "needed": None})
    rows.sort(key=lambda r: -r["effect"])
    if price and price > 0:
        for row in [r for r in rows if r["kind"] != "int"][:SOLVED]:
            row["needed"] = market_implied(value_of, row["name"], parameters[row["name"]], row["base"], base_value,
                                           price)
    return pd.DataFrame(rows, columns=["name", "label", "kind", "base", "low", "high", "value_low", "value_high",
                                       "effect", "needed"])


def format_assumption(value: Any, kind: str) -> str:
    number = to_float(value)
    if number is None:
        return ""
    return {"percent": f"{number * 100:.1f}%", "currency": f"${number:,.2f}", "int": f"{number:.0f}"}.get(
        kind, f"{number:,.2f}")


def display_table(table: pd.DataFrame) -> pd.DataFrame:
    """The analysis as text for the page and the report."""
    solved = table["needed"].notna().any()
    out = pd.DataFrame({
        "Assumption": table["label"],
        "Used": [format_assumption(v, k) for v, k in zip(table["base"], table["kind"])],
        "Moved to": [f"{format_assumption(a, k)} / {format_assumption(b, k)}"
                     for a, b, k in zip(table["low"], table["high"], table["kind"])],
        "Fair value": [f"${a:,.2f} / ${b:,.2f}" for a, b in zip(table["value_low"], table["value_high"])],
    })
    if solved:
        out["Needed for the market price"] = [format_assumption(v, k) for v, k in zip(table["needed"], table["kind"])]
    return out


def operating_break_even(revenue: Optional[float], operating_income: Optional[float], contribution_margin: float,
                         interest: float = 0.0) -> Optional[Dict[str, Optional[float]]]:
    """
    Break-even with operating costs outside the contribution margin treated as fixed.

    Returns ``revenue`` (break-even level), ``fall`` (change of revenue that brings operating income to
    zero; positive when the company makes a loss and must grow), ``interest_fall`` (the same for
    operating income equal to interest) and ``leverage`` (change of operating income in % for a 1%
    change of revenue, None for a loss).
    """
    if not revenue or revenue <= 0 or operating_income is None or contribution_margin <= 0:
        return None
    fall = -operating_income / (revenue * contribution_margin)
    return {
        "revenue": revenue * (1 + fall),
        "fall": fall,
        "interest_fall": -(operating_income - interest) / (revenue * contribution_margin) if interest > 0 else None,
        "leverage": contribution_margin * revenue / operating_income if operating_income > 0 else None,
    }
