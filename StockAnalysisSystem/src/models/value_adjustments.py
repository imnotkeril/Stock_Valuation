"""
Value adjustments as a what-if (SPEC F49): claims and assets outside the models, and the control premium.

Nothing here feeds the fair value, the label or the rating.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import pandas as pd

from StockAnalysisSystem.src.utils.financial_data import to_float
from StockAnalysisSystem.src.valuation.capital import MARGINAL_TAX_RATE

ITEM, EFFECT, AMOUNT, PROBABILITY, TAX = "Item", "Effect", "Amount ($M)", "Probability (%)", "Tax effect"
REDUCES, ADDS = "Reduces value", "Adds value"

#: Claim from SEC filings -> (starting probability in %, payment lowers taxable income). The probabilities are a judgement.
CLAIM_DEFAULTS: Dict[str, tuple] = {
    "Pension and retiree benefit deficit": (100.0, True),
    "Site clean-up and dismantling": (100.0, True),
    "Legal claims, booked": (100.0, True),
    "Legal claims, possible but not booked": (50.0, True),
    "Disputed taxes": (50.0, False),
}
CLEAN_UP = "Site clean-up and dismantling"


def starting_items(claims: Mapping[str, float], sector: Optional[str] = None) -> pd.DataFrame:
    """Editable list filled with the claims found; utilities recover clean-up from customers, so it starts at 0 %."""
    rows = []
    for name, amount in claims.items():
        probability, tax = CLAIM_DEFAULTS[name]
        rows.append({ITEM: name, EFFECT: REDUCES, AMOUNT: round(amount / 1e6, 1),
                     PROBABILITY: 0.0 if name == CLEAN_UP and sector == "Utilities" else probability, TAX: tax})
    table = pd.DataFrame(rows, columns=[ITEM, EFFECT, AMOUNT, PROBABILITY, TAX])
    return table.astype({ITEM: object, EFFECT: object, AMOUNT: float, PROBABILITY: float, TAX: bool})


def adjust_value(fair_value: float, shares: float, items: pd.DataFrame,
                 tax_rate: float = MARGINAL_TAX_RATE) -> Dict[str, Any]:
    """
    Fair value per share after the listed items.

    Rows without an amount are skipped; an empty probability counts as 100 %, an empty effect as a reduction.
    ``value`` is not below zero; ``exceeds`` tells that the claims are larger than the fair value.
    """
    rows = []
    for row in items.to_dict("records"):
        amount, probability = to_float(row.get(AMOUNT)), to_float(row.get(PROBABILITY))
        if not amount or amount < 0:
            continue
        share = 1.0 if probability is None else min(max(probability, 0.0), 100.0) / 100
        after_tax = 1 - tax_rate if row.get(TAX) is True else 1.0
        sign = 1 if row.get(EFFECT) == ADDS else -1
        name = row.get(ITEM)
        rows.append({"item": name if isinstance(name, str) and name.strip() else "Unnamed item",
                     "per_share": sign * amount * 1e6 * share * after_tax / shares})
    total = sum(row["per_share"] for row in rows)
    return {"rows": rows, "total": total, "value": max(fair_value + total, 0.0), "exceeds": fair_value + total < 0}


def covered_premium(value: float, price: float) -> float:
    """Highest premium over the market price at which a buyer still pays no more than ``value`` (negative: none)."""
    return value / price - 1
