"""
How far the fair value was from later prices in the historical test (SPEC F37).

Test of 2026-12-23: 24 dates from 2015 to 2026, the 50 largest companies of each sector, SEC data as filed.
The number is the median distance to the price 12 months later, as a factor: 0.55 means that half of the values were
within 1.55 times of that price, up or down, and half were further away. For comparison, "the price stays as it is"
missed by 0.21. Only companies still listed today were tested.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional

from StockAnalysisSystem.src.config import normalize_sector
from StockAnalysisSystem.src.utils.financial_data import to_float

TYPICAL_MISS: Dict[str, float] = {
    "Communication Services": 0.88, "Consumer Discretionary": 0.64, "Consumer Staples": 0.49, "Energy": 0.78,
    "Financials": 0.43, "Healthcare": 0.56, "Industrials": 0.74, "Materials": 0.65, "Real Estate": 0.35,
    "Technology": 0.53, "Utilities": 0.40,
}
ALL_SECTORS_MISS = 0.55
PRICE_STAYS_MISS = 0.21
#: Highest weighted method value to the lowest: up to the first bound the methods agree, from the second they argue.
#: Rounded thirds of the test sample.
AGREE_UP_TO, ARGUE_FROM = 1.6, 3.0
#: Past miss when methods agree, differ, argue. Only sectors where agreement went with a smaller miss both before and
#: from 2020; elsewhere it did not, or fewer than 100 values with agreeing methods were tested.
AGREEMENT_MISS: Dict[str, Dict[str, float]] = {
    "Consumer Discretionary": {"agree": 0.48, "differ": 0.63, "argue": 1.24},
    "Consumer Staples": {"agree": 0.44, "differ": 0.52, "argue": 0.59},
    "Financials": {"agree": 0.33, "differ": 0.47, "argue": 0.95},
    "Real Estate": {"agree": 0.31, "differ": 0.30, "argue": 0.44},
    "Technology": {"agree": 0.45, "differ": 0.45, "argue": 0.87},
    "Utilities": {"agree": 0.30, "differ": 0.49, "argue": 0.61},
}
ONE_METHOD_MISS = 1.07
AGREEMENT_LABELS = {"agree": "Methods roughly agree", "differ": "Methods differ", "argue": "Methods argue",
                    "one": "Only one method"}
_BADGE_COLORS = {"agree": "green", "differ": "orange", "argue": "red", "one": "red"}
HORIZON_NOTE = "The label compares price and model value: a guide for 3-5 years, not a one-year forecast."


def typical_range(fair_value: Any, sector: Optional[str]) -> Optional[Dict[str, float]]:
    """``{miss, low, high}`` around a positive fair value, else None."""
    fair = to_float(fair_value)
    if fair is None or fair <= 0:
        return None
    miss = TYPICAL_MISS.get(normalize_sector(sector), ALL_SECTORS_MISS)
    return {"miss": miss, "low": fair / (1 + miss), "high": fair * (1 + miss)}


def gap_is_small(fair_value: Any, price: Any, sector: Optional[str]) -> bool:
    """True when price and fair value are closer to each other than the values of this sector usually miss."""
    found, price = typical_range(fair_value, sector), to_float(price)
    return bool(found and price and price > 0
                and abs(math.log(to_float(fair_value) / price)) < math.log(1 + found["miss"]))


def weighted_values(valuation: Mapping[str, Any]) -> Dict[str, float]:
    """Positive value per share of every method that has a weight in the fair value, by the name of the method."""
    weights = (valuation.get("valuation_summary") or {}).get("weights") or {}
    methods = valuation.get("valuation_methods") or {}
    return {str(methods[key].get("method") or key): value for key in weights if key in methods
            and (value := to_float(methods[key].get("value_per_share"))) is not None and value > 0}


def method_agreement(valuation: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """
    How far apart the weighted methods of a valuation result are; it never changes the fair value.

    ``{level, label, ratio, color, note}``: ``level`` is agree, differ, argue or one (a single method), ``ratio`` the
    highest value to the lowest. ``color`` is gray where past agreement did not go with a smaller miss. None without a
    fair value.
    """
    values = weighted_values(valuation)
    if not values or typical_range(valuation.get("value_per_share"), valuation.get("sector")) is None:
        return None
    if len(values) == 1:
        return {"level": "one", "label": AGREEMENT_LABELS["one"], "ratio": None, "color": _BADGE_COLORS["one"],
                "note": f"Only {next(iter(values))} could be used, so no other method confirms the value. In the past half "
                        f"of such values missed the price 12 months later by more than {1 + ONE_METHOD_MISS:.2f} times."}
    low, high = min(values, key=values.__getitem__), max(values, key=values.__getitem__)
    ratio = values[high] / values[low]
    level = "agree" if ratio <= AGREE_UP_TO else "argue" if ratio >= ARGUE_FROM else "differ"
    past = AGREEMENT_MISS.get(normalize_sector(valuation.get("sector")))
    history = (f"In this sector half of the past values missed the price 12 months later by more than "
               f"{1 + past['agree']:.2f} times when methods agreed, {1 + past['differ']:.2f} when they differed and "
               f"{1 + past['argue']:.2f} when they argued." if past else
               "In this sector the test did not show that agreement makes a value more accurate.")
    return {"level": level, "label": AGREEMENT_LABELS[level], "ratio": ratio,
            "color": _BADGE_COLORS[level] if past else "gray",
            "note": f"The highest method, {high} (USD {values[high]:,.2f}), is {ratio:.1f} times the lowest, {low} "
                    f"(USD {values[low]:,.2f}). {history}"}


def accuracy_note(fair_value: Any, sector: Optional[str], price: Any = None) -> str:
    """How to read the label, for the page and the reports; empty without a fair value."""
    found = typical_range(fair_value, sector)
    if not found:
        return ""
    small = (" The gap between price and value here is smaller than that miss, so it says little on its own."
             if gap_is_small(fair_value, price, sector) else "")
    return (f"{HORIZON_NOTE} Past accuracy: in this sector half of the fair values missed the price 12 months later by "
            f"more than {1 + found['miss']:.2f} times, up or down. Here that is a range of USD {found['low']:,.2f} to "
            f"{found['high']:,.2f}.{small}")
