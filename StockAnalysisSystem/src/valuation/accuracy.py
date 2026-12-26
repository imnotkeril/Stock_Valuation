"""
How far the fair value was from later prices in the historical test (SPEC F37).

Test of 2026-12-23: 24 dates from 2015 to 2026, the 50 largest companies of each sector, SEC data as filed.
The number is the median distance to the price 12 months later, as a factor: 0.55 means that half of the values were
within 1.55 times of that price, up or down, and half were further away. For comparison, "the price stays as it is"
missed by 0.21. Only companies still listed today were tested.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

from StockAnalysisSystem.src.config import normalize_sector
from StockAnalysisSystem.src.utils.financial_data import to_float

TYPICAL_MISS: Dict[str, float] = {
    "Communication Services": 0.88, "Consumer Discretionary": 0.64, "Consumer Staples": 0.49, "Energy": 0.78,
    "Financials": 0.43, "Healthcare": 0.56, "Industrials": 0.74, "Materials": 0.65, "Real Estate": 0.35,
    "Technology": 0.53, "Utilities": 0.40,
}
ALL_SECTORS_MISS = 0.55
PRICE_STAYS_MISS = 0.21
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
