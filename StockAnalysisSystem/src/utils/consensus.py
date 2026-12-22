"""
Analyst consensus (SPEC AC27.2): price targets and ratings published by brokers, collected by Yahoo Finance.

An external opinion shown next to the model's fair value. It never feeds the valuation or the rating.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

from StockAnalysisSystem.src.utils.financial_data import to_float

#: Below this number the average depends on single opinions
MIN_ANALYSTS = 5
COUNT_LABELS = {"strongBuy": "Strong buy", "buy": "Buy", "hold": "Hold", "sell": "Sell", "strongSell": "Strong sell"}
#: Upper ends of the Yahoo scale from 1 (strong buy) to 5 (strong sell)
RATING_BANDS: List[Tuple[float, str]] = [(1.5, "Strong buy"), (2.5, "Buy"), (3.5, "Hold"), (4.5, "Sell"),
                                         (5.0, "Strong sell")]


def rating_label(mean: Optional[float]) -> Optional[str]:
    """Word for the mean rating; None outside the 1-5 scale."""
    if mean is None or not 1 <= mean <= 5:
        return None
    return next(label for limit, label in RATING_BANDS if mean <= limit)


def summarize(analyst: Optional[Mapping[str, Any]], price: Optional[float],
              fair_value: Optional[float] = None) -> Dict[str, Any]:
    """
    Consensus figures for the screen, empty when no analyst covers the company.

    ``target_upside`` and ``fair_value_upside`` are fractions of ``price``; ``spread`` is the distance
    between the highest and the lowest target relative to the mean target.
    """
    analyst = analyst or {}
    targets = {k: to_float(analyst.get(f"target_{k}")) for k in ("low", "mean", "median", "high")}
    rating = to_float(analyst.get("rating_mean"))
    counts = {label: int(analyst["counts"].get(key) or 0) for key, label in COUNT_LABELS.items()} \
        if isinstance(analyst.get("counts"), Mapping) else {}
    if targets["mean"] is None and rating is None and not any(counts.values()):
        return {}
    analysts = to_float(analyst.get("analysts"))
    analysts = int(analysts) if analysts else (sum(counts.values()) or None)

    def upside(value: Optional[float]) -> Optional[float]:
        return value / price - 1 if value and price and price > 0 else None

    spread = None
    if targets["high"] is not None and targets["low"] is not None and targets["mean"]:
        spread = (targets["high"] - targets["low"]) / targets["mean"]
    return {
        "targets": targets, "rating_mean": rating, "rating": rating_label(rating), "analysts": analysts,
        "counts": counts if any(counts.values()) else {}, "thin": analysts is not None and analysts < MIN_ANALYSTS,
        "spread": spread, "price": price, "fair_value": fair_value,
        "target_upside": upside(targets["mean"]), "fair_value_upside": upside(fair_value),
    }
