"""Short interest and the largest funds of a company from ``DataLoader.get_ownership`` (Yahoo Finance; SPEC AC56.5)."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import pandas as pd

from StockAnalysisSystem.src.utils.financial_data import to_float

HOLDER_COLUMNS = ["holder", "share", "shares", "value", "change", "date"]


def short_interest(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """
    ``shares``, ``of_float``, ``change`` to the month before, ``days_to_cover`` (days of usual volume needed to buy the
    shares back), ``date`` and ``previous_date``. Empty without a figure; US exchanges publish it twice a month.
    """
    data = (payload or {}).get("short") or {}
    shares, prior = to_float(data.get("sharesShort")), to_float(data.get("sharesShortPriorMonth"))
    if not shares:
        return {}
    of_float = to_float(data.get("shortPercentOfFloat"))
    floating = to_float(data.get("floatShares"))
    return {"shares": shares, "of_float": of_float if of_float is not None else shares / floating if floating else None,
            "change": shares / prior - 1 if prior else None, "days_to_cover": to_float(data.get("shortRatio")),
            "date": _day(data.get("dateShortInterest")), "previous_date": _day(data.get("sharesShortPreviousMonthDate"))}


def _day(seconds: Any) -> Optional[str]:
    value = to_float(seconds)
    return f"{pd.Timestamp(value, unit='s'):%Y-%m-%d}" if value else None


def holders(payload: Mapping[str, Any], kind: str) -> pd.DataFrame:
    """Largest holders, ``kind`` "institutions" or "funds": holder, share of the company, shares, value, change, date."""
    # a fund comes as "TRUST-Fund": the fund itself is enough
    rows = [{"holder": str(r["Holder"]).split("-", 1)[-1].strip() if kind == "funds" else str(r["Holder"]).strip(), "share": to_float(r.get("pctHeld")), "shares": to_float(r.get("Shares")),
             "value": to_float(r.get("Value")), "change": to_float(r.get("pctChange")), "date": r.get("Date Reported")}
            for r in (payload or {}).get(kind) or [] if r.get("Holder")]
    frame = pd.DataFrame(rows, columns=HOLDER_COLUMNS)
    return frame.sort_values("shares", ascending=False, na_position="last").reset_index(drop=True)


def overall(payload: Mapping[str, Any]) -> Dict[str, Optional[float]]:
    """Share of the company held by insiders and by institutions."""
    data = (payload or {}).get("short") or {}
    return {"insiders": to_float(data.get("heldPercentInsiders")), "institutions": to_float(data.get("heldPercentInstitutions"))}
