"""
Insider transactions from SEC Form 4 (SPEC AC56.4); no key, only the contact address that SEC asks for.

Directors, officers and owners above 10 % report every trade within two business days. Purchases with own money (code P)
and sales on the open market (S) are kept apart from grants, exercised options and tax withholding, and sales under a plan
fixed in advance (Rule 10b5-1) from sales by own decision. Filings are read once and kept.
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from datetime import date, timedelta
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from StockAnalysisSystem.src.utils import sec_edgar
from StockAnalysisSystem.src.utils.financial_data import to_float
from StockAnalysisSystem.src.utils.parallel import RateLimiter, parallel_map

logger = logging.getLogger(__name__)

FORMS = ("4", "4/A")
YEARS = 2
COLUMNS = ["date", "name", "role", "code", "type", "plan", "shares", "price", "value", "holding_after", "filed", "url"]
#: Form 4 transaction codes (SEC). Only P and S are open-market trades that carry a signal.
CODES = {
    "P": "Buy (open market)", "S": "Sell (open market)", "A": "Grant / award", "M": "Option exercise",
    "F": "Tax withholding", "G": "Gift", "D": "Disposition to issuer", "C": "Conversion", "X": "Option exercise",
    "J": "Other",
}
MARKET_CODES = ("P", "S")
PLAN = re.compile(r"10b5\s*-\s*1", re.I)


# ---------------------------------------------------------------------------
# One filing
# ---------------------------------------------------------------------------
def parse_form4(text: str) -> Dict[str, Any]:
    """``issuer`` (CIK), ``owner`` (CIK), ``name``, ``role`` and ``trades`` in shares: date, code, shares (signed), price,
    holding after, whether under a plan."""
    found = re.search(r"<ownershipDocument\b.*?</ownershipDocument>", text, re.S)
    if not found:
        raise ValueError("no ownership document")
    root = ET.fromstring(found.group(0))
    owners = root.findall("reportingOwner")
    names = [_text(o, "reportingOwnerId/rptOwnerName") for o in owners]
    footnotes = {f.get("id"): "".join(f.itertext()) for f in root.iter("footnote")}
    trades, noted = [], False
    for node in root.iterfind("nonDerivativeTable/nonDerivativeTransaction"):
        shares = to_float(_text(node, "transactionAmounts/transactionShares/value"))
        if not shares:
            continue
        sign = -1 if _text(node, "transactionAmounts/transactionAcquiredDisposedCode/value") == "D" else 1
        by_note = any(PLAN.search(footnotes.get(link.get("id"), "")) for link in node.iter("footnoteId"))
        noted = noted or by_note
        trades.append([_text(node, "transactionDate/value")[:10], _text(node, "transactionCoding/transactionCode").upper(),
                       sign * shares, to_float(_text(node, "transactionAmounts/transactionPricePerShare/value")) or None,
                       to_float(_text(node, "postTransactionAmounts/sharesOwnedFollowingTransaction/value")), by_note])
    if not noted and _text(root, "aff10b5One").lower() in ("true", "1"):  # the box on the cover counts for all trades
        trades = [[*trade[:5], trade[1] in MARKET_CODES] for trade in trades]
    return {"issuer": _text(root, "issuer/issuerCik").zfill(10), "name": (names or [""])[0] + (" and others" if len(names) > 1 else ""),
            "owner": _text(owners[0], "reportingOwnerId/rptOwnerCik") if owners else "",
            "role": _role(owners[0]) if owners else "", "trades": trades}


def _text(node: ET.Element, path: str) -> str:
    return (node.findtext(path) or "").strip()


def _role(owner: ET.Element) -> str:
    """Title of an officer, else director or owner above 10 %."""
    def flag(name: str) -> bool:
        return _text(owner, f"reportingOwnerRelationship/{name}").lower() in ("true", "1")

    if flag("isOfficer"):
        return _text(owner, "reportingOwnerRelationship/officerTitle") or "Officer"
    return "Director" if flag("isDirector") else "Owner above 10%" if flag("isTenPercentOwner") else "Other"


# ---------------------------------------------------------------------------
# A company
# ---------------------------------------------------------------------------
def transactions_table(filings: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    One row per transaction, newest first, from parsed filings with ``form``, ``filed`` and ``url``.

    An amendment replaces the lines with the same person, day and code. One trade reported by two persons of a group counts
    once.
    """
    amended = {(f["owner"], trade[0], trade[1]) for f in filings if f["form"].endswith("/A") for trade in f["trades"]}
    rows = []
    for filing in filings:
        for day, code, shares, price, after, plan in filing["trades"]:
            when = pd.to_datetime(day, errors="coerce")
            if pd.isna(when) or (not filing["form"].endswith("/A") and (filing["owner"], day, code) in amended):
                continue
            rows.append({"date": when, "name": filing["name"].strip() or "n/a", "role": filing["role"], "code": code,
                         "type": CODES.get(code, code or "n/a"), "plan": bool(plan), "shares": shares, "price": price,
                         "value": shares * price if price else None, "holding_after": after, "filed": filing["filed"],
                         "url": filing["url"], "owner": filing["owner"]})
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    table = pd.DataFrame(rows).sort_values(["date", "filed"], ascending=False, kind="stable")
    first = table.groupby(["date", "code", "shares", "price", "holding_after"], dropna=False)["owner"].transform("first")
    repeated = table["code"].isin(MARKET_CODES) & (table["owner"] != first)
    return table[~repeated][COLUMNS].reset_index(drop=True)


def get_insider_transactions(ticker: str, today: Optional[date] = None,
                             progress: Optional[Callable[[int, int, str], None]] = None) -> pd.DataFrame:
    """Transactions of the last two years. ``attrs``: ``filings`` listed and ``unread`` ones that could not be loaded."""
    cik = sec_edgar.get_cik(ticker) if ticker else None
    if not cik:
        return pd.DataFrame(columns=COLUMNS)
    since = f"{pd.Timestamp(today or date.today()) - pd.DateOffset(years=YEARS):%Y-%m-%d}"
    ciks = [cik] + ([f"{sec_edgar.PREDECESSOR_CIKS[int(cik)]:010d}"] if int(cik) in sec_edgar.PREDECESSOR_CIKS else [])
    filings = [{**row, "cik": c} for c in ciks for row in sec_edgar.list_filings(c, FORMS, since, max_pages=12)]
    # sec_edgar spaces the requests itself, so filings from the cache are not held up
    parsed = parallel_map(lambda f: sec_edgar.parsed_submission(f["cik"], f["accession"], "form4", parse_form4), filings,
                          workers=8, progress_callback=progress, label=lambda f: f["filed"], limiter=RateLimiter(0))
    table = transactions_table([
        {**found, "form": f["form"], "filed": f["filed"],
         "url": f"https://www.sec.gov/Archives/edgar/data/{int(f['cik'])}/{f['accession'].replace('-', '')}/{f['accession']}-index.htm"}
        for f, found in zip(filings, parsed) if found and found["issuer"] in ciks])  # a bank also reports about others
    table.attrs.update(filings=len(filings), unread=sum(found is None for found in parsed))
    return table


def summarize(transactions: pd.DataFrame, days: int = 365, today: Optional[date] = None) -> Dict[str, Any]:
    """Open-market trades of the last ``days`` days: purchases, sales by own decision and sales under a plan."""
    start = pd.Timestamp(today or date.today()) - timedelta(days=days)
    recent = transactions[transactions["date"] >= start] if len(transactions) else transactions
    parts = {"purchases": recent[recent["code"] == "P"], "sales": recent[(recent["code"] == "S") & ~recent["plan"].astype(bool)],
             "plan_sales": recent[(recent["code"] == "S") & recent["plan"].astype(bool)]}
    return {"days": days, "transactions": len(recent),
            **{name: {"trades": len(part), "people": int(part["name"].nunique()), "shares": float(part["shares"].abs().sum()),
                      "value": float(pd.to_numeric(part["value"]).abs().sum())} for name, part in parts.items()}}
