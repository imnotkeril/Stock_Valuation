"""
Tagged figures of a company including its newest reports.

SEC publishes the figures of all reports in one table, but some quarterly reports reach it months late or not at all
(two in a row at Prologis, Duke Energy and NextEra in 2026). :func:`get_facts` adds them from the report itself: its inline
XBRL has the same names, periods and amounts. A report is read once and kept in the cache.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from lxml import etree

from StockAnalysisSystem.src.utils import sec_edgar
from StockAnalysisSystem.src.utils.filing_facts import _local, _number, _tag

FORMS = ("10-K", "10-KT", "10-Q")
CACHE_KIND = "figures1"
#: Only the last reports can be missing for being new
LOOK_BACK_DAYS = 550
MAX_READ = 4
_UNITS = {"usd": "USD", "shares": "shares"}


def parse_figures(document: str) -> List[List[Any]]:
    """``[concept, unit, start or "", end, value]`` of the whole company: figures by segment or class of shares are left out."""
    root = etree.fromstring(document.encode("utf-8"), etree.XMLParser(recover=True, huge_tree=True))
    if root is None:
        return []
    contexts: Dict[str, Tuple[str, str]] = {}
    units: Dict[str, str] = {}
    figures = []
    for node in root.iter():
        kind = _tag(node)
        if kind == "context":
            parts = {_tag(child): (child.text or "").strip() for child in node.iter()}
            if not parts.keys() & {"explicitmember", "typedmember"} and (end := parts.get("enddate") or parts.get("instant")):
                contexts[node.get("id")] = (parts.get("startdate", ""), end)
        elif kind == "unit":
            measures = [_local((child.text or "").strip()).lower() for child in node.iter() if _tag(child) == "measure"]
            if len(measures) == 1 and measures[0] in _UNITS:
                units[node.get("id")] = _UNITS[measures[0]]
        elif kind == "nonfraction" and str(node.get("name") or "").startswith("us-gaap:"):
            figures.append(node)
    found: Dict[Tuple[str, str, str, str], float] = {}
    for node in figures:
        context, unit = contexts.get(node.get("contextRef")), units.get(node.get("unitRef"))
        value = _number(node) if context and unit else None
        if value is not None:
            found.setdefault((_local(node.get("name")), unit, *context), value)
    return [[*key, value] for key, value in found.items()]


def _accession(url: str) -> str:
    """``0001193125-26-197850`` from the address of a document of that filing."""
    folder = re.search(r"/data/\d+/(\d{18})/", url)
    return f"{folder[1][:10]}-{folder[1][10:12]}-{folder[1][12:]}" if folder else ""


def _add_missing(facts: Dict[str, Any], cik: str, today: Optional[date]) -> None:
    tagged = facts.get("facts", {}).get("us-gaap")
    if not tagged:
        return
    known = {row.get("accn") for concept in tagged.values() for rows in concept.get("units", {}).values() for row in rows}
    since = f"{pd.Timestamp(today or date.today()) - pd.Timedelta(days=LOOK_BACK_DAYS):%Y-%m-%d}"
    reports = sec_edgar._registrant_filings(cik, FORMS)
    reports = reports[reports["filed"] >= since]
    missing = [(row, a) for row in reports.to_dict("records") if (a := _accession(row["url"])) and a not in known]
    for row, accession in missing[:MAX_READ]:
        for concept, unit, start, end, value in sec_edgar.parsed_document(f"{CACHE_KIND}_{accession}", row["url"], parse_figures) or []:
            entry = {"end": end, "val": value, "accn": accession, "form": row["form"], "filed": row["filed"],
                     "fp": "Q" if row["form"] == "10-Q" else "FY", **({"start": start} if start else {})}
            tagged.setdefault(concept, {"units": {}})["units"].setdefault(unit, []).append(entry)


def get_facts(ticker: str, today: Optional[date] = None) -> List[Dict[str, Any]]:
    """:func:`sec_edgar.get_facts` with the figures of reports that SEC's table lacks."""
    found = sec_edgar.get_facts(ticker)
    for facts in found:
        _add_missing(facts, f"{int(facts.get('cik') or 0):010d}", today)
    return found
