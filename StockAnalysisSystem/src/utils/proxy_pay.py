"""
Pay of the chief executive against results, from the table "pay versus performance" of the proxy statement (SPEC F61).

Since 2023 companies tag this table (names beginning with ``ecd:``). It holds up to five fiscal years: pay as awarded, pay
"actually paid" (awards at the value they had at the end of the year or when they were vested), the value of $100 put into
the shares and into a peer group at the start, and net income. In a year with two chief executives each has a figure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from lxml import etree

from StockAnalysisSystem.src.models.capital_allocation import AnnualFacts
from StockAnalysisSystem.src.utils import report_facts, sec_edgar
from StockAnalysisSystem.src.utils.filing_facts import _label, _local, _number, _tag
from StockAnalysisSystem.src.utils.report_facts import _accession

CACHE_KIND = "pay1"
FORM = "DEF 14A"
#: A company can file another proxy statement in between, for a merger for example
MAX_READ = 3
AMOUNTS = {"PeoTotalCompAmt": "awarded", "PeoActuallyPaidCompAmt": "paid", "TotalShareholderRtnAmt": "return",
           "PeerGroupTotalShareholderRtnAmt": "peer_return", "NetIncomeLoss": "net_income", "ProfitLoss": "net_income"}
OF_A_PERSON = ("awarded", "paid")
_PERSON, _CATEGORY = "IndividualAxis", "ExecutiveCategoryAxis"
_YEAR_DAYS = (300, 380)


@dataclass(frozen=True)
class Pay:
    """``years``: return, peer_return, net_income by fiscal year, oldest first. ``chiefs``: one row per year and person."""

    years: pd.DataFrame = field(default_factory=pd.DataFrame)
    chiefs: pd.DataFrame = field(default_factory=pd.DataFrame)
    filed: str = ""
    url: str = ""

    @property
    def totals(self) -> pd.DataFrame:
        """Pay of all chief executives of a year together."""
        return self.chiefs.groupby("end")[list(OF_A_PERSON)].sum(min_count=1)


def _contexts(root: Any) -> Dict[str, Tuple[str, str, Dict[str, str]]]:
    """Context id -> start, end, {axis: member}; points in time and typed axes are left out."""
    found = {}
    for node in root.iter():
        if _tag(node) != "context":
            continue
        days: Dict[str, str] = {}
        axes: Dict[str, str] = {}
        typed = False
        for child in node.iter():
            tag = _tag(child)
            if tag in ("startdate", "enddate"):
                days[tag] = (child.text or "").strip()
            elif tag == "explicitmember":
                axes[_local(child.get("dimension") or "")] = _local((child.text or "").strip())
            typed = typed or tag == "typedmember"
        if len(days) == 2 and not typed:
            found[node.get("id")] = (days["startdate"], days["enddate"], axes)
    return found


def parse_pay(document: str) -> List[List[Any]]:
    """``[item, start, end, person, value]``; item "name" has the name of the chief executive as its value."""
    root = etree.fromstring(document.encode("utf-8"), etree.XMLParser(recover=True, huge_tree=True))
    if root is None:
        return []
    contexts, found = _contexts(root), {}
    for node in root.iter():
        tag = _tag(node)
        if tag not in ("nonfraction", "nonnumeric") or node.get("contextRef") not in contexts:
            continue
        name = _local(str(node.get("name") or ""))
        item = "name" if name == "PeoName" else AMOUNTS.get(name)
        start, end, axes = contexts[node.get("contextRef")]
        if item is None or set(axes) - {_PERSON, _CATEGORY} or axes.get(_CATEGORY, "PeoMember") != "PeoMember":
            continue
        if item not in (*OF_A_PERSON, "name") and axes:
            continue
        value = " ".join("".join(node.itertext()).split()) if item == "name" else _number(node)
        if value not in (None, ""):
            found.setdefault((item, start, end, axes.get(_PERSON, "")), value)
    return [[*key, value] for key, value in found.items()]


def table_of(rows: List[List[Any]], filed: str = "", url: str = "") -> Optional[Pay]:
    """:class:`Pay` from the result of :func:`parse_pay`; None without pay of a chief executive."""
    years: Dict[pd.Timestamp, Dict[str, Any]] = {}
    people: Dict[Tuple[pd.Timestamp, str], Dict[str, Any]] = {}
    names: Dict[str, str] = {}
    names_by_year: Dict[pd.Timestamp, str] = {}
    spans = {(pd.Timestamp(start), pd.Timestamp(end)) for _, start, end, _, _ in rows}
    full = [s for s in spans if _YEAR_DAYS[0] <= (s[1] - s[0]).days <= _YEAR_DAYS[1]]
    for item, start, end, person, value in rows:
        # someone who left or came during the year can have a shorter period
        day = next((to for since, to in full if since <= pd.Timestamp(start) and pd.Timestamp(end) <= to), None)
        if item in ("return", "peer_return") and day is None:  # some count from the start of the whole table
            day = next((to for _, to in full if to == pd.Timestamp(end)), None)
        if day is None:
            continue
        if item == "name":
            value = re.sub(r"\b(Mr|Ms|Mrs|Dr)\.(?=\w)", r"\1. ", value)
            names.setdefault(person, value)
            names_by_year.setdefault(day, value)
        elif item in OF_A_PERSON:
            people.setdefault((day, person), {})[item] = value
        else:
            years.setdefault(day, {})[item] = value
    # a dash for someone who was not in office that year is tagged as zero
    people = {key: amounts for key, amounts in people.items() if any(amounts.values())}
    if not people:
        return None
    single = {day for day, person in people if person}


    def name_of(day: pd.Timestamp, person: str) -> str:
        if person in names and person:
            return names[person]
        if not person:
            return names_by_year.get(day) or "Chief executive"
        words = _label(person)
        return next((n for n in {**names, **names_by_year}.values() if n.split()[-1].lower() in words.lower().split()), words)

    chiefs = [{"end": day, "name": name_of(day, person),
               **{k: amounts.get(k) for k in OF_A_PERSON}}
              for (day, person), amounts in sorted(people.items(), key=lambda x: x[0][0]) if person or day not in single]
    frame = pd.DataFrame(chiefs).astype({k: float for k in OF_A_PERSON})
    table = pd.DataFrame.from_dict(years, orient="index", columns=["return", "peer_return", "net_income"], dtype=float)
    return Pay(table.reindex(sorted({*years, *frame["end"]})), frame, filed, url)


def with_reported_income(pay: Pay, facts: AnnualFacts) -> Pay:
    """
    Net income from the annual reports instead of the proxy statement, where some companies tag millions as dollars. A year
    without an annual report has none.
    """
    found = [next((value for name in ("NetIncomeLoss", "ProfitLoss") for end, (_, value) in facts.series(name).items()
                   if abs((end - day).days) <= 10), None) for day in pay.years.index]
    return replace(pay, years=pay.years.assign(net_income=pd.Series(found, index=pay.years.index, dtype=float)))


def statements(ticker: str) -> List[Dict[str, Any]]:
    """The newest proxy statements of a company, newest first; empty when SEC has none or does not answer."""
    cik = sec_edgar.get_cik(ticker)
    if not cik:
        return []
    filings = sec_edgar._registrant_filings(cik, (FORM,))
    if filings.empty and int(cik) in sec_edgar.PREDECESSOR_CIKS:
        filings = sec_edgar._registrant_filings(f"{sec_edgar.PREDECESSOR_CIKS[int(cik)]:010d}", (FORM,))
    return filings.head(MAX_READ).to_dict("records")


def get_pay(ticker: str) -> Optional[Pay]:
    """Pay table of the newest proxy statement that has one; None when there is none or it can not be read."""
    for row in statements(ticker):
        rows = sec_edgar.parsed_document(f"{CACHE_KIND}_{_accession(row['url'])}", row["url"], parse_pay)
        found = table_of(rows, str(row["filed"]), row["url"]) if rows else None
        if found:
            return with_reported_income(found, AnnualFacts(report_facts.get_facts(ticker)))
    return None
