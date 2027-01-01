"""
Facts from the text of annual reports (10-K), without any language model.

* :func:`parse_segments` - revenue and operating income by segment, product and region from the inline XBRL tags
* :func:`risk_factor_changes` - paragraphs added to and removed from "Item 1A. Risk Factors" against last year
* :func:`profitability_stability` - level and spread of returns over ten years
* :func:`get_filing_facts` - the first two for a ticker; parsed results are cached, a filed report never changes

Everything shown is a tagged number or a quoted paragraph of the filing. Nothing is scored and nothing enters
the fair value or the rating.
"""

from __future__ import annotations

import html
import json
import logging
import re
from datetime import date
from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from lxml import etree
from lxml import html as lxml_html

from StockAnalysisSystem.src import config
from StockAnalysisSystem.src.utils import sec_edgar

logger = logging.getLogger(__name__)

PARSER_VERSION = 2
TIMEOUT_SECONDS = 60
SIMILAR = 0.5  # share of common words from which two paragraphs count as the same one, reworded
CONTAINED = 0.8  # share of its words found in one other paragraph: a split or merged paragraph, not a new one
MIN_WORDS = 12  # shorter blocks are headings

AXES = {"StatementBusinessSegmentsAxis": "Segment", "ProductOrServiceAxis": "Product or service",
        "StatementGeographicalAxis": "Region"}
#: Second axis that only says "operating segments, before eliminations".
_NEUTRAL = {("ConsolidationItemsAxis", "OperatingSegmentsMember")}
REVENUE = ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "RevenuesNetOfInterestExpense",
           "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax",
           "RegulatedAndUnregulatedOperatingRevenue")
PROFIT = ("OperatingIncomeLoss", "NetIncomeLoss", "ProfitLoss")


def _local(name: str) -> str:
    return name.rsplit(":", 1)[-1]


def _tag(node: Any) -> str:
    return node.tag.rsplit("}", 1)[-1].rsplit(":", 1)[-1].lower() if isinstance(node.tag, str) else ""


def _label(member: str) -> str:
    """``us-gaap:IPhoneMember`` -> ``I Phone``: the tag name in words."""
    name = re.sub(r"(Segment)?Member$", "", _local(member)) or _local(member)
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name).strip()
    words = re.sub(r"(?<=[a-z]{2}[^lrms\W])and(?= [A-Z])", " and", words)  # "Homeand Accessories", not "Thailand"
    return re.sub(r"\bI (?=P(?:hone|ad)\b)", "i", words)


def _number(node: Any) -> Optional[float]:
    text = "".join(node.itertext()).replace(",", "").replace("\xa0", "").strip()
    if text in {"—", "–", "-"}:
        return 0.0
    try:
        value = float(text) * 10 ** int(node.get("scale") or 0)
    except ValueError:
        return None
    return -value if node.get("sign") == "-" else value


def parse_segments(document: bytes) -> List[Dict[str, Any]]:
    """
    Full-year revenue and profit by member of each axis: ``axis, member, item, end, value``.

    ``member`` is empty for the company total. Only values tagged with one axis are used, so a segment is never
    mixed with its own split by product.
    """
    root = etree.fromstring(document, etree.XMLParser(recover=True, huge_tree=True))
    if root is None:
        return []
    contexts: Dict[str, Tuple[str, str, str]] = {}
    for node in root.iter():
        if _tag(node) != "context":
            continue
        parts = {"start": "", "end": ""}
        dims, typed = [], False
        for child in node.iter():
            kind = _tag(child)
            if kind in ("startdate", "enddate"):
                parts[kind[:-4]] = (child.text or "").strip()
            elif kind == "explicitmember":
                dims.append((_local(child.get("dimension") or ""), (child.text or "").strip()))
            typed = typed or kind == "typedmember"
        dims = [d for d in dims if (d[0], _local(d[1])) not in _NEUTRAL]
        if typed or len(dims) > 1 or not (parts["start"] and parts["end"]) or (dims and dims[0][0] not in AXES):
            continue
        days = (pd.Timestamp(parts["end"]) - pd.Timestamp(parts["start"])).days
        if 330 <= days <= 400:
            contexts[node.get("id")] = (*(dims[0] if dims else ("", "")), parts["end"])
    found: Dict[Tuple[str, str, str, str], Dict[str, float]] = {}
    for node in root.iter():
        if _tag(node) != "nonfraction" or node.get("contextRef") not in contexts:
            continue
        concept = _local(node.get("name") or "")
        item = "revenue" if concept in REVENUE else "profit" if concept in PROFIT else None
        value = _number(node) if item else None
        if value is not None:
            axis, member, end = contexts[node.get("contextRef")]
            found.setdefault((axis, member, item, end), {}).setdefault(concept, value)
    rows = []
    for (axis, member, item, end), values in found.items():
        concept = next(c for c in (REVENUE if item == "revenue" else PROFIT) if c in values)
        rows.append({"axis": AXES.get(axis, ""), "member": _label(member) if member else "", "item": item, "end": end,
                     "concept": concept, "value": values[concept]})
    return rows


def segment_table(rows: Sequence[Dict[str, Any]], axis: str) -> pd.DataFrame:
    """Latest year by member of one axis: revenue, share of company revenue, growth, operating income, margin."""
    columns = ["member", "revenue", "share", "growth", "operating_income", "margin"]
    frame = pd.DataFrame(list(rows))
    if frame.empty:
        return pd.DataFrame(columns=columns)
    sales = frame[frame["item"] == "revenue"]
    ends = sorted(sales.loc[sales["axis"] == axis, "end"].unique())
    if not ends:
        return pd.DataFrame(columns=columns)
    pick = sales[sales["axis"] == axis].pivot_table(index="member", columns="end", values="value", aggfunc="first")
    total = sales[(sales["axis"] == "") & (sales["end"] == ends[-1])]["value"]
    table = pd.DataFrame({"revenue": pick[ends[-1]]}).dropna()
    table = table[table["revenue"] != 0]
    table["share"] = table["revenue"] / total.max() if len(total) and total.max() > 0 else None
    previous = pick[ends[-2]].reindex(table.index) if len(ends) > 1 else pd.Series(index=table.index, dtype=float)
    table["growth"] = (table["revenue"] / previous - 1).where(previous > 0)
    profit = frame[(frame["concept"] == "OperatingIncomeLoss") & (frame["axis"] == axis) & (frame["end"] == ends[-1])]
    table["operating_income"] = profit.groupby("member")["value"].first().reindex(table.index)
    table["margin"] = (table["operating_income"] / table["revenue"]).where(table["revenue"] > 0)
    return table.sort_values("revenue", ascending=False).reset_index()[columns]


MAX_SUBTOTALS = 4
#: The lines make up the whole revenue within this part of it
ROUNDING = 0.01
#: Names that only say "the rest" or "all of it"
_NOT_ONE = re.compile(r"^(all other|other|rest|total|sales and other operating|non[ -]?us|international|foreign|outside|consolidated)\b", re.IGNORECASE)


def segment_history(rows: Sequence[Dict[str, Any]], older: Sequence[Dict[str, Any]], axis: str) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Revenue by line (rows) and fiscal year (columns, oldest first), and the revenue of the company.

    The newest report counts for each of its years; the one before only adds its first year for lines with the same name.
    Subtotals that stand next to their own parts are left out when the other lines make up the whole revenue.
    """
    lines: Dict[str, Dict[str, float]] = {}
    total: Dict[str, float] = {}
    for source, newest in ((older, False), (rows, True)):
        for row in source:
            if row["item"] != "revenue":
                continue
            if row["axis"] == axis:
                lines.setdefault(row["member"], {})[row["end"]] = row["value"]
            elif not row["axis"]:
                total[row["end"]] = max(row["value"], total.get(row["end"], 0.0)) if newest else row["value"]
    named = {row["member"] for row in rows if row["axis"] == axis and row["item"] == "revenue"}
    table = pd.DataFrame.from_dict({name: years for name, years in lines.items() if name in named}, orient="index", dtype=float)
    company = pd.Series(total, dtype=float).sort_index()
    if table.empty:
        return table, company
    table = table[sorted(table.columns)]
    last = table.columns[-1]
    table = table[table[last].fillna(0) != 0].sort_values(last, ascending=False)
    return table.drop(index=_subtotals(table[last], company.get(last))), company


def _subtotals(values: pd.Series, total: Optional[float]) -> List[str]:
    """The fewest lines without which the others add up to the total; none when nothing fits or nothing is counted twice."""
    surplus = values.sum() - total if total else 0.0
    if not total or surplus <= ROUNDING * total or len(values) > 25:
        return []
    for count in range(1, min(MAX_SUBTOTALS, len(values) - 2) + 1):
        fits = [names for names in combinations(values.index, count) if abs(values[list(names)].sum() - surplus) <= ROUNDING * total]
        if fits:
            return list(min(fits, key=lambda names: abs(values[list(names)].sum() - surplus)))
    return []


def largest_line(table: pd.DataFrame, company: pd.Series) -> Optional[Tuple[str, float]]:
    """The line with the most revenue in the newest year and its share; "Other" and totals are not one line."""
    if table.empty:
        return None
    last = table.columns[-1]
    named = table[last][[not _NOT_ONE.match(str(name)) for name in table.index]].dropna()
    total = company.get(last)
    return (str(named.idxmax()), float(named.max() / total)) if len(named) and total else None


# ---------------------------------------------------------------------------
# Risk factors
# ---------------------------------------------------------------------------
_BLOCKS = {"p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "table", "td"}
#: Page numbers, "Table of Contents" and running heads between the two halves of a paragraph.
_FURNITURE = re.compile(r"^(?:\W*\d{1,3}\W*|table of contents|.{0,80}form 10-k.{0,40})$", re.IGNORECASE)
_ITEM = re.compile(r"^\s*(?:part\s+i\W+)?item\s*(\d+[abc]?)\s*[.:\-—–]?", re.IGNORECASE)


def _blocks(document: bytes) -> List[str]:
    """Text blocks of the page in reading order."""
    root = lxml_html.fromstring(document)
    out: List[str] = []
    current: List[str] = []

    def flush() -> None:
        text = re.sub(r"\s+", " ", html.unescape("".join(current))).strip()
        if text:
            out.append(text)
        current.clear()

    def walk(node: Any) -> None:
        kind = _tag(node)
        hidden = kind in ("script", "style", "header") or "display:none" in (node.get("style") or "").replace(" ", "")
        if kind and not hidden:
            block = kind in _BLOCKS
            if block:
                flush()
            current.append(node.text or "")
            for child in node:
                walk(child)
                current.append(child.tail or "")
            if block or kind == "br":
                flush()

    walk(root)
    flush()
    return out


def risk_factors(document: bytes) -> List[str]:
    """Paragraphs of Item 1A, without headings and page furniture; empty when the section is not found."""
    blocks = _blocks(document)
    best: List[str] = []
    for i, text in enumerate(blocks):
        match = _ITEM.match(text)
        if not match or match.group(1).lower() != "1a":
            continue
        section = []
        for other in blocks[i + 1:]:
            found = _ITEM.match(other)
            if found and found.group(1).lower() in ("1b", "1c", "2", "3") and len(other) < 200:
                break
            section.append(other)
        else:
            continue  # no end found: a mention of the item, not the section
        if sum(map(len, section)) > sum(map(len, best)):
            best = section
    joined: List[str] = []
    for text in best:
        if _FURNITURE.match(text):
            continue
        # A page break cuts a paragraph in two: the rest starts in lower case after an unfinished sentence.
        if joined and text[0].islower() and joined[-1][-1] not in ".:;!?\"\u201d":
            joined[-1] += " " + text
        else:
            joined.append(text)
    return [p for p in joined if len(p.split()) >= MIN_WORDS]


def _words(text: str) -> frozenset:
    return frozenset(re.findall(r"[a-z]{3,}", text.lower()))


def risk_factor_changes(now: Sequence[str], before: Sequence[str]) -> Dict[str, Any]:
    """
    Paragraphs without a counterpart in the other year.

    Two paragraphs are the same when at least half of their distinct words are common (Jaccard) or when nearly all
    words of one are in the other, so a reworded, moved, split or merged paragraph is not reported as new.
    """
    def missing(source: Sequence[str], other: Sequence[str]) -> List[str]:
        exact, sets = set(other), [_words(p) for p in other]
        out = []
        for paragraph in source:
            if paragraph in exact:
                continue
            words = _words(paragraph)
            if not any(len(words & s) >= min(SIMILAR * len(words | s), CONTAINED * len(words)) for s in sets if s):
                out.append(paragraph)
        return out

    if not now or not before:
        return {"added": [], "removed": [], "paragraphs": len(now), "previous": len(before), "available": False}
    return {"added": missing(now, before), "removed": missing(before, now), "paragraphs": len(now),
            "previous": len(before), "available": True}


# ---------------------------------------------------------------------------
# Ten-year stability
# ---------------------------------------------------------------------------
def profitability_stability(history: pd.DataFrame) -> pd.DataFrame:
    """Median, worst, best and latest year of three ratios from the EDGAR annual history (5+ years each)."""
    ratios = {"Operating margin": ("Operating income", "Revenue"), "Return on assets": ("Net income", "Total assets"),
              "Return on equity": ("Net income", "Shareholders' equity"),
              "Free cash flow margin": ("Free cash flow", "Revenue")}
    rows = []
    for name, (top, bottom) in ratios.items():
        if history.empty or top not in history.index or bottom not in history.index:
            continue
        base = history.loc[bottom].astype(float)
        series = (history.loc[top].astype(float) / base.where(base > 0)).dropna()
        if len(series) >= 5:
            rows.append({"ratio": name, "years": len(series), "median": series.median(), "worst": series.min(),
                         "best": series.max(), "latest": series.iloc[-1], "loss_years": int((series < 0).sum())})
    return pd.DataFrame(rows, columns=["ratio", "years", "median", "worst", "best", "latest", "loss_years"])


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _fetch_document(url: str) -> bytes:
    """HTTP GET of a filing (network only; patched in tests)."""
    return sec_edgar.get(url, timeout=TIMEOUT_SECONDS).content


def _parsed(url: str) -> Optional[Dict[str, Any]]:
    """Segments and risk factors of one filing: from the cache, else downloaded and parsed."""
    name = re.sub(r"\W+", "_", url.split("/data/")[-1])
    path = sec_edgar._cache_path(f"filing_{name}")
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("version") == PARSER_VERSION:
                return data
        except (OSError, ValueError):
            logger.info("Unreadable filing cache %s", path.name)
    if config.OFFLINE_MODE or not sec_edgar.is_configured():
        return None
    try:
        document = _fetch_document(url)
        data = {"version": PARSER_VERSION, "segments": parse_segments(document), "risks": risk_factors(document)}
    except Exception as exc:  # noqa: BLE001 - network errors and malformed pages must not break the tab
        logger.info("Filing %s could not be read: %s", url, exc)
        return None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        logger.warning("Could not cache filing %s", path.name)
    return data


def get_risk_changes(ticker: str, filed: str) -> Dict[str, Any]:
    """Risk-factor changes of the 10-K filed on a day against the one before it; ``{}`` when either cannot be read."""
    filings = sec_edgar.get_annual_reports(ticker, limit=4)
    place = next((i for i, day in enumerate(filings["filed"]) if day == filed), None)
    if place is None or place + 1 >= len(filings):
        return {}
    now, before = (_parsed(filings["url"].iloc[i]) for i in (place, place + 1))
    if not now or not before:
        return {}
    return {"report_date": filings["report_date"].iloc[place], "previous_report_date": filings["report_date"].iloc[place + 1],
            "risks": risk_factor_changes(now["risks"], before["risks"])}


def get_filing_facts(ticker: str) -> Dict[str, Any]:
    """Facts of the latest 10-K and its risk-factor changes; ``{}`` when no 10-K can be read."""
    filings = sec_edgar.get_annual_reports(ticker, limit=2)
    if filings.empty:
        return {}
    latest = _parsed(filings["url"].iloc[0])
    if latest is None:
        return {}
    previous = _parsed(filings["url"].iloc[1]) if len(filings) > 1 else None
    return {"url": filings["url"].iloc[0], "filed": filings["filed"].iloc[0], "report_date": filings["report_date"].iloc[0],
            "previous_url": filings["url"].iloc[1] if previous else None,
            "previous_report_date": filings["report_date"].iloc[1] if previous else None,
            "segments": latest["segments"], "previous_segments": (previous or {}).get("segments", []),
            "risks": risk_factor_changes(latest["risks"], (previous or {}).get("risks", [])),
            "read_on": date.today().isoformat()}
