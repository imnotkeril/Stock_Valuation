"""
What a company says about its future in its results releases, and whether earlier ranges came true (SPEC AC57.1-57.2).

Releases are exhibits 99 of form 8-K, item 2.02. A range counts only when metric, period and both bounds are read without doubt;
everything else is shown as a quote and not counted. A wrong count would be worse than a missing one.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from lxml import html as lxml_html

from StockAnalysisSystem.src.utils import sec_edgar
from StockAnalysisSystem.src.utils.parallel import RateLimiter, parallel_map

logger = logging.getLogger(__name__)

#: Item of form 8-K under which results are published
RESULTS_ITEM = "2.02"
QUARTERS = 8
#: Pages of the list of filings; only the largest banks need more than two
MAX_PAGES = 20
CACHE_KIND = "release1"
_BLOCK_TAGS = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "tr", "br", "ul", "ol", "body", "td", "th", "hr"}


# ---------------------------------------------------------------------------
# The release
# ---------------------------------------------------------------------------
def parse_release(text: str) -> List[List[str]]:
    """Blocks of text of every exhibit 99 of a filing; a table row is one block with `` | `` between its cells."""
    exhibits = []
    for body in re.findall(r"<DOCUMENT>\s*<TYPE>EX-99.*?<TEXT>(.*?)</TEXT>", text, re.S | re.I):
        if "<" in body and not body.lstrip().startswith("begin "):  # a uuencoded picture or PDF
            exhibits.append(text_blocks(body))
    return [blocks for blocks in exhibits if blocks]


def text_blocks(page: str) -> List[str]:
    """Paragraphs and table rows of an HTML page in reading order."""
    root = lxml_html.fromstring(re.sub(r"^\s*<\?xml[^>]*\?>", "", page))
    out: List[str] = []
    current: List[str] = []

    def flush() -> None:
        text = _clean("".join(current))
        if text:
            out.append(text)
        current.clear()

    def walk(node: Any) -> None:
        kind = node.tag.lower() if isinstance(node.tag, str) else ""
        if not kind or kind in ("script", "style", "head"):
            return
        if kind == "tr" and node.find(".//table") is None:
            cells = [c for c in (_clean(" ".join(cell.itertext())) for cell in node if isinstance(cell.tag, str)) if c]
            if len(cells) > 1:
                flush()
                out.append(" | ".join(cells))
                return
        if kind in _BLOCK_TAGS:
            flush()
        current.append(node.text or "")
        for child in node:
            walk(child)
            current.append(child.tail or "")
        if kind in _BLOCK_TAGS:
            flush()

    walk(root)
    flush()
    return out


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u200b", "").replace("\u2011", "-")).strip()


def list_releases(ticker: str, count: int = QUARTERS + 1) -> List[Dict[str, Any]]:
    """The last results releases without their text, newest first: ``filed``, ``url``, ``cik``, ``accession``."""
    cik = sec_edgar.get_cik(ticker)
    if not cik:
        return []
    ciks = [cik] + ([f"{sec_edgar.PREDECESSOR_CIKS[int(cik)]:010d}"] if int(cik) in sec_edgar.PREDECESSOR_CIKS else [])
    since = f"{pd.Timestamp.now() - pd.DateOffset(months=3 * count + 6):%Y-%m-%d}"  # banks fill a page of the list in a few months
    filings = [{**row, "cik": c} for c in ciks for row in sec_edgar.list_filings(c, ("8-K",), since, max_pages=MAX_PAGES)
               if RESULTS_ITEM in row["items"].split(",")]
    return [{**f, "url": f"https://www.sec.gov/Archives/edgar/data/{int(f['cik'])}/{f['accession'].replace('-', '')}/{f['accession']}-index.htm"}
            for f in sorted(filings, key=lambda f: f["filed"], reverse=True)[:count]]


def load_releases(ticker: str, count: int = QUARTERS + 1) -> List[Dict[str, Any]]:
    """The last results releases, newest first: ``filed``, ``url``, ``exhibits`` (blocks; None when it was not read)."""
    filings = list_releases(ticker, count)
    texts = parallel_map(lambda f: sec_edgar.parsed_submission(f["cik"], f["accession"], CACHE_KIND, parse_release), filings,
                         label=lambda f: f["filed"], limiter=RateLimiter(0))
    return [{"filed": f["filed"], "exhibits": text, "url": f["url"]} for f, text in zip(filings, texts)]


# ---------------------------------------------------------------------------
# Words
# ---------------------------------------------------------------------------
_FUTURE = re.compile(r"\b(?:expects?|expected|expectations?|outlook|guidance|anticipates?|anticipated|forecasts?|targeting|projects|"
                     r"will be in the range)\b", re.I)
_BOILERPLATE = re.compile(
    r"forward[- ]looking|differ materially|risks? and uncertaint|litigation reform|undue reliance|conference call|webcast|replay|"
    r"non-GAAP financial measures? (?:is|are|as)|does not provide|not able to reconcile|exceed(?:ed|ing|s)?\b.{0,60}(?:guidance|"
    r"expectation)|(?:guidance|outlook) (?:does not|assumes|excludes)|dividend of|payable|unaudited|reconciliation", re.I)
#: A forecast needs a figure that is no year, quarter or footnote number
_FIGURE = re.compile(r"\$\s?\d|\d(?:\.\d+)?\s?(?:%|percent|billion|million|basis points)|\b(?:single|double)[- ]digit|"
                     r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\b.{0,30}\bpercent", re.I)
#: Longer blocks are the text layer of a slide, where figures lose their labels
MAX_BLOCK = 1200
QUOTES = 6
QUOTE_LENGTH = 320


def sentences(block: str) -> List[str]:
    text = re.sub(r"(?<=[.!?]) \| ", " ", block)  # a layout table beside a paragraph
    return [part.strip() for part in re.split(r"(?<=[.!?])(?<!vs\.)\s+(?=[A-Z\u201c\"])", text) if part.strip()]


def _strip(text: str) -> str:
    return re.sub(r"^[\s|\u2022\u25e6\u25aa\u25cf\u2013\u2014*\u00b7-]+", "", text)


#: A heading of the part about the future: "Fiscal 2026 Guidance", "Business Outlook", "continues to expect:"
_HEADING = re.compile(r"(?:outlook|guidance|estimates|expectations)\s?\d?\W*$|"
                      r"\b(?:expects?|expectations|outlook|guidance|estimates)\b.*:$", re.I)
_HEADLINE = re.compile(r"\b(?:raise[sd]?|raising|report(?:s|ed)?|update[sd]|increase[sd]?|reaffirm(?:s|ed)|announce[sd]?|"
                       r"exceed\w*)\b.*[^:]$", re.I)
_PAST = re.compile(r"\b(?:increased|decreased|declined|grew|was|were|reported|recognized|included|generated|returned|paid|rose|fell|"
                   r"up \d|compared (?:to|with) (?:the )?(?:prior|same|\$))", re.I)


def outlook_quotes(exhibits: Sequence[Sequence[str]]) -> List[str]:
    """Short passages about the future that contain a figure, in the order of the release; from the first exhibit that has any."""
    for blocks in sorted(exhibits, key=lambda one: not readable([one])):  # the release itself before a supplement of slides
        found: Dict[Tuple[str, ...], str] = {}  # the same figures under the same first word are one passage
        left, period = 0, ""  # blocks that still belong to an outlook heading, and the period it names
        for block in blocks:
            left -= 1
            if len(block) > MAX_BLOCK or (_BOILERPLATE.search(block) and len(block) > 400):
                continue
            if len(block) < 160 and _HEADING.search(block) and not (_HEADLINE.search(block) or _FIGURE.search(block)):
                named = [Period(q, y).label for q, y in periods(block) if y]
                left, period = 14, f"{named[0]}, " if len(named) == 1 else ""
                continue
            for sentence in sentences(block):
                text, cells = _strip(sentence), sentence.count(" | ")
                if cells > 2 or not _FIGURE.search(text) or _BOILERPLATE.search(text) or text[0] == "(" or text[0].islower():
                    continue
                listed = left > 0 and len(text) < 200 and not _PAST.search(text)
                if not (listed or _FUTURE.search(text)):
                    continue
                word = text.split()[0].strip(":,").lower()
                if listed and period and not periods(text):
                    text = period + text
                found.setdefault((word, *re.findall(r"\d[\d.]*", text)), text.replace(" | ", ": ", 1) if len(text) <= QUOTE_LENGTH
                                 else f"{text[:QUOTE_LENGTH].rsplit(' ', 1)[0]}...")
        if found:
            return list(found.values())[:QUOTES]
    return []


def readable(exhibits: Sequence[Sequence[str]]) -> bool:
    """False when most of the release is the text layer of slides: nothing found there does not mean nothing was said."""
    sizes = [len(block) for blocks in exhibits for block in blocks]
    return bool(sizes) and sum(size for size in sizes if size > MAX_BLOCK) < 0.5 * sum(sizes)


# ---------------------------------------------------------------------------
# Ranges
# ---------------------------------------------------------------------------
REVENUE, EPS = "Revenue", "Diluted EPS"
_UNITS = {"billion": 1e9, "b": 1e9, "million": 1e6, "m": 1e6}
_NUMBER = r"\$?\s?(\d[\d,]*(?:\.\d+)?)\s?(billion|million|B\b|M\b)?"
_RANGE = re.compile(rf"\$\s?(\d[\d,]*(?:\.\d+)?)\s?(billion|million|B\b|M\b)?\s?(?:to|and|-|\u2013|\u2014)\s?{_NUMBER}", re.I)
_AROUND = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)\s?(billion|million|B\b|M\b)?\s?,?\s?(?:plus or minus|\+/-|\u00b1)\s?"
                     r"(?:(\d+(?:\.\d+)?)\s?(?:%|percent)|\$\s?(\d[\d,]*(?:\.\d+)?)\s?(billion|million|B\b|M\b)?)", re.I)
_LABEL_UNIT = re.compile(r"\(\s?(?:in |\$ ?in |\$\s?)(billions?|millions?|B|M)\s?\)", re.I)
_REVENUE_WORD = re.compile(r"\b(?:revenues?|net sales|total sales)\b", re.I)
_EPS_WORD = re.compile(r"\b(?:earnings per (?:diluted )?share|EPS)\b", re.I)
#: Words that may stand right before "revenue" when the whole company is meant
_TOTAL = {"", "total", "net", "consolidated", "gaap", "reported", "quarter", "year", "full-year", "our", "its", "the", "expects",
          "expect", "anticipates", "for", "of", "fiscal", "that", "company", "updated", "worldwide"}
_NOT_REVENUE = re.compile(r"\b(?:growth|grow|increase|decrease|decline|organic|comparable|non-GAAP|adjusted|constant|excluding|from|"
                          r"expenses?|costs?|margin|income|segment|operational|as a percent)", re.I)
_NOT_EPS = re.compile(r"\b(?:growth|grow|increase|decrease|decline|non-GAAP|adjusted|core|comparable|operational|excluding|cash|FFO|"
                      r"impact|per unit|attributable to other|underlying|ongoing|operating)\b", re.I)
_OTHER_EPS = re.compile(r"\b(?:non-GAAP|adjusted|core|comparable|underlying|ongoing|operating)\W+(?:\(?\d\)?\W*)?(?:diluted |net )*"
                        r"(?:earnings per|EPS)", re.I)
_EARLIER = re.compile(r"\b(?:previous(?:ly)?|prior (?:outlook|guidance|range|expectation)|compared (?:to|with)|versus|up from|down from|"
                      r"narrowed from|raised from|lowered from)\b", re.I)

_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4}
_QUARTER = re.compile(r"\b(?:(first|second|third|fourth)[- ](?:fiscal )?quarter|Q([1-4]))\b"
                      r"(?:(?:,? of)?(?: the)?(?: fiscal| calendar)?(?: year)?\s?(?:FY\s?)?'?(20\d\d|\d\d)\b)?", re.I)
_WEEKS = re.compile(r"\b\d\d[- ]weeks?\b", re.I)  # a period in words that are not read
_YEAR = re.compile(r"\b(?:full[- ](?:fiscal )?year(?:,? (?:of )?(?:fiscal )?(?:year )?(?:FY\s?'?)?(20\d\d|\d\d)\b)?|"
                   r"(20\d\d) (?:full|fiscal)[- ]year|fiscal (?:year )?(20\d\d)|\bfor (20\d\d)\b|FY\s?'?(20\d\d|\d\d)\b)", re.I)


@dataclass(frozen=True)
class Period:
    """A fiscal quarter (1-4) or, with quarter 0, a fiscal year; the year is the company's own label."""
    quarter: int
    year: int

    @property
    def label(self) -> str:
        return f"Q{self.quarter} {self.year}" if self.quarter else f"Year {self.year}"


@dataclass(frozen=True)
class Promise:
    """A range read without doubt; dollars or dollars per share."""
    metric: str
    period: Period
    low: float
    high: float
    digits: int  # decimals of the bounds in billions, or in dollars per share
    quote: str


def _full_year(text: Optional[str]) -> Optional[int]:
    return None if not text else int(text) if len(text) == 4 else 2000 + int(text)


def periods(text: str) -> List[Tuple[int, Optional[int]]]:
    """Every (quarter or 0, year or None) named in the text, once each."""
    found: Dict[Tuple[int, Optional[int]], None] = {}
    rest = list(text)
    for match in _QUARTER.finditer(text):
        found[(_ORDINALS.get((match.group(1) or "").lower()) or int(match.group(2) or 0), _full_year(match.group(3)))] = None
        rest[match.start():match.end()] = " " * (match.end() - match.start())
    for match in _YEAR.finditer("".join(rest)):
        found[(0, _full_year(next((g for g in match.groups() if g), None)))] = None
    # "the fourth quarter ... fourth quarter 2026": the one without a year says nothing new
    return [(q, y) for q, y in found if y or not any(q == other and year for other, year in found)]


_WITH_YEAR = re.compile(r"\b(quarter|Q4),? and (?:full[- ](?:fiscal )?year|fiscal year|fiscal|year)\b(?: fiscal)?", re.I)


def reported_quarter(exhibits: Sequence[Sequence[str]]) -> Optional[Period]:
    """The quarter whose results are published: the one named most often at the beginning, with its year."""
    counts: Counter = Counter()
    for blocks in exhibits:
        for block in blocks[:40]:
            if len(block) <= MAX_BLOCK and not _FUTURE.search(block):
                counts.update(match for match in periods(_WITH_YEAR.sub(r"\1", block)) if match[0] and match[1])
    if not counts:
        return None
    (first, times), *others = counts.most_common(4)
    # the year before may be named more often, in comparisons: the later one is meant
    best = max([first, *(p for p, n in others if n >= times * 0.2 and p[0] == first[0])], key=lambda p: p[1])
    return Period(*best)


def next_periods(now: Period) -> Tuple[Period, Period]:
    """Quarter after the reported one and the fiscal year it belongs to: the only periods whose ranges count."""
    quarter = Period(1, now.year + 1) if now.quarter == 4 else Period(now.quarter + 1, now.year)
    return quarter, Period(0, quarter.year)


def _amounts(text: str) -> List[Tuple[int, int, float, float, int, bool]]:
    """Ranges in a sentence: start, end, low, high, decimals, whether a unit (billion, million) was named."""
    found = []
    for match in _AROUND.finditer(text):
        middle, unit, percent, amount, amount_unit = match.groups()
        scale = _UNITS.get((unit or "").lower(), 1.0)
        value = _value(middle) * scale
        spread = value * float(percent) / 100 if percent else _value(amount) * _UNITS.get((amount_unit or unit or "").lower(), 1.0)
        found.append((match.start(), match.end(), value - spread, value + spread, max(_decimals(middle), 2), bool(unit)))
    for match in _RANGE.finditer(text):
        low, low_unit, high, high_unit = match.groups()
        after = text[match.end():match.end() + 9]
        if re.match(r"\s?(?:%|percent|basis)", after) or any(a <= match.start() < b for a, b, *_ in found):
            continue
        scale_high = _UNITS.get((high_unit or low_unit or "").lower(), 1.0)
        scale_low = _UNITS.get((low_unit or high_unit or "").lower(), 1.0)
        if low_unit and not high_unit:
            continue  # "$5 billion and 3 ..." is no range
        found.append((match.start(), match.end(), _value(low) * scale_low, _value(high) * scale_high,
                      max(_decimals(low), _decimals(high)) + (3 if scale_high == 1e6 else 0), bool(high_unit)))
    return sorted(found)


def _value(text: str) -> float:
    return float(text.replace(",", ""))


def _decimals(text: str) -> int:
    return len(text.split(".")[1]) if "." in text else 0


def _metric(before: str, other_eps: bool) -> Optional[str]:
    """Metric the text before a range names last, when it is revenue of the whole company or GAAP earnings per share."""
    revenue, eps = list(_REVENUE_WORD.finditer(before)), list(_EPS_WORD.finditer(before))
    if eps and (not revenue or eps[-1].start() > revenue[-1].start()):
        part = before[revenue[-1].end() if revenue else 0:]
        stated = re.search(r"(?<!non-)\bGAAP\b", part, re.I)
        clean = re.sub(r"\bnon-GAAP\b.*$", "", part, flags=re.I) if stated and not part.lower().startswith("non-gaap") else part
        if _NOT_EPS.search(clean) or (other_eps and not stated) or re.search(r"non-GAAP", part, re.I):
            return None
        return EPS
    if revenue:
        words = re.findall(r"[\w-]+", before[:revenue[-1].start()])
        last = words[-1].lower() if words else ""
        if not (last in _TOTAL or re.fullmatch(r"(?:fy)?\d{2,4}|q[1-4]", last)):
            return None
        return None if _NOT_REVENUE.search(before[max(revenue[-1].start() - 25, 0):]) else REVENUE
    return None


def promises(exhibits: Sequence[Sequence[str]]) -> List[Promise]:
    """Ranges for the next quarter and the running fiscal year that are read without doubt."""
    now = reported_quarter(exhibits)
    if not now:
        return []
    allowed = next_periods(now)
    other_eps = any(_OTHER_EPS.search(block) for blocks in exhibits for block in blocks)
    found: Dict[Tuple[str, Period], Dict[Tuple[float, float], Promise]] = {}
    for blocks in exhibits:
        for i, block in enumerate(blocks):
            if len(block) > MAX_BLOCK:
                continue
            context, above = "", blocks[max(i - 8, 0):i]
            for sentence in sentences(block):
                read = [found_one for part in sentence.split(";") for found_one in _read(part, context, above, allowed, other_eps)]
                context = sentence if periods(sentence) or _WEEKS.search(sentence) else context
                for promise in read:
                    found.setdefault((promise.metric, promise.period), {}).setdefault((promise.low, promise.high), promise)
    return [next(iter(ranges.values())) for ranges in found.values() if len(ranges) == 1]  # two different ranges: doubt


def _read(sentence: str, context: str, above: Sequence[str], allowed: Sequence[Period], other_eps: bool) -> List[Promise]:
    amounts = _amounts(sentence)
    if " | " in sentence:  # one range, or the same in both columns; two may be the earlier and the new one
        amounts = amounts[:1] if len({(low, high) for _, _, low, high, *_ in amounts}) == 1 else []
    out, start = [], 0
    for begin, end, low, high, digits, unit in amounts:
        before, start = sentence[start:begin], end
        metric = _metric(before, other_eps)
        if not metric or _EARLIER.search(before) or not 0 < low < high or high > 1.5 * low:
            continue
        period = _period(sentence[:end], sentence[end:end + 40], context, above, allowed)
        if not period:
            continue
        if metric == REVENUE:
            if not unit:
                label = _LABEL_UNIT.search(before)
                if not label:
                    continue
                scale = _UNITS[label.group(1).lower().rstrip("s")]
                low, high, digits = low * scale, high * scale, digits + (3 if scale == 1e6 else 0)
        elif unit:
            continue
        out.append(Promise(metric, period, low, high, digits, _strip(sentence)[:QUOTE_LENGTH]))
    return out


def _period(text: str, after: str, context: str, above: Sequence[str], allowed: Sequence[Period]) -> Optional[Period]:
    """
    The one period the text names; else the one of the last sentence before it in the paragraph that names any; else the one of
    the closest heading above. It must be a period that counts, and the words behind the range must not contradict it.
    """
    source = text if periods(text) or _WEEKS.search(text) else context
    future = bool(_FUTURE.search(text) or _FUTURE.search(context))
    if not source:
        for block in reversed(above):
            if periods(block):
                if len(block) > 160:
                    return None  # a paragraph about some period, no heading
                source = block
                future = future or any(_FUTURE.search(b) for b in above if len(b) <= 160)
                break
    named = periods(source)
    if len(named) != 1 or _WEEKS.search(source) or not future:
        return None
    quarter, year = named[0]
    if re.search(r"\bfor the (?:full |fiscal )?year\b" if quarter else r"\bfor the (?:\w+ )?quarter\b", after, re.I):
        return None
    return next((p for p in allowed if p.quarter == quarter and year in (None, p.year)), None)


# ---------------------------------------------------------------------------
# What came
# ---------------------------------------------------------------------------
_QUARTER_DAYS = 365.25 / 4


def flow_facts(facts: Dict[str, Any], concept: str) -> pd.DataFrame:
    """Amounts of a concept as first reported: start, end, days, value."""
    units = ((facts.get("facts") or {}).get("us-gaap") or {}).get(concept, {}).get("units", {})
    rows = [(e["start"], e["end"], float(e["val"]), e.get("filed", "")) for e in units.get("USD") or units.get("USD/shares") or []
            if e.get("start") and e.get("end") and str(e.get("form", "")).startswith("10-")]
    frame = pd.DataFrame(rows, columns=["start", "end", "value", "filed"]).sort_values("filed", kind="stable")
    frame = frame.drop_duplicates(["start", "end"], keep="first")
    frame["start"], frame["end"] = pd.to_datetime(frame["start"]), pd.to_datetime(frame["end"])
    frame["days"] = (frame["end"] - frame["start"]).dt.days
    return frame.reset_index(drop=True)


def _amount(frame: pd.DataFrame, end: pd.Timestamp, yearly: bool, subtract: bool) -> Optional[float]:
    """Amount of the quarter or year that ends around ``end``; a fourth quarter is the year less nine months."""
    near = frame[(frame["end"] - end).abs() <= pd.Timedelta(days=14)]
    year = near[near["days"].between(350, 380)]
    if yearly:
        return float(year["value"].iloc[0]) if len(year) else None
    quarter = near[near["days"].between(80, 100)]
    if len(quarter):
        return float(quarter["value"].iloc[0])
    if subtract and len(year):
        nine = frame[(frame["start"] == year["start"].iloc[0]) & frame["days"].between(255, 290)]
        if len(nine):
            return float(year["value"].iloc[0] - nine["value"].iloc[0])
    return None


def quarter_end(facts: Dict[str, Any], filed: str, quarter: int) -> Optional[pd.Timestamp]:
    """End of the quarter a release of ``filed`` reports; None when the calendar does not confirm the quarter named in it."""
    ends = sorted({end for concept in sec_edgar.ANNUAL_CONCEPTS["Net income"]
                   for end in (lambda f: f.loc[f["days"].between(350, 380), "end"])(flow_facts(facts, concept))})
    day = pd.Timestamp(filed) - pd.Timedelta(days=5)
    before = [end for end in ends if end <= day]
    if not before:
        return None
    passed = int((day - before[-1]).days // _QUARTER_DAYS)
    if passed > 5 or (passed % 4 or 4) != quarter:
        return None
    return before[-1] + pd.Timedelta(days=passed * _QUARTER_DAYS)


def delivered(facts: Dict[str, Any], promise: Promise, end: pd.Timestamp, now: Period) -> List[float]:
    """Reported figures for the promised period, one per reporting concept; empty while it is not reported."""
    ahead = 1 if promise.period.quarter else 4 - now.quarter % 4
    target = end + pd.Timedelta(days=ahead * _QUARTER_DAYS)
    values = []
    for concept in sec_edgar.ANNUAL_CONCEPTS[promise.metric]:
        value = _amount(flow_facts(facts, concept), target, not promise.period.quarter, promise.metric == REVENUE)
        if value is not None:
            values.append(value)
    return values


def verdict(promise: Promise, value: float) -> str:
    """"Below", "Inside" or "Above", at the precision in which companies speak."""
    if promise.metric == EPS:
        scale, digits = 1.0, 2
    else:
        scale, digits = 1e9, max(promise.digits, 1)
    low, high, actual = (round(v / scale, digits) for v in (promise.low, promise.high, value))
    return "Below" if actual < low else "Above" if actual > high else "Inside"


def track_record(releases: Sequence[Dict[str, Any]], facts: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    One row per promise, newest first: ``filed, url, metric, period, low, high, quote, actual, result``. Of the ranges for one
    fiscal year the earliest counts, and none that is given after the third quarter: later ones know most of the year.
    ``result`` is None while the figure is missing or unclear.
    """
    rows: Dict[Tuple[str, Period], Dict[str, Any]] = {}
    for release in sorted(releases, key=lambda r: r["filed"]):
        exhibits = release["exhibits"] or []
        now = reported_quarter(exhibits)
        end = quarter_end(facts, release["filed"], now.quarter) if now else None
        if not now or end is None:
            continue
        for promise in promises(exhibits):
            key = (promise.metric, promise.period)
            if key in rows or (promise.period.quarter == 0 and now.quarter == 3):  # three quarters of that year are known
                continue
            last = _amount_before(facts, promise, end, now)
            middle = (promise.low + promise.high) / 2
            if last and not 0.4 <= middle / last <= 2.5:
                continue  # a part of the company, a wrong unit or the wrong period
            values = delivered(facts, promise, end, now)
            results = {verdict(promise, value) for value in values}
            rows[key] = {"filed": release["filed"], "url": release["url"], "metric": promise.metric, "period": promise.period.label,
                         "low": promise.low, "high": promise.high, "quote": promise.quote, "actual": values[0] if values else None,
                         "result": results.pop() if len(results) == 1 else None}
    return sorted(rows.values(), key=lambda r: (r["filed"], r["period"], r["metric"]), reverse=True)


def _amount_before(facts: Dict[str, Any], promise: Promise, end: pd.Timestamp, now: Period) -> Optional[float]:
    """The same metric one year before the promised period; for a fourth quarter without its own figure a quarter of that year."""
    before = end - pd.Timedelta(days=365.25)
    values = delivered(facts, promise, before, now)
    if values or promise.period.quarter != 4:
        return values[0] if values else None
    year = _amount_of_year(facts, promise.metric, before + pd.Timedelta(days=_QUARTER_DAYS))
    return year / 4 if year else None


def _amount_of_year(facts: Dict[str, Any], metric: str, end: pd.Timestamp) -> Optional[float]:
    amounts = (_amount(flow_facts(facts, concept), end, True, False) for concept in sec_edgar.ANNUAL_CONCEPTS[metric])
    return next((amount for amount in amounts if amount), None)


def company_facts(ticker: str) -> Dict[str, Any]:
    """Reported figures of the company from SEC; empty when it has none."""
    cik = sec_edgar.get_cik(ticker)
    return sec_edgar.get_company_facts(cik) if cik else {}
