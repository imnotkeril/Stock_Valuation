"""
Figures of the last twelve months at the end of every quarter, from the figures companies tag for SEC.

A quarterly report holds the months since the start of the fiscal year, so twelve months are: last fiscal year, plus this
year so far, less the same months of last year. The three parts stand in different filings. When one of them was restated
in between (a business was sold, a rule changed) the sum would mix two definitions, and the figure is missing instead.

``known(day)`` shows only what had been filed by that day, so an older report is read with the figures of its time.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Iterator, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.utils import report_facts

REPORT_FORMS = ("10-K", "10-KT", "10-Q", "20-F", "40-F")
FORMS = frozenset(form + tail for form in REPORT_FORMS for tail in ("", "/A"))
#: Parts of a sum that differ by more than this between two filings follow different definitions
RESTATED = 0.02
_PART_DAYS = (75, 329)
_QUARTER_DAYS = (75, 120)  # some shops count twelve or sixteen weeks
_SAME_SPAN_DAYS = 10
_ALWAYS = "9999"
_SHARES = "diluted_shares"  # an average, so it can not be added up over quarters

Entries = Dict[str, Tuple[str, float]]  # filing -> (filed, value)


@dataclass(frozen=True)
class Report:
    """One annual or quarterly report; ``filed`` is empty for statements that come without a filing."""

    end: pd.Timestamp
    filed: str
    form: str
    url: str = ""

    @property
    def annual(self) -> bool:
        return not self.form.startswith("10-Q")

    @property
    def label(self) -> str:
        return f"{'Year' if self.annual else 'Quarter'} to {self.end:%b %d, %Y}"


class TrailingYears(rf.SecYears):
    """:class:`red_flags.SecYears` with a value at every quarter end."""

    def __init__(self, facts: Sequence[Mapping[str, Any]]):
        #: concept -> end -> start -> entries
        self.spans: Dict[str, Dict[pd.Timestamp, Dict[pd.Timestamp, Entries]]] = {}
        #: concept -> day -> entries
        self.points: Dict[str, Dict[pd.Timestamp, Entries]] = {}
        self.known_on = _ALWAYS
        self._registrants: Dict[str, int] = {}
        self._filings: Dict[str, Tuple[str, str]] = {}  # filing -> (form, filed)
        days: Dict[str, pd.Timestamp] = {}

        def day(text: str) -> pd.Timestamp:
            if text not in days:
                days[text] = pd.Timestamp(text)
            return days[text]

        concepts = {c for names in rf.CONCEPTS.values() for c in names}
        for company in facts:
            tagged = company.get("facts", {}).get("us-gaap", {})
            for concept in concepts & set(tagged):
                units = tagged[concept].get("units", {})
                for row in units.get("USD") or units.get("shares") or []:
                    if row.get("form") not in FORMS or not row.get("end"):
                        continue
                    accession, filed = str(row.get("accn")), str(row.get("filed") or "")
                    self._registrants.setdefault(accession, int(company.get("cik") or 0))
                    self._filings.setdefault(accession, (row["form"], filed))
                    if row.get("start"):
                        store = self.spans.setdefault(concept, {}).setdefault(day(row["end"]), {}).setdefault(day(row["start"]), {})
                    else:
                        store = self.points.setdefault(concept, {}).setdefault(day(row["end"]), {})
                    store[accession] = (filed, float(row["val"]))

    def known(self, filed: str) -> "TrailingYears":
        """The same company as it was known on a day (ISO date)."""
        view = copy.copy(self)
        view.known_on = filed or _ALWAYS
        return view

    @property
    def filing_days(self) -> List[str]:
        """Days on which reports were filed (ISO dates), oldest first."""
        return sorted({filed for _, filed in self._filings.values() if filed})

    # -- ends and reports -------------------------------------------------------------------------------------------
    @property
    def ends(self) -> List[pd.Timestamp]:
        return sorted({end for end, _ in self._result_ends()})

    def _result_ends(self) -> Iterator[Tuple[pd.Timestamp, str]]:
        """Ends of the periods with a result, with the filings that tell it."""
        for item in ("net_income", "operating_cash_flow"):
            for concept in rf.FLOWS[item]:
                for end, starts in self.spans.get(concept, {}).items():
                    for start, entries in starts.items():
                        if (end - start).days >= _PART_DAYS[0]:
                            yield from ((end, a) for a, (filed, _) in entries.items() if filed <= self.known_on)

    def reports(self, count: int = 8) -> List[Report]:
        """The last reports, newest first; one per period, the first filing about it."""
        latest: Dict[str, pd.Timestamp] = {}
        for end, accession in self._result_ends():
            latest[accession] = max(end, latest.get(accession, end))
        first: Dict[pd.Timestamp, Tuple[str, str]] = {}
        for accession, end in latest.items():
            form, filed = self._filings[accession]
            if form in REPORT_FORMS:
                first[end] = min((filed, accession), first.get(end, (_ALWAYS, "")))
        return [Report(end, filed, self._filings[a][0], self._page(a))
                for end, (filed, a) in sorted(first.items(), reverse=True)[:count]]

    def _page(self, accession: str) -> str:
        registrant = self._registrants.get(accession)
        return (f"https://www.sec.gov/Archives/edgar/data/{registrant}/{accession.replace('-', '')}/{accession}-index.htm"
                if registrant else "")

    def link(self, end: pd.Timestamp) -> str:
        return next((r.url for r in self.reports(10 ** 6) if r.end == end), "")

    # -- values -----------------------------------------------------------------------------------------------------
    def _values(self, entries: Entries) -> List[float]:
        """What the filings known by then say, the latest last."""
        return [value for _, value in sorted(e for e in entries.values() if e[0] <= self.known_on)]

    def _tagged(self, item: str, end: pd.Timestamp) -> Optional[float]:
        return next((v for c in rf.CONCEPTS.get(item, ()) if (v := self._value(item, c, end)) is not None), None)

    def _value(self, item: str, concept: str, end: pd.Timestamp) -> Optional[float]:
        if item in rf.BALANCES:
            found = self._values(self.points.get(concept, {}).get(end, {}))
            return found[-1] if found else None
        if item == _SHARES:
            spans = self._average_spans(concept, end)
            return self._values(spans[0][1])[-1] if spans else None
        return self._twelve_months(concept, end)

    def _known_spans(self, concept: str, end: pd.Timestamp) -> Dict[pd.Timestamp, Entries]:
        return {start: entries for start, entries in self.spans.get(concept, {}).get(end, {}).items() if self._values(entries)}

    def average_shares(self, end: pd.Timestamp) -> Optional[Tuple[str, float]]:
        """Diluted shares of the period with the day of the filing they stand in: that day tells their split basis."""
        for concept in rf.CONCEPTS[_SHARES]:
            if spans := self._average_spans(concept, end):
                return max(e for e in spans[0][1].values() if e[0] <= self.known_on)
        return None

    def _full_year(self, concept: str, end: pd.Timestamp) -> Optional[Tuple[pd.Timestamp, Entries]]:
        return next(((s, e) for s, e in self._known_spans(concept, end).items() if rf._full_year_apart(end, s)), None)

    def _average_spans(self, concept: str, end: pd.Timestamp) -> List[Tuple[pd.Timestamp, Entries]]:
        """The fiscal year first, else the shortest span: the average of the last quarter."""
        spans = [(s, e) for s, e in self._known_spans(concept, end).items() if (end - s).days >= _PART_DAYS[0]]
        return sorted(spans, key=lambda x: (not rf._full_year_apart(end, x[0]), (end - x[0]).days))

    def _twelve_months(self, concept: str, end: pd.Timestamp) -> Optional[float]:
        year = self._full_year(concept, end)
        if year:
            return self._values(year[1])[-1]
        parts = [(s, e) for s, e in self._known_spans(concept, end).items() if _PART_DAYS[0] <= (end - s).days <= _PART_DAYS[1]]
        if not parts:
            return None
        start, so_far = min(parts, key=lambda x: x[0])
        ends = self.spans[concept]
        before = next((e for e in sorted(ends, reverse=True) if 0 <= (start - e).days <= 7 and self._full_year(concept, e)), None)
        if before is None:
            return None
        year_start, year_values = self._full_year(concept, before)
        same = next((entries for e in ends if rf._full_year_apart(end, e)
                     for s, entries in self._known_spans(concept, e).items()
                     if abs((s - year_start).days) <= _SAME_SPAN_DAYS and abs((e - s).days - (end - start).days) <= _SAME_SPAN_DAYS), None)
        if same is None:
            return None
        found = [self._values(entries) for entries in (year_values, so_far, same)]
        if any(abs(values[0] - values[-1]) > RESTATED * abs(values[-1]) for values in found):
            return None
        return found[0][-1] + found[1][-1] - found[2][-1]

    def quarter(self, concept: str, end: pd.Timestamp) -> Optional[float]:
        """The quarter alone. No report tells the last quarter of a fiscal year: it is the year less its first nine months."""
        def quarter_long(days: int) -> bool:
            return _QUARTER_DAYS[0] <= days <= _QUARTER_DAYS[1]

        alone = next((e for s, e in self._known_spans(concept, end).items() if quarter_long((end - s).days)), None)
        if alone:
            return self._values(alone)[-1]
        year = self._full_year(concept, end)
        if not year:
            return None
        rest = next((entries for e in self.spans[concept] if quarter_long((end - e).days)
                     for s, entries in self._known_spans(concept, e).items() if abs((s - year[0]).days) <= _SAME_SPAN_DAYS), None)
        if rest is None:
            return None
        found = [self._values(year[1]), self._values(rest)]
        if any(abs(values[0] - values[-1]) > RESTATED * abs(values[-1]) for values in found):
            return None
        return found[0][-1] - found[1][-1]

    def quarter_pair(self, item: str, end: pd.Timestamp) -> Tuple[Optional[float], Optional[float]]:
        """An amount of the quarter and of the same quarter a year before, both from one concept when it has both."""
        first: Tuple[Optional[float], Optional[float]] = (None, None)
        before = self._year_before(end)
        for concept in rf.CONCEPTS.get(item, ()):
            now = self.quarter(concept, end)
            then = self.quarter(concept, before) if before is not None else None
            if None not in (now, then):
                return now, then
            if now is not None and first[0] is None:
                first = (now, None)
        return first

    def pair(self, item: str, end: pd.Timestamp) -> Optional[Tuple[float, float]]:
        """
        Values at ``end`` and a year before. A fiscal year and a share count come from one filing that has both, so splits and
        new definitions do not look like growth; for other quarters each side is its own sum of twelve months.
        """
        if item in ("debt", "current_borrowings"):
            earlier = self._year_before(end)
            now, before = self.level(item, end), self.level(item, earlier) if earlier is not None else None
            return None if None in (now, before) else (now, before)
        for concept in rf.CONCEPTS.get(item, ()):
            if item not in rf.BALANCES:
                spans = self._average_spans(concept, end)[:1] if item == _SHARES else [y for y in [self._full_year(concept, end)] if y]
                if spans:
                    both = self._in_one_filing(concept, end, *spans[0])
                    if both:
                        return both
                    continue
            for e in sorted((e for e in (self.points if item in rf.BALANCES else self.spans).get(concept, {})
                             if rf._full_year_apart(end, e)), key=lambda e: abs((end - e).days - 365)):
                now, before = self._value(item, concept, end), self._value(item, concept, e)
                if None not in (now, before):
                    return now, before
        return None

    def _in_one_filing(self, concept: str, end: pd.Timestamp, start: pd.Timestamp, entries: Entries) -> Optional[Tuple[float, float]]:
        found = []
        for e, starts in self.spans[concept].items():
            if not rf._full_year_apart(end, e):
                continue
            for s, earlier in starts.items():
                if abs((e - s).days - (end - start).days) <= _SAME_SPAN_DAYS:
                    found += [(entries[a][0], entries[a][1], earlier[a][1]) for a in entries
                              if a in earlier and entries[a][0] <= self.known_on]
        return max(found)[1:] if found else None

    def _year_before(self, end: pd.Timestamp) -> Optional[pd.Timestamp]:
        found = [e for e in self.ends if rf._full_year_apart(end, e)]
        return min(found, key=lambda e: abs((end - e).days - 365)) if found else None

    def year(self, end: pd.Timestamp, kinds: FrozenSet[str] = frozenset()) -> rf.Year:
        """The twelve months to ``end`` with the same day of the years before as its history."""
        history, day = [], end
        while (day := self._year_before(day)) is not None:
            history.append(day)
        return rf.Year(self, end, kinds, tuple(history))


@dataclass(frozen=True)
class Figures:
    """What is known about the results of a company: the figures tagged for SEC, then the annual statements of Yahoo."""

    sec: TrailingYears
    yahoo: rf.YahooYears
    kinds: FrozenSet[str]

    def reports(self, count: int = 8) -> List[Report]:
        """Reports filed with SEC, newest first; without them (foreign companies, no connection) the annual statements."""
        found = self.sec.reports(count)
        return found or [Report(end, "", "Annual statements") for end in reversed(self.yahoo.ends)][:count]

    def years(self, report: Report) -> List[rf.Year]:
        """The twelve months to the end of a report through each source, with the figures filed by that day."""
        sec = self.sec.known(report.filed)
        found = [sec.year(report.end, self.kinds)] if report.end in sec.ends else []
        yahoo = rf.year_of(self.yahoo, report.end, self.kinds) if report.annual else None
        return found + ([yahoo] if yahoo else [])


def load_figures(ticker: str, financial_data: Optional[Mapping[str, Any]], company_info: Optional[Mapping[str, Any]]) -> Figures:
    """:class:`Figures` of a company; needs the network only when the SEC figures are not in the cache of the day."""
    info = company_info or {}
    return Figures(TrailingYears(report_facts.get_facts(ticker)), rf.YahooYears(financial_data or {}),
                   rf.company_kinds(info.get("sector"), info.get("industry")))
