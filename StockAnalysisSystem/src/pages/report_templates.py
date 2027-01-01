"""
Note after a report, comparison of companies and sector overview as documents (SPEC F70).

Like the dossier they only arrange what the pages already count: the page After the Report, Passports of Peer Comparison and
the Guide of Sector Analysis. Every table and chart has its source and date, a part that fails says so.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from StockAnalysisSystem.src.industry import sector_metrics as sm
from StockAnalysisSystem.src.industry.universe import MARKET_BENCHMARK, get_sector_etf
from StockAnalysisSystem.src.models import report_review as review
from StockAnalysisSystem.src.pages.company_analysis import after_report_panel as after
from StockAnalysisSystem.src.pages.company_analysis.opinions.brokers_panel import load_brokers
from StockAnalysisSystem.src.pages.company_analysis.opinions.company_panel import record_table
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import fmt_money, fmt_pct, fmt_price
from StockAnalysisSystem.src.pages.company_analysis.sector_valuation import base_valuation
from StockAnalysisSystem.src.pages.comparison import peer_passports as peers
from StockAnalysisSystem.src.pages.comparison import sector_guide
from StockAnalysisSystem.src.pages.dossier import DISCLAIMER, NONE, chapter, clean, day_text, missing, part, text_frame
from StockAnalysisSystem.src.pages.screening.market_screener import load_scorecard
from StockAnalysisSystem.src.utils import filing_facts, journal, sec_edgar, sec_events
from StockAnalysisSystem.src.utils.export import (
    PERFORMANCE_LABELS,
    ChartSpec,
    Report,
    ReportSection,
    format_value,
    price_performance,
)
from StockAnalysisSystem.src.utils.financial_data import to_float
from StockAnalysisSystem.src.utils.report_layout import SOURCES

Part = Optional[ReportSection]
Step = Callable[[float, str], None]

#: Names and figures in the largest tables of a document
SHOWN_BROKERS, SHOWN_RISKS, RISK_EXCERPT, WHOLE = 10, 3, 260, 150
RANKED, LEADERS, NAMED, TOP_RATED = 4, 5, 10, 10
FULL_YEAR = 355


def _quiet(share: float, text: str) -> None:
    """No progress bar."""


def _today() -> str:
    return day_text(date.today())


def _sources() -> ReportSection:
    return ReportSection(SOURCES, text=["“No data” means that the source has no figure; it never means zero."])


def _sentence(text: str) -> str:
    return text if text.endswith((".", "!", "?")) else f"{text}."


# ---------------------------------------------------------------------------
# Note after a report
# ---------------------------------------------------------------------------
WHAT_HAPPENED = "What the report brought"


@dataclass
class Note:
    """One report of one company."""

    ticker: str
    name: str
    page: after.Page

    def statements(self, what: str = "reports filed with SEC") -> Dict[str, str]:
        report = self.page.report
        filed = f"{report.form} filed on {day_text(report.filed)}" if report.filed else "annual statements of Yahoo Finance"
        return {"source": f"{what}, {filed}; read {_today()}", "link": report.url or ""}

    def yahoo(self, what: str) -> Dict[str, str]:
        return {"source": f"Yahoo Finance, {what}, {_today()}", "link": f"https://finance.yahoo.com/quote/{self.ticker}/analysis"}


def load_note(ticker: str, place: int = 0) -> Note:
    """The report at ``place``, 0 is the last one; :class:`LookupError` when it can not be read."""
    bundle = peers.load_bundle(ticker)
    if bundle is None:
        raise LookupError(f"No data is available for {ticker}.")
    figures, moments, reactions = after.load_moments(ticker, bundle["financial_data"], bundle["info"])
    if place >= len(moments):
        raise LookupError(f"Only {len(moments)} reports of {ticker} could be read." if moments else f"No report of {ticker} could be read.")
    return Note(ticker, str(bundle["info"].get("name") or ticker), after.page_of(ticker, figures, moments, reactions, place))


def _result_lines(n: Note) -> Tuple[str, List[review.Line]]:
    """The quarter when it is known, else the fiscal year."""
    found = review.results(n.page.figures, n.page.report)
    return ("quarter", found["quarter"]) if found["quarter"] else ("fiscal year", found["year"])


def _results(n: Note) -> Any:
    found = review.results(n.page.figures, n.page.report)
    shown = [(name, found[key]) for key, name in (("quarter", "The quarter"), ("year", "The fiscal year")) if found[key]]
    parts = [part(f"{name} to {n.page.report.end:%b %d, %Y}", [after.estimate_text(n.page)] if i == 0 else [], after.results_table(lines), source=n.statements())
             for i, (name, lines) in enumerate(shown)]
    return parts or missing("Results", "the figures of this report could not be read.")


def _deviations(n: Note) -> Part:
    found, title = review.deviations(n.page.figures, n.page.report), "What changed more than usual"
    if not found:
        return missing(title, f"a norm needs the quarterly reports of about {review.MIN_CHANGES + 2} periods in a row with SEC.")
    table = after.deviation_table(found).drop(columns="How it is counted")
    table["Times the usual change"] = table["Times the usual change"].map("{:.1f}".format)
    return part(title, ["Revenue, profit and cash cover twelve months. The usual change is the middle one of up to "
                        f"{review.NORM_REPORTS} earlier reports. A large number says that something moved, not whether that is good."], table,
                ChartSpec("rows", {d.metric.name: round(d.times, 1) for d in found}, "Times the usual change", marks={"Usual": 1.0}), source=n.statements())


def _promises(n: Note) -> Part:
    found, problem = after.find_promises(n.page)
    title = "Promises of the company"
    if found is None:
        return missing(title, problem)
    table = record_table(found.due).astype(str) if found.due else None
    words = [] if found.due else [f"No earlier range for revenue or earnings per share of {found.period or 'this period'} could be read without doubt."]
    words += ["The release says about the future:", *(f'"{quote}"' for quote in found.quotes[:5])] if found.quotes else \
        ["The release gives no numeric forecast." if found.readable else f"{NONE} on the future: the release consists of slides or pictures."]
    release = n.page.now.release
    return part(title, words, table, source={"source": f"results release filed with SEC on {day_text(release['filed'])}", "link": release["url"]}, wide=True)


def _flags(n: Note) -> Part:
    earlier = n.page.earlier.report if n.page.earlier else None
    changes, title = review.flag_changes(n.page.figures, n.page.report, earlier), "Red flags"
    if changes is None:
        return missing(title, "there is no report before this one to compare with.")
    rows = [{"What happened": what, "Check": check.name, "Before": old.state, "Now": new.state, "Figure": clean(new.detail or new.figure)}
            for what, group in (("Appeared or got worse", changes.came), ("Went or got better", changes.went), ("Stays", changes.stay)) for check, old, new in group]
    words = [f"{len(changes.came)} appeared or got worse, {len(changes.went)} went or got better, {len(changes.stay)} stay. The limits are rules of thumb, "
             "not tested on history.", f"{NONE}: {', '.join(c.name for c in changes.unknown)}." if changes.unknown else ""]
    return part(title, words, text_frame(rows), source=n.statements("twelve months to this report against the report before"))


def _filed(n: Note) -> Part:
    earlier = n.page.earlier.report if n.page.earlier else None
    found, title = review.filed_between(sec_events.get_events(n.ticker, after.EVENT_YEARS), n.page.report, earlier), "Documents filed since the report before"
    if found is None:
        return missing(title, "the list of documents filed between the two reports could not be read.")
    if found.empty:
        return part(title, ["Nothing unusual."], source=n.statements("list of filings at SEC"))
    rows = [{"Filed": day_text(e.filed), "Event": e.event, "Document": e.url} for e in found.head(8).itertuples()]
    return part(title, table=text_frame(rows), source=n.statements("list of filings at SEC"))


def _risks(n: Note) -> Part:
    if n.page.report.form not in ("10-K", "10-KT") or not sec_edgar.is_configured():
        return None
    title, facts = "New risks in the annual report", filing_facts.get_risk_changes(n.ticker, n.page.report.filed)
    risks = (facts or {}).get("risks") or {}
    if not risks.get("available"):
        return missing(title, "the risk factors of two annual reports are needed.")
    whole = [text for text in risks["added"] if len(text) > WHOLE and text[0].isupper()][:SHOWN_RISKS]
    shown = [text if len(text) <= RISK_EXCERPT else text[:RISK_EXCERPT].rsplit(" ", 1)[0] + " ..." for text in whole]
    return part(title, [f"{len(risks['added'])} new and {len(risks['removed'])} removed paragraphs against the year before."
                        + (f" The beginning of {len(shown)} of the new ones:" if shown else ""), *(f'"{text}"' for text in shown)], source=n.statements())


def _value(n: Note) -> Part:
    return part("Our value before and after", [*after.value_lines(n.page), "A value is stored on each day the company is opened; earlier days are not counted afterwards."],
                source={"source": f"values stored by this application, read {_today()}"})


def _price(n: Note) -> Part:
    row, title = n.page.now.reaction, "Reaction of the price"
    if row is None:
        return missing(title, "no earnings date of Yahoo Finance fits this report.")
    usual = review.usual_reaction(n.page.reactions, n.page.now.published)
    rows = [{"Move": name, "This report": fmt_pct(value, signed=True) if (value := to_float(row[key])) is not None else NONE,
             "Usual size": f"{fmt_pct(usual[key])} up or down" if usual and usual.get(key) is not None else NONE} for name, key in (("First day", "move"), ("Next 5 trading days", "drift"))]
    if to_float(row.get("excess")) is not None:
        rows.append({"Move": "First day against the fund of its sector", "This report": fmt_pct(row["excess"], signed=True), "Usual size": ""})
    past = n.page.reactions[n.page.reactions["date"] <= n.page.now.published].head(9).iloc[::-1]
    moves = pd.DataFrame({"First day": past["move"].astype(float).to_numpy()}, index=[f"{pd.Timestamp(day):%b %Y}" for day in past["date"]])
    return part(title, [f"Usual is the middle size of the moves after {usual['reports']} earlier reports." if usual else "Fewer than four earlier reports, so nothing is usual yet."],
                text_frame(rows), ChartSpec("bars", moves, "Move of the price on the first day after each report", percent=True), source=n.yahoo("prices and earnings dates"))


def _brokers(n: Note) -> Part:
    history, title = load_brokers(n.ticker)["history"], "Brokers in the two weeks after"
    if history.empty or n.page.now.published is None:
        return missing(title, "no statement of a broker is known." if history.empty else "the day of the results is unknown.")
    found = review.broker_moves(history, n.page.now.published)
    rows = [{"Date": f"{r.date:%Y-%m-%d}", "Firm": r.firm, "Grade": r.grade or NONE, "Old target": fmt_price(r.old_target) if pd.notna(r.old_target) else NONE,
             "New target": fmt_price(r.target) if pd.notna(r.target) else NONE, "Change": fmt_pct(r.change, signed=True) if pd.notna(r.change) else NONE}
            for r in found.head(SHOWN_BROKERS).itertuples()]
    return part(title, [after.broker_text(n.page, found) + (f" The newest {SHOWN_BROKERS} are listed." if len(found) > SHOWN_BROKERS else "")], text_frame(rows),
                source=n.yahoo("targets and grades by firm"))


def _idea(n: Note) -> Any:
    found = []
    for idea in journal.ideas(n.ticker):
        states = review.idea_states(journal.states(idea.id), n.page.report, journal.SAME_REPORT_DAYS)
        title = f"Idea of {day_text(idea.created)}"
        if states.empty:
            found.append(missing(title, after.idea_gap(n.page, idea)))
        else:
            table = pd.DataFrame({"Condition": states["text"], "State": states["state"], "Figure": states["figure"]})
            found.append(part(title, ["Conditions the author of this document wrote down, checked against this report."], table,
                              source={"source": f"journal of the author, read {_today()}"}))
    return found


def note_conclusions(n: Note) -> str:
    """What the report brought, one sentence per line, from the figures of the note."""
    lines, (period, results) = [], _result_lines(n)

    def line(name: str) -> Optional[review.Line]:
        return next((found for found in results if found.name == name), None)
    for name in ("Revenue", "Net income"):
        if found := line(name):
            change = f", {fmt_pct(found.change, signed=True)} to the year before" if found.change is not None else ""
            lines.append(f"{name} of the {period}: {fmt_money(found.now)}{change}.")
    lines.append(after.estimate_text(n.page))
    if (odd := review.deviations(n.page.figures, n.page.report)) and odd[0].times >= 1.5:
        lines.append(f"Largest unusual change: {odd[0].metric.name}, {odd[0].metric.show(odd[0].before)} to {odd[0].metric.show(odd[0].now)}, "
                     f"{odd[0].times:.1f} times the usual change.")
    changes = review.flag_changes(n.page.figures, n.page.report, n.page.earlier.report if n.page.earlier else None)
    if changes is not None:
        came, went = (", ".join(check.name for check, _, _ in group) for group in (changes.came, changes.went))
        lines.append(f"Red flags that appeared or got worse: {came or 'none'}. Went or got better: {went or 'none'}.")
    move = after.value_move(n.page)
    if move.change is not None:
        lines.append(f"Our value moved by {fmt_pct(move.change, signed=True)}, from {fmt_price(move.before['fair_value'])} to {fmt_price(move.after['fair_value'])}.")
    row, usual = n.page.now.reaction, review.usual_reaction(n.page.reactions, n.page.now.published)
    if row is not None:
        lines.append(f"The price moved by {fmt_pct(row['move'], signed=True)} on the first day" + (f"; {fmt_pct(usual['move'])} up or down is usual." if usual else "."))
    return "\n".join(clean(text) for text in lines)


NOTE = ((WHAT_HAPPENED, (("Results", _results),)),
        ("Changes and promises", (("What changed more than usual", _deviations), ("Promises of the company", _promises))),
        ("Risks", (("Red flags", _flags), ("Documents filed since the report before", _filed), ("New risks in the annual report", _risks))),
        ("Value, price and opinions", (("Our value before and after", _value), ("Reaction of the price", _price), ("Brokers in the two weeks after", _brokers))),
        ("Ideas of the author", (("Ideas", _idea),)))


def note_document(note: Note) -> Report:
    """Two to four pages on what one report changed."""
    label = note.page.report.label
    sections = [section for title, builders in NOTE if (section := chapter(title, note, builders)).parts]
    report = Report(f"{note.name} ({note.ticker}): after the report, {label[0].lower()}{label[1:]}", "report_note", clean(after._header(note.page.now)), sections,
                    metadata={"ticker": note.ticker}, draft=note_conclusions(note), disclaimer=DISCLAIMER)
    report.lead = WHAT_HAPPENED
    return report


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
SIDE_BY_SIDE = "The companies side by side"
BEST = "Best"


@dataclass
class Peers:
    """Companies with their passports, in the order of the user."""

    bundles: Dict[str, Dict[str, Any]]
    failed: List[str] = field(default_factory=list)

    @property
    def ticker(self) -> str:
        return ", ".join(self.bundles)

    @property
    def blocks(self) -> List[Dict[str, Any]]:
        return [b["blocks"] for b in self.bundles.values()]

    def source(self, what: str) -> Dict[str, str]:
        days = [b["prices"].index[-1] for b in self.bundles.values() if len(b["prices"])]
        return {"source": f"{what}; prices of {day_text(max(days))}, counted {_today()}" if days else f"{what}; counted {_today()}"}


def load_peers(tickers: Sequence[str]) -> Peers:
    found, failed = peers.collect(list(dict.fromkeys(tickers))[:peers.MAX_COMPANIES])
    if len(found) < 2:
        raise LookupError("At least two companies with available data are needed" + (f" (no data for {', '.join(failed)})." if failed else "."))
    return Peers(found, failed)


def compared(rows: Sequence[peers.Row], companies: Sequence[str]) -> pd.DataFrame:
    """Rows as text with the best of the shown companies named; empty where neither end is better."""
    places = [peers.best_and_worst(row)[0] for row in rows]
    table = pd.DataFrame([row.texts for row in rows], columns=list(companies))
    table.insert(0, "Figure", [row.name for row in rows])
    table[BEST] = [", ".join(companies[i] for i in found) if len(found) < len(companies) else "" for found in places]
    return table


def _group(*titles: str, source: str) -> Callable[[Peers], List[ReportSection]]:
    def build(p: Peers) -> List[ReportSection]:
        return [part(title, table=compared(rows(p.blocks), list(p.bundles)), source=p.source(source), wide=True) for title, rows in peers.GROUPS if title in titles]
    return build


def _names(p: Peers) -> Part:
    rows = [{"Company": f"{b['info'].get('name') or t} ({t})", "Sector": str(b["info"].get("sector") or NONE), "Industry": str(b["info"].get("industry") or NONE),
             "Market value": fmt_money(value) if (value := to_float(b["info"].get("market_cap"))) else NONE} for t, b in p.bundles.items()]
    gaps = {t: peers._gap(b["blocks"]["value"].data["fair"], b["blocks"]["value"].data["price"]) for t, b in p.bundles.items()}
    return part("The companies", table=text_frame(rows), chart=ChartSpec("rows", gaps, "Our value against the price", percent=True),
                source=p.source("our model; company profiles from Yahoo Finance"))


def _rating_chart(p: Peers) -> Part:
    scores = pd.DataFrame({t: {row.name: figure for row in peers.rating_rows([b["blocks"]]) if (figure := row.figures[0]) is not None} for t, b in p.bundles.items()})
    if scores.empty:
        return None
    scores.index = [str(name).replace("Rating, of 100", "Rating").replace("Inside its sector", "In its sector") for name in scores.index]
    return part("Rating by part", chart=ChartSpec("bars", scores, "100 is the best company of the market", marks={"Middle of the market": 50}), source=p.source("our rating (SEC, Yahoo Finance)"))


def _sector_rows(p: Peers) -> Part:
    scheme, rows = peers.sector_rows(p.bundles)
    title = "Metrics of the sector"
    if scheme is None:
        return missing(title, "the companies belong to different sectors, whose metrics can not be compared.")
    table = compared(rows, [*p.bundles, "Sector, middle"])
    return part(title, [f"{scheme}: last fiscal year from the annual reports. The middle company is counted from companies still listed today."], table,
                source=p.source("annual reports filed with SEC"), wide=True)


def _history(p: Peers) -> List[ReportSection]:
    tables, out = peers.histories(p.bundles), []
    source = p.source("annual reports filed with SEC")
    for name in (peers.REVENUE, peers.MARGIN, peers.RETURN):
        if name == peers.REVENUE:
            table, start, left = peers.indexed(tables, name)
            title = f"{name}, {start} = 100" if start else name
            words = [f"Left out, no figure or a start at or below zero: {', '.join(left)}." if left else "",
                     "The scale shows equal percentages as equal steps." if peers.stretched(table) else ""]
        else:
            table, title, words = pd.DataFrame({t: found[peers._COLUMNS[name]] for t, found in tables.items()}).sort_index(), name, []
        table = table.astype(float).dropna(how="all")
        if table.empty:
            out.append(missing(name, "no annual figures."))
            continue
        chart = ChartSpec("bars", table.set_axis([str(year) for year in table.index]), title, percent=name != peers.REVENUE, lines=tuple(table.columns),
                          log=name == peers.REVENUE and peers.stretched(table))
        out.append(part(name, words, chart=chart, source=source))
    return out


_PERFORMANCE = ("return_1m", "return_3m", "return_6m", "return_1y", "volatility", "max_drawdown")


def _year(prices: Optional[pd.DataFrame]) -> Dict[str, Optional[float]]:
    """Figures of a price history. The pages load 365 days, a few days short of a year by trading days: then all of it is the year."""
    found = price_performance(prices)
    if found["return_1y"] is None and prices is not None and len(prices) and (prices.index[-1] - prices.index[0]).days >= FULL_YEAR:
        found["return_1y"] = found["return_total"]
    return found


def _performance(prices: Mapping[str, pd.DataFrame], title: str, source: Mapping[str, str], words: Sequence[str] = ()) -> ReportSection:
    """Returns of a year in a table and the prices from one start."""
    found = {name: _year(frame) for name, frame in prices.items() if frame is not None and len(frame)}
    if not found:
        return missing(title, "no prices.")
    rows = {"Figure": [PERFORMANCE_LABELS[key][0] for key in _PERFORMANCE],
            **{name: [NONE if figures[key] is None else format_value(figures[key], "pct") for key in _PERFORMANCE] for name, figures in found.items()}}
    return part(title, words, pd.DataFrame(rows), ChartSpec("line", {name: prices[name]["Close"] for name in found}, "Price, start = 100", normalize=True), source=source, wide=True)


def comparison_conclusions(p: Peers) -> str:
    """Best and worst of the shown companies in the main rows, and who is best most often."""
    rows = [row for _, build in peers.GROUPS for row in build(p.blocks)]
    companies, lines = list(p.bundles), []
    for name in ("Our value against the price", "Companies of this size that did it", "Rating, of 100", "Serious flags", "Against the price"):
        row = next((r for r in rows if r.name == name), None)
        best, worst = peers.best_and_worst(row) if row else ([], [])
        if best:
            title = {"Companies of this size that did it": "Companies of this size that grew as the price needs", "Against the price": "Middle broker target against the price"}.get(name, name)
            lines.append(f"{title}: best {_who(row, best, companies)}, worst {_who(row, worst, companies)}.")
    marked = [best for row in rows if (best := peers.best_and_worst(row)[0])]
    if marked:
        counts = {company: sum(i in best for best in marked) for i, company in enumerate(companies)}
        lines.append("Best of the shown companies, in rows: " + ", ".join(f"{company} {n}" for company, n in sorted(counts.items(), key=lambda c: -c[1]))
                     + f" of {len(marked)}. The rows are not equally important.")
    return "\n".join(lines)


def _who(row: peers.Row, places: Sequence[int], companies: Sequence[str]) -> str:
    return f"{', '.join(companies[i] for i in places)} ({row.texts[places[0]]})"


COMPARISON = (
    (SIDE_BY_SIDE, (("The companies", _names),)),
    ("Value", (("Value", _group("Value", "What the price needs", source="our model on statements of Yahoo Finance; past growth from SEC")),)),
    ("Quality", (("Rating", _group("Rating, 100 is the best", source="our rating (SEC, Yahoo Finance)")), ("Rating by part", _rating_chart),
                 ("Metrics of the sector", _sector_rows), ("Investment styles", _group("Investment styles", source="our rating (SEC, Yahoo Finance)")))),
    ("Risks", (("Red flags", _group("Red flags", source="annual statements and documents filed with SEC")),)),
    ("Opinions and reports", (("Opinions", _group("Who thinks what", "Reports", source="Yahoo Finance; known investors from forms 13F at SEC")),)),
    ("History", (("History", _history),
                 ("Price over a year", lambda p: _performance({t: b["prices"] for t, b in p.bundles.items()}, "Price over a year", p.source("Yahoo Finance"))))))


def comparison_document(p: Peers, step: Step = _quiet) -> Report:
    """Four to eight pages on two to six companies."""
    sections = []
    for i, (title, builders) in enumerate(COMPARISON):
        step(i / len(COMPARISON), title)
        sections.append(chapter(title, p, builders))
    report = Report(f"Comparison: {p.ticker}", "comparison", "“Best” compares the shown companies with each other only", [*sections, _sources()],
                    metadata={"tickers": list(p.bundles), **({"missing": p.failed} if p.failed else {})}, draft=comparison_conclusions(p), disclaimer=DISCLAIMER, contents=True)
    report.lead = SIDE_BY_SIDE
    return report


# ---------------------------------------------------------------------------
# Sector
# ---------------------------------------------------------------------------
ONE_PAGE = "The sector on one page"


@dataclass
class Sector:
    """A set of metrics with its companies; ``fund`` and ``market`` are a year of prices."""

    scheme: str
    table: pd.DataFrame
    day: str
    trouble: Dict[str, Tuple[int, int]]
    fund_name: str
    fund: pd.DataFrame
    market: pd.DataFrame
    count: int = 12
    smallest: float = 1e9
    values: Dict[str, Tuple[Optional[float], Optional[float]]] = field(default_factory=dict)  # ticker -> our value, price

    @property
    def ticker(self) -> str:
        return self.scheme

    @property
    def guide(self) -> sector_guide.Guide:
        return sector_guide.GUIDES[self.scheme]

    @property
    def cards(self) -> pd.DataFrame:
        """Rating and its metrics for the companies of the sector, the largest first."""
        cards = load_scorecard()
        found = cards.loc[cards.index.intersection(self.table.index)]
        return found.sort_values("market_cap", ascending=False)

    @property
    def metrics(self) -> List[sm.Metric]:
        return [m for m in sm.METRICS[self.scheme] if m.key in self.table and self.table[m.key].notna().sum() >= sm.MIN_COMPANIES]

    def source(self, what: str = "annual reports filed with SEC") -> Dict[str, str]:
        return {"source": f"{what}, last fiscal year; prices of {self.day} from Yahoo Finance"}


def load_sector(scheme: str, prices: Callable[[str], pd.DataFrame], count: int = 12, value: bool = False, step: Step = _quiet) -> Sector:
    """Companies of the sector out of the universe on this computer; with ``value`` our value of the ``count`` largest is counted."""
    table, day, _, trouble = sector_guide.sector_data(scheme)
    if table.empty:
        raise LookupError(f"No figures of the sector {scheme}. They need the company universe: open Market Screener and download it once.")
    fund = get_sector_etf("Financials" if scheme in sm.FINANCIALS else scheme) or ""
    found = Sector(scheme, table, day, trouble, fund, prices(fund) if fund else pd.DataFrame(), prices(MARKET_BENCHMARK), count)
    if value:
        largest = list(found.cards.index[:count])
        for i, ticker in enumerate(largest):
            step(i / len(largest), f"Our value of {ticker}")
            bundle = peers.load_bundle(ticker)
            result = base_valuation(ticker, bundle["financial_data"], bundle["info"]) if bundle else {}
            found.values[ticker] = to_float(result.get("value_per_share")), to_float(result.get("current_price"))
    return found


def _middle(cards: pd.DataFrame, column: str) -> Optional[float]:
    values = pd.to_numeric(cards[column], errors="coerce").dropna() if column in cards else pd.Series(dtype=float)
    return float(values.median()) if len(values) >= sm.MIN_COMPANIES else None


def _sector_facts(s: Sector) -> Part:
    cards = s.cards
    caps = pd.to_numeric(s.table["market_cap"], errors="coerce").dropna().sort_values(ascending=False)
    everyone = load_scorecard()

    def row(name: str, column: str, show: Callable[[float], str]) -> Dict[str, str]:
        own, market = _middle(cards, column), _middle(everyone, column)
        return {"Figure": name, "The sector": NONE if own is None else show(own), "All sectors": NONE if market is None else show(market)}
    rows = [{"Figure": "Companies", "The sector": str(len(s.table)), "All sectors": str(len(everyone))},
            {"Figure": "Market value together", "The sector": fmt_money(float(caps.sum())), "All sectors": fmt_money(float(pd.to_numeric(everyone["market_cap"]).sum()))},
            {"Figure": "Share of the five largest", "The sector": fmt_pct(float(caps.head(5).sum() / caps.sum())), "All sectors": ""},
            row("P/E of profitable companies, middle", "pe", lambda v: f"{v:.1f}"), row("Free cash flow yield, middle", "fcf_yield", fmt_pct),
            row("Growth of revenue in 3 years, a year, middle", "revenue_growth_3y", fmt_pct), row("Return on equity, middle", "roe", fmt_pct),
            row("Price over a year, middle", "return_1y", lambda v: fmt_pct(v, signed=True)), row("Volatility of a year, middle", "volatility_1y", fmt_pct)]
    largest = {f"{name} ({t})": cap / 1e9 for t, name, cap in zip(caps.index[:10], s.table.loc[caps.index[:10], "name"], caps)}
    return part("The sector in figures", ["US-listed companies that file with SEC in dollars. Only companies still listed today."], text_frame(rows),
                ChartSpec("rows", largest, "Largest companies by market value", "USD billions", prefix="$"), source=s.source())


def _fund(s: Sector) -> Part:
    title = "The fund of the sector against the market"
    if s.fund is None or s.fund.empty:
        return missing(title, "no prices of a fund of this sector.")
    words = ["The fund holds banks, insurers and other financial companies together."] if s.scheme in sm.FINANCIALS else []
    return _performance({s.fund_name: s.fund, MARKET_BENCHMARK: s.market}, title,
                        {"source": f"Yahoo Finance, prices to {day_text(s.fund.index[-1])}", "link": f"https://finance.yahoo.com/quote/{s.fund_name}"}, words)


def _what_matters(s: Sector) -> List[ReportSection]:
    formulas = [{"Metric": m.name, "Formula": m.formula} for m in sm.METRICS[s.scheme]]
    return [part("Metrics of the sector", [f"Half of the companies lie in the middle half. A middle value needs at least {sm.MIN_COMPANIES} companies."],
                 sector_guide.metrics_table(s.scheme, s.table), source=s.source()),
            part("How they are counted", table=text_frame(formulas), source={"source": f"definitions of this application, {_today()}"})]


def _leaders(s: Sector) -> Any:
    out = []
    for metric in [m for m in s.metrics if m.better is not None][:RANKED]:
        first, last = sector_guide.ranking(s.table, metric, s.smallest)
        names = s.table["name"]
        rows = [{"Best": f"{names[a]} ({a})", metric.name: metric.text(first[a]), "Weakest": f"{names[b]} ({b})", f"{metric.name} ": metric.text(last[b])}
                for a, b in zip(first.index[:LEADERS], last.index[:LEADERS])]
        if rows:
            out.append(part(metric.name, [metric.why], text_frame(rows), source=s.source()))
    return out or missing("Leaders and laggards", f"fewer than {sm.MIN_COMPANIES} companies report the metrics of this sector.")


def _pair(s: Sector) -> Part:
    across, up = (sm.by_key(s.scheme)[key] for key in sector_guide.PAIRS[s.scheme])
    title = f"{across.name} and {up.name.lower()}"
    if across.key not in s.table or up.key not in s.table:
        return missing(title, "the figures are not on this computer.")
    large = s.table[pd.to_numeric(s.table["market_cap"], errors="coerce").fillna(0) >= s.smallest].dropna(subset=[across.key, up.key])
    if len(large) < sm.MIN_COMPANIES:
        return missing(title, f"only {len(large)} companies report both figures.")
    points = pd.DataFrame({"x": large[across.key].astype(float), "y": large[up.key].astype(float), "name": large["name"]})
    named = large["market_cap"].astype(float).nlargest(NAMED).index
    points["label"] = [t if t in named else "" for t in points.index]
    ranges = []
    for axis in ("x", "y"):
        low, high = (float(points[axis].quantile(q)) for q in sector_guide.SHOWN)
        room = (high - low) * 0.05 or abs(high) * 0.1 or 0.01
        ranges.append((low - room, high + room))
    outside = int((~(points["x"].between(*ranges[0]) & points["y"].between(*ranges[1]))).sum())
    data = {"points": points, "names": (across.name, up.name), "percent": (across.kind != sm.TIMES, up.kind != sm.TIMES),
            "middle": (float(points["x"].median()), float(points["y"].median())), "ranges": ranges}
    return part("Two metrics at once", [f"{across.why} {up.why}"], chart=ChartSpec("points", data, title),
                caption=f"Dotted lines: the middle company. {len(points)} companies above {fmt_money(s.smallest)}, the {NAMED} largest are named"
                        + (f"; {outside} with extreme values lie outside the picture." if outside else "."), source=s.source())


def _company_rows(s: Sector, cards: pd.DataFrame) -> Optional[pd.DataFrame]:
    rows = []
    for ticker, card in cards.iterrows():
        def text(key: str, show: Callable[[float], str], card: pd.Series = card) -> str:
            value = to_float(card.get(key))
            return NONE if value is None else show(value)
        row = {"Company": f"{card['name']} ({ticker})", "Market value": text("market_cap", fmt_money), "Rating": text("rating", lambda v: f"{v:.0f}"), "P/E": text("pe", lambda v: f"{v:.1f}"),
               "Growth, 3 years": text("revenue_growth_3y", fmt_pct), "ROE": text("roe", fmt_pct), "Price, 1 year": text("return_1y", lambda v: fmt_pct(v, signed=True))}
        if s.values:
            fair, price = s.values.get(ticker, (None, None))
            row |= {"Price": fmt_price(price) if price else NONE, "Our value": fmt_price(fair) if fair is not None else NONE}
        rows.append(row)
    return text_frame(rows)


def _largest(s: Sector) -> Part:
    shown = s.cards.head(s.count)
    words = ["Our value is the weighted result of the methods of today."] if s.values else []
    return part(f"The {len(shown)} largest companies", words, _company_rows(s, shown), source=s.source("our rating, figures from SEC"), wide=True)


def _top_rated(s: Sector) -> Part:
    cards = s.cards
    shown = cards[pd.to_numeric(cards["market_cap"]) >= s.smallest].nlargest(TOP_RATED, "rating")
    plain = Sector(s.scheme, s.table, s.day, s.trouble, s.fund_name, s.fund, s.market)
    return part("Highest rating in the sector", [f"Companies above {fmt_money(s.smallest)}. The rating compares figures of the past; it is not a forecast and says nothing about the price to pay."],
                _company_rows(plain, shown), source=s.source("our rating, figures from SEC"), wide=True)


def _wrong(s: Sector) -> List[ReportSection]:
    rows = [{"Trouble in the last fiscal year": name, "Companies": str(bad), "Of": str(known), "Share": f"{bad / known:.0%}"} for name, (bad, known) in s.trouble.items()]
    return [part("Typical troubles", list(s.guide.flags)), *([part("How often it happened", table=text_frame(rows), source=s.source())] if rows else [])]


def _methods(s: Sector) -> Part:
    return part("Our methods", ["Weights of the methods when all of them have data."], sector_guide.methods_table(s.scheme), source={"source": f"our sector model, {_today()}"})


def sector_conclusions(s: Sector) -> str:
    """How the sector lives and where its middle company stands."""
    cards, everyone, lines = s.cards, load_scorecard(), [s.guide.lives_on]
    for name, column, show in (("P/E", "pe", lambda v: f"{v:.1f}"), ("growth of revenue in 3 years", "revenue_growth_3y", fmt_pct), ("return on equity", "roe", fmt_pct)):
        own, market = _middle(cards, column), _middle(everyone, column)
        if own is not None and market is not None:
            lines.append(f"Middle {name}: {show(own)}, {show(market)} in all sectors.")
    fund, market = (_year(p)["return_1y"] for p in (s.fund, s.market))
    if fund is not None and market is not None:
        lines.append(f"The fund of the sector ({s.fund_name}) moved by {fmt_pct(fund, signed=True)} in a year, the market ({MARKET_BENCHMARK}) by {fmt_pct(market, signed=True)}.")
    if s.trouble:
        name, (bad, known) = max(s.trouble.items(), key=lambda t: t[1][0] / t[1][1])
        lines.append(f"Most frequent trouble in the last fiscal year: {name[0].lower()}{name[1:]}, {bad / known:.0%} of {known} companies.")
    return "\n".join(_sentence(line) for line in lines)


SECTOR = ((ONE_PAGE, (("The sector in figures", _sector_facts),)),
          ("What matters here", (("Metrics of the sector", _what_matters),)),
          ("Leaders and laggards", (("Leaders and laggards", _leaders), ("Two metrics at once", _pair))),
          ("Companies", (("Largest companies", _largest), ("Highest rating in the sector", _top_rated))),
          ("Price", (("The fund of the sector", _fund),)),
          ("What usually goes wrong", (("Typical troubles", _wrong),)),
          ("How we value these companies", (("Our methods", _methods),)))


def sector_document(s: Sector) -> Report:
    """Six to twelve pages on one sector."""
    report = Report(f"{s.scheme}: sector overview", "sector", f"{len(s.table)} companies listed in the US, prices of {s.day}",
                    [*(chapter(title, s, builders) for title, builders in SECTOR), _sources()], metadata={"sector": s.scheme}, draft=sector_conclusions(s),
                    disclaimer=DISCLAIMER, contents=True)
    report.lead = ONE_PAGE
    return report
