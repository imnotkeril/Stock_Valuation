"""
Dossier and passport as documents (SPEC F70).

The figures and sentences come from the functions behind the sections of Company Analysis, so a document can not differ from
the page. Every table and chart carries its source and date; a part that fails says so and never stops the document. The
conclusions are written by rules from the same figures and can be edited by hand.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date
from functools import cached_property
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd
import streamlit as st

from StockAnalysisSystem.src.models import advantages as adv
from StockAnalysisSystem.src.models import capital_allocation as ca
from StockAnalysisSystem.src.models import implied, thesis
from StockAnalysisSystem.src.models import money_flow as mf
from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.models import returns_on_capital as roc
from StockAnalysisSystem.src.models import scenarios as sc
from StockAnalysisSystem.src.models.sensitivity import display_table
from StockAnalysisSystem.src.pages.company_analysis import (
    business,
    capital_allocation_panel,
    crisis_panel,
    expectations_panel,
    filing_panel,
    journal_panel,
    multiples_history_panel,
    passport,
    pay_panel,
    red_flags_panel,
    returns_panel,
    scenarios_panel,
    sector_metrics_panel,
    sector_valuation,
    sensitivity_panel,
    style_panel,
    value_history_panel,
)
from StockAnalysisSystem.src.pages.company_analysis.events_panel import load_events, meeting_of, with_meeting
from StockAnalysisSystem.src.pages.company_analysis.financials import EPS, annual_history
from StockAnalysisSystem.src.pages.company_analysis.opinions import (
    brokers_panel,
    insiders_panel,
    investors_panel,
    overview_panel,
)
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import (
    canonical_sector,
    fmt_money,
    fmt_pct,
    fmt_price,
    get_statement,
    item_series,
    latest_close,
)
from StockAnalysisSystem.src.pages.company_analysis.rating_panel import find_rating, metric_table
from StockAnalysisSystem.src.pages.comparison import sector_guide
from StockAnalysisSystem.src.pages.comparison.peer_passports import load_bundle, similar_by_figures
from StockAnalysisSystem.src.scoring import styles
from StockAnalysisSystem.src.scoring.scorecard import BLOCK_LABELS, BLOCKS
from StockAnalysisSystem.src.universe import industry as ind
from StockAnalysisSystem.src.utils import (
    broker_targets,
    consensus,
    events,
    holdings_13f,
    insider,
    journal,
    report_facts,
    sec_edgar,
)
from StockAnalysisSystem.src.utils import filing_facts as ff
from StockAnalysisSystem.src.utils import sector_inputs as si
from StockAnalysisSystem.src.utils.data_loader import DataLoader
from StockAnalysisSystem.src.utils.export import ChartSpec, Report, ReportSection
from StockAnalysisSystem.src.utils.financial_data import to_float
from StockAnalysisSystem.src.utils.report_layout import SOURCES
from StockAnalysisSystem.src.valuation import past_values
from StockAnalysisSystem.src.valuation.accuracy import accuracy_note, gap_is_small, method_agreement, weighted_values

logger = logging.getLogger(__name__)

NONE = "No data"
MAIN = "The company on one page"
REASONS = 3
#: Metrics of the rating that are a strength or a weakness by themselves (percentile in the sector)
STRONG, WEAK = 75, 25
SHOWN_TARGETS, SHOWN_RISKS, EXCERPT, WHOLE = 15, 5, 320, 150
INVESTORS_LINK = "https://www.sec.gov/edgar/search/"
DISCLAIMER = ("For research and education only. Not investment advice. Figures come from filings with SEC, Yahoo Finance and a model whose "
              "assumptions can be wrong; they can be incomplete or inaccurate. Opinions of brokers and investors are shown for comparison and "
              "are not part of our value.")

Part = Optional[ReportSection]


def clean(text: Any) -> str:
    """A sentence of a page without its Markdown, HTML and badges."""
    out = re.sub(r"<[^<>]+>", "", str(text))
    out = re.sub(r"\[([^\[\]]*)\]\((https?://[^)\s]+)\)", r"\1", out)
    out = re.sub(r":material/\w+:", "", out)
    for _ in range(2):
        out = re.sub(r":(?:[a-z]+)(?:-badge|-background)?\[([^\[\]]*)\]", r"\1", out)
    out = re.sub(r"\\([\\`*_{}\[\]<>#|~:$])", r"\1", out.replace("**", ""))
    return " ".join(out.split())


def day_text(day: Any) -> str:
    return f"{pd.Timestamp(day):%b %d, %Y}"


# ---------------------------------------------------------------------------
# The company
# ---------------------------------------------------------------------------
@dataclass
class Company:
    """Data of one company, each piece loaded when a part asks for it first."""

    ticker: str
    info: Dict[str, Any]
    financial_data: Dict[str, Any]
    prices: pd.DataFrame

    @cached_property
    def args(self) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
        return self.ticker, self.financial_data, self.info

    @cached_property
    def sector(self) -> str:
        return canonical_sector(self.info, self.financial_data)

    @cached_property
    def figures(self) -> Any:
        return returns_panel.company_figures(*self.args)

    @cached_property
    def lender(self) -> bool:
        return roc.is_lender(self.figures.kinds)

    @cached_property
    def facts(self) -> ca.AnnualFacts:
        return ca.AnnualFacts(report_facts.get_facts(self.ticker))

    @cached_property
    def blocks(self) -> Dict[str, passport.Block]:
        return passport.collect(*self.args, self.prices)

    @cached_property
    def base(self) -> Dict[str, Any]:
        return sector_valuation.base_valuation(*self.args)

    @cached_property
    def fair(self) -> Optional[float]:
        return to_float(self.base.get("value_per_share"))

    @cached_property
    def price(self) -> Optional[float]:
        return to_float(self.base.get("current_price")) or latest_close(self.prices)

    @cached_property
    def returns(self) -> pd.DataFrame:
        return roc.returns_by_year(self.figures)

    @cached_property
    def cost(self) -> float:
        return returns_panel.cost_of_capital(*self.args, self.lender)

    @cached_property
    def industry(self) -> ind.Industry:
        return ind.load(self.ticker, self.info.get("industry"))

    @cached_property
    def flags(self) -> Tuple[rf.RedFlags, bool]:
        return red_flags_panel.known_flags(*self.args)

    @cached_property
    def filing(self) -> Dict[str, Any]:
        return filing_panel.segments_if_loaded(self.ticker)

    # ----- where the figures come from ------------------------------------------
    @cached_property
    def today(self) -> str:
        return day_text(date.today())

    @cached_property
    def price_day(self) -> str:
        return day_text(self.prices.index[-1]) if len(self.prices) else self.today

    def filings(self, form: str = "10-K") -> str:
        """Page of SEC with the company's filings of one form."""
        cik = sec_edgar.get_cik(self.ticker)
        return f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={cik}&type={form}" if cik else ""

    def filed(self, what: str = "annual reports filed with SEC") -> Dict[str, str]:
        """Source of figures out of the annual reports of several years."""
        ends = self.facts.ends()
        last = f", last fiscal year to {day_text(ends[-1])}" if ends else ""
        return {"source": f"{what}{last}; read {self.today}", "link": self.filings()}

    def report(self) -> Dict[str, str]:
        """Source of figures out of the last annual report."""
        found = self.filed("annual report (10-K)")
        return {**found, "link": self.filing.get("url") or found["link"]}

    def yahoo(self, what: str, page: str = "") -> Dict[str, str]:
        return {"source": f"Yahoo Finance, {what}, {self.today}", "link": f"https://finance.yahoo.com/quote/{self.ticker}/{page}"}

    def model(self, what: str = "our model") -> Dict[str, str]:
        income = get_statement(self.financial_data, "income_statement")
        last = f"annual statements to {day_text(max(income.columns))} (Yahoo Finance), " if len(income.columns) else ""
        return {"source": f"{what}, {last}price of {self.price_day}; counted {self.today}"}

    def rated(self) -> Dict[str, str]:
        return {"source": f"our rating of US companies, data of {find_rating(self.ticker)[0].attrs.get('as_of', NONE)} (SEC, Yahoo Finance)"}


def read_documents(company: Company, step: Callable[[float, str], None] = lambda share, text: None) -> None:
    """
    Everything the pages load on a button: the last two annual reports, the documents behind the red flags, the reports of
    known investors and the value of past years. A source that does not answer leaves its parts without data.
    """
    ticker = company.ticker

    def filing() -> None:
        st.session_state[f"{filing_panel.KEY}loaded_{ticker}"] = True
        ff.get_filing_facts(ticker)

    def past() -> None:
        table = past_values.load(ticker)
        if table.empty or past_values.out_of_date(table):
            values = past_values.count(ticker, DataLoader())
            if any(value.fair_value is not None for value in values):
                past_values.save(ticker, values)

    steps = (("Annual reports", filing), ("Red flags", lambda: red_flags_panel._all_flags(*company.args, company.prices)),
             ("Known investors", lambda: investors_panel._positions(ticker, company.info, holdings_13f.load_managers())),
             ("Value of past years", past))
    for n, (name, run) in enumerate(steps):
        step(n / len(steps), name)
        if name != "Value of past years" and not sec_edgar.is_configured():
            continue
        try:
            run()
        except Exception:
            logger.exception("%s of %s not loaded for the dossier", name, ticker)


def load(ticker: str) -> Company:
    """The company with the data its page would use; :class:`LookupError` without prices or statements."""
    bundle = load_bundle(ticker)
    if bundle is None:
        raise LookupError(f"No data is available for {ticker}.")
    return Company(ticker, bundle["info"], bundle["financial_data"], bundle["prices"])


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def part(title: str, text: Sequence[Any] = (), table: Optional[pd.DataFrame] = None, chart: Optional[ChartSpec] = None,
         caption: str = "", source: Optional[Mapping[str, str]] = None, index: bool = False, wide: bool = False, **more: Any) -> ReportSection:
    """One table and one chart with their sentences; text is cleaned of Markdown."""
    section = ReportSection(title, text=[c for t in text if t and (c := clean(t))], table=table, table_index=index, wide=wide,
                            table_formats={"*": "text"} if table is not None else {}, **dict(source or {}), **more)
    section.set_chart(chart, caption)
    return section


def missing(title: str, why: str) -> ReportSection:
    return ReportSection(title, text=[f"{NONE}: {why}"])


def chapter(title: str, company: Company, builders: Sequence[Tuple[str, Callable[[Company], Any]]], text: Sequence[str] = ()) -> ReportSection:
    """Parts in their order. A builder gives one part, a list of them or None when the part has no meaning for the company."""
    parts: List[ReportSection] = []
    for name, build in builders:
        try:
            found = build(company)
        except Exception:
            logger.exception("Part %s of the dossier of %s failed", name, company.ticker)
            found = missing(name, "this part could not be built.")
        parts += [p for p in (found if isinstance(found, list) else [found]) if p is not None and not p.is_empty()]
    return ReportSection(title, text=list(text), parts=parts)


def years_chart(table: pd.DataFrame, title: str, ylabel: str = "", percent: bool = False, stacked: bool = False, lines: Sequence[str] = (),
                marks: Optional[Mapping[str, float]] = None) -> Optional[ChartSpec]:
    """Bars by fiscal year; the index holds the ends of the years."""
    if table.empty or not table.notna().any().any():
        return None
    shown = table.set_axis([f"{pd.Timestamp(end):%b %Y}" for end in table.index])
    return ChartSpec("bars", shown, title, ylabel, percent=percent, stacked=stacked, lines=tuple(lines), marks=dict(marks or {}))


def text_frame(rows: Sequence[Mapping[str, Any]]) -> Optional[pd.DataFrame]:
    return pd.DataFrame(list(rows)) if rows else None


def ruler(company: Company) -> Optional[ChartSpec]:
    """Price, our value and the targets of brokers on one scale."""
    value, brokers = company.blocks["value"].data, company.blocks["opinions"].data
    rows = []
    if value.get("fair") and value.get("usual"):
        rows.append({"row": passport.OURS, "low": value["usual"]["low"], "high": value["usual"]["high"], "points": {"Our value": value["fair"]}})
    if brokers.get("count"):
        rows.append({"row": passport.BROKERS, "low": brokers["low"], "high": brokers["high"], "points": {"Middle target": brokers["median"]}})
    return ChartSpec("ruler", rows, "Price, our value and broker targets", marks={"Price": value["price"]} if value.get("price") else {}) if rows else None


RULER_CAPTION = "Pale bars: the usual miss of our values in this sector, and the lowest and highest broker target of the last 12 months."


# ---------------------------------------------------------------------------
# Conclusions by rules
# ---------------------------------------------------------------------------
def _standing(company: Company, strong: bool) -> List[str]:
    """Metrics of the rating at the good or the bad end of the sector."""
    cards, symbol, _ = find_rating(company.ticker)
    if symbol is None:
        return []
    rows = passport.standing(metric_table(cards, symbol))[0 if strong else 1]
    return [f"{clean(passport.metric_text(r['Metric'], r['Value']))}: better than {'' if strong else 'only '}{r['Sector']:.0f} of 100 companies of the sector."
            for r in rows.to_dict("records") if (r["Sector"] >= STRONG if strong else r["Sector"] <= WEAK)]


def reasons(company: Company) -> Tuple[List[str], List[str]]:
    """What speaks for the company and against it, most important first. Each line is a figure of the document against a fixed limit."""
    good: List[str] = []
    bad: List[str] = []
    fair, price = company.fair, company.price
    if fair and fair > 0 and price and not gap_is_small(fair, price, company.sector):
        line = f"The price is {abs(price / fair - 1):.0%} {'below' if price < fair else 'above'} our value, more than our values usually miss in this sector."
        (good if price < fair else bad).append(line)
    flags, full = company.flags
    counts = red_flags_panel.count_states(flags, full)
    names = company.blocks["flags"].data.get("names") or []
    if names:
        bad.append(f"Serious red flags: {', '.join(names[:3])}{f' and {len(names) - 3} more' if len(names) > 3 else ''}.")
    needs = company.blocks["needs"].data
    share = needs.get("share")
    if share and share["share"] < 0.1 and (needs.get("needed") or 0) > (needs.get("ours") or 0):
        bad.append(f"The price needs revenue growth of {fmt_pct(share['growth'])} a year over {share['years']} years; "
                   f"{expectations_panel.share_text(share['share'])} of companies of this size managed that.")
    known = company.returns["return"].dropna()
    if len(known) >= 5:
        above = int((known >= company.cost).sum())
        name = "Return on tangible equity" if company.lender else "Return on capital"
        cost = "cost of equity" if company.lender else "cost of capital"
        line = f"{name} was above today's {cost} of {fmt_pct(company.cost)} in {above} of {len(known)} years, last {fmt_pct(known.iloc[-1])}."
        if above >= 0.8 * len(known):
            good.append(line)
        elif above <= 0.4 * len(known):
            bad.append(line)
    if company.filing:
        table, total = ff.segment_history(company.filing["segments"], company.filing["previous_segments"], "Product or service")
        found = ff.largest_line(table, total) if len(table) > 1 else None
        if found and found[1] > filing_panel.DEPENDENT:
            bad.append(f"{found[0]} brings {found[1]:.0%} of revenue, so the company depends on it.")
    if (flags.revenue_falls or 0) > 1:
        bad.append(f"Revenue has fallen for {flags.revenue_falls} years in a row.")
    good += _standing(company, True)
    bad += _standing(company, False)
    fits = [name for name, v in company.blocks["styles"].data.items() if v.get("fits")]
    if fits:
        good.append(f"Passes the checks of these investment styles: {', '.join(fits)}.")
    if not names and counts[rf.CLEAR] and not counts[rf.NO_DATA]:
        good.append(f"None of {sum(counts.values())} red flag checks is serious.")
    return good[:REASONS], bad[:REASONS]


def conclusions(company: Company, short: bool = False) -> str:
    """Value, what the price needs, reasons for and against; one paragraph per line, for the user to edit."""
    lines: List[str] = []
    value, needs = company.blocks["value"], company.blocks["needs"]
    if company.fair is not None:
        side = f", {abs(company.fair / company.price - 1):.0%} {'above' if company.fair > company.price else 'below'} the price of {fmt_price(company.price)}" \
            if company.price else ""
        label = f" {value.data['label']}" + (f", confidence {str(value.data['confidence']).lower()}." if value.data.get("confidence") else ".") \
            if value.data.get("label") else ""
        lines.append(f"Our model gives {fmt_price(company.fair)} per share{side}.{label}")
    else:
        lines.append(clean(value.lines[0]))
    if needs.data and not needs.data.get("problem") and not short:
        lines.append("What the price needs. " + "; ".join(clean(line) for line in needs.lines) + ".")
    brokers = company.blocks["opinions"]
    if not short:
        lines.append("Others. " + "; ".join(clean(line) for line in brokers.lines if "not loaded" not in line) + ".")
    for name, found in zip(("For", "Against"), reasons(company)):
        lines += [f"{name} {n}. {line}" for n, line in enumerate(found, 1)]
        if len(found) < REASONS:
            lines.append(f"{name}: the rules found {len(found) or 'nothing'}{' of 3 reasons' if found else ''}.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 1. One page
# ---------------------------------------------------------------------------
def main_figures(c: Company) -> ReportSection:
    value, opinions, rating, flags = (c.blocks[name].data for name in ("value", "opinions", "rating", "flags"))
    rows = [("Price", fmt_price(c.price)), ("Our value", fmt_price(c.fair) if c.fair is not None else NONE),
            ("Range of the methods", f"{fmt_price(value['low'])} to {fmt_price(value['high'])}" if value.get("low") else NONE),
            ("Our label", value.get("label") or NONE),
            ("Middle broker target", f"{fmt_price(opinions['median'])} ({opinions['count']} firms)" if opinions.get("count") else NONE),
            ("Our rating", f"{rating['rating']:.0f} of 100" if rating.get("rating") is not None else NONE),
            ("Market value", fmt_money(value_) if (value_ := to_float(c.info.get("market_cap"))) else NONE),
            ("Red flags", f"{flags.get(rf.SERIOUS, 0)} serious, {flags.get(rf.WATCH, 0)} to watch, {flags.get(rf.NO_DATA, 0)} without data")]
    return part("Main figures", table=pd.DataFrame(rows, columns=["Figure", "Today"]), chart=ruler(c), caption=RULER_CAPTION,
                source=c.model("our model and rating; brokers from Yahoo Finance"))


# ---------------------------------------------------------------------------
# 2. Business
# ---------------------------------------------------------------------------
def description(c: Company) -> Part:
    words = str(c.info.get("description") or c.info.get("longBusinessSummary") or "").strip()
    if not words:
        return missing("What the company does", "Yahoo Finance has no description of this company.")
    if len(words) > 1100:
        words = words[:1100].rsplit(". ", 1)[0].rstrip(".") + "."
    return part("What the company does", [words], source=c.yahoo("company profile", "profile"))


def earnings_flow(c: Company) -> Part:
    income = red_flags_panel._annual(c.ticker, c.financial_data).get("income_statement")
    kinds = rf.company_kinds(c.info.get("sector"), c.info.get("industry"))
    columns = sorted(income.columns, reverse=True) if income is not None and not income.empty else []
    flow = next((f for col in columns[:2] if (f := business.company_flow(c.ticker, income, kinds, col, 12))), None)
    if flow is None:
        return missing("How it earns", "an income statement with revenue, profit before tax and net income is needed.")
    earlier = mf.same_period_before(columns, flow.end)
    before = business.company_flow(c.ticker, income, kinds, earlier, 12) if earlier is not None else None
    chart = ChartSpec("rows", {name: value / flow.revenue for name, value, _ in mf.rows(flow)}, "Each line to revenue; costs to the left", percent=True)
    return part("How it earns", [business.flow_sentence(flow)], business.flow_table(flow, before), chart,
                source=c.yahoo(f"income statement, fiscal year to {day_text(flow.end)}", "financials"))


def segments(axis: str) -> Callable[[Company], Part]:
    title = {"Product or service": "Products", "Segment": "Segments", "Region": "Regions"}[axis]

    def build(c: Company) -> Part:
        if not c.filing:
            return missing(title, "the annual reports were not read.") if axis != "Segment" else None
        table, company = ff.segment_history(c.filing["segments"], c.filing["previous_segments"], axis)
        if table.empty:
            return missing(title, "the annual report has no such split of revenue in its tags.") if axis != "Segment" else None
        shown = table.head(filing_panel.MAX_LINES)
        last = table.columns[-1]
        rows = pd.DataFrame({axis: [str(name) for name in shown.index],
                             **{f"{pd.Timestamp(end):%b %Y}": [fmt_money(v) if pd.notna(v) else NONE for v in shown[end]] for end in table.columns},
                             "Of revenue": [fmt_pct(v / company[last]) if pd.notna(v) and company.get(last) else NONE for v in shown[last]]})
        if len(table.columns) > 1:
            then = shown[table.columns[-2]]
            rows["Growth, last year"] = [fmt_pct(a / b - 1, signed=True) if pd.notna(a) and pd.notna(b) and b > 0 else NONE for a, b in zip(shown[last], then)]
        chart = years_chart(shown.T / 1e9, f"Revenue by {axis.lower()}", "USD billions", stacked=True)
        return part(title, [filing_panel.dependence_text(axis, table, company)], rows, chart if len(table) > 1 else None, source=c.report())
    return build


def backlog(c: Company) -> Part:
    table = business.backlog_by_year(c.facts)
    if table.empty:
        return None
    last = table.iloc[-1]
    return part("Orders not delivered yet", [f"Signed orders of {fmt_money(last['backlog'])}, {last['backlog'] / last['revenue']:.1f} years of revenue."],
                chart=years_chart(table.set_axis(["Orders not delivered yet", "Revenue of the year"], axis=1) / 1e9, "Orders and revenue", "USD billions"),
                source=c.filed())


def advantages(c: Company) -> Part:
    rows = business.traces(*c.args, c.industry)
    return part("Advantages in figures", ["A lasting advantage leaves such traces in the accounts. They do not prove one."],
                pd.DataFrame(rows, columns=["Trace", "The company", "Against others"]), source=c.filed("annual reports of the company and its industry at SEC"))


def own_words(c: Company) -> Part:
    found = journal.advantages(c.ticker)
    return part("Advantages in the author's words", [f"Opinion of the author of this document, written on {found[0][:10]}. It is not a figure.", found[1]]) if found else None


# ---------------------------------------------------------------------------
# 3. Industry
# ---------------------------------------------------------------------------
def industry_metrics(c: Company) -> Part:
    scheme = sector_metrics_panel.sm.scheme_of(c.info.get("sector"), c.info.get("industry"))
    title = "Metrics of the industry"
    if scheme is None:
        return missing(title, "the sector of this company is not known.")
    table = sector_metrics_panel.company_table(c.ticker, scheme, to_float(c.info.get("market_cap")))
    if table.empty:
        return missing(title, "SEC has no annual reports of this company with tagged figures.")
    sector, day, _, _ = sector_guide.sector_data(scheme)
    shown = sector_metrics_panel.shown_table(scheme, table, sector, c.ticker).reset_index()
    found = c.filed(f"annual reports filed with SEC; sector: up to {len(sector)} companies, prices of {day}" if len(sector) else "annual reports filed with SEC")
    return part(title, [f"Set of metrics: {scheme}. Only companies still listed today are compared."], shown, source=found)


def typed_figures(c: Company) -> Part:
    """Figures the user copied from a report; always marked."""
    found = si.latest(c.ticker)
    if not found:
        return None
    rows = [{"Figure": row["name"], "Value": f"{si.text(row)} ({si.MARK})", "Date": row["date"], "Source given by the author": row["source"] or NONE}
            for row in found.values()]
    return part("Figures typed in by hand", ["Copied by the author of this document. No other figure uses them."], text_frame(rows),
                source={"source": f"{si.MARK} by the author; the dates are in the table"})


def industry_share(c: Company) -> Part:
    found = c.industry
    title = "Share of the industry"
    share = adv.revenue_share(found.facts, found.own) if found.facts is not None and found.own else pd.DataFrame()
    if share.empty:
        return missing(title, f"{found.why or 'too few companies of the industry report their revenue to SEC'}.")
    return part(title, [f"{share['share'].iloc[-1]:.1%} of the revenue of {int(share['companies'].iloc[-1])} listed companies in {found.name}. Companies that failed or "
                        "were bought are missing, foreign and private ones too, so this is not a share of the world market."],
                chart=ChartSpec("bars", share[["share"]].set_axis(["Share of revenue"], axis=1).set_axis([str(y) for y in share.index]),
                                f"Revenue of the company in the revenue of {found.name}", percent=True), source=c.filed("annual reports of the industry at SEC"))


def rating(c: Company) -> Part:
    cards, symbol, problem = find_rating(c.ticker)
    if symbol is None:
        return missing("Our rating", problem)
    row = cards.loc[symbol]
    table = metric_table(cards, symbol)
    shown = pd.DataFrame({"Part": table["Block"], "Metric": [m.removesuffix(passport.PERCENT) for m in table["Metric"]],
                          "Value": [NONE if pd.isna(v) else f"{v:,.1f}%" if m.endswith(passport.PERCENT) else f"{v:,.2f}" for m, v in zip(table["Metric"], table["Value"])],
                          "In the sector": [NONE if pd.isna(v) else f"{v:.0f}" for v in table["Sector"]],
                          "In the market": [NONE if pd.isna(v) else f"{v:.0f}" for v in table["Market"]]})
    scores = {BLOCK_LABELS[b]: round(float(row[b])) for b in BLOCKS if pd.notna(row[b])}
    return part("Our rating", [*c.blocks["rating"].lines[:1], "Places run from 0 to 100, 100 is best. The rating does not enter the value."], shown,
                ChartSpec("rows", scores, "Rating by part, 100 is best", marks={"Middle of the market": 50}), source=c.rated())


def style_checks(c: Company) -> Part:
    verdicts, problem = style_panel.company_styles(*c.args)
    if not verdicts:
        return missing("Investment styles", problem)
    rows = [{"Style": v.style, "Checks passed": style_panel.short_text(v), "Fits": "yes" if v.fits else "no",
             "Not passed": ", ".join(line.check.name for line in v.lines if line.state == styles.FAILED) or "-"} for v in verdicts]
    return part("Investment styles", [styles.RULE], text_frame(rows), source=c.rated())


def neighbours(c: Company) -> Part:
    cards, symbol, _ = find_rating(c.ticker)
    found = similar_by_figures(c.ticker)
    if symbol is None or not found:
        return None
    rows = []
    for ticker in (symbol, *(s for s, _ in found)):
        row = cards.loc[ticker]

        def text(key: str, show: Callable[[float], str], row: pd.Series = row) -> str:
            value = to_float(row.get(key))
            return NONE if value is None else show(value)
        rows.append({"Company": f"{row['name']} ({ticker})", "Market value": text("market_cap", fmt_money), "Rating": text("rating", lambda v: f"{v:.0f}"),
                     "P/E": text("pe", lambda v: f"{v:.1f}"), "ROE": text("roe", fmt_pct), "ROIC": text("roic", fmt_pct), "Operating margin": text("operating_margin", fmt_pct),
                     "Growth, 3 years": text("revenue_growth_3y", fmt_pct)})
    shown = pd.DataFrame(rows)
    shown = shown.loc[:, (shown != NONE).any()]  # a bank has no ROIC and no operating margin
    return part("Companies with similar figures", ["The closest companies of the sector by the metrics of the rating."], shown, source=c.rated())


# ---------------------------------------------------------------------------
# 4. Finances
# ---------------------------------------------------------------------------
def ten_years(c: Company) -> Part:
    title, history = "Ten years of results", annual_history(c.ticker)
    if history.empty:
        income = get_statement(c.financial_data, "income_statement")
        revenue, net = item_series(income, "revenue"), item_series(income, "net_income")
        if revenue.empty:
            return missing(title, "no annual statements.")
        table = pd.DataFrame({"Revenue": revenue, "Net income": net}).sort_index()
        source: Dict[str, str] = c.yahoo("income statement", "financials")
        shown = pd.DataFrame({f"{pd.Timestamp(end):%b %Y}": [fmt_money(v) if pd.notna(v) else NONE for v in table.loc[end]] for end in table.index}, index=table.columns)
        words = ["SEC has no tagged history of this company, so only the years of Yahoo Finance are shown."]
    else:
        shown = pd.DataFrame({f"{end:%b %Y}": [NONE if pd.isna(v) else f"{v:,.2f}" if item == "Diluted EPS" else f"{v / 1e9:,.1f}"
                                               for item, v in history[end].items()] for end in history.columns}, index=history.index)
        table = history.T.reindex(columns=["Revenue", "Net income", "Free cash flow"]).dropna(axis=1, how="all").astype(float)
        source = c.filed()
        growth = [f"{r['item'] if r['item'] == EPS else r['item'].lower()} {r['cagr']:+.1%} a year over {r['years']} years" for r in sec_edgar.history_summary(history)
                  if r["cagr"] is not None and r["item"] in ("Revenue", "Net income", "Diluted EPS", "Free cash flow")]
        words = [f"Growth: {', '.join(growth)}." if growth else "", "USD billions, earnings per share in USD on today's shares. Other figures as last reported."]
    return part(title, words, shown, years_chart(table / 1e9, "Revenue, profit and free cash flow", "USD billions"), source=source, index=True, wide=True)


def margins(c: Company) -> Part:
    table = adv.margins_by_year(c.figures)
    names = {"gross_margin": "Gross margin", "operating_margin": "Operating margin", "net_margin": "Net margin", "research": "Research to revenue",
             "capex": "Plants and equipment to revenue"}
    table = table.rename(columns=names).dropna(axis=1, how="all")
    if table.empty:
        return None
    lines = [n for n in ("Gross margin", "Operating margin", "Net margin") if n in table]
    shown = pd.DataFrame({f"{end:%b %Y}": [NONE if pd.isna(v) else f"{v:.1%}" for v in table.loc[end]] for end in table.index}, index=table.columns)
    return part("Margins", table=shown, chart=ChartSpec("bars", table[lines].set_axis([f"{e:%b %Y}" for e in table.index]), "Margins by fiscal year", percent=True, lines=tuple(lines)),
                source=c.filed(), index=True, wide=True)


def capital_returns(c: Company) -> Part:
    table, name = c.returns, "ROTCE" if c.lender else "ROIC"
    title = "Returns on capital"
    if table["return"].isna().all():
        return missing(title, "profit and capital of two years in a row are needed, with more capital than cash.")
    known = table["return"].dropna()
    cost_name = "cost of equity" if c.lender else "cost of capital"
    shown = returns_panel.returns_table(table, c.cost, c.lender).iloc[:, ::-1]
    new = [f"New capital, {years} years: {returns_panel.new_capital_text(found)}" + ("" if found.rate is None else f" That is {found.rate:.0%} a year on each new dollar.")
           for years in (3, 5) if (found := roc.return_on_new_capital(table, years))]
    return part(title, [f"{int((known >= c.cost).sum())} of {len(known)} years earned more than today's {cost_name} of {fmt_pct(c.cost)}.", *new], shown,
                years_chart(known.to_frame(name), f"{name} by fiscal year", percent=True, marks={f"Today's {cost_name}": c.cost}),
                returns_panel._method(c.figures, c.lender), c.filed(), index=True, wide=True)


def debt(c: Company) -> Part:
    wall = roc.debt_wall(c.figures.sec)
    if wall is None:
        return missing("When the debt has to be repaid", "the last annual report does not tag the repayments by year.")
    report = next(iter(c.figures.sec.reports(1)))
    cash = rf._liquid(c.figures.sec.year(report.end))
    years = wall.covered(cash)
    words = "The cover can not be counted: the cash or the first year is missing." if years is None else \
        f"Without new loans the cash of {fmt_money(cash)} covers the repayments of {years} of the next 5 years."
    data = {f"Year {n}": None if v is None else v / 1e9 for n, v in enumerate(wall.due, 1)}
    chart = ChartSpec("bars", pd.DataFrame({"To repay": data}).astype(float), "Long-term debt to repay", "USD billions",
                      marks={"Cash and short-term investments": cash / 1e9} if cash is not None else {})
    return part("When the debt has to be repaid", [words, f"Another {fmt_money(wall.later)} of debt is due after year five." if wall.later is not None else ""], chart=chart,
                source={**c.report(), **({"link": wall.url} if wall.url else {})})


def crises(c: Company) -> Part:
    rows = crisis_panel.crisis_table(sec_edgar.get_concept_history(c.ticker)) if sec_edgar.is_configured() else []
    if not rows:
        return missing("Results in past crises", "the filings have no figures for those years.")
    items = [item for item in crisis_panel.ITEMS if not (c.lender and item in ("Operating income", "Operating cash flow"))]
    table = pd.DataFrame({"Result": [*items, "Revenue back at the old level"], **{
        f"{row['crisis'].years[0]}-{row['crisis'].years[-1]} vs {row['crisis'].base_year}":
            [*(crisis_panel.effect_text(row["effects"].get(item)) for item in items), crisis_panel.recovery_text(row["effects"].get("Revenue"))] for row in rows}})
    return part("Results in past crises", ["The worst fiscal year of each crisis against the year before."], table, source=c.filed())


# ---------------------------------------------------------------------------
# 5. Management
# ---------------------------------------------------------------------------
def money_uses(c: Company) -> Any:
    flows = capital_allocation_panel.company_money(c.ticker)["flows"]
    if flows.empty:
        return missing("Where the money goes", "this needs annual reports filed with SEC with a full cash flow statement in US dollars.")
    total = ca.totals(flows) / 1e9
    total = total[total.abs() > 0.005].sort_values(ascending=False)
    first = part("Where the money goes", [capital_allocation_panel.spending_text(flows),
                                         "For a bank or an insurer loans, deposits and securities move much more money than the business." if c.lender else ""],
                 chart=ChartSpec("rows", {ca.NAMES[k]: v for k, v in total.items()}, f"{len(flows)} fiscal years together: money in and out", "USD billions", prefix="$"),
                 source=c.filed())
    shown = capital_allocation_panel.flows_table(flows).iloc[:, ::-1]
    uses = -flows[list(capital_allocation_panel.CHOICES)].rename(columns=ca.NAMES) / 1e9
    uses[ca.NAMES["operating"]] = flows["operating"] / 1e9
    chart = None if c.lender else years_chart(uses.dropna(axis=1, how="all"), "Main uses against the cash from the business", "USD billions", stacked=True,
                                              lines=[ca.NAMES["operating"]])
    return [first, part("The same by year", table=shown, chart=chart, source=c.filed(), index=True, wide=True)]


def buybacks(c: Company) -> Part:
    table = capital_allocation_panel.company_money(c.ticker)["buybacks"]
    if table.empty:
        return None
    found = ca.summarize_buybacks(table)
    reasons_ = table["problem"].dropna()
    words = [capital_allocation_panel.buyback_text(found, c.price), capital_allocation_panel.dilution_text(table)] if found else \
        [f"{NONE} on the price of buybacks: {reasons_.iloc[-1] if len(reasons_) else 'no annual report'}."]
    known = table.dropna(subset=["average"])[["average", "market"]].set_axis(["Price the company paid", "Average price of the year"], axis=1)
    return part("Buybacks and new shares", words, capital_allocation_panel.buyback_table(table, c.price).iloc[:, ::-1],
                years_chart(known, "Average price of buybacks", "USD per share, today's shares", marks={"Price today": c.price} if c.price else {}),
                source=c.filed("annual reports filed with SEC, prices from Yahoo Finance"), index=True, wide=True)


def acquisitions(c: Company) -> Part:
    table = capital_allocation_panel.company_money(c.ticker)["goodwill"]
    return None if table.empty else part("Companies bought", [capital_allocation_panel.acquisitions_text(table)], source=c.filed())


def pay(c: Company) -> Part:
    found = pay_panel._pay(c.ticker)
    if found is None:
        return missing("Pay of the chief executive", "SEC has no proxy statement of this company with a tagged table of pay against results.")
    return part("Pay of the chief executive", pay_panel.summary(found), pay_panel.pay_table(found),
                source={"source": f"proxy statement filed {found.filed}", "link": found.url})


def insiders(c: Company) -> Part:
    trades = (st.session_state.get(f"{insiders_panel.KEY}memo") or {}).get("table") if c.flags[1] else None
    title = "Trades of directors and officers"
    if trades is None:
        return missing(title, "the reports of insiders were not read.")
    source = {"source": f"reports of insiders (form 4) at SEC, read {c.today}", "link": c.filings("4")}
    if trades.empty:
        return part(title, ["No transactions of insiders were reported in the last two years."], source=source)
    summary = insider.summarize(trades)
    rows = [{"Last 12 months": name, "Value": fmt_money(found["value"]) if found["trades"] else "None", "Trades": str(found["trades"]), "People": str(found["people"])}
            for name, found in (("Purchases with own money", summary["purchases"]), ("Sales by own decision", summary["sales"]),
                                ("Sales under a plan fixed months before", summary["plan_sales"]))]
    return part(title, table=text_frame(rows), source=source)


# ---------------------------------------------------------------------------
# 6. Valuation
# ---------------------------------------------------------------------------
def methods(c: Company) -> Part:
    table = sector_valuation._methods_table(c.base)
    if table.empty:
        return missing("All methods", clean(c.blocks["value"].lines[0]))
    agreement = method_agreement(c.base)
    marks = {k: v for k, v in (("Price", c.price), ("Our value", c.fair)) if v}
    words = [f"Our value is {fmt_price(c.fair)} per share, the weighted result of the methods." if c.fair is not None else clean(c.blocks["value"].lines[0]),
             f"Why the methods differ. {agreement['label']}. {agreement['note']}" if agreement else "", accuracy_note(c.fair, c.sector, c.price)]
    table = table.replace("—", "-").rename(columns={"Upside": "To the price"})
    return part("All methods", words, table, ChartSpec("rows", weighted_values(c.base), "Value per share by method", prefix="$", marks=marks), source=c.model())


def assumptions(c: Company) -> Part:
    used, rows = c.base.get("assumptions") or {}, []
    _, model, _, subsector = sector_valuation.base_model(*c.args)
    for name, spec in model.get_parameters(subsector).items():
        value = to_float(used.get(name))
        if value is not None:
            rows.append({"Assumption": spec.get("label", name), "Our model": sector_valuation.format_value(name, value) if spec.get("kind") != "percent" else fmt_pct(value),
                         "What it is": clean(spec.get("help") or "")})
    return part("Assumptions of the model", table=text_frame(rows), source=c.model()) if rows else None


def price_needs(c: Company) -> Part:
    answers = expectations_panel.price_answers(*c.args)
    title = "What the price needs"
    if not answers:
        return missing(title, "no market price, or no method of this company depends on growth or return.")
    revenue = implied.latest_revenue(c.financial_data)
    words = [a.problem if a.problem else expectations_panel.growth_sentence(a, revenue) if a.kind == "growth" else expectations_panel.simple_sentence(a) for a in answers]
    rows = [{"Assumption": a.label, "The price needs": expectations_panel.show_value(a, a.needed) if a.needed is not None else "Out of range",
             "Our model": expectations_panel.show_value(a, a.base), "Method": a.method} for a in answers]
    return part(title, words, text_frame(rows), source=c.model("our model solved for the price; growth of other companies from SEC filings"))


def scenarios(c: Company) -> Part:
    title = "Bear, base and bull case"
    saved = journal.scenarios(c.ticker)
    if saved:
        mine = saved[0]
        rows = [{"Assumption": r["name"], **dict(zip(sc.CASES, map(fmt_pct, r["values"])))} for r in mine.rows]
        values, price = dict(zip(sc.CASES, mine.values)), c.price
        words = [f"Assumptions chosen by the author of this document on {mine.created[:10]}, valued by one method, {mine.method}. They are not part of our value."]
    else:
        found = scenarios_panel.company_scenarios(*c.args)
        if found.problem:
            return missing(title, found.problem)
        rows = [{"Assumption": a.name, **{case: fmt_pct(a.start(case)) for case in sc.CASES},
                 "Own past: least / middle / most": f"{fmt_pct(a.past.low)} / {fmt_pct(a.past.middle)} / {fmt_pct(a.past.high)}" if a.past else NONE}
                for a in found.assumptions]
        values, price = {case: found.value(found.start(case)) for case in sc.CASES}, found.price
        words = [f"Counted by one method, {found.method}. Base is our model; bear and bull start from the worse and the better quarter of the company's own years. "
                 "Nobody knows how likely the cases are, so there is no weighted value."]
    rows.append({"Assumption": "Value per share", **{case: fmt_price(v) if v is not None else NONE for case, v in values.items()}})
    return part(title, words, pd.DataFrame(rows).fillna(""), ChartSpec("rows", values, "Value per share by case", prefix="$", marks={"Price": price} if price else {}),
                source=c.model("our model; own past from SEC filings"))


def sensitivity(c: Company) -> Part:
    found = sensitivity_panel._run(*c.args)
    table = found.get("table")
    if table is None or table.empty:
        return missing("Sensitivity", "the model gave no value to test.")
    return part("Sensitivity", [sensitivity_panel.METHOD_NOTE], display_table(table.head(12)),
                ChartSpec("tornado", table, "Value per share when one assumption moves", base=found["value"]), source=c.model())


def own_multiples(c: Company) -> Part:
    table = multiples_history_panel._by_week(*c.args).dropna(axis=1, how="all")
    if table.empty:
        return missing("Multiples against the own past", "this needs reports filed with SEC and a share count of the same class as the price.")
    words = [multiples_history_panel.place_text(roc.MULTIPLES[key].name, roc.band(table[key], roc.WINDOWS[-1])) for key in table]
    return part("Multiples against the own past", words, multiples_history_panel.multiples_table(table),
                source=c.filed("prices by week from Yahoo Finance, results as they were known then from SEC"))


def past_accuracy(c: Company) -> Part:
    table = past_values.load(c.ticker)
    title = "Price against our value in past years"
    if table.empty:
        return missing(title, "the past years were not counted.")
    shown = value_history_panel.past_table(table)
    shown = shown.drop(columns=[col for col in ("Treasury yield", "Report used, year to") if col in shown]
                       + ([] if table["why"].any() else ["Why there is no value"]))
    lines = table[["price", "fair_value"]].astype(float).set_axis(["Price", "Value by today's method"], axis=1).sort_index()
    lines.index = [f"{pd.Timestamp(day):%Y}" for day in lines.index]
    return part(title, ["Counted today with today's method from the reports known then. We did not publish these values at the time."], shown,
                ChartSpec("bars", lines, "Price and value at the end of each year", "USD per share", lines=tuple(lines)),
                source={"source": f"our model on filings with SEC and prices of Yahoo Finance, counted {table['counted'].iloc[-1]}"})


# ---------------------------------------------------------------------------
# 7. Opinions
# ---------------------------------------------------------------------------
def targets(c: Company) -> Part:
    data = brokers_panel.load_brokers(c.ticker)
    current = broker_targets.current_targets(data["history"], c.price, c.fair)
    summary = broker_targets.target_summary(current)
    if not summary["count"]:
        return missing("Broker targets", "no firm has given a target in the last 12 months.")
    fresh = current[~current["stale"].astype(bool)].sort_values("date", ascending=False)
    shown = brokers_panel.targets_table(fresh.head(SHOWN_TARGETS), broker_targets.record(data["outcomes"])).drop(columns="Miss if price stays")
    shown["Date"] = shown["Date"].astype(str)
    for column in shown.select_dtypes("number"):
        dollars, miss = column in ("Old target", "New target"), column == "Usual miss"
        shown[column] = [NONE if pd.isna(v) else f"${v:,.2f}" if dollars else f"{v:.0f}%" if miss else f"{v:+.1f}%" for v in shown[column]]
    words = [f"{summary['count']} firms: middle {fmt_price(summary['median'])}, lowest {fmt_price(summary['low'])}, highest {fmt_price(summary['high'])}."
             + (f" The newest {SHOWN_TARGETS} are listed." if len(fresh) > SHOWN_TARGETS else "")]
    counted = consensus.summarize(DataLoader().get_company_extras(c.ticker).get("analyst"), c.price, c.fair)
    if counted and counted.get("counts"):
        words.append("Grades of analysts: " + ", ".join(f"{name} {n}" for name, n in counted["counts"].items()) + ".")
    if everyone := broker_targets.record_of_all(data["outcomes"]):
        words.append(brokers_panel.record_sentence(everyone))
    return part("Broker targets", words, shown, source=c.yahoo("targets and grades by firm", "analysis"), wide=True)


def estimates(c: Company) -> Any:
    payload = brokers_panel.load_brokers(c.ticker)["payload"]
    eps, revenue = broker_targets.estimate_changes(payload), broker_targets.revenue_estimates(payload)
    out = []
    if eps:
        out.append(part("Expected earnings per share", table=text_frame(brokers_panel._eps_rows(eps)), source=c.yahoo("average of analysts", "analysis"), wide=True))
    if revenue:
        rows = [{"Period": r["period"], "Average": fmt_money(r["average"]), "Lowest": fmt_money(r["low"]), "Highest": fmt_money(r["high"]),
                 "Growth to the year before": fmt_pct(r["growth"], signed=True), "Analysts": str(r["analysts"] or NONE)} for r in revenue]
        out.append(part("Expected revenue", table=text_frame(rows), source=c.yahoo("average of analysts", "analysis")))
    return out or missing("Estimates of analysts", "Yahoo Finance has none for this company.")


def difference(c: Company) -> Part:
    title = "Where we differ and why"
    data = brokers_panel.load_brokers(c.ticker)
    summary = broker_targets.target_summary(broker_targets.current_targets(data["history"], c.price, c.fair))
    if not summary["count"] or not c.price or not c.fair or c.fair <= 0:
        return missing(title, "a broker target and a value of our model are needed.")
    rates = overview_panel._analyst_rates(data["payload"])
    lines = overview_panel.difference_text(c.price, c.fair, summary, implied.value_with_growth(c.base, rates), rates, overview_panel.cost_of_equity(c.base),
                                           to_float((c.base.get("assumptions") or {}).get("discount_rate")))
    return part(title, lines, chart=ruler(c), caption=RULER_CAPTION, source=c.model("our model; targets from Yahoo Finance"))


def investors(c: Company) -> Part:
    found = investors_panel.read_positions(c.ticker)
    if not found:
        return missing("Known investors", "their reports (form 13F) were not read.")
    positions, read = found
    words = [f"{investors_panel.owner_count(positions)} of {read} known investors had shares at their last report. The reports come up to "
             f"{holdings_13f.DEADLINE_DAYS} days after the quarter and show shares and options only."]
    rows = [{"Investor": p.investor, "Firm": p.firm, "On": str(p.period), "Shares": f"{p.shares:,.0f}", "Value": fmt_money(p.value) if p.value is not None else NONE,
             "Of the portfolio": NONE if p.weight is None else f"{p.weight:.1%}", "Last quarter": p.change} for p in positions]
    return part("Known investors", words, text_frame(rows), source={"source": f"forms 13F filed with SEC by these investors, read {c.today}", "link": INVESTORS_LINK})


# ---------------------------------------------------------------------------
# 8. Risks
# ---------------------------------------------------------------------------
def red_flags(c: Company) -> Any:
    flags, full = c.flags
    checks, others = red_flags_panel.shown_checks(flags, full)
    if not checks:
        return missing("Red flags", "no annual statements to check.")
    counts = red_flags_panel.count_states(flags, full)
    words = [", ".join(f"{n} {state}" for state, n in counts.items()).capitalize() + ". The limits are rules of thumb; a flag is a reason to read further, not a verdict.",
             rf.value_trap(flags, c.fair, c.price) or "", "" if full else "Counted from the annual statements alone; the documents were not read."]
    rows = [{"Check": check.name, "State": cell.state.capitalize(), "Figure": clean(cell.detail or cell.figure), "Rule": clean(check.rule)}
            for state in (rf.SERIOUS, rf.WATCH) for check in checks if (cell := flags.current(check.key)).state == state]
    source = c.filed("statements, documents filed with SEC and prices" if full else "annual statements")
    found = [part("Red flags today", words, text_frame(rows), source=source)]
    grid = red_flags_panel.grid(flags, checks)[0]
    kept = [red_flags_panel.CHECK, *list(grid.columns[1:])[-9:]]
    found.append(part("All checks by year", ["!! is serious, ! is to watch, no mark is clear."
                                             + (f" Not used for this kind of company: {', '.join(o.name for o in others)}." if others else "")],
                      grid[kept].fillna(""), source=source, wide=True))
    return found


def distress(c: Company) -> Part:
    from StockAnalysisSystem.src.models.bankruptcy_models import BankruptcyAnalyzer

    found = BankruptcyAnalyzer().get_comprehensive_risk_assessment(c.financial_data, c.sector) or {}
    rows = [{"Model": m.get("model", key), "Score": f"{score:,.2f}", "Zone": str(m.get("assessment", "")).title(), "How": clean(m.get("formula", ""))}
            for key, m in (found.get("models") or {}).items() if isinstance(m, dict) and m.get("applicable", True) and (score := to_float(m.get("score"))) is not None]
    words = [f"Overall distress risk: {found.get('overall_risk_level', NONE)}.", found.get("overall_description") or ""]
    return part("Models of bankruptcy", words, text_frame(rows), source=c.yahoo("annual statements", "balance-sheet"))


def risk_factors(c: Company) -> Part:
    title = "New risks in the annual report"
    risks = (c.filing or {}).get("risks") or {}
    if not risks.get("available"):
        return missing(title, "the risk factors of two annual reports are needed.")
    whole = [text for text in risks["added"] if len(text) > WHOLE and text[0].isupper()]  # the rest are headings and torn lines
    shown = [text if len(text) <= EXCERPT else text[:EXCERPT].rsplit(" ", 1)[0] + " ..." for text in whole[:SHOWN_RISKS]]
    words = [f"{len(risks['added'])} new and {len(risks['removed'])} removed paragraphs against the report for {c.filing['previous_report_date']}."
             + (f" The beginning of {len(shown)} of the new ones:" if shown else ""), *(f'"{text}"' for text in shown)]
    return part(title, words, source=c.report())


# ---------------------------------------------------------------------------
# 9. What would break the idea
# ---------------------------------------------------------------------------
def idea(c: Company) -> Part:
    title = "What would break the idea"
    found = next(iter(journal.ideas(c.ticker, only_open=True)), None)
    if found:
        table = journal_panel.conditions_table(found, journal.states(found.id))[["Condition", "State", "Figure", "Proves me wrong"]].copy()
        table["Proves me wrong"] = table["Proves me wrong"].map({True: "yes", False: ""})
        return part(title, [f"Conditions the author of this document wrote down on {found.created[:10]}."], table.astype(str), source={"source": f"journal of the author, checked {c.today}"})
    reports = c.figures.reports(1)
    conditions = thesis.draft(c.figures.years(reports[0]), c.figures.kinds) if reports else []
    if not conditions:
        return missing(title, "the figures give no sensible conditions.")
    states = thesis.check_report(conditions, reports[0], c.figures.years(reports[0]), {"price": c.price, "fair_value": c.fair})
    rows = [{"Condition": s.condition.text, "Now": s.figure, "State": s.state} for s in states]
    return part(title, ["Proposed by rules from the company's own past. If one of them breaks, the reason to own the company has to be thought over again."],
                text_frame(rows), source=c.filed(f"report for the period to {day_text(reports[0].end)}"))


def next_events(c: Company) -> Any:
    found = load_events(c.ticker, c.sector)
    source, out = c.yahoo("calendar and earnings history", "analysis"), []
    upcoming, about_meeting = with_meeting(found["upcoming"], meeting_of(c.ticker))
    if upcoming:
        rows = [{"Event": e["event"], "Date": day_text(e["date"]), "In days": str(e["days"])} for e in upcoming]
        out.append(part("Nearest events", ["Dates of reports are estimates until the company confirms them.", about_meeting], text_frame(rows), source=source))
    else:
        out.append(missing("Nearest events", "no date is known."))
    reactions = found["reactions"]
    if len(reactions):
        summary, shown = events.reaction_summary(reactions), reactions.head(8)
        rows = [{"Report": day_text(r["date"]), "Expected": f"{r['estimate']:.2f}" if pd.notna(r["estimate"]) else NONE, "Reported": f"{r['reported']:.2f}",
                 "Price after it": fmt_pct(r["move"], signed=True)} for r in shown.to_dict("records")]
        beat = f"{summary['beats']} of {summary['with_estimate']} reports were above the estimates. " if summary["with_estimate"] else ""
        out.append(part("Price after past reports", [f"{beat}The usual move was {fmt_pct(summary['typical_move'])} up or down."], text_frame(rows), source=source))
    return out


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------
CHAPTERS: Tuple[Tuple[str, Tuple[Tuple[str, Callable[[Company], Any]], ...]], ...] = (
    (MAIN, (("Main figures", main_figures),)),
    ("Business", (("What the company does", description), ("How it earns", earnings_flow), ("Products", segments("Product or service")),
                  ("Segments", segments("Segment")), ("Regions", segments("Region")), ("Orders not delivered yet", backlog),
                  ("Advantages in figures", advantages), ("Advantages in the author's words", own_words))),
    ("Industry and place in it", (("Metrics of the industry", industry_metrics), ("Figures typed in by hand", typed_figures), ("Share of the industry", industry_share),
                                  ("Our rating", rating), ("Investment styles", style_checks), ("Companies with similar figures", neighbours))),
    ("Ten years of finances", (("Ten years of results", ten_years), ("Margins", margins), ("Returns on capital", capital_returns),
                               ("When the debt has to be repaid", debt), ("Results in past crises", crises))),
    ("Where management puts the money", (("Where the money goes", money_uses), ("Buybacks and new shares", buybacks), ("Companies bought", acquisitions),
                                         ("Pay of the chief executive", pay), ("Trades of directors and officers", insiders))),
    ("Valuation", (("All methods", methods), ("Assumptions of the model", assumptions), ("What the price needs", price_needs), ("Bear, base and bull case", scenarios),
                   ("Sensitivity", sensitivity), ("Multiples against the own past", own_multiples), ("Price against our value in past years", past_accuracy))),
    ("Who thinks what", (("Broker targets", targets), ("Estimates of analysts", estimates), ("Where we differ and why", difference), ("Known investors", investors))),
    ("Risks and red flags", (("Red flags", red_flags), ("Models of bankruptcy", distress), ("New risks in the annual report", risk_factors))),
    ("What would break the idea, and next events", (("What would break the idea", idea), ("Nearest events", next_events))),
)


def _document(company: Company, kind: str, sections: List[ReportSection]) -> Report:
    name = str(company.info.get("name") or company.ticker)
    place = ", ".join(str(v) for v in (company.info.get("sector"), company.info.get("industry")) if v)
    return Report(f"{name} ({company.ticker}): {kind}", f"company_{kind}", place, [s for s in sections if not s.is_empty()], draft=conclusions(company, short=kind == "passport"),
                  metadata={"ticker": company.ticker, "price_date": company.price_day}, disclaimer=DISCLAIMER, contents=True)


def dossier(company: Company, step: Callable[[float, str], None] = lambda share, text: None) -> Report:
    """All chapters. Their titles stay the same for every company, so a saved template fits the next one."""
    sections = []
    for n, (title, builders) in enumerate(CHAPTERS):
        step(n / len(CHAPTERS), title)
        sections.append(chapter(title, company, builders))
    sections.append(ReportSection(SOURCES, text=["Figures per share are on today's share basis. “No data” means that the source has no figure; it never means zero."]))
    report = _document(company, "dossier", sections)
    report.lead = MAIN
    return report


def _lines_table(blocks: Sequence[passport.Block]) -> pd.DataFrame:
    return pd.DataFrame([{"Field": b.title, "What the figures say": "; ".join(t for line in b.lines if (t := clean(line)))} for b in blocks])


def passport_document(company: Company) -> Report:
    """The passport of the page on one or two sheets."""
    blocks = company.blocks
    scores = {BLOCK_LABELS[b]: blocks["rating"].data[b] for b in BLOCKS if b in blocks["rating"].data}
    rated = passport.Block("Rating", (), blocks["rating"].lines[:1] + ([", ".join(f"{k} {v:.0f}" for k, v in scores.items())] if scores else []))
    value = passport.Block("Fair value", (), [line for line in blocks["value"].lines if "Pale green" not in line])
    sections = [
        part("Value", table=_lines_table([value, blocks["needs"], blocks["opinions"]]), chart=ruler(company), caption=RULER_CAPTION,
             source=company.model("our model; brokers from Yahoo Finance")),
        part("Quality against the sector", ["In brackets: place in the sector, 100 is the best."],
             _lines_table([rated, blocks["strong"], blocks["weak"], blocks["styles"]]), source=company.rated()),
        part("Risks and events", table=_lines_table([blocks["flags"], blocks["report"], *([blocks["idea"]] if blocks["idea"].data else [])]),
             source=company.filed("annual statements and documents filed with SEC; report dates from Yahoo Finance"))]
    report = _document(company, "passport", sections)
    report.contents = False
    return report
