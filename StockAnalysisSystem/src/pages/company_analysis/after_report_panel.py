"""After the Report tab: one page about any of the last eight reports (SPEC F59)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import streamlit as st

from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.models import report_review as review
from StockAnalysisSystem.src.models.report_review import Line, Moment
from StockAnalysisSystem.src.models.trailing import Figures, Report
from StockAnalysisSystem.src.pages.company_analysis.events_panel import load_events
from StockAnalysisSystem.src.pages.company_analysis.filing_panel import _render_risks
from StockAnalysisSystem.src.pages.company_analysis.journal_panel import (
    STORE_ERRORS,
    STYLES,
    _check_reports,
    _figures,
)
from StockAnalysisSystem.src.pages.company_analysis.opinions.brokers_panel import load_brokers, price_and_value
from StockAnalysisSystem.src.pages.company_analysis.opinions.company_panel import read_releases, record_table
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import (
    canonical_sector,
    fmt_money,
    fmt_pct,
    fmt_price,
    get_statement,
    is_quarterly,
    plain_text,
    render_section,
)
from StockAnalysisSystem.src.pages.company_analysis.red_flags_panel import BADGES
from StockAnalysisSystem.src.utils import filing_facts, guidance, history_store, journal, sec_edgar, sec_events
from StockAnalysisSystem.src.utils.financial_data import to_float

KEY = "ov_after_"
NO = "No data: "
EVENT_YEARS = 3


@dataclass(frozen=True)
class Page:
    """The chosen report with what the parts share; ``earlier`` is the report before it, ``later`` the one after."""

    ticker: str
    figures: Figures
    now: Moment
    earlier: Optional[Moment]
    later: Optional[Moment]
    reactions: pd.DataFrame

    @property
    def report(self) -> Report:
        return self.now.report


def _day(day: Any) -> str:
    return f"{pd.Timestamp(day):%b %d, %Y}"


# ---------------------------------------------------------------------------
# 1. Results
# ---------------------------------------------------------------------------
def results_table(lines: Sequence[Line]) -> pd.DataFrame:
    """Amounts and shares of revenue against the year before."""
    def show(line: Line, value: Optional[float]) -> str:
        return "No data" if value is None else fmt_pct(value) if line.share else fmt_money(value)

    def change(line: Line) -> str:
        if line.change is None:
            return "No data" if line.before is None else "from a loss"
        return f"{line.change * 100:+.1f} points" if line.share else fmt_pct(line.change, signed=True)

    return pd.DataFrame([{"Figure": line.name, "Now": show(line, line.now), "A year before": show(line, line.before),
                          "Change": change(line)} for line in lines])


def _year_ago(page: Page) -> Optional[float]:
    """Earnings per share a year earlier, counted by analysts in the same way."""
    if page.now.reaction is None:
        return None
    day = page.now.published - pd.DateOffset(years=1)
    near = page.reactions[(page.reactions["date"] - day).abs() <= pd.Timedelta(days=30)]
    return to_float(near.iloc[0]["reported"]) if len(near) else None


def estimate_text(page: Page) -> str:
    """Earnings per share against the average estimate and against the year before."""
    row = page.now.reaction
    if row is None:
        return f"{NO}no earnings date of Yahoo Finance fits this report."
    expected, reported, before = to_float(row["estimate"]), to_float(row["reported"]), _year_ago(page)
    against = "no estimate is stored" if expected is None else f"expected {expected:.2f}"
    size = f", {to_float(row['surprise']):+.1f}%" if expected is not None and to_float(row["surprise"]) is not None else ""
    ago = f"; a year before {before:.2f}" if before is not None else ""
    return f"Earnings per share {reported:.2f}, {against}{size}{ago}."


def _render_results(page: Page) -> None:
    found = review.results(page.figures, page.report)
    shown = [(name, found[key]) for key, name in (("quarter", "The quarter"), ("year", "The fiscal year")) if found[key]]
    if not shown:
        st.caption(f"{NO}the figures of this report could not be read.")
    for column, (name, lines) in zip(st.columns(max(len(shown), 1)), shown):
        column.caption(f"{name} to {page.report.end:%b %d, %Y}")
        column.dataframe(results_table(lines), hide_index=True, width="stretch", key=f"{KEY}results_{name}")
    if found["year"] and not found["quarter"] and page.report.filed:
        st.caption("The last quarter is the year less nine months. It is left out because one of the two is missing or was restated.")
    st.markdown(f"**Against estimates.** {estimate_text(page)}")
    st.caption("Earnings per share are counted as analysts count them, mostly without one-off items. Free sources keep no earlier "
               "estimates of revenue, so revenue stands only against last year.")


# ---------------------------------------------------------------------------
# 2. Unusual changes
# ---------------------------------------------------------------------------
def deviation_table(found: Sequence[review.Deviation]) -> pd.DataFrame:
    return pd.DataFrame([{
        "Figure": d.metric.name, "Report before": d.metric.show(d.before), "This report": d.metric.show(d.now),
        "Change": d.show_change(), "Times the usual change": round(d.times, 1), "How it is counted": d.metric.formula} for d in found])


def _render_deviations(page: Page) -> None:
    found = review.deviations(page.figures, page.report)
    if not found:
        st.caption(f"{NO}a norm needs the quarterly reports of about {review.MIN_CHANGES + 2} periods in a row with SEC.")
        return
    if found[0].times < 1.5:
        st.markdown("Nothing changed much more than usual.")
    st.dataframe(
        deviation_table(found), hide_index=True, width="stretch", key=f"{KEY}deviations",
        column_config={"Times the usual change": st.column_config.NumberColumn(format="%.1f")})
    st.caption(f"Revenue, profit and cash cover twelve months. The usual change is the middle one of up to {review.NORM_REPORTS} earlier reports of "
               "this company. A large number says that something moved, not whether that is good.")


# ---------------------------------------------------------------------------
# 3. Promises
# ---------------------------------------------------------------------------
def find_promises(page: Page) -> Tuple[Optional[review.Promises], str]:
    """What was said before and what is said now, or why it is not known."""
    release = page.now.release
    if release is None:
        return None, "no results release (form 8-K, item 2.02) was found between the end of the period and the report."
    releases, record = read_releases(page.ticker)
    full = next((r for r in releases if r["url"] == release["url"]), None)
    if full is None or full["exhibits"] is None:
        return None, "the release could not be loaded."
    return review.promises(full, record), ""


def _render_promises(page: Page) -> None:
    found, problem = find_promises(page)
    if found is None:
        st.caption(f"{NO}{problem}")
        return
    st.markdown("**Said before, came now**")
    if found.due:
        st.dataframe(record_table(found.due), hide_index=True, width="stretch", key=f"{KEY}due",
                     column_config={"Release": st.column_config.LinkColumn("Release", display_text="Open")})
    elif not found.period:
        st.caption(f"{NO}the release does not name its quarter clearly.")
    else:
        st.caption(f"No earlier range for revenue or earnings per share of {found.period} could be read without doubt.")
    st.markdown("**Says now about the future**")
    if found.quotes:
        st.markdown("\n".join(f"- {plain_text(quote)}" for quote in found.quotes))
    elif found.readable:
        st.caption("The release gives no numeric forecast.")
    else:
        st.caption(f"{NO}the release consists of slides or pictures.")


# ---------------------------------------------------------------------------
# 4. Risks
# ---------------------------------------------------------------------------
def _render_risk_changes(page: Page) -> None:
    if page.report.form not in ("10-K", "10-KT"):
        st.caption("Only the annual report (10-K) lists all risks; a quarterly report names at most a few changes.")
        return
    flag = f"{KEY}risks_{page.ticker}_{page.report.filed}"
    if not st.session_state.get(flag):
        st.button("Read the two annual reports", key=f"{KEY}read_risks", icon=":material/find_in_page:",
                  on_click=st.session_state.update, args=({flag: True},))
        st.caption("Downloads this annual report and the one before from SEC (up to 30 MB, once).")
        return
    with st.spinner("Reading the annual reports..."):
        facts = filing_facts.get_risk_changes(page.ticker, page.report.filed)
    if facts:
        _render_risks(facts)
    else:
        st.caption(f"{NO}this annual report or the one before could not be read.")


# ---------------------------------------------------------------------------
# 5. Flags
# ---------------------------------------------------------------------------
def _flag_line(check: rf.Check, cell: rf.Cell, was: Optional[rf.Cell] = None) -> str:
    before = f" (before: {was.state})" if was else ""
    return f"- :{BADGES[cell.state]}-badge[{cell.state}] **{check.name}**{before}: {plain_text(cell.detail or cell.figure)}"


def _render_flags(page: Page) -> None:
    earlier = page.earlier.report if page.earlier else None
    changes = review.flag_changes(page.figures, page.report, earlier)
    if changes is None:
        st.caption(f"{NO}there is no report before this one to compare with.")
        return
    st.markdown("\n".join(["**Appeared or got worse**", "", *([_flag_line(c, new, old) for c, old, new in changes.came] or ["None."])]))
    st.markdown("\n".join(["**Went or got better**", "", *([_flag_line(c, new, old) for c, old, new in changes.went] or ["None."])]))
    if changes.stay:
        with st.expander(f"Unchanged flags: {len(changes.stay)}"):
            st.markdown("\n".join(_flag_line(c, new) for c, _, new in changes.stay))
    if changes.unknown:
        st.caption(f"{NO}{', '.join(c.name for c in changes.unknown)}: the figures are missing in one of the two reports.")
    filed = review.filed_between(sec_events.get_events(page.ticker, EVENT_YEARS), page.report, earlier)
    if filed is None:
        st.caption(f"{NO}the list of documents filed between the two reports could not be read.")
    elif filed.empty:
        st.markdown("**Documents filed since the report before:** nothing unusual.")
    else:
        st.markdown("\n".join(["**Documents filed since the report before**", "",
                               *(f"- {_day(e.filed)}: [{e.event}]({e.url})" for e in filed.head(8).itertuples())]))
        if len(filed) > 8:
            st.caption(f"The last 8 of {len(filed)} are shown. All stand under Events.")
    st.caption("Checks of the statements over the twelve months to this report, against the twelve months to the report before. "
               "The limits are rules of thumb, not tested on history.")


# ---------------------------------------------------------------------------
# 6. Fair value
# ---------------------------------------------------------------------------
def value_move(page: Page) -> review.ValueMove:
    return review.value_move(history_store.history(page.ticker), page.now.published, page.earlier and page.earlier.published,
                             page.later and page.later.published)


def value_lines(page: Page) -> List[str]:
    """Our value before and after the results and what else changed between the two days."""
    move, lines = value_move(page), []
    for label, side in (("Before", move.before), ("After", move.after)):
        if side:
            value, price = (plain_text(fmt_price(side[column])) for column in ("fair_value", "price"))
            lines.append(f"{label}: **{value}** on {_day(side['day'])}, price {price}")
        else:
            lines.append(f"{label}: {NO}the application stored no value of this company in that time.")
    if move.change is not None:
        lines.append(f"Move: **{fmt_pct(move.change, signed=True)}**. " + (
            f"Besides the report, {'; '.join(move.reasons())}." if move.reasons() else
            "Method, model and risk-free rate stayed the same, so it comes from new figures, estimates and market data."))
    return lines


def _render_value(page: Page) -> None:
    for line in value_lines(page):
        st.markdown(line)
    move = value_move(page)
    if move.after and not move.settled:
        st.caption(f"The value after is from {move.after['waited']} days after the results. Yahoo Finance may show the new statements "
                   "later, so it can still rest on the old ones.")
    st.caption("A value is stored once on each day you open the company. Earlier days are not calculated afterwards.")


# ---------------------------------------------------------------------------
# 7. Brokers and 8. price
# ---------------------------------------------------------------------------
def broker_text(page: Page, found: pd.DataFrame) -> str:
    """How many raised and cut their target, from :func:`review.broker_moves`."""
    if found.empty:
        return f"No broker wrote about the company from {_day(page.now.published)} to two weeks after."
    changed = found.loc[found["change"].abs() > 1e-9, "change"]
    up = int((changed > 0).sum())
    return (f"**{up}** raised and **{len(changed) - up}** cut their target; {found['firm'].nunique()} firms wrote."
            + (f" Middle change: {fmt_pct(changed.median(), signed=True)}." if len(changed) else ""))


def _render_brokers(page: Page) -> None:
    history = load_brokers(page.ticker)["history"]
    published = page.now.published
    if history.empty or published is None:
        st.caption(f"{NO}{'no statement of a broker is known' if history.empty else 'the day of the results is unknown'}.")
        return
    found = review.broker_moves(history, published)
    st.markdown(broker_text(page, found))
    if len(found):
        st.dataframe(pd.DataFrame({
            "Date": found["date"].dt.strftime("%Y-%m-%d"), "Firm": found["firm"], "Grade": found["grade"],
            "Old target": found["old_target"], "New target": found["target"], "Change (%)": found["change"] * 100}),
            hide_index=True, width="stretch", height=248, key=f"{KEY}brokers",
            column_config={**{c: st.column_config.NumberColumn(format="$%.2f") for c in ("Old target", "New target")},
                           "Change (%)": st.column_config.NumberColumn(format="%+.1f")})
    if pd.Timestamp.now() < published + pd.Timedelta(days=review.BROKER_DAYS):
        st.caption("The two weeks are not over yet.")


def _render_price(page: Page) -> None:
    row = page.now.reaction
    if row is None:
        st.caption(f"{NO}no earnings date of Yahoo Finance fits this report.")
        return
    usual = review.usual_reaction(page.reactions, page.now.published)
    day, week = st.columns(2)
    day.metric("First day", fmt_pct(row["move"], signed=True),
               f"usual ±{fmt_pct(usual['move'])}" if usual else None, delta_color="off", delta_arrow="off")
    week.metric("Next 5 trading days", fmt_pct(row["drift"], signed=True) if to_float(row["drift"]) is not None else "No data",
                f"usual ±{fmt_pct(usual['drift'])}" if usual and usual["drift"] is not None else None, delta_color="off", delta_arrow="off")
    if to_float(row["excess"]) is not None:
        st.markdown(f"Against the fund of its sector on the first day: **{fmt_pct(row['excess'], signed=True)}**")
    st.caption(f"Usual is the middle size of the moves after {usual['reports']} earlier reports, up or down." if usual
               else f"{NO}fewer than four earlier reports, so nothing is usual yet.")


# ---------------------------------------------------------------------------
# 9. Idea
# ---------------------------------------------------------------------------
def idea_gap(page: Page, idea: journal.Idea) -> str:
    """Why an idea has no states for this report."""
    return "the idea was written after this report." if page.report.filed and idea.created[:10] > page.report.filed else "the idea was not checked against this report."


def _render_ideas(page: Page, today: Callable[[], Optional[Dict[str, Any]]]) -> None:
    try:
        ideas = journal.ideas(page.ticker)
        if any(i.open for i in ideas) and (now := today()):
            _check_reports(page.ticker, ideas, lambda: page.figures, now)
        found = [(idea, review.idea_states(journal.states(idea.id), page.report, journal.SAME_REPORT_DAYS)) for idea in ideas]
    except STORE_ERRORS as exc:
        st.caption(f"{NO}the journal could not be read: {exc}")
        return
    if not ideas:
        st.caption("You have written no idea about this company. The Journal section is the place for it.")
    for idea, states in found:
        st.markdown(f"**Idea of {_day(idea.created)}**" + ("" if idea.open else f", closed {_day(idea.closed)}: {idea.outcome}"))
        if states.empty:
            st.caption(f"{NO}{idea_gap(page, idea)}")
            continue
        st.dataframe(pd.DataFrame({"Condition": states["text"], "State": states["state"], "Figure": states["figure"]})
                     .style.map(lambda s: STYLES.get(s, ""), subset=["State"]), hide_index=True, width="stretch", key=f"{KEY}idea_{idea.id}")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def _part(title: str, renderer: Callable[..., None], *args: Any) -> None:
    with st.container(border=True):
        st.markdown(f"##### {title}")
        render_section(title, renderer, *args)


def _header(moment: Moment) -> str:
    report, parts = moment.report, []
    if moment.published is not None:
        parts.append(f"results on {_day(moment.published)}")
    if moment.release:
        parts.append(f"[release]({moment.release['url']})")
    if report.filed:
        parts.append(f"[report {report.form}]({report.url}) filed on {_day(report.filed)}" if report.url
                     else f"report {report.form} filed on {_day(report.filed)}")
    else:
        parts.append("annual statements of Yahoo Finance, no filing found")
    return f"{report.label}: {', '.join(parts)}"


def load_moments(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> Tuple[Figures, List[Moment], pd.DataFrame]:
    """The reports that can be looked at and one more, newest first, with their releases and earnings dates."""
    figures = _figures(ticker, financial_data, company_info)
    reports = figures.reports(review.SHOWN + 1)
    if not reports:
        return figures, [], pd.DataFrame()
    reactions = load_events(ticker, canonical_sector(company_info, financial_data))["reactions"]
    releases = guidance.list_releases(ticker)
    return figures, [review.match(report, releases, reactions) for report in reports], reactions


def page_of(ticker: str, figures: Figures, moments: Sequence[Moment], reactions: pd.DataFrame, place: int) -> Page:
    return Page(ticker, figures, moments[place], moments[place + 1] if place + 1 < len(moments) else None, moments[place - 1] if place else None, reactions)


def render_after_report(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any], price_data: pd.DataFrame,
                        **_: Any) -> None:
    """Nine parts about one report; each says why it has no data and never shows figures of another report instead."""
    st.subheader("After the report")
    figures, moments, reactions = load_moments(ticker, financial_data, company_info)
    if not moments:
        st.info("No report of this company could be read.", icon=":material/info:")
        return
    if sec_edgar.refused():
        st.info("SEC refuses requests for the moment, so parts may be missing. Try again in about ten minutes.", icon=":material/cloud_off:")
    labels = [m.report.label for m in moments[: review.SHOWN]]
    chosen = st.selectbox("Report", labels, key=f"{KEY}report_{ticker}")
    place = labels.index(chosen)
    page = page_of(ticker, figures, moments, reactions, place)
    st.markdown(_header(page.now))
    if not place:
        _note_newer(page.now, guidance.list_releases(ticker))

    def today() -> Optional[Dict[str, Any]]:
        """Price and our value for conditions about the price; they need full years."""
        if is_quarterly(list(get_statement(financial_data, "income_statement").columns)):
            return None
        own = price_and_value(ticker, financial_data, company_info, price_data)
        return {"price": own["price"], "fair_value": own["fair"]}

    _part("Results", _render_results, page)
    _part("What changed more than usual", _render_deviations, page)
    _part("Promises", _render_promises, page)
    _part("Risks named by the company", _render_risk_changes, page)
    _part("Flags", _render_flags, page)
    left, right = st.columns(2)
    with left:
        _part("Our value before and after", _render_value, page)
        _part("Reaction of the price", _render_price, page)
    with right:
        _part("Brokers in the two weeks after", _render_brokers, page)
        _part("My idea", partial(_render_ideas, page, today))
    st.caption("Nothing on this page changes our value or the rating. For research and education only, not investment advice.")


def _note_newer(latest: Moment, releases: List[Dict[str, Any]]) -> None:
    """Results are out, the report itself is not."""
    known = max(filter(None, (latest.report.filed, latest.release["filed"] if latest.release else "")), default="")
    newer = [r for r in releases if known and pd.Timestamp(r["filed"]) > pd.Timestamp(known) + pd.Timedelta(days=30)]
    if newer:
        st.caption(f"The company published [newer results]({newer[0]['url']}) on {_day(newer[0]['filed'])}. Their page appears here once the "
                   "report itself is filed with SEC.")
