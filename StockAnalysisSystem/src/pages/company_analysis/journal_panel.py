"""Journal section of a company: write an idea with measurable conditions and see how they stand (SPEC F60)."""

from __future__ import annotations

import logging
import sqlite3
from datetime import date
from functools import partial
from typing import Any, Callable, Dict, List, Mapping, Optional

import pandas as pd
import streamlit as st

from StockAnalysisSystem.src.models import thesis
from StockAnalysisSystem.src.models.thesis import BROKEN, HOLDING, NO_DATA, WEAKENING, Condition
from StockAnalysisSystem.src.models.trailing import Figures, load_figures
from StockAnalysisSystem.src.pages.company_analysis.journal_comment_panel import forget, render_comment
from StockAnalysisSystem.src.pages.company_analysis.opinions.brokers_panel import price_and_value
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import (
    fmt_pct,
    fmt_price,
    get_statement,
    is_quarterly,
    plain_text,
)
from StockAnalysisSystem.src.pages.company_analysis.red_flags_panel import _annual
from StockAnalysisSystem.src.pages.company_analysis.scenarios_panel import render_saved_scenarios
from StockAnalysisSystem.src.utils import journal, user_store
from StockAnalysisSystem.src.utils.journal import Idea

logger = logging.getLogger(__name__)

KEY = "jr_"
NEW = "new"  # value of the form key while a new idea is written
MAX_ROWS = 8
COLORS = {HOLDING: "green", WEAKENING: "orange", BROKEN: "red", NO_DATA: "gray"}
STYLES = {HOLDING: "background-color: rgba(116, 241, 116, 0.10)", WEAKENING: "background-color: rgba(255, 245, 157, 0.28)",
          BROKEN: "background-color: rgba(244, 143, 177, 0.40)", NO_DATA: "color: #8a8a8a"}
#: What can go wrong with the file of the journal
STORE_ERRORS = (OSError, sqlite3.Error, user_store.NewerFile)
PURPOSE = ("An idea is written down together with 3 to 5 conditions that can be measured, and at least one of them has to be able to "
           "prove you wrong. After each new report every condition is marked as holding, weakening (beyond the limit by at most a "
           "tenth of it), broken or without data. Earlier marks are never changed, so later you see what you really thought.")


def badges(counts: Mapping[str, int]) -> str:
    """``3 holding`` ``1 broken`` as Markdown badges; states nobody is in are left out."""
    return " ".join(f":{COLORS[s]}-badge[{n} {s}]" for s, n in counts.items() if n)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _figures(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> Figures:
    """Figures of all reports, read once per company and session."""
    stored = st.session_state.get(f"{KEY}memo") or {}
    if stored.get("ticker") != ticker:
        with st.spinner("Reading the reported figures; a few seconds the first time..."):
            stored = {"ticker": ticker, "figures": load_figures(ticker, _annual(ticker, financial_data), company_info)}
        st.session_state[f"{KEY}memo"] = stored
    return stored["figures"]


def _check_reports(ticker: str, ideas: List[Idea], figures: Callable[[], Figures], today: Mapping[str, Any]) -> None:
    """Judge the open ideas after reports that came since; once per company, session and day."""
    done, now = f"{KEY}checked", (ticker, date.today().isoformat())
    if st.session_state.get(done) == now or not any(i.open for i in ideas):
        return
    for idea in ideas:
        if idea.open:
            journal.update(idea.id, figures(), today)
    st.session_state[done] = now


# ---------------------------------------------------------------------------
# Form
# ---------------------------------------------------------------------------
def _factor(metric: thesis.Metric) -> int:
    return 100 if metric.unit == thesis.PERCENT else 1


def _put_row(condition: Condition) -> None:
    """Add a line with this condition to the form."""
    state = st.session_state
    n = state[f"{KEY}next"] = state.get(f"{KEY}next", 0) + 1
    state[f"{KEY}rows"] = [*state.get(f"{KEY}rows", []), n]
    state[f"{KEY}metric_{n}"], state[f"{KEY}side_{n}"] = condition.metric, condition.direction
    state[f"{KEY}limit_{n}"] = round(condition.limit * _factor(thesis.METRIC[condition.metric]), 4)
    state[f"{KEY}proof_{n}"], state[f"{KEY}id_{n}"] = condition.disproves, condition.id


def _row(n: int) -> Condition:
    state = st.session_state
    metric = thesis.METRIC[state[f"{KEY}metric_{n}"]]
    return Condition(metric.key, state[f"{KEY}side_{n}"], round(state[f"{KEY}limit_{n}"] / _factor(metric), 6),
                     bool(state[f"{KEY}proof_{n}"]), state.get(f"{KEY}id_{n}", ""))


def _open_form(target: str) -> None:
    _close_form()
    st.session_state[f"{KEY}form"] = target


def start_with(text: str) -> None:
    """Open the form of a new idea with this text, for a button in another section."""
    _open_form(NEW)
    st.session_state[f"{KEY}draft"] = text[:journal.MAX_TEXT]


def _close_form() -> None:
    kept = {f"{KEY}{name}" for name in ("memo", "checked", "next")}
    for key in [k for k in st.session_state if isinstance(k, str) and k.startswith(KEY) and k not in kept]:
        del st.session_state[key]


def _starting_condition(key: str, figures: Figures) -> Condition:
    """The proposal for a metric; without one its present figure, else zero to be filled in."""
    reports = figures.reports(1)
    years = figures.years(reports[0]) if reports else []
    if found := thesis.propose(key, years, figures.kinds):
        return found
    metric = thesis.METRIC[key]
    reading = thesis.read(key, years)[0]
    value = reading.value if reading and abs(reading.value) != float("inf") else 1.0 if key == "price_to_value" else 0.0
    return Condition(key, metric.direction, round(value, 3))


def _metric_changed(n: int, figures: Figures) -> None:
    """Another figure needs another side and limit."""
    state = st.session_state
    found = _starting_condition(state[f"{KEY}metric_{n}"], figures)
    state[f"{KEY}side_{n}"] = found.direction
    state[f"{KEY}limit_{n}"] = round(found.limit * _factor(thesis.METRIC[found.metric]), 4)


def _add_row(figures: Figures) -> None:
    used = {st.session_state[f"{KEY}metric_{n}"] for n in st.session_state[f"{KEY}rows"]}
    key = next(m.key for m in thesis.applicable(figures.kinds) if m.key not in used)
    _put_row(_starting_condition(key, figures))


def _drop_row(n: int) -> None:
    st.session_state[f"{KEY}rows"] = [k for k in st.session_state[f"{KEY}rows"] if k != n]


def _save(ticker: str, name: Optional[str], figures: Figures, today: Mapping[str, Any]) -> None:
    state = st.session_state
    conditions, text, target = [_row(n) for n in state[f"{KEY}rows"]], state.get(f"{KEY}text", ""), state[f"{KEY}form"]
    try:
        if target == NEW:
            journal.add(ticker, name, text, conditions, figures, today["price"], today["fair_value"])
        else:
            journal.edit(target, text, conditions, figures, today["price"], today["fair_value"])
    except ValueError as exc:
        state[f"{KEY}problem"] = str(exc)
    except STORE_ERRORS as exc:
        logger.warning("Idea not saved: %s", exc)
        state[f"{KEY}problem"] = f"The idea could not be saved: {exc}"
    else:
        _close_form()


def _render_row(n: int, figures: Figures, today: Mapping[str, Any]) -> None:
    metric = thesis.METRIC[st.session_state[f"{KEY}metric_{n}"]]
    options = [m.key for m in thesis.applicable(figures.kinds)]
    options = options if metric.key in options else [metric.key, *options]
    columns = st.columns([4, 1.4, 1.6, 2, 0.6], vertical_alignment="bottom")
    columns[0].selectbox("Figure", options, key=f"{KEY}metric_{n}", on_change=_metric_changed, args=(n, figures),
                         format_func=lambda k: f"{thesis.METRIC[k].group}: {thesis.METRIC[k].name}", help=metric.formula)
    columns[1].selectbox("Side", thesis.DIRECTIONS, key=f"{KEY}side_{n}")
    unit = {thesis.PERCENT: "Limit, %", thesis.TIMES: "Limit, times", thesis.NUMBER: "Limit"}[metric.unit]
    columns[2].number_input(unit, step=round(metric.step * _factor(metric), 4), format="%.2f", key=f"{KEY}limit_{n}")
    columns[3].checkbox("Proves me wrong", key=f"{KEY}proof_{n}", help="If this breaks, the idea was wrong. Mark at least one.")
    columns[4].button("", icon=":material/delete:", key=f"{KEY}drop_{n}", on_click=_drop_row, args=(n,), help="Remove this condition")
    now = journal.states_now([_row(n)], figures, today)[0]
    st.markdown(f":{COLORS[now.state]}-badge[{now.state}] :gray[Now {plain_text(now.figure)}. {plain_text(now.detail)}]")


def _render_form(ticker: str, name: Optional[str], figures: Figures, today: Mapping[str, Any]) -> None:
    state = st.session_state
    target, reports = state[f"{KEY}form"], figures.reports(1)
    idea = None if target == NEW else journal.get(target)
    if f"{KEY}rows" not in state:
        state[f"{KEY}rows"], state[f"{KEY}text"] = [], idea.text if idea else state.pop(f"{KEY}draft", "")
        for condition in idea.conditions if idea else thesis.draft(figures.years(reports[0]) if reports else [], figures.kinds):
            _put_row(condition)
    st.subheader("Change the idea" if idea else "New idea")
    source = f" Figures after the last report: {reports[0].label}, {reports[0].form}." if reports else ""
    st.caption("The limits are proposed from the company's own last years: what it meets today and met in at least half of them; for "
               "growth half of that, because growth slows down with size. They are rules of thumb, not tested on history. Change "
               f"them as you see it.{source}")
    st.text_area("Why this company (optional)", key=f"{KEY}text", max_chars=journal.MAX_TEXT, height=90,
                 placeholder="In your own words: what do you expect, and what do others not see?")
    if not state[f"{KEY}rows"]:
        st.caption("There is no condition yet. Add at least one that can prove you wrong.")
    for n in state[f"{KEY}rows"]:
        with st.container(border=True):
            _render_row(n, figures, today)
    if len(state[f"{KEY}rows"]) < MAX_ROWS:
        st.button("Add a condition", key=f"{KEY}add", icon=":material/add:", on_click=_add_row, args=(figures,))
    if problem := state.pop(f"{KEY}problem", None):
        st.error(plain_text(problem))
    if idea:
        st.caption("A condition with a changed figure, side or limit starts anew today; the old one stays in the history.")
    with st.container(horizontal=True):
        st.button("Save the idea", type="primary", key=f"{KEY}save", on_click=_save, args=(ticker, name, figures, today))
        st.button("Cancel", key=f"{KEY}cancel", on_click=_close_form)


# ---------------------------------------------------------------------------
# An idea
# ---------------------------------------------------------------------------
def _then_and_now(label: str, then: Optional[float], now: Optional[float]) -> str:
    change = f" ({fmt_pct(now / then - 1, signed=True)})" if then and now else ""
    return plain_text(f"{label} then {fmt_price(then) if then else 'no data'}, now {fmt_price(now) if now else 'no data'}{change}")


def conditions_table(idea: Idea, table: pd.DataFrame) -> pd.DataFrame:
    """The conditions of an idea with their last state."""
    now = journal.latest(table)
    rows = []
    for c in idea.conditions:
        s = now.loc[c.id] if c.id in now.index else {}
        rows.append({"Condition": c.text, "State": s.get("state", NO_DATA), "Figure": s.get("figure", ""),
                     "Proves me wrong": c.disproves, "Period to": s.get("period"), "Report": s.get("form", ""),
                     "Document": s.get("url") or None, "From": s.get("detail", "")})
    return pd.DataFrame(rows)


def history_table(table: pd.DataFrame) -> pd.DataFrame:
    """Every stored check, newest first, also of conditions that were replaced."""
    shown = table.iloc[::-1]
    return pd.DataFrame({"Checked": shown["checked"].str[:10], "Condition": shown["text"], "State": shown["state"], "Figure": shown["figure"],
                         "Period to": shown["period"], "Report": shown["form"], "Document": shown["url"].where(shown["url"] != "", None),
                         "Replaced": shown["ended"].str[:10].where(shown["ended"].notna(), "")}).reset_index(drop=True)


def _styled(table: pd.DataFrame) -> Any:
    return table.style.map(lambda s: STYLES.get(s, ""), subset=["State"])


def _do(action: Callable[..., None], *args: Any) -> None:
    """A change of the journal from a button."""
    try:
        action(*args)
    except (ValueError, *STORE_ERRORS) as exc:
        logger.warning("Journal not changed: %s", exc)
        st.toast(f"The journal could not be changed: {exc}")


def _delete(idea_id: str) -> None:
    _do(journal.delete, idea_id)
    if journal.get(idea_id) is None:
        _do(forget, idea_id)


def _close_idea(idea_id: str) -> None:
    state = st.session_state
    _do(journal.close, idea_id, state.get(f"{KEY}outcome_{idea_id}"), state.get(f"{KEY}lesson_{idea_id}", ""))


def render_idea(idea: Idea, today: Mapping[str, Any], edit: Optional[Callable[[str], None]] = None) -> None:
    """One idea: then and now, the conditions, every check and what can be done with it."""
    table, link = journal.states(idea.id), {"Document": st.column_config.LinkColumn(display_text="Open")}
    with st.container(border=True):
        st.markdown(f"**{plain_text(idea.name)}**, written on {pd.Timestamp(idea.created):%b %d, %Y} &nbsp; {badges(journal.count_states(table))}")
        if not idea.open:
            st.markdown(f":blue-badge[Closed {pd.Timestamp(idea.closed):%b %d, %Y}: {idea.outcome}] {plain_text(idea.lesson)}")
        if idea.text:
            st.markdown(plain_text(idea.text).replace("\n", "  \n"))
        st.markdown(_then_and_now("Price", idea.price, today.get("price")) + "  \n"
                    + _then_and_now("Our value", idea.fair_value, today.get("fair_value")))
        shown = conditions_table(idea, table)
        failed = shown.loc[(shown["State"] == BROKEN) & shown["Proves me wrong"], "Condition"].tolist() if len(shown) else []
        if failed:
            st.markdown(f":red-badge[Broken] You wrote that this would prove you wrong: {plain_text('; '.join(failed))}.")
        if len(shown):
            st.dataframe(_styled(shown), hide_index=True, width="stretch", key=f"{KEY}table_{idea.id}", column_config=link)
        with st.expander(f"Every check ({len(table)})"):
            st.dataframe(_styled(history_table(table)), hide_index=True, width="stretch", key=f"{KEY}history_{idea.id}", column_config=link)
        render_comment(idea, table)
        with st.container(horizontal=True):
            if idea.open:
                if edit:
                    st.button("Edit", key=f"{KEY}edit_{idea.id}", icon=":material/edit:", on_click=edit, args=(idea.id,))
                with st.popover("Close the idea", icon=":material/flag:"):
                    st.radio("How did it end?", journal.OUTCOMES, key=f"{KEY}outcome_{idea.id}")
                    st.text_area("What did you learn (optional)", key=f"{KEY}lesson_{idea.id}", max_chars=journal.MAX_TEXT)
                    st.button("Close it", type="primary", key=f"{KEY}close_{idea.id}", on_click=_close_idea, args=(idea.id,))
            else:
                st.button("Open again", key=f"{KEY}reopen_{idea.id}", on_click=_do, args=(journal.reopen, idea.id))
            with st.popover("Delete", icon=":material/delete:"):
                st.markdown("The idea, its conditions and every check will be gone for good.")
                st.button("Delete for good", key=f"{KEY}delete_{idea.id}", on_click=_delete, args=(idea.id,))


# ---------------------------------------------------------------------------
# Section
# ---------------------------------------------------------------------------
def render_journal(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any], price_data: pd.DataFrame,
                   **_: Any) -> None:
    """Form or ideas of this company. Nothing is loaded before there is an idea or the user starts one."""
    try:
        ideas = journal.ideas(ticker)
    except STORE_ERRORS as exc:
        st.error(f"The journal could not be read: {exc} The file was left as it is.")
        return
    figures = partial(_figures, ticker, financial_data, company_info)
    own = price_and_value(ticker, financial_data, company_info, price_data)
    today = {"price": own["price"], "fair_value": own["fair"]}
    quarterly = is_quarterly(list(get_statement(financial_data, "income_statement").columns))
    if quarterly:  # our value needs full years, so nothing of it is stored now
        st.caption("Choose annual financial statements in the sidebar to write or change an idea: our value of the day is stored with it "
                   "and needs full years.")
        today["fair_value"] = None
    else:
        if st.session_state.get(f"{KEY}form"):
            _render_form(ticker, (company_info or {}).get("name"), figures(), today)
            return
        _check_reports(ticker, ideas, figures, today)
    st.subheader("Idea journal")
    if not ideas:
        st.markdown(PURPOSE)
    st.button("Write another idea" if ideas else "Write down an idea", type="secondary" if ideas else "primary", key=f"{KEY}write",
              icon=":material/edit_note:", on_click=_open_form, args=(NEW,), disabled=quarterly)
    for idea in sorted(ideas, key=lambda i: not i.open):
        render_idea(idea, today, None if quarterly else _open_form)
    render_saved_scenarios(ticker, "jr_scenarios_")
    st.caption("Growth, margins and debt are taken over the last twelve months from the reports filed with SEC. The journal is stored only on "
               "this computer and changes neither our value nor the rating. For research and education only, not investment advice.")
