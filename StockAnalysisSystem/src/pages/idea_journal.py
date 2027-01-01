"""Idea Journal page: every idea with its conditions, then and now, and what was learned from closed ones (SPEC AC60.3)."""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from StockAnalysisSystem.src.models import thesis
from StockAnalysisSystem.src.models.thesis import BROKEN
from StockAnalysisSystem.src.navigation import COMPANY_ANALYSIS, get_active_ticker, go_to
from StockAnalysisSystem.src.pages.company_analysis.journal_panel import PURPOSE, STORE_ERRORS, render_idea
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import close_series, plain_text, render_section
from StockAnalysisSystem.src.universe import idea_check
from StockAnalysisSystem.src.utils import events, history_store, journal
from StockAnalysisSystem.src.utils.data_loader import DataLoader
from StockAnalysisSystem.src.utils.journal import Idea

logger = logging.getLogger(__name__)

SHOW = {"Open": lambda i, n: i.open, "Only broken": lambda i, n: i.open and n[BROKEN] > 0, "Closed": lambda i, n: not i.open}
PRICE_DAYS = 14


def _today(symbol: str) -> Dict[str, Any]:
    """Last ``price``, last stored ``fair_value`` and the ``next`` report; None for what is not known."""
    found: Dict[str, Any] = {"price": None, "fair_value": None, "next": None}
    loader, today = DataLoader(), date.today()

    def price() -> Optional[float]:
        close = close_series(loader.get_historical_prices(symbol, (today - timedelta(days=PRICE_DAYS)).isoformat(), today.isoformat()))
        return float(close.iloc[-1]) if len(close) else None

    def fair_value() -> Optional[float]:
        values = history_store.history(symbol)["fair_value"].dropna()
        return float(values.iloc[-1]) if len(values) else None

    def report() -> Optional[date]:
        coming = events.upcoming_events(loader.get_company_extras(symbol))
        return next((e["date"].date() for e in coming if e["event"] == "Earnings report"), None)

    for key, read in (("price", price), ("fair_value", fair_value), ("next", report)):
        try:
            found[key] = read()
        except Exception:  # one missing source leaves a gap in the table, not the page
            logger.exception("No %s for %s", key, symbol)
    return found


def ideas_table(ideas: List[Idea], counts: Dict[str, Dict[str, int]], today: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """One row per idea."""
    number = lambda values: pd.to_numeric(pd.Series(values, dtype=object), errors="coerce")  # noqa: E731
    table = pd.DataFrame({
        "Company": [f"{i.symbol} - {i.name}" for i in ideas], "Written": [i.created[:10] for i in ideas],
        "Price then": number([i.price for i in ideas]), "Price now": number([today[i.symbol]["price"] for i in ideas]),
        "Our value then": number([i.fair_value for i in ideas]), "Our value now": number([today[i.symbol]["fair_value"] for i in ideas]),
        **{state.capitalize(): [counts[i.id][state] for i in ideas] for state in thesis.STATES},
        "Next report": [today[i.symbol]["next"] for i in ideas]})
    if any(not i.open for i in ideas):
        table["Outcome"] = [i.outcome or "" for i in ideas]
        table["Lesson"] = [i.lesson for i in ideas]
    return table


def lessons(ideas: List[Idea], states: Dict[str, pd.DataFrame]) -> List[str]:
    """How closed ideas ended and which conditions broke most often in those that were wrong."""
    closed = [i for i in ideas if not i.open]
    if not closed:
        return []
    ended = pd.Series([i.outcome for i in closed]).value_counts().reindex(journal.OUTCOMES, fill_value=0)
    lines = [f"Closed ideas: {len(closed)}. " + ", ".join(f"{name}: **{n}**" for name, n in ended.items()) + "."]
    last = [journal.latest(states[i.id]) for i in closed if i.outcome == journal.WRONG]
    broken = pd.Series([thesis.METRIC[m].name for now in last for m in set(now.loc[now["state"] == BROKEN, "metric"])], dtype=object)
    if len(broken):
        lines.append("Broken most often when you were wrong: "
                     + ", ".join(f"{name} ({n})" for name, n in broken.value_counts().head(3).items()) + ".")
    return lines


def _check_all(symbols: List[str]) -> None:
    """Look for new reports of the companies with open ideas."""
    bar = st.progress(0.0, "Looking for new reports...")
    new, failed = idea_check.check_ideas(symbols, progress=lambda done, total, name: bar.progress(done / total, f"Looking for new reports: {name}"))
    bar.empty()
    st.caption((f"New checks: {new}." if new else "No new report since the last check.")
               + (f" Not reached: {', '.join(failed)}. Try again later." if failed else ""))


def _import(uploaded: Any) -> None:
    try:
        done = journal.import_json(uploaded.getvalue().decode("utf-8"))
    except (ValueError, *STORE_ERRORS) as exc:  # a file that is not text is a ValueError too
        st.error(plain_text(str(exc)))
        return
    st.success(f"Added: {done['added']}. Already here and left as they are: {done['skipped']}.")


def _render_files(ideas: List[Idea]) -> None:
    with st.expander("Save or load the journal as a file"):
        st.caption("The file holds your texts, conditions and every check. An idea that is already here is never overwritten.")
        if ideas:
            st.download_button("Save as a file", journal.export_json(), f"idea_journal_{date.today():%Y-%m-%d}.json", "application/json",
                               key="ij_export", icon=":material/download:")
        uploaded = st.file_uploader("Load a saved journal", type="json", key="ij_file")
        if uploaded and st.button("Add its ideas", key="ij_import"):
            _import(uploaded)


def render_idea_journal() -> None:
    st.title("Idea Journal")
    try:
        ideas = journal.ideas()
        states = {i.id: journal.states(i.id) for i in ideas}
    except STORE_ERRORS as exc:
        st.error(f"The journal could not be read: {exc} The file was left as it is.")
        return
    if ideas:
        render_section("Ideas", _render_ideas, ideas, states)
    else:
        st.markdown(PURPOSE)
        st.markdown("To write the first one, open a company and choose **Journal**.")
        ticker = get_active_ticker()
        st.button(f"Write an idea about {ticker}" if ticker else "Choose a company", key="ij_first", type="primary", on_click=go_to,
                  args=(COMPANY_ANALYSIS, ticker, "Journal"), icon=":material/edit_note:")
    _render_files(ideas)
    st.caption("This is not a portfolio: it holds no quantities and no money, and it changes neither our value nor the rating. For research "
               "and education only, not investment advice.")


def _render_ideas(ideas: List[Idea], states: Dict[str, pd.DataFrame]) -> None:
    st.caption("Why you thought a company was good, and whether it is still true.")
    counts = {key: journal.count_states(table) for key, table in states.items()}
    left, right = st.columns([3, 2], vertical_alignment="bottom")
    show = left.segmented_control("Show", list(SHOW), default="Open", key="ij_show") or "Open"
    symbols = list(dict.fromkeys(i.symbol for i in ideas if i.open))
    if right.button("Check for new reports", key="ij_check", icon=":material/refresh:", disabled=not symbols, width="stretch"):
        _check_all(symbols)
        states = {i.id: journal.states(i.id) for i in ideas}
        counts = {key: journal.count_states(table) for key, table in states.items()}
    chosen = [i for i in ideas if SHOW[show](i, counts[i.id])]
    if chosen:
        with st.spinner("Loading prices and dates..."):
            today = {symbol: _today(symbol) for symbol in dict.fromkeys(i.symbol for i in chosen)}
        money = st.column_config.NumberColumn(format="$%.2f")
        st.dataframe(ideas_table(chosen, counts, today), hide_index=True, width="stretch", key="ij_table", column_config={
            name: money for name in ("Price then", "Price now", "Our value then", "Our value now")})
        st.caption("Our value now is the one stored when the company was last opened or checked. Report dates are estimates until the company "
                   "confirms them.")
        names = {i.id: f"{i.symbol} - {i.name}, {i.created[:10]}" for i in chosen}
        pick, analyze = st.columns([4, 1], vertical_alignment="bottom")
        key = pick.selectbox("Idea", list(names), format_func=names.get, key="ij_pick")
        idea = next(i for i in chosen if i.id == key)
        analyze.button("Open the company", key="ij_open", on_click=go_to, args=(COMPANY_ANALYSIS, idea.symbol, "Journal"), width="stretch")
        render_idea(idea, today[idea.symbol])
    else:
        st.markdown({"Open": "There is no open idea.", "Only broken": "No condition of an open idea is broken."}.get(
            show, "No idea was closed yet."))
    for line in lessons(ideas, states):
        st.markdown(line)


