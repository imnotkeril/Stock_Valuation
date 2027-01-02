"""Comment under an idea of the journal: what the last report changed, and the reasons the company gives (SPEC AC76.1)."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from StockAnalysisSystem.src.ai import documents, harness, journal_comment
from StockAnalysisSystem.src.pages.company_analysis.ask_report_panel import render_answer
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import plain_text
from StockAnalysisSystem.src.pages.model_choice import choose_model, run_button, work
from StockAnalysisSystem.src.utils import user_store
from StockAnalysisSystem.src.utils.journal import Idea

KEY = "jc_"
STORE = "ai_journal"
KEEP = 12  # comments kept per idea, one for each report


def saved(idea_id: str) -> List[Dict[str, Any]]:
    """Kept comments of an idea, the newest report first."""
    rows = user_store.load(STORE).get(idea_id)
    return [r for r in rows if isinstance(r, dict) and isinstance(r.get("parts"), list)] if isinstance(rows, list) else []


def _store(idea_id: str, rows: List[Dict[str, Any]]) -> None:
    kept = {key: value for key, value in user_store.load(STORE).items() if key != idea_id}
    user_store.save(STORE, {**kept, idea_id: rows[:KEEP]} if rows else kept)


def forget(idea_id: str) -> None:
    """Remove the comments of an idea that is deleted."""
    if saved(idea_id):
        _store(idea_id, [])


def _forget_one(idea_id: str, period: str) -> None:
    _store(idea_id, [r for r in saved(idea_id) if r.get("period") != period])


def _keep(idea_id: str, entry: Dict[str, Any]) -> None:
    rows = [entry, *(r for r in saved(idea_id) if r.get("period") != entry["period"])]
    _store(idea_id, sorted(rows, key=lambda r: str(r.get("period")), reverse=True))


def _render_new(idea: Idea, table: pd.DataFrame) -> None:
    key = f"{KEY}{idea.id}_"
    if not st.toggle("Explain the last report with AI", key=f"{key}open",
                     help="Code lists how your conditions changed. A language model looks in the report for the reasons the company gives."):
        return
    found = journal_comment.subject(table)
    if found is None:
        st.caption("No condition of this idea was checked against a report filed with SEC yet.")
        return
    if not found.topics:
        st.caption("The conditions of this idea are about the price only, and a report does not explain the price.")
        return
    provider = choose_model(key)
    if provider is None or not run_button(key, f"Explain the {found.title}", provider, len(found.topics), False):
        return

    def job(progress: harness.Progress) -> List[Any]:
        progress("Loading the report")
        document = documents.load_filing(idea.symbol, found.url)
        if document is None:
            raise ValueError("The report could not be read.")
        return journal_comment.write_comment(provider, document, found.topics, progress)

    parts = work(job)
    if parts is not None:
        _keep(idea.id, {"period": found.period, "report": found.title, "url": found.url, "model": provider.name, "day": date.today().isoformat(),
                        "changes": [c.text for c in found.changes], "parts": [[name, harness.to_dict(answer)] for name, answer in parts]})


def _render_saved(idea: Idea) -> None:
    for number, entry in enumerate(saved(idea.id)):
        with st.expander(plain_text(f"Comment on the {entry.get('report')}"), expanded=number == 0):
            try:
                parts = [(str(name), harness.from_dict(answer)) for name, answer in entry["parts"]]
                changes = [str(c) for c in entry["changes"]]
            except (KeyError, TypeError, ValueError):  # the file can be edited by hand
                st.caption("This comment can no longer be read.")
                continue
            st.markdown("**Your conditions**\n" + "\n".join(f"- {plain_text(c)}" for c in changes))
            for name, answer in parts:
                render_answer(name, answer)
            st.caption(plain_text(f"The changes are counted by code. The reasons are an AI draft by {entry.get('model')}, {entry.get('day')}; each quote was taken "
                                  "from the report by code. They are the company's own words on its results. Nothing here changes a condition, our value or the "
                                  "rating. Not investment advice."))
            st.button("Delete the comment", key=f"{KEY}delete_{idea.id}_{entry.get('period')}", icon=":material/delete:", on_click=_forget_one,
                      args=(idea.id, str(entry.get("period"))))


def render_comment(idea: Idea, table: pd.DataFrame) -> None:
    """Offer a comment for an open idea and show the kept ones. ``table`` comes from :func:`journal.states`."""
    if idea.open and len(table):
        _render_new(idea, table)
    _render_saved(idea)
