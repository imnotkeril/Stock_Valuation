"""Ask the Report: questions, a memo and an own PDF, answered by a language model with checked quotes (SPEC F76)."""

from __future__ import annotations

import logging
import uuid
from datetime import date
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import streamlit as st

from StockAnalysisSystem.src import navigation
from StockAnalysisSystem.src.ai import budget, documents, figures, harness, providers
from StockAnalysisSystem.src.pages.company_analysis.filing_panel import edgar_loaded
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import fmt_money, fmt_pct, fmt_price, plain_text
from StockAnalysisSystem.src.utils import filing_facts, own_documents, sec_edgar, user_store

logger = logging.getLogger(__name__)

KEY = "ai_"
STORE = "ai_answers"
KEEP = 10  # answers kept per company
ASK, MEMO, PDF = "Ask a question", "Write a memo", "Check my PDF"
CLAUDE_LABEL = "Claude (Anthropic, paid)"
#: The local model that did best in our trial; any other can be chosen
PREFERRED = "qwen3.5:9b"

Part = Tuple[str, harness.Answer]


# ---------------------------------------------------------------------------
# Model, consent, limit
# ---------------------------------------------------------------------------
def _choose_model() -> Optional[providers.Provider]:
    """The chosen model, or None with an explanation of what is missing."""
    local = providers.local_models()
    ready, missing = providers.claude_state()
    options = [*local, *([CLAUDE_LABEL] if ready else [])]
    if not options:
        st.info("No language model is connected, and the rest of the application does not need one. Two ways to connect one:\n\n"
                f"- **On this computer, free:** start [Ollama](https://ollama.com) with a model such as `{PREFERRED}`. Reports stay on this computer.\n"
                f"- **Claude, paid:** {missing} Reports are then sent to Anthropic in the USA.", icon=":material/info:")
        return None
    start = options.index(PREFERRED) if PREFERRED in options else max(len(local) - 1, 0)
    if st.session_state.get(f"{KEY}model") not in options:
        st.session_state[f"{KEY}model"] = options[start]
    chosen = st.selectbox("Model", options, key=f"{KEY}model",
                          help="Models without a price run on this computer. A larger one reads better and takes longer.")
    if chosen != CLAUDE_LABEL:
        return providers.Local(chosen)
    return providers.Claude() if _render_consent() else None


def _render_consent() -> bool:
    """Consent before the first upload and the limit for a month."""
    if not budget.consent_given():
        st.info("Passages of the reports and of your PDF, together with your question, go to Anthropic in the USA. Anthropic may keep them for 30 days or longer under "
                   "its own terms. This application stores nothing there. Send a PDF only when its licence allows it.", icon=":material/cloud_upload:")
        st.button("I agree to send them", key=f"{KEY}consent", on_click=budget.set_consent, args=(True,))
        return False
    left, right = st.columns([2, 1], vertical_alignment="bottom")
    limit = left.number_input("Limit per month, USD", min_value=0.0, max_value=500.0, step=1.0, value=budget.limit(), key=f"{KEY}limit")
    if limit != budget.limit():
        budget.set_limit(limit)
    right.button("Withdraw the consent", key=f"{KEY}withdraw", on_click=budget.set_consent, args=(False,), width="stretch")
    st.caption(f"Spent this month: {budget.spent():.2f} USD. A request that could pass the limit is not sent.")
    return True


def _run_button(label: str, provider: providers.Provider, answers: int, phrases: bool, disabled: bool = False) -> bool:
    """The button with the cost beside it."""
    if provider.local:
        st.caption(f"Runs on this computer and costs nothing. Expect about half a minute for each of {answers} parts."
                   if answers > 1 else "Runs on this computer and costs nothing. Expect about half a minute.")
    else:
        highest = harness.highest_cost(provider, answers, phrases)
        st.caption(f"Costs at most {highest:.2f} USD, usually much less.")
        if budget.spent() + highest > budget.limit():
            st.caption("The run may stop halfway, because it could pass your limit.")
    return st.button(label, key=f"{KEY}run", type="primary", disabled=disabled)


def _work(job: Callable[[harness.Progress], Any]) -> Any:
    """``job`` with its progress on the page; None when the model failed."""
    with st.status("Reading...", expanded=True) as status:
        try:
            result = job(lambda text: st.write(plain_text(text)))
        except (providers.ModelError, ValueError) as exc:
            status.update(label="Stopped", state="error")
            st.error(plain_text(str(exc)), icon=":material/error:")
            return None
        status.update(label="Done", state="complete", expanded=False)
    return result


# ---------------------------------------------------------------------------
# Saved answers
# ---------------------------------------------------------------------------
def saved(ticker: str) -> List[Dict[str, Any]]:
    """Kept answers of a company, newest first."""
    rows = user_store.load(STORE).get(ticker)
    return [r for r in rows if isinstance(r, dict) and r.get("id") and isinstance(r.get("parts"), list)] if isinstance(rows, list) else []


def keep(ticker: str, title: str, model: str, parts: Sequence[Part]) -> None:
    entry = {"id": uuid.uuid4().hex, "title": title, "model": model, "day": date.today().isoformat(),
             "parts": [[name, harness.to_dict(answer)] for name, answer in parts]}
    user_store.save(STORE, {**user_store.load(STORE), ticker: [entry, *saved(ticker)][:KEEP]})


def _forget(ticker: str, entry_id: str) -> None:
    user_store.save(STORE, {**user_store.load(STORE), ticker: [r for r in saved(ticker) if r["id"] != entry_id]})


def _to_journal(text: str) -> None:
    from StockAnalysisSystem.src.pages.company_analysis import journal_panel

    journal_panel.start_with(text)
    navigation.open_tab("Journal")


def _render_answer(name: str, answer: harness.Answer) -> None:
    source = f"[{plain_text(answer.title)}]({answer.url})" if answer.url else plain_text(answer.title)
    st.markdown(f"**{plain_text(name)}**" + (f" · {source}" if name != answer.title else f" · [Open]({answer.url})" if answer.url else ""))
    if not answer.statements:
        st.markdown(":gray[Nothing in the passages found answers this.]")
    for statement in answer.statements:
        st.markdown(f"- {plain_text(statement.text)}  \n  :gray[{plain_text(statement.place)}: “{plain_text(statement.quote)}”]")
    if answer.dropped:
        st.caption(f"Left out, because the quote did not prove it: {answer.dropped}.")


def _render_saved(ticker: str) -> None:
    for number, entry in enumerate(saved(ticker)):
        with st.expander(plain_text(f"{entry['day']}: {entry['title']}"), expanded=number == 0):
            try:
                parts = [(str(name), harness.from_dict(answer)) for name, answer in entry["parts"]]
            except (KeyError, TypeError, ValueError):  # the file can be edited by hand
                st.caption("This answer can no longer be read.")
                continue
            st.caption(plain_text(f"AI draft by {entry['model']}. Each quote was taken from the report by code. Not investment advice."))
            for name, answer in parts:
                _render_answer(name, answer)
            with st.container(horizontal=True):
                st.button("Use in the journal", key=f"{KEY}journal_{entry['id']}", icon=":material/edit_note:", on_click=_to_journal,
                          args=(harness.as_text(parts, entry["model"], entry["day"]),), disabled=not any(a.statements for _, a in parts))
                st.button("Delete", key=f"{KEY}delete_{entry['id']}", icon=":material/delete:", on_click=_forget, args=(ticker, entry["id"]))


# ---------------------------------------------------------------------------
# The three jobs
# ---------------------------------------------------------------------------
def _other_reports(text: str) -> Tuple[List[Tuple[str, Dict[str, Any]]], List[str]]:
    """Latest annual reports of the companies typed in, and the symbols without one."""
    found, missing = [], []
    for symbol in dict.fromkeys(s.strip().upper() for s in text.replace(";", ",").split(",") if s.strip()):
        rows = sec_edgar.get_annual_reports(symbol, 1).to_dict("records")
        if rows:
            found.append((symbol, rows[0]))
        else:
            missing.append(symbol)
    return found, missing


def _load(chosen: Sequence[Tuple[str, Dict[str, Any]]], progress: harness.Progress) -> List[documents.Document]:
    found = []
    for symbol, filing in chosen:
        progress(f"Loading {symbol}, {filing['report_date']}")
        document = documents.load_report(symbol, filing)
        if document:
            found.append(document)
        else:
            progress(f"The report of {symbol} for {filing['report_date']} could not be read.")
    if not found:
        raise ValueError("No report could be read.")
    return found


def _render_question(ticker: str, provider: providers.Provider, own: List[Dict[str, Any]]) -> None:
    question = st.text_input("Question", key=f"{KEY}question", max_chars=harness.MAX_QUESTION, placeholder="Which customers bring more than a tenth of revenue?")
    years = {f"{r['report_date']}": r for r in own}
    picked = st.multiselect(f"Annual reports of {ticker}", list(years), default=list(years)[:1], key=f"{KEY}years_{ticker}")
    others = st.text_input("Latest reports of other companies", key=f"{KEY}others", placeholder="MSFT, GOOG", help="Symbols with a comma between them.")
    wanted = len(picked) + len([s for s in others.split(",") if s.strip()])
    if wanted > harness.MAX_REPORTS:
        st.caption(f"One question goes to at most {harness.MAX_REPORTS} reports.")
    if not _run_button("Ask", provider, max(wanted, 1), True, disabled=not 1 <= wanted <= harness.MAX_REPORTS):
        return

    def job(progress: harness.Progress) -> List[harness.Answer]:
        asked = harness.clean_question(question)
        rest, missing = _other_reports(others)
        if missing:
            progress(f"No annual report found for {', '.join(missing)}.")
        return harness.ask_reports(provider, asked, _load([*((ticker, years[y]) for y in picked), *rest], progress), progress)

    answers = _work(job)
    if answers:
        keep(ticker, " ".join(question.split()), provider.name, [(a.title, a) for a in answers])


def _render_memo(ticker: str, provider: providers.Provider, own: List[Dict[str, Any]]) -> None:
    st.markdown("Short facts from the latest annual report: " + ", ".join(t.name.lower() for t in harness.MEMO) + ", and risks that are new since last year.")
    if not _run_button("Write the memo", provider, len(harness.MEMO) + 1, False):
        return

    def job(progress: harness.Progress) -> List[Part]:
        document = _load([(ticker, own[0])], progress)[0]
        changes = filing_facts.get_risk_changes(ticker, own[0]["filed"]).get("risks") or {}
        return harness.write_memo(provider, document, changes.get("added") or [], progress)

    parts = _work(job)
    if parts:
        keep(ticker, f"Memo on the annual report for {own[0]['report_date']}", provider.name, parts)


def figures_table(rows: Sequence[figures.Figure]) -> pd.DataFrame:
    def shown(metric: str, value: Optional[float]) -> str:
        return "No data" if value is None else fmt_price(value) if metric == "Diluted EPS" else fmt_money(value)

    return pd.DataFrame([{"Figure": f.metric, "Year": str(f.year), "In the PDF": shown(f.metric, f.value), "Reported": shown(f.metric, f.ours),
                          "Year ended": f.year_end or "No data", "Difference": "No data" if f.difference is None else fmt_pct(f.difference, signed=True),
                          "Result": f.verdict, "Place": f.place, "Quote": f.quote} for f in rows])


def _render_pdf(ticker: str, provider: providers.Provider) -> None:
    if not documents.pdf_support():
        st.info("Reading a PDF needs the package `pypdf`. Install it and restart the application.", icon=":material/info:")
        return
    upload = st.file_uploader("PDF about this company", type="pdf", key=f"{KEY}pdf", max_upload_size=own_documents.MAX_PDF_BYTES // 1024 ** 2)
    question = st.text_input("Question to the PDF (optional)", key=f"{KEY}pdf_question", max_chars=harness.MAX_QUESTION)
    st.caption("Yearly figures in the PDF are compared with the ones the company reported to SEC, in US dollars. The file itself is not kept.")
    asked = bool(question.strip())
    if not _run_button("Check the PDF", provider, 1 + asked, asked, disabled=upload is None) or upload is None:
        return

    def job(progress: harness.Progress) -> Tuple[List[figures.Figure], int, List[harness.Answer]]:
        document = documents.read_pdf(upload.getvalue(), own_documents.safe_name(upload.name))
        progress("Comparing the figures")
        rows, dropped, _ = figures.compare(provider, document, sec_edgar.get_annual_history(ticker))
        return rows, dropped, harness.ask_reports(provider, question, [document], progress) if asked else []

    result = _work(job)
    if result is None:
        return
    rows, dropped, answers = result
    st.session_state[f"{KEY}checked"] = (ticker, upload.name, rows, dropped)
    if answers:
        keep(ticker, " ".join(question.split()), provider.name, [(a.title, a) for a in answers])


def _render_checked(ticker: str) -> None:
    """Result of the last check of a PDF in this session."""
    owner, name, rows, dropped = st.session_state.get(f"{KEY}checked") or ("", "", [], 0)
    if owner != ticker:
        return
    st.markdown(f"**Figures in {plain_text(own_documents.safe_name(name))}**")
    if rows:
        st.dataframe(figures_table(rows), hide_index=True, width="stretch", key=f"{KEY}figures")
        st.caption("Same means a difference of at most 1%. A difference is not always a mistake: a PDF may use adjusted figures or another "
                   "year end. No data: we have no reported figure for that year, for example for a forecast.")
    else:
        st.caption("No yearly figure of the whole company was found in the PDF.")
    if dropped:
        st.caption(f"Left out, because the amount, unit or year was not in the line: {dropped}.")


def render_ask_report(ticker: str) -> None:
    st.subheader("Ask the report")
    st.caption("A language model picks sentences of annual reports that answer you. Code takes the quotes from the report, and a sentence "
               "without a quote that proves it is left out. Nothing here enters the fair value or the rating.")
    provider = _choose_model()
    if provider is not None and edgar_loaded(ticker, "ask"):
        own = sec_edgar.get_annual_reports(ticker, harness.MAX_REPORTS).to_dict("records")
        job = st.segmented_control("What to do", [ASK, MEMO, PDF], default=ASK, key=f"{KEY}job", label_visibility="collapsed")
        if job == PDF:
            _render_pdf(ticker, provider)
            _render_checked(ticker)
        elif not own:
            st.info(f"SEC has no annual report (10-K) of {ticker}. Foreign companies file other forms.", icon=":material/info:")
        elif job == MEMO:
            _render_memo(ticker, provider, own)
        else:
            _render_question(ticker, provider, own)
    _render_saved(ticker)
