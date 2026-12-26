"""Letters and Documents tab of the Opinions section: links to public letters and the user's own entries (SPEC AC57.3)."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict

import pandas as pd
import streamlit as st

from StockAnalysisSystem.src.pages.company_analysis.page_helpers import fmt_price, plain_text
from StockAnalysisSystem.src.utils import own_documents

KEY = "op_documents_"


def render_documents(ticker: str) -> None:
    """Own entries of the company, the form for a new one, the list of letters."""
    st.subheader("Added by me")
    saved = own_documents.entries(ticker)
    if not saved:
        st.caption(f"Nothing added for {ticker} yet. A report you have read, an article or a letter fits here; with a target it "
                   "also appears in the overall picture.")
    for entry in saved:
        _render_entry(entry)
    _render_form(ticker)
    _render_letters()


def _render_entry(entry: Dict[str, Any]) -> None:
    with st.container(border=True):
        target = f", target {fmt_price(entry['target'])}" if entry.get("target") else ""
        st.markdown(f"**{plain_text(entry['author'])}**, {entry['date']}{plain_text(target)}")
        if entry.get("notes"):
            st.text(entry["notes"])
        link, file, remove = st.columns(3)
        if entry.get("url"):
            link.link_button("Open the link", entry["url"], icon=":material/open_in_new:", width="stretch")
        if entry.get("file"):
            content = own_documents.pdf_content(entry)
            if content is None:
                file.caption("The PDF is no longer on this computer.")
            else:
                file.download_button(entry["file_name"], content, file_name=entry["file_name"], mime="application/pdf",
                                     key=f"{KEY}file_{entry['id']}", icon=":material/picture_as_pdf:", width="stretch")
        asking = f"{KEY}ask"
        if st.session_state.get(asking) != entry["id"]:
            remove.button("Delete", key=f"{KEY}delete_{entry['id']}", icon=":material/delete:", width="stretch",
                          on_click=st.session_state.update, args=({asking: entry["id"]},))
            return
        st.markdown(f"Delete this entry{' and its PDF' if entry.get('file') else ''}? It cannot be brought back.")
        yes, no = st.columns(2)
        yes.button("Yes, delete", key=f"{KEY}yes_{entry['id']}", type="primary", width="stretch", on_click=_delete, args=(entry["id"],))
        no.button("Keep it", key=f"{KEY}no_{entry['id']}", width="stretch", on_click=st.session_state.pop, args=(asking, None))


def _delete(entry_id: str) -> None:
    own_documents.delete(entry_id)
    st.session_state.pop(f"{KEY}ask", None)


def _render_form(ticker: str) -> None:
    with st.expander("Add an opinion or a document"):
        count = f"{KEY}count"  # a saved form starts empty again, one with a mistake keeps what was typed
        name = f"{KEY}form_{ticker}_{st.session_state.get(count, 0)}"
        with st.form(name, border=False):
            left, middle, right = st.columns(3)
            author = left.text_input("Who", placeholder="Fund, broker, author", key=f"{name}_who")
            day = middle.date_input("Date", value=date.today(), max_value=date.today(), key=f"{name}_day")
            target = right.number_input("Target per share, USD", min_value=0.0, value=None, step=1.0, placeholder="Optional",
                                        key=f"{name}_target")
            url = st.text_input("Link", placeholder="https://", key=f"{name}_link")
            notes = st.text_area("In my own words", max_chars=own_documents.MAX_NOTES, key=f"{name}_notes")
            upload = st.file_uploader("PDF", type="pdf", max_upload_size=own_documents.MAX_PDF_BYTES // 1024 ** 2,
                                      key=f"{name}_pdf")
            sent = st.form_submit_button("Save", type="primary")
        st.caption("Everything stays on this computer. Add only documents that you are allowed to keep.")
        if not sent:
            return
        try:
            own_documents.add(ticker, author, day, target, url, notes, upload.getvalue() if upload else None,
                              upload.name if upload else "")
        except ValueError as exc:
            st.error(str(exc), icon=":material/error:")
        except OSError:
            st.error("The entry could not be saved on this computer.", icon=":material/error:")
        else:
            st.session_state[count] = st.session_state.get(count, 0) + 1
            st.rerun()


def _render_letters() -> None:
    st.subheader("Public letters of funds")
    st.dataframe(pd.DataFrame(own_documents.fund_letters()).rename(columns={"author": "Author", "about": "About", "url": "Page"}),
                 hide_index=True, width="stretch", key=f"{KEY}letters",
                 column_config={"Page": st.column_config.LinkColumn("Page", display_text="Open")})
    st.caption("Links only: the texts belong to their authors. They seldom name a target; what counts is how they argue.")
