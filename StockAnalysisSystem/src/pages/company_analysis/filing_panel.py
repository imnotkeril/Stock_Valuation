"""Facts from annual reports: segments, changes in risk factors, stability of returns (SPEC F38)."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from StockAnalysisSystem.src.pages.company_analysis.page_helpers import fmt_pct
from StockAnalysisSystem.src.utils import filing_facts as ff
from StockAnalysisSystem.src.utils import sec_edgar

KEY = "ov_filing_"
MAX_PARAGRAPHS = 40
EXCERPT = 700


def _plain(text: str) -> str:
    """Filing text without Markdown meaning (``$`` starts a formula in Streamlit)."""
    for char in "\\`*_{}[]<>#$~|":
        text = text.replace(char, "\\" + char)
    return text


def edgar_loaded(ticker: str, place: str) -> bool:
    """True once the user asked for SEC EDGAR data of this company; otherwise shows the button (or how to set it up)."""
    if not sec_edgar.is_configured():
        st.info(f"Add `{sec_edgar.USER_AGENT_ENV}=\"Your Name you@yourdomain.com\"` to `.env` to load SEC EDGAR "
                "filings and 10 years of reported financials (free; SEC requires a contact address).",
                icon=":material/info:")
        return False
    flag = f"ov_edgar_loaded_{ticker}"
    if st.session_state.get(flag):
        return True
    # A callback hides the button in the same run
    st.button("Load from SEC EDGAR", key=f"ov_edgar_{place}_{ticker}", icon=":material/description:",
              on_click=st.session_state.update, args=({flag: True},))
    st.caption("US-listed companies only; foreign filers may report under IFRS and show fewer items.")
    return False


def render_stability(history: pd.DataFrame) -> None:
    """Level and spread of returns over the EDGAR history."""
    table = ff.profitability_stability(history)
    if table.empty:
        return
    st.markdown("**How stable the returns were**")
    show = pd.DataFrame({
        "Ratio": table["ratio"], "Years": table["years"], "Median": table["median"].map(fmt_pct),
        "Worst year": table["worst"].map(fmt_pct), "Best year": table["best"].map(fmt_pct),
        "Latest": table["latest"].map(fmt_pct), "Years below zero": table["loss_years"]})
    st.dataframe(show, hide_index=True, width="stretch", key=f"{KEY}stability")
    st.caption("High and steady returns are what a lasting advantage looks like in the accounts. They do not prove one, "
               "and nothing here is scored. Buybacks can push return on equity up without a better business.")


def _render_segments(rows: List[Dict[str, Any]]) -> None:
    shown = False
    for axis in ff.AXES.values():
        table = ff.segment_table(rows, axis)
        if table.empty:
            continue
        shown = True
        st.markdown(f"**Revenue by {axis.lower()}**")
        display = pd.DataFrame({axis: table["member"], "Revenue, $B": table["revenue"] / 1e9,
                                "Share of revenue": table["share"].map(fmt_pct),
                                "Growth": table["growth"].map(lambda x: fmt_pct(x, signed=True))})
        if table["operating_income"].notna().any():
            display["Operating income, $B"] = table["operating_income"] / 1e9
            display["Margin"] = table["margin"].map(fmt_pct)
        st.dataframe(display, hide_index=True, width="stretch", key=f"{KEY}{axis}",
                     column_config={c: st.column_config.NumberColumn(format="%.2f") for c in display.columns
                                    if c.endswith("$B")})
        total = table["share"].sum() if table["share"].notna().any() else None
        if total is not None and total > 1.05:
            st.caption(f"The lines add up to {total:.0%} of revenue: some are subtotals of others, or include sales "
                       "between segments.")
        elif total is not None and total < 0.95:
            st.caption(f"The lines cover {total:.0%} of revenue: the report tags the rest in a way that cannot be split "
                       "safely.")
    if not shown:
        st.info("The report has no revenue split that can be read from its tags.")


def _render_paragraphs(title: str, paragraphs: List[str], icon: str) -> None:
    with st.expander(f"{title}: {len(paragraphs)}", icon=icon):
        for text in paragraphs[:MAX_PARAGRAPHS]:
            st.markdown("- " + _plain(text[:EXCERPT] + (" ..." if len(text) > EXCERPT else "")))
        if len(paragraphs) > MAX_PARAGRAPHS:
            st.caption(f"The first {MAX_PARAGRAPHS} are shown. Read the rest in the report.")
        if not paragraphs:
            st.caption("None.")


def _render_risks(facts: Dict[str, Any]) -> None:
    risks = facts["risks"]
    st.markdown("**What changed in the risk factors**")
    if not risks["available"]:
        st.info("The risk factors of two annual reports are needed; one of them could not be read.")
        return
    st.caption(f"Paragraphs of the report for {facts['report_date']} ({risks['paragraphs']}) against the report for "
               f"{facts['previous_report_date']} ({risks['previous']}). Reworded or moved paragraphs are left out. "
               "When a company rewrites the whole section, the lists get long without new risks.")
    _render_paragraphs("New paragraphs", risks["added"], ":material/add_circle:")
    _render_paragraphs("Removed paragraphs", risks["removed"], ":material/remove_circle:")


def render_filing_facts(ticker: str, part: str) -> None:
    """``part`` "segments" or "risks" of the last two 10-K reports, read once on demand for both."""
    flag = f"{KEY}loaded_{ticker}"
    if not st.session_state.get(flag):
        # A callback hides the button in the same run, so the page keeps its layout and the open tab stays open
        st.button("Read the last two annual reports", key=f"{KEY}{part}_{ticker}", icon=":material/find_in_page:",
                  on_click=st.session_state.update, args=({flag: True},))
        st.caption("Downloads two 10-K reports from SEC (up to 30 MB, once). No AI: tagged numbers and quoted text only.")
        return
    with st.spinner("Reading the annual reports..."):
        facts = ff.get_filing_facts(ticker)
    if not facts:
        st.warning(f"No annual report (10-K) of {ticker} could be read. Foreign companies file other forms.")
        return
    st.markdown(f"Source: [annual report for {facts['report_date']}, filed {facts['filed']}]({facts['url']})"
                + (f" and [the one before]({facts['previous_url']})" if facts["previous_url"] else ""))
    if part == "segments":
        _render_segments(facts["segments"])
    else:
        _render_risks(facts)
