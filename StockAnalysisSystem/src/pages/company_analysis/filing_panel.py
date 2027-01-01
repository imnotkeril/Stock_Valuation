"""Facts from annual reports: segments, changes in risk factors, stability of returns (SPEC F38)."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import COLORS
from StockAnalysisSystem.src.pages.company_analysis.charts import show_chart, style_figure
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import fmt_pct, plain_text
from StockAnalysisSystem.src.utils import filing_facts as ff
from StockAnalysisSystem.src.utils import sec_edgar

KEY = "ov_filing_"
MAX_PARAGRAPHS = 40
EXCERPT = 700
#: One product or region above this part of revenue is marked
DEPENDENT = 0.5
MAX_LINES = 12
PALETTE = (COLORS["info"], COLORS["primary"], COLORS["secondary"], COLORS["warning"], COLORS["accent"], COLORS["success"], "#fcbe6e", "#91bea8",
           "#f48fb1", "#9e9e9e", "#64b5f6", "#ce93d8")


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


def segments_if_loaded(ticker: str) -> Dict[str, Any]:
    """Facts of the annual reports once the user asked for them; ``{}`` before."""
    return ff.get_filing_facts(ticker) if st.session_state.get(f"{KEY}loaded_{ticker}") else {}


def dependence_text(axis: str, table: pd.DataFrame, company: pd.Series) -> str:
    """The largest line and whether the company depends on it."""
    found = ff.largest_line(table, company)
    if found is None:
        return ""
    name, share = found
    half = share > DEPENDENT
    return (f"Largest {axis.lower()}: {name}, {fmt_pct(share, 0)} of revenue." + (" **The company depends on it.**" if half else ""))


def segments_chart(table: pd.DataFrame, company: pd.Series, shares: bool, stacked: bool) -> go.Figure:
    """Revenue of each line by year, in dollars or as part of the revenue of the company."""
    years = table.div(company.reindex(table.columns), axis=1) if shares else table / 1e9
    labels = [f"{pd.Timestamp(end):%b %Y}" for end in years.columns]
    fig = go.Figure([go.Bar(x=labels, y=line, name=str(name), marker_color=PALETTE[i % len(PALETTE)],
                            hovertemplate="%{fullData.name}: " + ("%{y:.1%}" if shares else "$%{y:,.1f}B") + "<extra></extra>")
                     for i, (name, line) in enumerate(years.head(MAX_LINES).iterrows())])
    style_figure(fig, height=340, yaxis_title=None if shares else "USD billions", yaxis_tickformat=".0%" if shares else None, hovermode="closest")
    fig.update_xaxes(type="category")
    fig.update_layout(barmode="stack" if stacked else "group", legend={"orientation": "v", "x": 1.02, "xanchor": "left", "y": 1, "yanchor": "top"},
                      margin={"t": 20, "b": 40})
    return fig


def _render_segments(rows: List[Dict[str, Any]], older: List[Dict[str, Any]]) -> None:
    shown = False
    unit = st.radio("Figures", ["Amounts", "Share of revenue"], key=f"{KEY}unit", horizontal=True)
    for axis in ff.AXES.values():
        history, company = ff.segment_history(rows, older, axis)
        table = ff.segment_table(rows, axis)
        table = table[table["member"].isin(history.index)]
        if table.empty:
            continue
        shown = True
        st.markdown(f"**Revenue by {axis.lower()}**")
        if text := dependence_text(axis, history, company):
            st.markdown(text.replace("$", "\\$"))
        if len(history) > 1:
            last = history[history.columns[-1]].sum() / (company.get(history.columns[-1]) or float("nan"))
            show_chart(segments_chart(history, company, unit != "Amounts", last <= 1.05), key=f"{KEY}chart_{axis}")
        growth = history.pct_change(axis=1, fill_method=None).where(history.shift(axis=1) > 0)
        display = pd.DataFrame({axis: table["member"], "Revenue, $B": table["revenue"] / 1e9,
                                "Share of revenue": table["share"].map(fmt_pct)})
        for end in reversed(history.columns[1:]):
            display[f"Growth to {pd.Timestamp(end):%b %Y}"] = [fmt_pct(growth.at[m, end], signed=True) if pd.notna(growth.at[m, end]) else "No data"
                                                               for m in table["member"]]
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
    if shown:
        st.caption(f"Names are the tags of the reports. A dependence is marked above {DEPENDENT:.0%} of revenue: a rule of thumb, not tested on history.")
    else:
        st.info("The report has no revenue split that can be read from its tags.")


def _render_paragraphs(title: str, paragraphs: List[str], icon: str) -> None:
    with st.expander(f"{title}: {len(paragraphs)}", icon=icon):
        for text in paragraphs[:MAX_PARAGRAPHS]:
            st.markdown("- " + plain_text(text[:EXCERPT] + (" ..." if len(text) > EXCERPT else "")))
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
        _render_segments(facts["segments"], facts["previous_segments"])
    else:
        _render_risks(facts)
