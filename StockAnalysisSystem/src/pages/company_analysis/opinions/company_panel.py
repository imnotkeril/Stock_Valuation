"""Company Outlook tab of the Opinions section: what the company expects and how earlier ranges came out (SPEC AC57.1-57.2)."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import pandas as pd
import streamlit as st

from StockAnalysisSystem.src.config import COLORS
from StockAnalysisSystem.src.pages.company_analysis.filing_panel import edgar_loaded
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import plain_text
from StockAnalysisSystem.src.utils import guidance, sec_edgar

KEY = "op_company_"
RESULTS = {"Above": COLORS["primary"], "Below": COLORS["accent"]}
NO_FORECAST = "The release gives no numeric forecast."


def render_company_outlook(ticker: str) -> None:
    """Quotes of the last results release, then ranges against what was reported."""
    st.subheader("What the company expects")
    if not edgar_loaded(ticker, "company"):
        return
    releases, record = read_releases(ticker)
    if sec_edgar.refused():
        st.info("SEC refuses requests for the moment, so releases may be missing. Try again in about ten minutes.",
                icon=":material/cloud_off:")
    if not releases:
        st.caption("No results release (form 8-K, item 2.02) was found. Foreign companies publish theirs in another form.")
        return
    _render_quotes(releases[0])
    _render_record(releases, record)


def read_releases(ticker: str) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Releases and the record made of them, read once per session."""
    stored = st.session_state.get(f"{KEY}memo") or {}
    if stored.get("ticker") != ticker:
        with st.spinner("Reading the last results releases..."):
            releases = guidance.load_releases(ticker)
            stored = {"ticker": ticker, "releases": releases,
                      "record": guidance.track_record(releases, guidance.company_facts(ticker)) if releases else []}
        if releases and all(release["exhibits"] is not None for release in releases):  # an incomplete set is tried again
            st.session_state[f"{KEY}memo"] = stored
    return stored["releases"], stored["record"]


# ---------------------------------------------------------------------------
# The last release
# ---------------------------------------------------------------------------
def _render_quotes(release: Dict[str, Any]) -> None:
    st.caption(f"Results release of {release['filed']}, form 8-K. Short passages with figures, in the words of the company.")
    exhibits = release["exhibits"]
    quotes = guidance.outlook_quotes(exhibits or [])
    if quotes:
        st.markdown("\n".join(f"- {plain_text(quote)}" for quote in quotes))
        st.caption("A period in front of a passage comes from the heading above it. Two figures in a table row are mostly GAAP and "
                   "adjusted, or the new and the earlier forecast: the release says which.")
    elif exhibits is None:
        st.caption("The release could not be loaded.")
    elif not exhibits or not guidance.readable(exhibits):
        st.caption("The release consists of slides or pictures, so a forecast in it cannot be found here.")
    else:
        st.caption(f"{NO_FORECAST} Many companies name figures only in the call with analysts.")
    st.link_button("Open the release", release["url"], icon=":material/open_in_new:")


# ---------------------------------------------------------------------------
# Promised and delivered
# ---------------------------------------------------------------------------
def record_table(record: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    """The columns of the screen."""
    return pd.DataFrame([{
        "Given": row["filed"], "Period": row["period"], "Figure": row["metric"],
        "Range": f"{_amount(row, row['low'])} to {_amount(row, row['high'])}",
        "Reported": "-" if row["actual"] is None else _amount(row, row["actual"]),
        "Result": row["result"] or _no_result(row), "Release": row["url"]}
        for row in record])


def _no_result(row: Dict[str, Any]) -> str:
    if row["actual"] is not None:
        return "Unclear"
    return "Not filed separately" if row["metric"] == guidance.EPS and row["period"].startswith("Q4") else "Not reported yet"


def _amount(row: Dict[str, Any], value: float) -> str:
    """Dollars per share, or billions (millions for a small company) with as many decimals as a narrow range needs."""
    if row["metric"] == guidance.EPS:
        return f"${value:,.2f}"
    if row["high"] < 1e9:
        return f"${value / 1e6:,.1f}M"
    text = f"{value / 1e9:,.3f}"
    return f"${text[:-1] if text.endswith('0') else text}B"


def _render_record(releases: Sequence[Dict[str, Any]], record: Sequence[Dict[str, Any]]) -> None:
    st.subheader("Promised and delivered")
    unread = sum(release["exhibits"] is None for release in releases)
    if unread:
        st.info(f"{unread} of {len(releases)} releases could not be loaded, so ranges may be missing.", icon=":material/cloud_off:")
    if not record:
        st.caption(f"No range for revenue or diluted earnings per share could be read without doubt in the last {len(releases)} "
                   "releases. Growth rates, adjusted figures and single values are not counted.")
        return
    counted = [row["result"] for row in record if row["result"]]
    if counted:
        for column, (label, name) in zip(st.columns(3), (("Above the range", "Above"), ("Inside the range", "Inside"),
                                                         ("Below the range", "Below"))):
            column.metric(label, f"{counted.count(name)} of {len(counted)}")
    st.dataframe(record_table(record).style.map(lambda v: f"color: {RESULTS[v]}" if v in RESULTS else "", subset=["Result"]),
                 hide_index=True, width="stretch", key=f"{KEY}record",
                 column_config={"Release": st.column_config.LinkColumn("Release", display_text="Open")})
    st.caption("Counted are only ranges for total revenue and diluted earnings per share by accounting rules (GAAP) whose period and "
               "both bounds are clear. Reported figures come from the 10-Q and 10-K filings. Earnings per share of a fourth quarter "
               "are not filed on their own and stay without a result; one-off items such as a tax benefit can move them far out of "
               "the range.")
    st.caption("Companies choose ranges they expect to reach, so many results above the range are the custom, not a proof of "
               "strength. A result below it says more.")
