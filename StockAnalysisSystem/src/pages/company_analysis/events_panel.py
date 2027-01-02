"""Tab Earnings and Dates: next dates with the shareholder meeting, and price reactions to reports (SPEC AC27.4)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from StockAnalysisSystem.src.industry.universe import SECTOR_ETFS
from StockAnalysisSystem.src.pages.company_analysis.charts import show_chart, signed_bar_chart
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import close_series, fmt_pct
from StockAnalysisSystem.src.utils import events, sec_edgar
from StockAnalysisSystem.src.utils.data_loader import DataLoader
from StockAnalysisSystem.src.utils.shareholder_meeting import Meeting, get_meeting

KEY = "ov_events_"
HISTORY_YEARS = 5
SHOWN_REPORTS = 12


def load_events(ticker: str, sector: str) -> Dict[str, Any]:
    """``upcoming`` dates, ``reactions`` to past reports (newest first) and whether any report is ``known``."""
    loader = DataLoader()
    extras = loader.get_company_extras(ticker)
    found = {"upcoming": events.upcoming_events(extras), "known": bool(extras.get("earnings")), "reactions": pd.DataFrame()}
    if found["known"]:
        start = (pd.Timestamp.now() - pd.DateOffset(years=HISTORY_YEARS)).strftime("%Y-%m-%d")
        close = close_series(loader.get_historical_prices(ticker, start))
        etf = SECTOR_ETFS.get(sector)
        sector_close = close_series(loader.get_historical_prices(etf, start)) if etf else None
        found["reactions"] = events.earnings_reactions(extras["earnings"], close, sector_close)
    return found


def meeting_of(ticker: str) -> Optional[Meeting]:
    """The last announced shareholder meeting, read once per company and session; the first time takes some seconds."""
    stored = st.session_state.get(f"{KEY}meeting") or {}
    if stored.get("ticker") != ticker:
        with st.spinner("Looking for the shareholder meeting..."):
            stored = {"ticker": ticker, "meeting": get_meeting(ticker) if sec_edgar.is_configured() else None}
        st.session_state[f"{KEY}meeting"] = stored
    return stored["meeting"]


def with_meeting(upcoming: List[Dict[str, Any]], meeting: Optional[Meeting]) -> Tuple[List[Dict[str, Any]], str]:
    """The list of dates with the shareholder meeting, and a sentence on where its date comes from or why there is none."""
    if meeting is None:
        return upcoming, "Shareholder meeting: No data."
    event = meeting.event()
    if event is None:
        return upcoming, f"The last shareholder meeting was on {meeting.date:%b %d, %Y}; the company has not announced the next one yet."
    return sorted([*upcoming, event], key=lambda e: e["date"]), \
        f"Shareholder meeting: from the proxy statement filed with SEC on {pd.Timestamp(meeting.filed):%b %d, %Y}; the company can still move it."


def render_events(ticker: str, sector: str) -> None:
    """Upcoming dates, then what the price did after past reports."""
    st.subheader("Events and earnings reactions")
    found = load_events(ticker, sector)
    meeting = meeting_of(ticker)
    (upcoming, about_meeting), reactions = with_meeting(found["upcoming"], meeting), found["reactions"]
    if upcoming:
        for column, event in zip(st.columns(max(len(upcoming), 3)), upcoming):
            column.metric(event["event"], f"{event['date']:%b %d, %Y}",
                          "today" if event["days"] == 0 else f"in {event['days']} days", delta_color="off",
                          delta_arrow="off")
        st.caption("Earnings dates are estimates until the company confirms them.")
    else:
        st.caption("No upcoming earnings or dividend date is known.")
    st.caption(about_meeting + (f" [Document]({meeting.url})" if meeting else ""))

    if not found["known"]:
        st.caption("No earnings history is available.")
        return
    summary = events.reaction_summary(reactions)
    if not summary:
        st.caption("No past report falls into the price history.")
        return
    columns = st.columns(4)
    columns[0].metric("Reports above estimates", fmt_pct(summary["beat_rate"], 0),
                      help=f"{summary['beats']} of {summary['with_estimate']} reports.")
    columns[1].metric("Typical move", f"±{fmt_pct(summary['typical_move'])}",
                      help=f"Median size of the move on the reaction day. Largest: {fmt_pct(summary['largest_move'])}.")
    columns[2].metric("Average after a beat", fmt_pct(summary["after_beat"], signed=True))
    columns[3].metric("Average after a miss", fmt_pct(summary["after_miss"], signed=True))
    shown = reactions.head(SHOWN_REPORTS)
    show_chart(signed_bar_chart([f"{d:%b %Y}" for d in shown["date"]], shown["move"].tolist(),
                                "Price move after the report", tickformat="+.1%"), key=f"{KEY}moves")
    with st.expander("Report by report"):
        table = reactions.copy()
        table["date"] = table["date"].dt.strftime("%Y-%m-%d")
        for column in ("move", "excess", "drift"):
            table[column] = pd.to_numeric(table[column]) * 100
        percent = {"format": "%+.1f"}
        st.dataframe(table.drop(columns="sector_move"), hide_index=True, key=f"{KEY}table", column_config={
            "date": "Report", "timing": "Time",
            "estimate": st.column_config.NumberColumn("EPS estimate", format="%.2f"),
            "reported": st.column_config.NumberColumn("EPS reported", format="%.2f"),
            "surprise": st.column_config.NumberColumn("Surprise (%)", **percent),
            "move": st.column_config.NumberColumn("Move (%)", **percent),
            "excess": st.column_config.NumberColumn("Above sector (%)", **percent),
            "drift": st.column_config.NumberColumn("Next 5 days (%)", **percent)})
    st.caption(f"{summary['reports']} reports in {HISTORY_YEARS} years. A move is measured on the first trading day that "
               "could react; past reactions do not predict the next one. Source: Yahoo Finance.")
