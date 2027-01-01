"""Investors tab of the Opinions section: known investors from form 13F and owners above 5 % (SPEC F56)."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import COLORS
from StockAnalysisSystem.src.pages.company_analysis.charts import show_chart, style_figure
from StockAnalysisSystem.src.pages.company_analysis.filing_panel import edgar_loaded
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import kept_editor
from StockAnalysisSystem.src.utils import holdings_13f, sec_edgar
from StockAnalysisSystem.src.utils.data_loader import DataLoader

KEY = "op_investors_"
#: A statement older than this describes a stake that may be quite different today
OLD_AFTER_MONTHS = 12
CHANGES = {"Reduced": COLORS["accent"], "Sold out": COLORS["accent"], "New": COLORS["primary"], "Added": COLORS["primary"]}


def render_investors(ticker: str, company_info: Dict[str, Any]) -> None:
    """Known investors, the history of a stake, owners above 5 %, the list of investors."""
    st.subheader("Known investors")
    st.info(f"Large US managers report their shares once a quarter, up to {holdings_13f.DEADLINE_DAYS} days after it ends "
            "(SEC form 13F). So this is a look back. The form shows shares and options only: no short positions, no cash, "
            "few foreign shares.", icon=":material/schedule:")
    if not edgar_loaded(ticker, "investors"):
        return
    managers = holdings_13f.load_managers()
    positions, loaded = _positions(ticker, company_info, managers)
    _render_positions(ticker, positions, managers, loaded)
    _render_owners(ticker)
    render_list(managers)


# ---------------------------------------------------------------------------
# Known investors
# ---------------------------------------------------------------------------
def reports_read(managers: Sequence[holdings_13f.Manager]) -> bool:
    """Whether this session has the reports of these investors."""
    return (st.session_state.get(f"{KEY}memo") or {}).get("managers") == list(managers)


def read_reports(managers: Sequence[holdings_13f.Manager]) -> Dict[str, Any]:
    """``loaded`` reports of the managers and the ``positions`` found in them; read once per session."""
    memo = st.session_state.get(f"{KEY}memo") or {}
    if memo.get("managers") != list(managers):
        bar = st.progress(0.0, text="Reading the reports of the investors; about a minute the first time...")
        loaded = holdings_13f.load_quarters(
            managers, lambda done, total, firm: bar.progress(done / total, text=f"Reading reports: {firm} ({done} of {total})"))
        bar.empty()
        memo = {"managers": list(managers), "loaded": loaded, "positions": {}}
        if not any(data["unread"] or data["status"] == holdings_13f.NOT_LOADED for data in loaded):
            st.session_state[f"{KEY}memo"] = memo  # incomplete reports are tried again on the next look
    return memo


def _positions(ticker: str, company_info: Dict[str, Any], managers: Sequence[holdings_13f.Manager]
               ) -> Tuple[List[holdings_13f.Position], List[Dict[str, Any]]]:
    """Positions in the company and the reports behind them; the reports are read once per session."""
    memo = read_reports(managers)
    if ticker not in memo["positions"]:
        names = [*sec_edgar.registrant_names(sec_edgar.get_cik(ticker) or ""), str(company_info.get("name") or "")]
        splits = DataLoader().get_company_extras(ticker).get("splits") or []
        memo["positions"][ticker] = holdings_13f.company_positions(ticker, [n for n in names if n], managers, memo["loaded"],
                                                                   splits)
    return memo["positions"][ticker], memo["loaded"]


def read_positions(ticker: str) -> Optional[Tuple[List[holdings_13f.Position], int]]:
    """Positions and the number of investors read, if this session has read them for ``ticker``. No request."""
    memo = st.session_state.get(f"{KEY}memo") or {}
    if ticker not in memo.get("positions", {}):
        return None
    return memo["positions"][ticker], sum(1 for data in memo["loaded"] if data["quarters"])


def owner_count(positions: Sequence[holdings_13f.Position]) -> int:
    return len({p.firm for p in positions if p.shares > 0})


def positions_table(positions: Sequence[holdings_13f.Position]) -> pd.DataFrame:
    """The columns of the screen; percentages as numbers so that they sort."""
    several = len({p.ticker for p in positions}) > 1
    table = pd.DataFrame([{
        "Investor": p.investor, "Firm": p.firm, "Class": p.ticker, "On": p.period, "Reported": p.filed,
        "Shares": p.shares, "Value": p.value, "Of the portfolio": None if p.weight is None else p.weight * 100,
        "Last quarter": p.change, "Change": None if p.change_pct is None else p.change_pct * 100,
        "Quarters": f"{p.quarters_held}{' or more' if p.held_at_least else ''}", "Options": options_words(p), "Status": p.status}
        for p in positions])
    for column in ("Value", "Of the portfolio", "Change"):
        table[column] = pd.to_numeric(table[column], errors="coerce")
    unused = [] if several else ["Class"]
    if not table["Options"].any():
        unused.append("Options")
    if (table["Status"] == holdings_13f.FILES).all():
        unused.append("Status")
    return table.drop(columns=unused)


def options_words(position: holdings_13f.Position) -> str:
    """Options of the report in words: they are rights on shares, not shares."""
    parts = [f"{kind} on {count:,.0f}" for kind, count in (("calls", position.calls), ("puts", position.puts)) if count]
    return ", ".join(parts)


def _render_positions(ticker: str, positions: List[holdings_13f.Position], managers: Sequence[holdings_13f.Manager],
                      loaded: Sequence[Dict[str, Any]]) -> None:
    render_gaps(managers, loaded)
    read = sum(1 for data in loaded if data["quarters"])
    if not read:
        return
    if not positions:
        st.caption(f"None of the {read} investors on the list reported shares of {ticker} in the last two quarters.")
        return
    st.markdown(f"**{owner_count(positions)} of {read} investors** on the list had shares of {ticker} at their last report.")
    table = positions_table(positions)
    money = {"Shares": "{:,.0f}", "Value": "${:,.0f}", "Of the portfolio": "{:.1f}%", "Change": "{:+.1f}%"}
    styled = table.style.map(lambda word: f"color: {CHANGES[word]}" if word in CHANGES else "", subset=["Last quarter"])
    for column, pattern in money.items():
        styled = styled.format(pattern, subset=[column])
    st.dataframe(styled, hide_index=True, width="stretch", key=f"{KEY}table", placeholder="-")
    st.caption("Of the portfolio: share of the US shares in the report, so it shows how much the stake matters to that "
               "investor. Last quarter: against the report before, with stock splits taken out. A dash means there is "
               "nothing to compare. A purchase by somebody known is no reason on its own: the reasons are not in the form.")
    if any(p.by_name for p in positions):
        st.caption("A security number in some reports is not known to the reference service; it was matched by the company name.")
    _render_history(ticker, positions)


def render_gaps(managers: Sequence[holdings_13f.Manager], loaded: Sequence[Dict[str, Any]]) -> None:
    """Name what is missing: reports that were not read and managers that stopped."""
    missing = [m.firm for m, data in zip(managers, loaded) if data["status"] == holdings_13f.NOT_LOADED or data["unread"]]
    if missing:
        why = "SEC limits requests and refused for now; try again in ten minutes" if sec_edgar.refused() else "try again later"
        st.info(f"Not every report could be read ({', '.join(missing)}): {why}. The table is incomplete.", icon=":material/info:")
    for status, words in ((holdings_13f.STOPPED, "no longer files"), (holdings_13f.REPORTS_ELSEWHERE, "reports through another manager")):
        names = [f"{m.investor} ({m.firm}, last report {max(data['quarters'], default='unknown')})"
                 for m, data in zip(managers, loaded) if data["status"] == status]
        if names:
            st.caption(f"{words[0].upper()}{words[1:]}: {'; '.join(names)}.")


def history_figure(position: holdings_13f.Position, prices: pd.DataFrame) -> go.Figure:
    """Shares at the end of each quarter as bars and the price as a line on its own axis."""
    history = pd.Series(position.history).sort_index()
    days = pd.to_datetime(history.index)
    fig = go.Figure(go.Bar(x=days, y=history.to_numpy(), name="Shares held", marker_color=COLORS["info"], opacity=0.6,
                           hovertemplate="%{x|%Y-%m-%d}: %{y:,.0f} shares<extra></extra>"))
    if len(prices) and len(days):
        close = prices["Close"].copy()
        close.index = pd.DatetimeIndex(close.index).tz_localize(None)
        close = close[close.index >= days.min() - pd.Timedelta(days=45)]
        fig.add_trace(go.Scatter(x=close.index, y=close, name="Price", yaxis="y2", line={"color": COLORS["warning"], "width": 1.6}))
    style_figure(fig, title=f"{position.firm}: shares of {position.ticker}", height=360, yaxis_title="Shares", hovermode="closest")
    fig.update_layout(yaxis2={"title": "Price (USD)", "overlaying": "y", "side": "right", "showgrid": False})
    return fig


def _render_history(ticker: str, positions: Sequence[holdings_13f.Position]) -> None:
    labels = {f"{p.investor}, {p.firm} ({p.ticker})": p for p in positions if any(p.history.values())}
    if not labels:
        return
    chosen = labels[st.selectbox("History of a stake", list(labels), key=f"{KEY}history_{ticker}")]
    if chosen.note:
        st.caption(chosen.note)
    prices = DataLoader().get_historical_prices(chosen.ticker, min(chosen.history)) if chosen.ticker == ticker else pd.DataFrame()
    show_chart(history_figure(chosen, prices), key=f"{KEY}history_chart")


# ---------------------------------------------------------------------------
# Owners above 5 %
# ---------------------------------------------------------------------------
def owners_table(owners: pd.DataFrame, today: Optional[date] = None) -> pd.DataFrame:
    """The columns of the screen; an old statement is marked."""
    limit = f"{pd.Timestamp(today or date.today()) - pd.DateOffset(months=OLD_AFTER_MONTHS):%Y-%m-%d}"
    return pd.DataFrame({
        "Owner": owners["holder"], "Of the company": pd.to_numeric(owners["percent"], errors="coerce") * 100,
        "Statement filed": owners["filed"], "Kind": owners["kind"],
        "Age": ["Older than a year" if filed < limit else "Current" for filed in owners["filed"]], "Filing": owners["url"]})


def _render_owners(ticker: str) -> None:
    st.subheader("Owners above 5%")
    with st.spinner("Loading ownership statements..."):
        owners = holdings_13f.large_holders(ticker)
    if owners.attrs.get("unread"):
        st.info(f"{owners.attrs['unread']} ownership statements could not be read; the list may be incomplete.",
                icon=":material/info:")
    if owners.empty:
        st.caption(f"No owner above 5% of {ticker} filed a statement in the last three years.")
        return
    st.dataframe(owners_table(owners).style.format("{:.1f}%", subset=["Of the company"]), hide_index=True,
                 width="stretch", key=f"{KEY}owners", placeholder="No data",
                 column_config={"Filing": st.column_config.LinkColumn("Filing", display_text="Open")})
    st.caption("Active (13D): the owner may want to influence the company. Passive (13G): an investment only, usual for index "
               "funds. The figure is the one of the last statement of each owner; an old one can be far from today's stake.")


# ---------------------------------------------------------------------------
# The list
# ---------------------------------------------------------------------------
def read_list(edited: pd.DataFrame) -> Tuple[List[holdings_13f.Manager], List[str]]:
    """Managers of the edited table and what is wrong with it."""
    managers, problems = [], []
    for row in edited.fillna("").astype(str).to_dict("records"):
        investor, firm, numbers = row["Investor"].strip(), row["Firm"].strip(), row["CIK"].replace(",", " ").split()
        if not (investor or firm or numbers):
            continue
        if not firm and not investor:
            problems.append(f"CIK {row['CIK']} has no name")
        elif not numbers or not all(n.isdigit() and 0 < int(n) < 10 ** 10 for n in numbers):
            problems.append(f"{investor or firm}: the CIK is a number of up to 10 digits")
        else:
            managers.append(holdings_13f.Manager(investor or firm, firm or investor, [int(n) for n in numbers], row["Note"].strip()))
    return managers, problems


def render_list(managers: Sequence[holdings_13f.Manager]) -> None:
    with st.expander("Edit the list of investors"):
        st.caption("The CIK is the number of the manager at SEC: find it with the company search on sec.gov. Two numbers "
                   "separated by a space are two entities of one manager.")
        table = pd.DataFrame([{"Investor": m.investor, "Firm": m.firm, "CIK": " ".join(map(str, m.ciks)), "Note": m.note}
                              for m in managers], columns=["Investor", "Firm", "CIK", "Note"])
        edited = kept_editor(table, key=f"{KEY}editor", num_rows="dynamic", hide_index=True, width="stretch")
        chosen, problems = read_list(edited)
        for problem in problems:
            st.error(problem, icon=":material/error:")
        save, back = st.columns(2)
        save.button("Save the list", key=f"{KEY}save", disabled=bool(problems) or not chosen or chosen == list(managers),
                    on_click=holdings_13f.save_managers, args=(chosen,), width="stretch")
        back.button("Back to the standard list", key=f"{KEY}standard", on_click=holdings_13f.save_managers, args=([],),
                    width="stretch")
