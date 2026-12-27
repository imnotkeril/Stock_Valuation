"""Red Flags tab of the Risk section and the value trap note next to the fair value (SPEC F58)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.pages.company_analysis.filing_panel import edgar_loaded
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import (
    get_statement,
    is_quarterly,
    market_snapshot,
    plain_text,
)
from StockAnalysisSystem.src.utils import ownership, sec_edgar
from StockAnalysisSystem.src.utils.data_loader import DataLoader

KEY = "risk_flags_"
CHECK, NOW = "Check", "Now"
STATEMENTS = {"income_statement": "income", "balance_sheet": "balance", "cash_flow": "cash"}
#: The mark says the same as the colour, for those who can not tell the colours apart
MARKS = {rf.SERIOUS: "!! ", rf.WATCH: "! "}
STYLES = {
    rf.SERIOUS: "background-color: rgba(244, 143, 177, 0.40)",
    rf.WATCH: "background-color: rgba(255, 245, 157, 0.28)",
    rf.CLEAR: "background-color: rgba(116, 241, 116, 0.08)",
    rf.NO_DATA: "color: #8a8a8a",
    rf.NOT_APPLICABLE: "color: #8a8a8a",
}
BADGES = {rf.SERIOUS: "red", rf.WATCH: "orange", rf.CLEAR: "green", rf.NO_DATA: "gray", rf.NOT_APPLICABLE: "gray"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _annual(ticker: str, financial_data: Dict[str, Any]) -> Dict[str, Any]:
    """The annual statements, also when the page shows quarters."""
    if not is_quarterly(list(get_statement(financial_data, "income_statement").columns)):
        return financial_data or {}
    loader = DataLoader()
    return {name: loader.get_financial_statements(ticker, kind, "annual") for name, kind in STATEMENTS.items()}


def statement_flags(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> rf.RedFlags:
    """Flags from the statements alone: no request, about four years, only the checks that have a formula."""
    signature = (ticker, tuple(map(str, get_statement(financial_data, "income_statement").columns)))
    stored = st.session_state.get(f"{KEY}statements") or {}
    if stored.get("signature") != signature:
        info = company_info or {}
        flags = rf.assess(_annual(ticker, financial_data), sector=info.get("sector"), industry=info.get("industry"))
        stored = {"signature": signature, "flags": flags}
        st.session_state[f"{KEY}statements"] = stored
    return stored["flags"]


def _all_flags(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any],
               price_data: pd.DataFrame) -> rf.RedFlags:
    """Flags with SEC figures, documents, insiders and short positions, read once per session."""
    stored = st.session_state.get(f"{KEY}all") or {}
    if stored.get("ticker") == ticker:
        return stored["flags"]
    # the package of opinions imports the valuation pages, which import this module
    from StockAnalysisSystem.src.pages.company_analysis.opinions.insiders_panel import insider_trades

    trades = insider_trades(ticker)
    snapshot = market_snapshot(financial_data, company_info, price_data)
    with st.spinner("Reading ten years of filings; up to a minute the first time..."):
        flags = rf.get_red_flags(
            ticker, _annual(ticker, financial_data), company_info, insiders=trades, price=snapshot.get("price"),
            short=ownership.short_interest(DataLoader().get_ownership(ticker)), shares=snapshot.get("shares"))
    if not trades.attrs.get("unread") and not sec_edgar.refused():  # an incomplete result is tried again
        st.session_state[f"{KEY}all"] = {"ticker": ticker, "flags": flags}
    return flags


def known_flags(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> Tuple[rf.RedFlags, bool]:
    """The full flags once they were read in this session (True), else those of the statements (False). No request."""
    stored = st.session_state.get(f"{KEY}all") or {}
    if stored.get("ticker") == ticker:
        return stored["flags"], True
    return statement_flags(ticker, financial_data, company_info), False


def count_states(flags: rf.RedFlags, full: bool) -> Dict[str, int]:
    """How many of the shown checks are in each state today."""
    states = [flags.current(c.key).state for c in shown_checks(flags, full)[0]]
    return {state: states.count(state) for state in (rf.SERIOUS, rf.WATCH, rf.CLEAR, rf.NO_DATA)}


def trap_note(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any], fair_value: Any,
              price: Any) -> Optional[str]:
    """Markdown line for the place next to the fair value, or None. Uses the full flags once they were read."""
    flags, full = known_flags(ticker, financial_data, company_info)
    text = rf.value_trap(flags, fair_value, price)
    if not text:
        return None
    label, reasons = text.split(": ", 1)
    seen = "Figures and sources" if full else "Judged by the annual statements alone; figures and documents"
    return f":orange-badge[{label}] {reasons[0].upper()}{reasons[1:]} {seen}: Risk, Red Flags."


# ---------------------------------------------------------------------------
# Texts and tables
# ---------------------------------------------------------------------------
def shown_checks(flags: rf.RedFlags, full: bool) -> Tuple[List[rf.Check], List[rf.Check]]:
    """Checks with a meaning for the company, and the others. Without SEC data only those that need the statements."""
    known = [c for c in rf.CHECKS if full or c.run]
    used = [c for c in known if any(cell.state != rf.NOT_APPLICABLE for cell in flags.cells[c.key].values())]
    return used, [c for c in known if c not in used]


def _label(column: Any) -> str:
    return NOW if column == rf.NOW else f"{column:%Y-%m}"  # two fiscal years can end in one calendar year


def grid(flags: rf.RedFlags, checks: List[rf.Check]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Text and CSS of the table: one row per check, one column per fiscal year, oldest first."""
    columns = [*flags.ends, rf.NOW] if any(rf.NOW in flags.cells[c.key] for c in checks) else flags.ends
    text, css = [], []
    for check in checks:
        words, styles = {CHECK: check.name}, {CHECK: ""}
        for column in columns:
            cell = flags.cells[check.key].get(column)
            state = cell.state if cell else None
            words[_label(column)] = ("" if not cell else "no data" if state == rf.NO_DATA else
                                     cell.figure or "n/a" if state == rf.NOT_APPLICABLE else MARKS.get(state, "") + cell.figure)
            styles[_label(column)] = STYLES.get(state, "")
        text.append(words)
        css.append(styles)
    order = [CHECK, *map(_label, columns)]
    return pd.DataFrame(text, columns=order), pd.DataFrame(css, columns=order)


def _source(cell: rf.Cell) -> str:
    if not cell.source:
        return ""
    link = f" ([filing]({cell.url}))" if cell.url else ""
    return f" Source: {plain_text(cell.source)}{link}."


def cell_text(flags: rf.RedFlags, check: rf.Check, column: str) -> str:
    """What a click on ``column`` of a check shows: state, sentence with the figure, rule and source."""
    rule = f"Rule: {plain_text(check.rule)}." + (f" {plain_text(check.note)}" if check.note else "")
    if column == CHECK:
        return f"**{check.name}** ({check.group.lower()})\n\n{rule}"
    cell = next((c for key, c in flags.cells[check.key].items() if _label(key) == column), None)
    if cell is None:
        has = "only the state of today" if rf.NOW in flags.cells[check.key] else "only full fiscal years"
        return f"**{check.name}**\n\nThis check has {has}.\n\n{rule}"
    lines = [f"**{check.name}, {column}** :{BADGES[cell.state]}-badge[{cell.state.capitalize()}]",
             f"{plain_text(cell.detail or cell.figure)}.", rule, _source(cell).strip()]
    return "\n\n".join(line for line in lines if line)


def _today_lines(flags: rf.RedFlags, checks: List[rf.Check], state: str) -> List[str]:
    return [f"- **{c.name}.** {plain_text(cell.detail or cell.figure)}.{_source(cell)}"
            for c in checks if (cell := flags.current(c.key)).state == state]


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def render_red_flags(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any],
                     price_data: pd.DataFrame) -> None:
    """The flags of the statements at once, then the full table when SEC data was asked for."""
    st.subheader("Red flags")
    st.caption("Warning signs from the statements, the documents and the market, with exceptions by kind of company. A flag is a "
               "reason to read further, not a verdict: the limits are rules of thumb. Nothing here changes the fair value.")
    wanted = edgar_loaded(ticker, "flags")
    if not wanted:
        st.caption("With SEC data the table covers ten years and also changes of the auditor and of officers, late or "
                   "withdrawn reports, letters with SEC, insiders, short positions and the price.")
    place = st.empty()
    if not wanted or (st.session_state.get(f"{KEY}all") or {}).get("ticker") != ticker:
        with place.container():
            _render_flags(ticker, statement_flags(ticker, financial_data, company_info), full=False)
    if wanted:
        flags = _all_flags(ticker, financial_data, company_info, price_data)
        with place.container():
            _render_flags(ticker, flags, full=True)
        if sec_edgar.refused():
            st.info("SEC limits requests and refused for now, so some cells have no data. Try again in ten minutes.",
                    icon=":material/info:")


@st.dialog("Check")
def _open_cell(text: str) -> None:
    st.markdown(text)


def _render_flags(ticker: str, flags: rf.RedFlags, full: bool) -> None:
    checks, others = shown_checks(flags, full)
    if not flags.ends and not full:
        st.info("The checks need annual statements, and there are none for this company.")
        return
    counts = count_states(flags, full)
    for column, (state, count) in zip(st.columns(4), counts.items()):
        column.metric(state.capitalize(), count)
    st.caption("Today: the last fiscal year and, for documents, the time since." +
               (f" Revenue has fallen for {flags.revenue_falls} years in a row." if (flags.revenue_falls or 0) > 1 else ""))
    for state, title in ((rf.SERIOUS, "Serious today"), (rf.WATCH, "To watch today")):
        if lines := _today_lines(flags, checks, state):
            st.markdown(f"**{title}**\n" + "\n".join(lines))

    st.markdown("**By fiscal year**")
    st.caption("Click a cell to see the figure, the rule and the source.")
    text, css = grid(flags, checks)
    event = st.dataframe(text.style.apply(lambda _: css, axis=None), hide_index=True, width="stretch", height="content",
                         key=f"{KEY}grid_{ticker}_{full}", on_select="rerun", selection_mode="single-cell",
                         column_config={CHECK: st.column_config.TextColumn(width="medium", pinned=True)})
    chosen = event.selection.cells[:1] if event else []
    if chosen and chosen != st.session_state.get(f"{KEY}opened") and chosen[0][0] < len(checks):
        _open_cell(cell_text(flags, checks[chosen[0][0]], chosen[0][1]))  # the table is taller than the screen
    st.session_state[f"{KEY}opened"] = chosen  # another input on the page must not open it again
    st.caption("!! is serious, ! is to watch, no mark is clear. A column is a fiscal year by the month of its end; documents stand in "
               "the year in which they were filed." +
               (f" Not used for this kind of company: {', '.join(c.name for c in others)}." if others else ""))
