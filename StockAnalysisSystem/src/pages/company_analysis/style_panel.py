"""Style checks of one company on the Overview tab and in the passport (SPEC F65). Context only."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from StockAnalysisSystem.src import config
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import canonical_sector, plain_text
from StockAnalysisSystem.src.pages.company_analysis.rating_panel import rated_symbol
from StockAnalysisSystem.src.pages.company_analysis.sector_valuation import base_valuation
from StockAnalysisSystem.src.pages.screening.market_history import market_styles, market_table
from StockAnalysisSystem.src.scoring import styles
from StockAnalysisSystem.src.utils import insider
from StockAnalysisSystem.src.utils.financial_data import to_float
from StockAnalysisSystem.src.valuation.accuracy import TYPICAL_MISS

KEY = "ov_style_"
MARKS = {styles.PASSED: ":green[:material/check:]", styles.FAILED: ":red[:material/close:]", styles.NO_DATA: ":gray[:material/remove:]"}
NOT_LOADED = "Style checks need ten years of market history. Open Market Screener, Styles, and load it once."


def _insider_purchases(ticker: str) -> Optional[float]:
    """Purchases of insiders in twelve months when the page of the insiders has read them already."""
    stored = st.session_state.get("op_insiders_memo") or {}
    if stored.get("ticker") != ticker:
        return None
    return float(insider.summarize(stored["table"])["purchases"]["trades"])


def company_styles(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> tuple[List[styles.Verdict], str]:
    """Styles of the company and why there are none. Our fair value is today's, everything else comes from the market table."""
    found = market_styles()
    if found is None:
        return [], NOT_LOADED
    symbol = rated_symbol(ticker, pd.DataFrame(index=found.schemes.index))
    if symbol is None:
        return [], f"{ticker} is not in the market list: US-listed companies with annual reports at SEC, a market cap of $300M or more and regular trading."
    base = base_valuation(ticker, financial_data, company_info)
    fair = to_float(base.get("value_per_share"))
    price = to_float(base.get("current_price"))
    own = {styles.MODEL: fair / price - 1 if fair and price else None, styles.INSIDERS: _insider_purchases(ticker)}
    return found.company(symbol, own), ""


def short_text(verdict: styles.Verdict) -> str:
    """``5 of 7``, or why there is no count."""
    if not verdict.applies:
        return styles.STYLES[verdict.style].otherwise
    if not verdict.enough:
        return "No data"
    missing = verdict.count(styles.NO_DATA)
    return f"{verdict.count(styles.PASSED)} of {len(verdict.lines)}" + (f", {missing} no data" if missing else "")


def _sentence(verdict: styles.Verdict) -> str:
    missing = verdict.count(styles.NO_DATA)
    if not verdict.applies:
        return styles.STYLES[verdict.style].otherwise + "."
    if not verdict.enough:
        return f"{missing} of {len(verdict.lines)} checks have no data, too many for a verdict."
    return f"{verdict.count(styles.PASSED)} of {len(verdict.lines)} checks passed" + (f", {missing} without data." if missing else ".")


def checks_table(verdict: styles.Verdict) -> pd.DataFrame:
    """One row per check with its figure, what is needed and how it is counted."""
    return pd.DataFrame([{
        "Check": line.check.name, "Result": f"{MARKS[line.state]} {line.state}", "Figure": plain_text(line.check.text(line.value)),
        "Needed": line.check.limit_text(line.limit), "How": plain_text(line.check.how)} for line in verdict.lines])


def render_styles(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> None:
    """The five styles, then every check of the chosen one."""
    st.subheader("Investment styles")
    verdicts, problem = company_styles(ticker, financial_data, company_info)
    if not verdicts:
        st.caption(problem)
        return
    for column, verdict in zip(st.columns(len(verdicts)), verdicts):
        column.metric(verdict.style, short_text(verdict).split(",")[0], help=styles.STYLES[verdict.style].looks_for)
    best = max(verdicts, key=lambda v: v.count(styles.PASSED) / len(v.lines) if v.enough else -1.0)
    name = st.segmented_control("Style", list(styles.STYLES), default=best.style, key=f"{KEY}name", label_visibility="collapsed") or best.style
    verdict = next(v for v in verdicts if v.style == name)
    st.markdown(f"**{name}.** {styles.STYLES[name].looks_for} " + _sentence(verdict))
    st.table(checks_table(verdict).set_index("Check"))
    sector = canonical_sector(company_info, financial_data)
    table = market_table()
    notes = [styles.RULE, f"Annual reports from SEC, prices of {table.attrs.get('as_of')} and month ends from Yahoo Finance; only companies still listed today."]
    if any(line.check.key == styles.MODEL for line in verdict.lines):
        notes.append(f"Usual miss of our values in this sector: {TYPICAL_MISS.get(sector, 0.55):.0%}.")
    if any(line.check.key == styles.INSIDERS and line.state == styles.NO_DATA for line in verdict.lines):
        notes.append("Insiders are read when you open Opinions, Insiders.")
    if config.OFFLINE_MODE:
        notes.append("Offline mode is on.")
    st.caption(" ".join(notes) + " For research and education only, not investment advice; fair value, rating and label do not use the styles.")
