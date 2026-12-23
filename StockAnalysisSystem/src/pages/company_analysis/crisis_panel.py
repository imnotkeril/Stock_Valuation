"""Company Analysis - Risk tab: the company's results in past crises, from SEC filings (SPEC F46)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from StockAnalysisSystem.src.models.crisis_resilience import CRISES, ITEMS, crisis_table
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import fmt_pct
from StockAnalysisSystem.src.utils import sec_edgar


def effect_text(effect: Optional[Dict[str, Any]]) -> str:
    """Change against the year before the crisis; a loss is named, not shown as a percentage."""
    if effect is None:
        return "No data"
    if effect["worst"] < 0:
        return f"Negative ({effect['worst_year']})"
    if effect["change"] is None:
        return "Base year not positive"
    return f"{fmt_pct(effect['change'], signed=True)} ({effect['worst_year']})"


def recovery_text(effect: Optional[Dict[str, Any]]) -> str:
    if effect is None:
        return "No data"
    if not effect["fell"]:
        return "No fall"
    return str(effect["recovered"]) if effect["recovered"] else f"Not by {effect['last_year']}"


def render_crisis_results(ticker: str, lender: bool = False) -> None:
    """``lender``: banks and insurers, whose operating cash flow follows deposits and loans, not results."""
    st.subheader("Results in past crises")
    if not sec_edgar.is_configured():
        st.caption(f"Needs SEC EDGAR: add `{sec_edgar.USER_AGENT_ENV}` to `.env` (see the Overview tab).")
        return
    flag = f"risk_crises_loaded_{ticker}"
    if not st.session_state.get(flag):
        # A callback hides the button in the same run: if it went one run later, the tabs would reset
        st.button("Load results from SEC EDGAR", key=f"risk_crises_{ticker}", icon=":material/history:",
                  on_click=st.session_state.update, args=({flag: True},))
        return
    with st.spinner("Loading SEC EDGAR data..."):
        rows = crisis_table(sec_edgar.get_concept_history(ticker))
    if not rows:
        st.info("SEC EDGAR has no annual figures that cover the years of a past crisis for this company.")
        return
    items = [item for item in ITEMS if not (lender and item in ("Operating income", "Operating cash flow"))]
    st.dataframe(pd.DataFrame({
        "Result": [*items, "Revenue back at the old level"],
        **{f"{row['crisis'].years[0]}-{row['crisis'].years[-1]} vs {row['crisis'].base_year}":
           [*(effect_text(row["effects"].get(item)) for item in items), recovery_text(row["effects"].get("Revenue"))]
           for row in rows},
    }), hide_index=True, width="stretch", key="risk_crises_table")
    missing = [crisis.name for crisis in CRISES if crisis not in [row["crisis"] for row in rows]]
    if missing:
        st.caption(f"No figures for: {', '.join(missing)}. Structured SEC data starts with reports for 2009, which "
                   "for most companies do not reach back to 2007.")
    st.caption("Financial crisis, COVID-19, and the 2022 rise of prices and rates: worst fiscal year against the year "
               "before, in reported dollars without inflation. "
               "Dividends paid are the total, so fewer shares also lower them. Acquisitions and sales of businesses are "
               "included. 2021 was itself a weak year for companies that COVID-19 hit hard. It describes the past and does "
               "not change the fair value. Source: SEC EDGAR annual reports.")
