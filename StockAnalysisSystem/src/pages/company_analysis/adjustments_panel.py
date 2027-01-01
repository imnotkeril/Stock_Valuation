"""Company Analysis - Valuation tab: value adjustments as a what-if (SPEC F49)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from StockAnalysisSystem.src.models import value_adjustments as va
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import fmt_pct, fmt_price, kept_editor
from StockAnalysisSystem.src.pages.company_analysis.sector_valuation import get_valuation_factory
from StockAnalysisSystem.src.utils import sec_edgar
from StockAnalysisSystem.src.utils.financial_data import to_float


def signed_price(value: float) -> str:
    """Change per share with the sign in front of the currency."""
    return f"{'-' if value < 0 else '+'}{fmt_price(abs(value))}" if value else fmt_price(0.0)


def _claims(ticker: str) -> Optional[Dict[str, Any]]:
    """Claims from SEC EDGAR once the user asked for them; None before that."""
    if not sec_edgar.is_configured():
        st.caption(f"To fill in claims from annual reports add `{sec_edgar.USER_AGENT_ENV}` to `.env`. "
                   "You can enter items yourself.")
        return None
    flag = f"val_claims_loaded_{ticker}"
    if not st.session_state.get(flag):
        # A callback hides the button in the same run: if it went one run later, the tabs would reset
        st.button("Fill in claims from SEC EDGAR", key=f"val_claims_{ticker}", icon=":material/download:",
                  on_click=st.session_state.update, args=({flag: True},),
                  help="Starts the list anew: items you entered before are dropped.")
        return None
    with st.spinner("Loading SEC EDGAR data..."):
        found = sec_edgar.get_claims(ticker)
    if not found.get("claims"):
        st.info("No such claims with a figure in the SEC data. That does not mean there are none: see the notes on "
                "commitments and contingencies in the annual report.")
    else:
        st.caption(f"Filled in from the annual report for {found['as_of']:%Y-%m-%d}. The chances are starting "
                   "points, not facts: set your own.")
        missing = [name for name in sec_edgar.CLAIM_CONCEPTS if name not in found["claims"]]
        if missing:
            st.caption(f"No figure found, which does not mean zero: {'; '.join(missing).lower()}.")
    return found


def _editor(ticker: str, found: Optional[Dict[str, Any]], sector: str) -> pd.DataFrame:
    return kept_editor(
        va.starting_items((found or {}).get("claims") or {}, sector), num_rows="dynamic", hide_index=True,
        width="stretch", key=f"val_adjustments_{ticker}_{'sec' if found is not None else 'own'}",
        column_config={
            va.ITEM: st.column_config.TextColumn(width=225),
            va.EFFECT: st.column_config.SelectboxColumn(width=115, options=[va.REDUCES, va.ADDS],
                                                       default=va.REDUCES),
            va.AMOUNT: st.column_config.NumberColumn("$M", width=75, min_value=0.0, format="%.0f"),
            va.PROBABILITY: st.column_config.NumberColumn("Chance %", width=105, min_value=0.0, max_value=100.0, default=100.0,
                                                            format="%.0f"),
            va.TAX: st.column_config.CheckboxColumn(
                "Tax", width=65, default=False, help=f"Counts the item after tax at {va.MARGINAL_TAX_RATE:.0%}.")})


def render_adjustments(ticker: str, financial_data: Dict[str, Any], sector: str,
                       snapshot: Dict[str, Optional[float]]) -> None:
    st.subheader("Value adjustments")
    st.caption("What the fair value would be after claims and assets that the models leave out, and what a buyer of the "
               "whole company could pay.")
    st.info("**What-if only.** The fair value, the label and the reports do not use this tab.", icon=":material/info:")
    result = get_valuation_factory().get_company_valuation(ticker, sector=sector, financial_data=financial_data)
    fair, price = to_float(result.get("value_per_share")), to_float(result.get("current_price")) or snapshot.get("price")
    shares = snapshot.get("shares")
    if not fair or fair <= 0 or not shares:
        st.info("This needs a fair value and the number of shares, which are not available for this company.")
        return

    st.markdown("**Claims and assets outside the models**")
    items = _editor(ticker, _claims(ticker), sector)
    adjusted = va.adjust_value(fair, shares, items)
    columns = st.columns(3)
    columns[0].metric("Fair value", fmt_price(fair))
    columns[1].metric("Adjustments per share", signed_price(adjusted["total"]))
    columns[2].metric("Adjusted value", fmt_price(adjusted["value"]),
                      delta=fmt_pct(adjusted["value"] / fair - 1, signed=True) if adjusted["rows"] else None)
    if adjusted["exceeds"]:
        st.warning("The claims are larger than the fair value: nothing would be left for shareholders.")
    if adjusted["rows"]:
        st.dataframe(pd.DataFrame({"Item": [r["item"] for r in adjusted["rows"]],
                                   "Per share": [signed_price(r["per_share"]) for r in adjusted["rows"]]}),
                     hide_index=True, key="val_adjustments_effect")
    st.caption("Effect = amount x chance, after tax where marked, divided by the shares. Yearly payments into pension "
               "plans and for clean-up already lower the cash flow, so a full deduction may count a part twice. Long-term "
               "securities and stakes that the models already add should not be entered again. The largest legal cases "
               "are often described only in the text of the report and are then missing here.")

    st.markdown("**Control premium**")
    if not price:
        st.info("The market price is unavailable.")
        return
    premium = st.slider("Premium over the market price", 0, 80, 30, 5, format="%d%%", key="val_control_premium",
                        help="Buyers of whole US companies often pay roughly 20 to 40 % above the last price.") / 100
    offer, covered = price * (1 + premium), va.covered_premium(adjusted["value"], price)
    columns = st.columns(3)
    columns[0].metric("Market price", fmt_price(price))
    columns[1].metric("Offer at this premium", fmt_price(offer))
    columns[2].metric("Highest premium covered", fmt_pct(covered) if covered > 0 else "None")
    if covered <= 0:
        st.markdown("The market price is already at or above the adjusted value: any premium would have to be earned by savings or "
                    "better management after the purchase.")
    elif offer > adjusted["value"]:
        st.markdown(f"The offer is {fmt_price(offer - adjusted['value'])} per share above the adjusted value: the buyer would need "
                    "savings or better management worth at least that much.")
    else:
        st.markdown(f"The offer is {fmt_price(adjusted['value'] - offer)} per share below the adjusted value.")
    st.caption("The premium applies to the market price. Adding it to a fair value would be wrong: a discounted cash flow "
               "already values all cash of the company. A shareholder receives a premium only if somebody makes an offer.")
