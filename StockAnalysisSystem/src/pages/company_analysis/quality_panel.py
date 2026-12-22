"""Earnings quality and productivity sections of the Risk tab (SPEC AC27.5-27.6)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from StockAnalysisSystem.src.models import earnings_quality as eq
from StockAnalysisSystem.src.models.bankruptcy_models import BankruptcyAnalyzer
from StockAnalysisSystem.src.pages.company_analysis.charts import line_trend_chart, show_chart
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import (
    fmt_money,
    fmt_number,
    fmt_pct,
    fmt_ratio,
    get_statement,
    is_quarterly,
)

KEY = "risk_quality_"


def _mark(passed: Optional[bool]) -> str:
    return "No data" if passed is None else "Yes" if passed else "No"


def render_earnings_quality(financial_data: Dict[str, Any], sector: str) -> None:
    """Piotroski, Beneish, accruals and Taffler."""
    st.subheader("Earnings quality")
    if sector == "Financials":
        st.caption("These checks use margins, working capital and accruals, which have no meaning for banks and "
                   "insurers.")
        return
    if is_quarterly(list(get_statement(financial_data, "income_statement").columns)):
        st.caption("These checks compare full years. Select annual statements in the sidebar to see them.")
        return
    piotroski = eq.piotroski_f_score(financial_data)
    beneish = eq.beneish_m_score(financial_data)
    accruals = eq.accruals_ratio(financial_data)
    taffler = BankruptcyAnalyzer().calculate_taffler_score(financial_data, sector)

    columns = st.columns(4)
    columns[0].metric("Piotroski F-score", f"{piotroski['passed']} of {piotroski['known']}",
                      help="Passed checks out of those with data. 7 or more of 9 is strong, 3 or fewer is weak.")
    columns[1].metric("Beneish M-score", fmt_number(beneish["score"]),
                      help=f"Above {eq.BENEISH_THRESHOLD} the accounts resemble those of known manipulators.")
    columns[2].metric("Accruals / assets", fmt_pct(accruals, signed=True),
                      help="(Net income - operating cash flow) / average assets. Negative is better: profit is backed "
                           "by cash.")
    columns[3].metric("Taffler Z-score", fmt_number(taffler["score"]),
                      help="Below 0 signals distress. Fitted on UK industrial companies in 1983: an extra check only.")

    if beneish["flagged"]:
        drivers = sorted((name for name in eq.BENEISH_WEIGHTS if beneish["components"][name] is not None),
                         key=lambda n: -eq.BENEISH_WEIGHTS[n][0] * (beneish["components"][n] - (n != "TATA")))[:2]
        st.warning("The Beneish score is above its threshold. Main drivers: "
                   + "; ".join(eq.BENEISH_WEIGHTS[n][1].lower() for n in drivers)
                   + ". Fast growth and acquisitions often cause this without any manipulation: read the notes to the "
                     "accounts.")
    elif beneish["score"] is None:
        st.caption(f"The Beneish score needs data that is not reported ({', '.join(beneish['missing'])}).")

    st.dataframe(pd.DataFrame([{"Group": c["group"], "Check": c["name"], "Passed": _mark(c["passed"])}
                               for c in piotroski["checks"]]), hide_index=True, key=f"{KEY}piotroski")
    with st.expander("Beneish and Taffler details"):
        st.dataframe(pd.DataFrame([
            {"Index": name, "Value": beneish["components"][name], "Weight": weight, "Higher means": meaning}
            for name, (weight, meaning) in eq.BENEISH_WEIGHTS.items()]), hide_index=True, key=f"{KEY}beneish",
            column_config={"Value": st.column_config.NumberColumn(format="%.3f"),
                           "Weight": st.column_config.NumberColumn(format="%+.3f")})
        if beneish["assumed"]:
            st.caption(f"Not reported and set to the neutral value 1: {', '.join(beneish['assumed'])}.")
        st.caption(f"Taffler: {taffler['formula']}. {taffler['interpretation']}")
    st.caption("Neither Beneish nor Taffler enters the overall distress risk or the company rating.")


def render_productivity(financial_data: Dict[str, Any], company_info: Dict[str, Any], sector: str) -> None:
    """Output per employee and per dollar of assets."""
    st.subheader("Productivity")
    found = eq.productivity(financial_data, (company_info or {}).get("employees"))
    quarterly = is_quarterly(list(get_statement(financial_data, "income_statement").columns))
    columns = st.columns(4)
    columns[0].metric("Revenue per employee", fmt_money(found["revenue_per_employee"]))
    columns[1].metric("Net income per employee", fmt_money(found["income_per_employee"]))
    columns[2].metric("Revenue / assets", fmt_ratio(found["asset_turnover"]))
    columns[3].metric("Revenue / fixed assets", fmt_ratio(found["fixed_asset_turnover"]))
    history = eq.turnover_history(financial_data)
    if sector == "Financials":
        history = {}
    if any(len(series) > 1 for series in history.values()):
        for name, series in history.items():  # different scales: one chart each
            show_chart(line_trend_chart({name: series}, name, tickformat=".2f", height=260), key=f"{KEY}{name}")
    staff = f"{found['employees']:,.0f} employees now" if found["employees"] else "The number of employees is unknown"
    st.caption(f"{staff}. Compare these figures within one industry only."
               + (" One quarter of revenue is shown because quarterly statements are selected." if quarterly else ""))
