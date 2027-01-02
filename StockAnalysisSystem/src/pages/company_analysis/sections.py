"""Sections of Company Analysis that are put together from several blocks; the list is ``navigation.COMPANY_SECTIONS``."""

from __future__ import annotations

from functools import partial
from typing import Any, Dict

import pandas as pd
import streamlit as st

from StockAnalysisSystem.src.pages.company_analysis.after_report_panel import render_after_report
from StockAnalysisSystem.src.pages.company_analysis.events_panel import render_events
from StockAnalysisSystem.src.pages.company_analysis.filing_panel import edgar_loaded, render_filing_facts
from StockAnalysisSystem.src.pages.company_analysis.news import render_company_news, render_event_feed
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import (
    canonical_sector,
    lazy_tabs,
    render_section,
)
from StockAnalysisSystem.src.utils import sec_edgar


def render_business(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any],
                    price_data: pd.DataFrame, **_: Any) -> None:
    """What the company does, where its revenue comes from and goes, and its advantages."""
    from StockAnalysisSystem.src.pages.company_analysis.business import render_business_tabs

    render_business_tabs(ticker, financial_data, company_info or {})


def render_management(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any],
                      price_data: pd.DataFrame, **_: Any) -> None:
    """What management does with the money of the shareholders."""
    from StockAnalysisSystem.src.pages.company_analysis.capital_allocation_panel import render_capital_allocation
    from StockAnalysisSystem.src.pages.company_analysis.pay_panel import render_pay
    from StockAnalysisSystem.src.pages.company_analysis.shareholder import render_company_shareholder

    lazy_tabs([
        ("Dividends and Buybacks", partial(render_company_shareholder, ticker, financial_data, company_info, price_data)),
        ("Where the Money Goes", partial(render_capital_allocation, ticker, company_info, price_data)),
        ("CEO Pay", partial(render_pay, ticker)),
    ], "ca_tabs_management")


def render_reports_and_news(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any],
                            price_data: pd.DataFrame, **_: Any) -> None:
    """The page after each report, events, dates and reactions, SEC filings, questions to the reports, news."""
    lazy_tabs([
        ("After the Report", partial(render_after_report, ticker, financial_data, company_info, price_data)),
        ("Events", partial(render_event_feed, ticker)),
        ("Earnings and Dates", partial(render_events, ticker, canonical_sector(company_info, financial_data))),
        ("SEC Filings", partial(_render_filings, ticker)),
        ("Ask the Report", partial(_render_ask, ticker)),
        ("News", partial(render_company_news, ticker, financial_data, company_info, price_data)),
    ], "ca_tabs_reports")


def _render_ask(ticker: str) -> None:
    from StockAnalysisSystem.src.pages.company_analysis.ask_report_panel import render_ask_report

    render_ask_report(ticker)


def _render_filings(ticker: str) -> None:
    st.subheader("SEC filings")
    if not edgar_loaded(ticker, "filings"):
        return
    with st.spinner("Loading SEC EDGAR data..."):
        filings = sec_edgar.get_recent_filings(ticker)
    if filings.empty:
        st.warning(f"No recent filings found for {ticker}.")
    else:
        st.dataframe(filings, width="stretch", hide_index=True,
                     column_config={"url": st.column_config.LinkColumn("Document", display_text="Open")})
    render_section("Risk factors", render_filing_facts, ticker, "risks")


def render_business_description(company_info: Dict[str, Any]) -> None:
    st.subheader("Business Description")
    description = (company_info.get("description") or company_info.get("longBusinessSummary") or "").strip()
    if description:
        if len(description) > 700:
            cut = description[:700].rsplit(" ", 1)[0]
            st.write(cut + " …")
            with st.expander("Read full description"):
                st.write(description)
        else:
            st.write(description)
    else:
        st.info("No business description is available for this company.")

    facts = [
        ("Country", company_info.get("country")),
        ("Exchange", company_info.get("exchange")),
        ("Currency", company_info.get("currency")),
        ("Website", company_info.get("website")),
    ]
    facts = [(label, value) for label, value in facts if value]
    if facts:
        st.markdown(" · ".join(f"**{label}:** {value}" for label, value in facts))
