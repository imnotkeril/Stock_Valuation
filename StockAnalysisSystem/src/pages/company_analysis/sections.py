"""Sections of Company Analysis that are put together from several blocks; the list is ``navigation.COMPANY_SECTIONS``."""

from __future__ import annotations

from functools import partial
from typing import Any, Dict

import pandas as pd
import streamlit as st

from StockAnalysisSystem.src.pages.company_analysis.events_panel import render_events
from StockAnalysisSystem.src.pages.company_analysis.filing_panel import edgar_loaded, render_filing_facts
from StockAnalysisSystem.src.pages.company_analysis.news import render_company_news
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import (
    canonical_sector,
    fmt_money,
    latest_close,
    lazy_tabs,
    render_section,
)
from StockAnalysisSystem.src.pages.company_analysis.rating_panel import render_consensus
from StockAnalysisSystem.src.pages.company_analysis.sector_valuation import base_valuation
from StockAnalysisSystem.src.utils import insider, sec_edgar
from StockAnalysisSystem.src.utils.financial_data import to_float


def render_business(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any],
                    price_data: pd.DataFrame, **_: Any) -> None:
    """What the company does and where its revenue comes from."""
    _render_business_description(company_info or {})
    st.subheader("Products and regions")
    render_section("Products and regions", render_filing_facts, ticker, "segments")


def render_opinions(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any],
                    price_data: pd.DataFrame, **_: Any) -> None:
    """What people outside this application think: brokers and insiders."""
    lazy_tabs([
        ("Brokers", partial(_render_analyst_consensus, ticker, financial_data, company_info, price_data)),
        ("Insiders", partial(_render_insider_transactions, ticker)),
    ], "ca_tabs_opinions")


def render_management(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any],
                      price_data: pd.DataFrame, **_: Any) -> None:
    """What management does with the money of the shareholders."""
    from StockAnalysisSystem.src.pages.company_analysis.shareholder import render_company_shareholder

    render_company_shareholder(ticker, financial_data, company_info, price_data)


def render_reports_and_news(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any],
                            price_data: pd.DataFrame, **_: Any) -> None:
    """Dates and reactions, SEC filings, news."""
    lazy_tabs([
        ("Earnings and Dates", partial(render_events, ticker, canonical_sector(company_info, financial_data))),
        ("SEC Filings", partial(_render_filings, ticker)),
        ("News", partial(render_company_news, ticker, financial_data, company_info, price_data)),
    ], "ca_tabs_reports")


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


def _render_analyst_consensus(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any],
                              price_data: pd.DataFrame) -> None:
    result = base_valuation(ticker, financial_data, company_info)
    price = to_float(result.get("current_price")) or latest_close(price_data)
    render_consensus(ticker, price, to_float(result.get("value_per_share")))


def _render_insider_transactions(ticker: str) -> None:
    """Form 4 insider trades from Finnhub (optional key)."""
    st.subheader("Insider transactions")
    if not insider.is_configured():
        st.info(f"Add `{insider.FINNHUB_ENV}` (free at finnhub.io) to `.env` to list insider buys and sells "
                "reported on SEC Form 4.", icon=":material/info:")
        return
    trades = insider.get_insider_transactions(ticker)
    if trades.empty:
        st.caption(f"No insider transactions reported for {ticker} in the last 12 months (or Finnhub is unavailable).")
        return
    summary = insider.summarize(trades)
    cols = st.columns(3)
    cols[0].metric("Open-market buys (90 days)", f"{summary['buys']}",
                   help=f"{summary['insiders_buying']} insider(s), {fmt_money(summary['buy_value'])}")
    cols[1].metric("Open-market sells (90 days)", f"{summary['sells']}",
                   help=f"{summary['insiders_selling']} insider(s), {fmt_money(summary['sell_value'])}")
    cols[2].metric("Net buy value (90 days)", fmt_money(summary["net_value"]))
    st.caption("Only open-market purchases (code P) and sales (S) count above. Grants, option exercises and tax "
               "withholding are routine; many sales are pre-planned (10b5-1), so a single sale says little.")
    table = trades.head(25).copy()
    table["date"] = table["date"].dt.strftime("%Y-%m-%d")
    st.dataframe(table.drop(columns=["code"]), hide_index=True, width="stretch", key="ov_insider_table",
                 column_config={"name": "Insider", "type": "Transaction",
                                "shares": st.column_config.NumberColumn("Shares", format="%+,.0f"),
                                "price": st.column_config.NumberColumn("Price", format="$%.2f"),
                                "value": st.column_config.NumberColumn("Value", format="$%,.0f"),
                                "holding_after": st.column_config.NumberColumn("Shares held after", format="%,.0f")})


def _render_business_description(company_info: Dict[str, Any]) -> None:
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
