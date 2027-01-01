"""
Application navigation state shared by main.py and the pages.

main.py renders the sidebar page selector bound to ``st.session_state[NAV_KEY]``.
Pages can jump elsewhere with a button callback::

    st.button("Analyze", on_click=go_to, args=("Company Analysis", "AAPL"))

The currently selected company ticker (if any) is kept in
``st.session_state[ACTIVE_TICKER_KEY]`` so pages can use it as a default.
"""

from typing import Dict, Optional, Tuple

import streamlit as st

NAV_KEY = "nav_page"
ACTIVE_TICKER_KEY = "active_ticker"
#: Open section of Company Analysis (a label of COMPANY_SECTIONS or "Peers")
SECTION_KEY = "ca_tabs_main"

HOME = "Home"
COMPANY_ANALYSIS = "Company Analysis"
IDEA_JOURNAL = "Idea Journal"
PEER_COMPARISON = "Peer Comparison"
SECTOR_ANALYSIS = "Sector Analysis"
MARKET_SCREENER = "Market Screener"
KNOWN_INVESTORS = "Known Investors"
STOCK_SCREENER = "Stock Screener"
VALUATION_FILTER = "Valuation Filter"
FORECASTING = "Forecasting"
REPORTS = "Reports"

#: Page name -> sidebar icon (Material Symbols shortcode)
PAGES = {
    HOME: ":material/home:",
    COMPANY_ANALYSIS: ":material/query_stats:",
    IDEA_JOURNAL: ":material/menu_book:",
    PEER_COMPARISON: ":material/compare_arrows:",
    SECTOR_ANALYSIS: ":material/donut_large:",
    MARKET_SCREENER: ":material/leaderboard:",
    KNOWN_INVESTORS: ":material/groups:",
    STOCK_SCREENER: ":material/filter_alt:",
    VALUATION_FILTER: ":material/price_check:",
    REPORTS: ":material/description:",
    FORECASTING: ":material/trending_up:",
}

#: Session key of the open tab inside a section
TAB_KEYS = {"Valuation": "ca_tabs_valuation", "Opinions": "ca_tabs_opinions", "Risk": "ca_tabs_risk",
            "Reports and News": "ca_tabs_reports"}

_PACKAGE = "StockAnalysisSystem.src.pages.company_analysis."

#: Sections of Company Analysis -> (module, function), in the order of the page. Every renderer takes ``(ticker,
#: financial_data, company_info, price_data, sector_data=...)``; only the open one runs. A section is listed here once
#: it has something to show. main.py adds "Peers" at the end.
COMPANY_SECTIONS: Dict[str, Tuple[str, str]] = {
    "Passport": (_PACKAGE + "passport", "render_passport"),
    "Overview": (_PACKAGE + "overview", "render_company_overview"),
    "Business": (_PACKAGE + "sections", "render_business"),
    "Financials": (_PACKAGE + "financials", "render_company_financials"),
    "Valuation": (_PACKAGE + "valuation", "render_company_valuation"),
    "Opinions": (_PACKAGE + "opinions", "render_opinions"),
    "Management": (_PACKAGE + "sections", "render_management"),
    "Risk": (_PACKAGE + "risk", "render_company_risk"),
    "Reports and News": (_PACKAGE + "sections", "render_reports_and_news"),
    "Journal": (_PACKAGE + "journal_panel", "render_journal"),
}


def go_to(page: str, ticker: Optional[str] = None, section: Optional[str] = None, tab: Optional[str] = None) -> None:
    """
    Switch to ``page``, optionally selecting ``ticker`` and, on Company Analysis, the ``section`` to open (the first
    one by default) with its ``tab``. Use as an ``on_click`` callback.
    """
    if page not in PAGES:
        raise ValueError(f"Unknown page: {page}")
    st.session_state[NAV_KEY] = page
    if section:
        open_tab(section, tab)
    elif page == COMPANY_ANALYSIS and ticker:
        st.session_state.pop(SECTION_KEY, None)
    if ticker:
        st.session_state[ACTIVE_TICKER_KEY] = ticker.upper()


def open_tab(section: str, tab: Optional[str] = None) -> None:
    """Open a section of the shown company and, when given, one of its tabs. Use as an ``on_click`` callback."""
    st.session_state[SECTION_KEY] = section
    if tab:
        st.session_state[TAB_KEYS[section]] = tab


def get_active_ticker(default: Optional[str] = None) -> Optional[str]:
    """Ticker currently selected in Company Analysis (or ``default``)."""
    return st.session_state.get(ACTIVE_TICKER_KEY) or default
