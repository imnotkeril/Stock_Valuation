"""Opinions section: what people outside this application think (SPEC F55-F57). None of it feeds our value or rating."""

from __future__ import annotations

from functools import partial
from typing import Any, Dict

import pandas as pd

from StockAnalysisSystem.src.pages.company_analysis.opinions.brokers_panel import render_brokers
from StockAnalysisSystem.src.pages.company_analysis.opinions.company_panel import render_company_outlook
from StockAnalysisSystem.src.pages.company_analysis.opinions.documents_panel import render_documents
from StockAnalysisSystem.src.pages.company_analysis.opinions.insiders_panel import render_insiders
from StockAnalysisSystem.src.pages.company_analysis.opinions.investors_panel import render_investors
from StockAnalysisSystem.src.pages.company_analysis.opinions.overview_panel import render_overall_picture
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import lazy_tabs


def render_opinions(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any],
                    price_data: pd.DataFrame, **_: Any) -> None:
    """The overall picture, then one tab per kind of voice."""
    lazy_tabs([
        ("Overall Picture", partial(render_overall_picture, ticker, financial_data, company_info, price_data)),
        ("Brokers", partial(render_brokers, ticker, financial_data, company_info, price_data)),
        ("Investors", partial(render_investors, ticker, company_info)),
        ("Insiders and Funds", partial(render_insiders, ticker)),
        ("Company Outlook", partial(render_company_outlook, ticker)),
        ("Letters and Documents", partial(render_documents, ticker)),
    ], "ca_tabs_opinions")
