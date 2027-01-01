"""Drives the whole application in tests: opens a company and one of its sections."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src import navigation as nav

MAIN = str(Path(__file__).resolve().parents[1] / "src" / "main.py")
TAB_KEYS = {"Business": "ca_tabs_business", "Financials": "ca_tabs_financials", "Valuation": "ca_tabs_valuation", "Models": "ca_tabs_models",
            "Opinions": "ca_tabs_opinions", "Risk": "ca_tabs_risk", "Management": "ca_tabs_management",
            "Reports and News": "ca_tabs_reports"}


def open_section(at: AppTest, *path: str) -> AppTest:
    """Open a section and its tabs, e.g. ``open_section(at, "Valuation", "Models", "DCF")``."""
    for key, label in zip([nav.SECTION_KEY] + [TAB_KEYS[p] for p in path[:-1]], path):
        at.session_state[key] = label
    return at.run()


def open_company(ticker: str, *path: str) -> AppTest:
    """The application with ``ticker`` analysed and, when given, one of its sections open."""
    at = AppTest.from_file(MAIN, default_timeout=600)
    at.run()
    at.sidebar.radio(key=nav.NAV_KEY).set_value(nav.COMPANY_ANALYSIS).run()
    at.sidebar.selectbox(key="ca_popular").set_value(ticker).run()
    at.sidebar.button(key="ca_analyze").click().run()
    return open_section(at, *path) if path else at


def leaf_paths(at: AppTest):
    """Every section and tab of the open company, by walking the tabs that are really there."""
    for section in list(nav.COMPANY_SECTIONS) + ["Peers"]:
        yield from _walk(at, (section,))


def _walk(at: AppTest, path, drawn=False):
    if not drawn:
        open_section(at, *path)
    children = tab_labels(at, TAB_KEYS.get(path[-1]))
    if not children:
        yield path
    for i, child in enumerate(children):
        yield from _walk(at, path + (child,), drawn=i == 0)  # the first tab is open already


def tab_labels(at: AppTest, key):
    """Labels of the tab group with this key, or [] when it is not on the page."""
    if key is None or key not in at.session_state:
        return []
    return [t.label for t in at.tabs if t.label in LABELS[key]]


LABELS = {
    "ca_tabs_business": ("How It Earns", "Products and Regions", "Advantages", "Industry Metrics"),
    "ca_tabs_financials": ("Income Statement", "Balance Sheet", "Cash Flow", "Ratios", "Returns on Capital", "Growth",
                           "10-Year History"),
    "ca_tabs_valuation": ("Summary", "Models", "Expectations", "Scenarios", "Adjustments", "History",
                          "Similar Situations"),
    "ca_tabs_models": ("DCF", "APV", "Relative", "Asset-Based", "Sector Model", "Precedents"),
    "ca_tabs_opinions": ("Overall Picture", "Brokers", "Investors", "Insiders and Funds", "Company Outlook",
                         "Letters and Documents"),
    "ca_tabs_management": ("Dividends and Buybacks", "Where the Money Goes", "CEO Pay"),
    "ca_tabs_risk": ("Red Flags", "Financial Health", "Stress Tests", "Market Risk", "Crises and Economy"),
    "ca_tabs_reports": ("After the Report", "Events", "Earnings and Dates", "SEC Filings", "Ask the Report", "News"),
}
