"""
Learning mode (SPEC F73): one switch in the sidebar; with it on, every page and every section of a company begins with
three plain sentences: what it is, what is good, where it misleads. The texts are in ``data/reference/learning.json``.
"""

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

import streamlit as st

LEARNING_KEY = "learning_mode"
FILE = Path(__file__).resolve().parent / "data" / "reference" / "learning.json"
PARTS = {"what": "What it is", "good": "What is good", "misleads": "Where it misleads"}
#: Group of tabs on the company page -> path of its sections in the file
GROUPS = {
    "ca_tabs_main": "", "ca_tabs_business": "Business/", "ca_tabs_financials": "Financials/", "ca_tabs_valuation": "Valuation/",
    "ca_tabs_models": "Valuation/Models/", "ca_tabs_opinions": "Opinions/", "ca_tabs_management": "Management/", "ca_tabs_risk": "Risk/",
    "ca_tabs_reports": "Reports and News/",
}


@lru_cache(maxsize=1)
def texts() -> Dict[str, Dict[str, Dict[str, str]]]:
    return json.loads(FILE.read_text(encoding="utf-8"))


def switch() -> None:
    """The switch; call it on every run so that its state is kept."""
    st.toggle("Learning mode", key=LEARNING_KEY,
              help="Three plain sentences at the start of every section: what it is, what is good, where it misleads. Nothing else changes.")


def _show(text: Optional[Dict[str, str]]) -> None:
    if text is None or not st.session_state.get(LEARNING_KEY):
        return
    with st.container(border=True):
        st.markdown("  \n".join(f"**{title}.** {text[part]}" for part, title in PARTS.items()))


def show_page(page: str) -> None:
    _show(texts()["pages"].get(page))


def show_section(group: str, label: str) -> None:
    """Text of the section ``label`` in a group of tabs; sections that only hold other tabs have none."""
    if group in GROUPS:
        _show(texts()["sections"].get(GROUPS[group] + label))
