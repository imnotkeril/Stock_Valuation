"""Sections of Company Analysis (SPEC F50): only the open one runs, nothing is lost, inputs survive a visit elsewhere."""

import pandas as pd
import pytest
import streamlit as st

from StockAnalysisSystem.src import navigation as nav
from StockAnalysisSystem.src.pages.company_analysis import page_helpers
from StockAnalysisSystem.tests.app_driver import leaf_paths, open_company, open_section

#: Blocks of the page before F50 -> where each one is now
OLD_BLOCKS = {
    "Price History": ("Overview",), "Key Statistics": ("Overview",), "Company rating": ("Overview",),
    "Financial Snapshot": ("Overview",), "Key Ratios vs Sector Benchmark": ("Overview",),
    "Technical Indicators": ("Overview",),
    "Business Description": ("Business", "How It Earns"), "Products and regions": ("Business", "Products and Regions"),
    "Analyst consensus": ("Opinions", "Brokers"), "Bets against the company": ("Opinions", "Insiders and Funds"),
    "Events and earnings reactions": ("Reports and News", "Earnings and Dates"),
    "SEC filings": ("Reports and News", "SEC Filings"), "News and sentiment": ("Reports and News", "News"),
    "Ten-year history": ("Financials", "10-Year History"),
    "Growth Analysis": ("Financials", "Growth"),
    "Precedent transactions": ("Valuation", "Models", "Precedents"),
    "Value adjustments": ("Valuation", "Adjustments"),
}


def _count_renderers(monkeypatch):
    calls = []
    import importlib
    for label, (module, function) in nav.COMPANY_SECTIONS.items():
        original = getattr(importlib.import_module(module), function)

        def counted(*args, _label=label, _original=original, **kwargs):
            calls.append(_label)
            return _original(*args, **kwargs)

        monkeypatch.setattr(importlib.import_module(module), function, counted)
    return calls


def test_only_the_open_section_runs(monkeypatch):
    calls = _count_renderers(monkeypatch)
    at = open_company("AAPL")
    assert set(calls) == {"Passport"}
    for label in list(nav.COMPANY_SECTIONS)[1:]:
        calls.clear()
        open_section(at, label)
        assert calls == [label]


def test_every_old_block_is_reachable():
    at = open_company("AAPL")
    found = {}
    for path in leaf_paths(at):
        for heading in [s.value for s in at.subheader]:
            found.setdefault(heading, path)
    missing = {block: path for block, path in OLD_BLOCKS.items() if found.get(block) != path}
    assert not missing, (missing, found)


def test_section_stays_for_the_next_company_and_links_choose_it():
    at = open_company("AAPL", "Risk", "Market Risk")
    at.sidebar.selectbox(key="ca_popular").set_value("XOM").run()
    at.sidebar.button(key="ca_analyze").click().run()
    assert at.session_state[nav.SECTION_KEY] == "Risk"
    assert any("Market risk" in s.value for s in at.subheader) or any("(XOM)" in h.value for h in at.header)


@pytest.mark.parametrize("section, expected", [(None, None), ("Risk", "Risk")])
def test_go_to_opens_the_asked_section(monkeypatch, section, expected):
    state = {nav.SECTION_KEY: "Valuation"}
    monkeypatch.setattr(st, "session_state", state)
    nav.go_to(nav.COMPANY_ANALYSIS, "jpm", section)
    assert state.get(nav.SECTION_KEY) == expected and state[nav.ACTIVE_TICKER_KEY] == "JPM"


def test_inputs_survive_a_visit_to_other_sections():
    at = open_company("AAPL", "Valuation", "Models", "DCF")
    at.slider(key="val_dcf_discount").set_value(15.0).run()
    at.checkbox(key="val_dcf_fade").uncheck().run()
    for other in (("Risk",), ("Overview",), ("Valuation", "Summary")):
        open_section(at, *other)
        assert not [s for s in at.slider if s.key == "val_dcf_discount"]
    open_section(at, "Valuation", "Models", "DCF")
    assert at.slider(key="val_dcf_discount").value == 15.0
    assert at.checkbox(key="val_dcf_fade").value is False
    assert not at.exception and not at.warning


def test_buttons_do_not_stay_pressed_after_a_visit():
    at = open_company("AAPL", "Risk", "Stress Tests")
    open_section(at, "Overview")
    open_section(at, "Risk")
    assert at.button(key="risk_sensitivity_run").value is False
    assert not at.exception, [e.value for e in at.exception]


def test_edited_table_survives_and_new_data_starts_afresh(monkeypatch):
    state, data = {}, pd.DataFrame({"x": [1, 2]})
    shown = []

    def editor(base, key, **_):
        shown.append(base["x"].tolist())
        state[key] = {}
        return base.assign(x=base["x"] + 10) if edit[0] else base

    monkeypatch.setattr(page_helpers.st, "session_state", state)
    monkeypatch.setattr(page_helpers.st, "data_editor", editor)
    edit = [True]
    assert page_helpers.kept_editor(data, "val_t")["x"].tolist() == [11, 12]
    page_helpers.kept_editor(data, "val_t")
    assert shown[-1] == [1, 2]  # still drawn: Streamlit applies the edits itself
    del state["val_t"]  # another section was open
    edit[0] = False
    assert page_helpers.kept_editor(data, "val_t")["x"].tolist() == [11, 12]
    page_helpers.kept_editor(pd.DataFrame({"x": [5]}), "val_t")
    assert shown[-1] == [5]
