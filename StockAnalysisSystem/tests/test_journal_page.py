"""Journal section, Idea Journal page and the block of the passport (SPEC AC60.1-AC60.3), offline."""

import json

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src import navigation as nav
from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.models import thesis as th
from StockAnalysisSystem.src.models import trailing as tr
from StockAnalysisSystem.src.models.thesis import BROKEN, HOLDING, LEAST, WEAKENING, Condition
from StockAnalysisSystem.src.pages import idea_journal
from StockAnalysisSystem.src.pages.company_analysis import journal_panel, passport
from StockAnalysisSystem.src.universe import idea_check
from StockAnalysisSystem.src.utils import history_store, journal
from StockAnalysisSystem.tests.app_driver import MAIN, open_company, open_section
from StockAnalysisSystem.tests.test_thesis import figures

GROWTH = Condition("revenue_growth", LEAST, 0.05, True)
MARGIN = Condition("operating_margin", LEAST, 0.31)  # 30 % in the figures: weakening


@pytest.fixture
def reported(monkeypatch):
    """Reports of the synthetic company until the day in ``until``; revenue falls in 2025 when ``falls``."""
    options = {"until": "2025-06-30"}

    def load(*_):
        def change(concept, year, quarter, value):
            return value * 0.5 if options.get("falls") and concept == "Revenues" and (year, quarter) == (2025, 2) else value
        return figures(until=options["until"], change=change)

    monkeypatch.setattr(journal_panel, "load_figures", load)
    monkeypatch.setattr(idea_check, "load_figures", load)
    return options


def _add(symbol="AAPL", conditions=(GROWTH, MARGIN), **options):
    return journal.add(symbol, f"{symbol} Inc.", "Grows <b>fast</b> for $5", list(conditions), figures(until="2025-06-30", **options), 100.0, 120.0)


def _page():
    at = AppTest.from_file(MAIN, default_timeout=600)
    at.session_state[nav.NAV_KEY] = nav.IDEA_JOURNAL  # not through Home, which would store a value of today
    return at.run()


def _clean(at):
    assert not at.exception and not at.error and not at.warning, [e.value for e in [*at.exception, *at.error, *at.warning]]


def _texts(at):
    return [e.value for e in [*at.markdown, *at.caption]]


# ---------------------------------------------------------------------------
# Section of the company
# ---------------------------------------------------------------------------
def test_an_idea_is_drafted_edited_and_stored(reported):
    at = open_company("AAPL", "Journal")
    _clean(at)
    assert any("prove you wrong" in t for t in _texts(at))
    at.button(key="jr_write").click().run()
    _clean(at)
    rows = at.session_state["jr_rows"]
    assert 3 <= len(rows) <= 5 and at.selectbox(key=f"jr_metric_{rows[0]}").value == "revenue_growth"
    assert at.number_input(key=f"jr_limit_{rows[0]}").value == 5.0  # half of 10 %

    at.button(key="jr_save").click().run()  # nothing can prove it wrong yet
    assert "at least one condition" in at.error[0].value and not journal.ideas()

    at.checkbox(key=f"jr_proof_{rows[0]}").check().run()
    at.number_input(key=f"jr_limit_{rows[0]}").set_value(7.5).run()
    at.button(key=f"jr_drop_{rows[1]}").click().run()
    at.button(key="jr_add").click().run()
    added = at.session_state["jr_rows"][-1]
    at.selectbox(key=f"jr_metric_{added}").set_value("debt_equity").run()
    assert at.selectbox(key=f"jr_side_{added}").value == "at most" and at.number_input(key=f"jr_limit_{added}").value == pytest.approx(0.7)
    at.text_area(key="jr_text").set_value("Strong brand").run()
    at.button(key="jr_save").click().run()
    _clean(at)

    idea, = journal.ideas("AAPL")
    assert idea.text == "Strong brand" and idea.price and idea.fair_value and idea.name
    kept = [c.metric for c in idea.conditions]
    assert kept[0] == "revenue_growth" and kept[-1] == "debt_equity" and len(kept) == len(rows)
    assert idea.conditions[0].limit == 0.075 and idea.conditions[0].disproves
    shown = at.dataframe[0].value
    assert shown["Condition"].tolist()[0] == "Revenue growth at least 7.5%" and set(shown["State"]) == {HOLDING}
    assert "jr_form" not in at.session_state


def test_the_stored_value_is_the_one_of_the_valuation(reported):
    at = open_company("JPM", "Journal")
    at.button(key="jr_write").click().run()
    at.checkbox(key=f"jr_proof_{at.session_state['jr_rows'][0]}").check().run()
    at.button(key="jr_save").click().run()
    idea, = journal.ideas("JPM")
    open_section(at, "Valuation", "Summary")
    shown = {m.label: m.value for m in at.metric}
    assert (shown["Weighted fair value"], shown["Current price"]) == (f"${idea.fair_value:,.2f}", f"${idea.price:,.2f}")


def test_an_unfinished_form_survives_another_section_but_not_another_company(reported):
    at = open_company("AAPL", "Journal")
    at.button(key="jr_write").click().run()
    first = at.session_state["jr_rows"][0]
    at.number_input(key=f"jr_limit_{first}").set_value(3.0).run()
    open_section(at, "Overview")
    open_section(at, "Journal")
    assert at.number_input(key=f"jr_limit_{first}").value == 3.0
    at.sidebar.selectbox(key="ca_popular").set_value("JPM").run()
    at.sidebar.button(key="ca_analyze").click().run()
    open_section(at, "Journal")
    _clean(at)
    assert "jr_rows" not in at.session_state and at.button(key="jr_write")


def test_a_new_report_is_judged_when_the_section_opens(reported):
    key = _add()
    reported.update(until="2025-09-30", falls=True)
    at = open_company("AAPL", "Journal")
    _clean(at)
    table = journal.states(key)
    assert table["period"].tolist() == ["2025-06-30"] * 2 + ["2025-09-30"] * 2
    assert at.dataframe[0].value["State"].tolist()[0] == BROKEN
    assert any("prove you wrong: Revenue growth" in t for t in _texts(at))
    assert any("Price then \\$100.00, now" in t and "Our value then \\$120.00, now" in t for t in _texts(at))
    assert any("\\<b\\>fast" in t and "\\$5" in t for t in _texts(at))  # typed text has no effect on the page
    open_section(at, "Overview")
    open_section(at, "Journal")
    assert len(journal.states(key)) == 4


def test_edit_close_reopen_and_delete(reported):
    key = _add()
    at = open_company("AAPL", "Journal")
    at.button(key=f"jr_edit_{key}").click().run()
    rows = at.session_state["jr_rows"]
    assert at.text_area(key="jr_text").value.startswith("Grows") and len(rows) == 2
    at.number_input(key=f"jr_limit_{rows[1]}").set_value(25.0).run()
    at.button(key="jr_save").click().run()
    _clean(at)
    assert [c.limit for c in journal.get(key).conditions] == [0.05, 0.25] and len(journal.states(key)) == 3

    at.radio(key=f"jr_outcome_{key}").set_value(journal.WRONG).run()
    at.text_area(key=f"jr_lesson_{key}").set_value("Too early").run()
    at.button(key=f"jr_close_{key}").click().run()
    _clean(at)
    idea = journal.get(key)
    assert (idea.outcome, idea.lesson, idea.open) == (journal.WRONG, "Too early", False)
    at.button(key=f"jr_reopen_{key}").click().run()
    assert journal.get(key).open
    at.button(key=f"jr_delete_{key}").click().run()
    _clean(at)
    assert not journal.ideas() and at.button(key="jr_write")


def test_quarterly_statements_only_show(reported, monkeypatch):
    _add()
    monkeypatch.setattr(journal_panel, "is_quarterly", lambda _: True)
    at = open_company("AAPL", "Journal")
    _clean(at)
    assert at.button(key="jr_write").disabled and any("Choose annual" in t for t in _texts(at))


def test_a_company_without_figures_can_still_have_an_idea(monkeypatch):
    nothing = tr.Figures(tr.TrailingYears([]), rf.YahooYears({}), rf.company_kinds("Technology", "Software"))
    monkeypatch.setattr(journal_panel, "load_figures", lambda *_: nothing)
    at = open_company("AAPL", "Journal")
    at.button(key="jr_write").click().run()
    _clean(at)
    assert at.session_state["jr_rows"] == []
    at.button(key="jr_add").click().run()
    row, = at.session_state["jr_rows"]
    at.selectbox(key=f"jr_metric_{row}").set_value("price_to_value").run()
    at.number_input(key=f"jr_limit_{row}").set_value(500.0).run()
    at.checkbox(key=f"jr_proof_{row}").check().run()
    at.button(key="jr_save").click().run()
    _clean(at)
    assert journal.ideas()[0].conditions[0].text == "Price / our fair value at most 500%"


def test_an_unreadable_journal_is_named_and_left_alone():
    journal.path().parent.mkdir(parents=True, exist_ok=True)
    journal.path().write_text("not a database " * 100)
    at = open_company("AAPL", "Journal")
    assert "could not be read" in at.error[0].value and journal.path().read_text().startswith("not a database")
    assert "could not be read" in passport.idea_block("AAPL").lines[0]
    assert "could not be read" in _page().error[0].value


# ---------------------------------------------------------------------------
# Passport
# ---------------------------------------------------------------------------
def test_block_of_the_passport():
    empty = passport.idea_block("AAPL")
    assert "Nothing written" in empty.lines[0] and not empty.data and empty.place == ("Journal",)
    _add(conditions=[GROWTH, MARGIN])
    block = passport.idea_block("AAPL")
    assert block.data["states"] == {HOLDING: 1, WEAKENING: 1, BROKEN: 0, th.NO_DATA: 0}
    assert "price \\$100.00" in block.lines[0] and "1 holding" in block.lines[1] and "Jun 30, 2025" in block.lines[2]
    assert passport.idea_block("JPM").data == {}


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def test_empty_page_explains_the_use():
    at = _page()
    _clean(at)
    assert any("prove you wrong" in t for t in _texts(at))
    at.button(key="ij_first").click().run()
    assert at.session_state[nav.NAV_KEY] == nav.COMPANY_ANALYSIS and at.session_state[nav.SECTION_KEY] == "Journal"


def test_page_lists_filters_and_opens(reported):
    history_store.record("AAPL", {"value_per_share": 150.0, "current_price": 110.0}, "2025-08-01")
    good, bad = _add(), _add("JPM", [GROWTH, Condition("operating_margin", LEAST, 0.50)])
    journal.close(_add("XOM"), journal.WRONG, "Oil fell")
    at = _page()
    _clean(at)
    table = at.dataframe[0].value
    assert table["Company"].tolist() == ["JPM - JPM Inc.", "AAPL - AAPL Inc."] and "Outcome" not in table
    apple = table.iloc[1]
    assert (apple["Price then"], apple["Our value then"], apple["Our value now"]) == (100.0, 120.0, 150.0) and apple["Price now"] > 0
    assert (apple["Holding"], apple["Weakening"], apple["Broken"]) == (1, 1, 0) and table.iloc[0]["Broken"] == 1
    assert not [c for c in table if any(w in c.lower() for w in ("quantity", "shares", "amount", "profit"))]

    at.session_state["ij_show"] = "Only broken"
    at.run()
    _clean(at)
    assert at.dataframe[0].value["Company"].tolist() == ["JPM - JPM Inc."] and at.selectbox(key="ij_pick").value == bad
    at.session_state["ij_show"] = "Closed"
    at.run()
    assert at.dataframe[0].value[["Outcome", "Lesson"]].values.tolist() == [[journal.WRONG, "Oil fell"]]
    assert any("Closed ideas: 1" in t for t in _texts(at))
    at.session_state["ij_show"] = "Open"
    at.run()
    at.selectbox(key="ij_pick").set_value(good).run()
    at.button(key="ij_open").click().run()
    assert at.session_state[nav.ACTIVE_TICKER_KEY] == "AAPL" and at.session_state[nav.SECTION_KEY] == "Journal"


def test_check_for_new_reports(reported, monkeypatch):
    key = _add()
    reported.update(until="2025-09-30", falls=True)
    at = _page()
    at.button(key="ij_check").click().run()
    _clean(at)
    assert any("New checks: 2" in t for t in _texts(at)) and at.dataframe[0].value["Broken"].tolist() == [1]
    assert journal.states(key)["state"].iloc[2] == BROKEN
    at.button(key="ij_check").click().run()
    assert any("No new report" in t for t in _texts(at))
    monkeypatch.setattr(idea_check, "company_data", lambda *_: (_ for _ in ()).throw(ValueError("no answer")))
    at.button(key="ij_check").click().run()
    _clean(at)
    assert any("Not reached: AAPL" in t for t in _texts(at))


def test_a_missing_source_leaves_a_gap(reported, monkeypatch):
    _add()

    def broken(*_, **__):
        raise RuntimeError("no answer")

    monkeypatch.setattr(idea_journal.DataLoader, "get_historical_prices", broken)
    monkeypatch.setattr(idea_journal.events, "upcoming_events", broken)
    assert idea_journal._today("AAPL") == {"price": None, "fair_value": None, "next": None}
    table = idea_journal.ideas_table(journal.ideas(), {i.id: journal.count_states(journal.states(i.id)) for i in journal.ideas()},
                                     {"AAPL": idea_journal._today("AAPL")})
    assert pd.isna(table["Price now"].iloc[0]) and pd.isna(table["Our value now"].iloc[0])


def test_lessons_count_outcomes_and_what_broke():
    wrong = _add("JPM", [GROWTH, Condition("operating_margin", LEAST, 0.50)])
    journal.close(wrong, journal.WRONG)
    journal.close(_add(), journal.RIGHT)
    ideas = journal.ideas()
    lines = idea_journal.lessons(ideas, {i.id: journal.states(i.id) for i in ideas})
    assert "Closed ideas: 2" in lines[0] and "I was right: **1**" in lines[0] and "Operating margin (1)" in lines[1]
    assert idea_journal.lessons([], {}) == []


def test_import_from_the_page(monkeypatch):
    class File:
        def __init__(self, content):
            self.content = content

        def getvalue(self):
            return self.content

    said = []
    monkeypatch.setattr(idea_journal.st, "error", said.append)
    monkeypatch.setattr(idea_journal.st, "success", said.append)
    key = _add()
    content = journal.export_json().encode()
    journal.delete(key)
    for part in (b"\xff\xfe", b"[]", content, content):
        idea_journal._import(File(part))
    assert said[2].startswith("Added: 1") and said[3].startswith("Added: 0. Already here and left as they are: 1")
    assert "not exported" in said[1] and journal.get(key) and json.loads(journal.export_json())["ideas"]
