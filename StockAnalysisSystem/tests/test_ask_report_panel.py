"""The section Ask the Report with a prepared model (SPEC AC76.1, AC76.2)."""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src.ai import budget, documents, providers
from StockAnalysisSystem.src.ai.documents import Document, Passage
from StockAnalysisSystem.src.pages.company_analysis import ask_report_panel as panel
from StockAnalysisSystem.src.utils import filing_facts, sec_edgar, user_store

REPORT = Document("k", "AAPL, annual report for 2026-09-26", "https://sec.test/a", (Passage("Item 1, Business", ("The company had 167,000 employees in 2026.",)),))
ROWS = pd.DataFrame([{"form": "10-K", "filed": "2026-10-30", "report_date": "2026-09-26", "url": "https://sec.test/a"},
                     {"form": "10-K", "filed": "2025-10-30", "report_date": "2025-09-27", "url": "https://sec.test/b"}])


def page():
    from StockAnalysisSystem.src.pages.company_analysis.ask_report_panel import render_ask_report

    render_ask_report("AAPL")


@pytest.fixture(autouse=True)
def prepared(tmp_path, monkeypatch):
    monkeypatch.setattr(user_store, "USER_DIR", tmp_path)
    monkeypatch.setattr(panel, "edgar_loaded", lambda *_: True)
    monkeypatch.setattr(sec_edgar, "get_annual_reports", lambda ticker, limit=10: ROWS.head(limit) if ticker == "AAPL" else ROWS.head(0))
    monkeypatch.setattr(documents, "load_report", lambda ticker, filing: REPORT)
    monkeypatch.setattr(filing_facts, "get_risk_changes", lambda *_: {"risks": {"added": ["Tariffs are a new risk."]}})
    monkeypatch.setattr(providers, "local_models", lambda: ["small", "big"])
    monkeypatch.setattr(providers, "claude_state", lambda: (False, "Add a key."))


def answers(self, system, text, schema, max_tokens):
    """A model that says one true and one wrong thing about employees."""
    kind = next(iter(schema["properties"]))
    data = {"phrases": {"phrases": ["employees"]},
            "statements": {"statements": [{"text": "It had 167,000 employees in 2026.", "lines": [1]}, {"text": "It had 99 employees.", "lines": [1]}]
                           if "employees" in text else []},
            "pairs": {"pairs": [{"pair": 1, "missing": "nothing", "supported": True}]}}[kind]
    return providers.Reply(data, 1, 1, 0.0 if self.local else 0.01)


def shown(at):
    return "\n".join(e.value for kind in ("markdown", "caption", "info") for e in getattr(at, kind))


def run():
    at = AppTest.from_function(page, default_timeout=60).run()
    assert not at.exception, at.exception
    return at


def test_without_a_model_the_section_explains_how_to_get_one(monkeypatch):
    monkeypatch.setattr(providers, "local_models", list)
    at = run()
    assert "Ollama" in shown(at) and "Add a key." in shown(at) and not at.button and not at.error


def test_a_question_shows_proven_statements_with_their_quote_and_keeps_them(monkeypatch):
    monkeypatch.setattr(providers.Local, "ask", answers)
    at = run()
    assert at.selectbox(key="ai_model").value == "big" and "costs nothing" in shown(at)
    at.text_input(key="ai_question").set_value("How many employees?")
    at.button(key="ai_run").click().run()
    text = shown(at)
    assert not at.exception and "It had 167,000 employees in 2026." in text and "“The company had 167,000 employees in 2026.”" in text
    assert "99 employees" not in text and "did not prove it: 1" in text and "Not investment advice" in text
    assert "It had 167,000 employees" in shown(run())  # a new session still has it

    entry = panel.saved("AAPL")[0]["id"]
    at.button(key=f"ai_journal_{entry}").click().run()
    assert at.session_state["jr_form"] == "new" and "167,000" in at.session_state["jr_draft"]
    at.button(key=f"ai_delete_{entry}").click().run()
    assert panel.saved("AAPL") == []


def test_an_empty_question_and_a_broken_model_are_told(monkeypatch):
    at = run()
    at.button(key="ai_run").click().run()
    assert [e.value for e in at.error] == ["Write a question."]

    def broken(*_):
        raise providers.ModelError("The model did not answer.")

    monkeypatch.setattr(providers.Local, "ask", broken)
    at.text_input(key="ai_question").set_value("How many employees?")
    at.button(key="ai_run").click().run()
    assert [e.value for e in at.error] == ["The model did not answer."] and not at.exception and panel.saved("AAPL") == []


def test_more_than_ten_reports_cannot_be_asked():
    at = run()
    at.text_input(key="ai_others").set_value(", ".join(f"A{n}" for n in range(10))).run()
    assert at.button(key="ai_run").disabled and "at most 10" in shown(at)


def test_a_memo_is_saved_with_the_new_risks(monkeypatch):
    monkeypatch.setattr(providers.Local, "ask", answers)
    at = run()
    at.segmented_control(key="ai_job").set_value(panel.MEMO).run()
    at.button(key="ai_run").click().run()
    assert not at.exception and [name for name, _ in panel.saved("AAPL")[0]["parts"]][-1] == "New risks"


def test_claude_asks_for_consent_first_and_shows_the_cost(monkeypatch):
    monkeypatch.setattr(providers, "local_models", list)
    monkeypatch.setattr(providers, "claude_state", lambda: (True, ""))
    monkeypatch.setattr(providers.Claude, "ask", answers)
    at = run()
    assert "Anthropic in the USA" in shown(at) and [b.key for b in at.button] == ["ai_consent"]
    at.button(key="ai_consent").click().run()
    assert budget.consent_given() and "Costs at most" in shown(at)
    at.text_input(key="ai_question").set_value("How many employees?")
    at.button(key="ai_run").click().run()
    assert budget.spent() == pytest.approx(0.03) and panel.saved("AAPL")
    at.number_input(key="ai_limit").set_value(0.0).run()
    at.button(key="ai_run").click().run()
    assert "limit" in at.error[0].value and budget.spent() == pytest.approx(0.03)
    at.button(key="ai_withdraw").click().run()
    assert not budget.consent_given() and "ai_run" not in [b.key for b in at.button]


def test_a_damaged_saved_answer_does_not_break_the_section():
    user_store.save(panel.STORE, {"AAPL": [{"id": "x", "day": "2027-01-02", "title": "t", "model": "m", "parts": [["a", {"nonsense": 1}]]}, "junk"]})
    assert "can no longer be read" in shown(run())


def test_the_table_of_figures_says_no_data():
    from StockAnalysisSystem.src.ai.figures import Figure

    table = panel.figures_table([Figure("Revenue", 2027, 510e9, "q", "Page 2"), Figure("Diluted EPS", 2026, 9.0, "q", "Page 2", 8.98, "Sep 2026")])
    assert table["Reported"].tolist() == ["No data", "$8.98"] and table["Result"].tolist() == ["No data", "Same"]
