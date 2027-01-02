"""Comment for an idea of the journal and connected text for a report, with a prepared model (SPEC AC76.1, F30), offline."""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src import navigation as nav
from StockAnalysisSystem.src.ai import documents, harness, journal_comment, providers, report_text
from StockAnalysisSystem.src.ai.documents import Document, Passage
from StockAnalysisSystem.src.models import thesis
from StockAnalysisSystem.src.pages import dossier, report_builder
from StockAnalysisSystem.src.pages.company_analysis import journal_comment_panel as panel
from StockAnalysisSystem.src.pages.company_analysis import journal_panel
from StockAnalysisSystem.src.utils import journal, sec_edgar
from StockAnalysisSystem.src.utils.export import Report, ReportSection
from StockAnalysisSystem.tests.app_driver import MAIN, open_company
from StockAnalysisSystem.tests.test_ai_layer import Fake, yes
from StockAnalysisSystem.tests.test_journal_page import GROWTH, MARGIN, _add, _clean, _texts, reported  # noqa: F401 - fixture

QUARTER = """<html><body><p>Item 2. Management's Discussion</p><p>Results</p>
<table><tr><td></td><td>2026</td><td>2025</td><td>2026</td><td>2025</td></tr><tr><td>Revenue</td><td>90</td><td>80</td><td>270</td><td>240</td></tr></table>
<p>Revenue increased $10 million or 13% driven by higher prices. Costs fell.</p><p>Example Corp | Form 10-Q | 12</p></body></html>"""


def said(*pairs):
    return {"statements": [{"text": text, "lines": lines} for text, lines in pairs]}


# ---------------------------------------------------------------------------
# What changed for an idea
# ---------------------------------------------------------------------------
def states(*rows):
    columns = ["condition", "period", "form", "url", "figure", "state", "metric", "ended", "text"]
    return pd.DataFrame([dict(zip(columns, row)) for row in rows], columns=columns)


def test_changes_are_counted_by_code_from_the_last_two_reports():
    table = states(("a", "2026-03-31", "10-Q", "u1", "9%", "holding", "revenue_growth", None, "Revenue growth at least 5%"),
                   ("b", "2026-03-31", "10-Q", "u1", "31%", "holding", "operating_margin", None, "Operating margin at least 30%"),
                   ("p", "2026-06-30", "10-Q", "u2", "40.0x", "broken", "pe", None, "P/E at most 30"),
                   ("old", "2026-03-31", "10-Q", "u1", "1", "holding", "current_ratio", "2026-04-01", "Current ratio at least 1"),
                   ("a", "2026-06-30", "10-Q", "u2", "4%", "weakening", "revenue_growth", None, "Revenue growth at least 5%"),
                   ("a", "2025-12-31", "10-K", "u0", "12%", "holding", "revenue_growth", None, "Revenue growth at least 5%"))
    found = journal_comment.subject(table)
    assert (found.url, found.title) == ("u2", "quarterly report for 2026-06-30")
    assert [c.text for c in found.changes] == ["Revenue growth at least 5%: 9% (holding), now 4% (weakening)",
                                               "Operating margin at least 30%: 31% (holding)", "P/E at most 30: 40.0x (broken)"]
    assert [t.name for t in found.topics] == ["Revenue", "Profit and margins"]  # a report does not explain the price
    assert journal_comment.subject(states(("a", "2025-12-31", "Annual statements", "", "12%", "holding", "roe", None, "x"))) is None
    assert journal_comment.subject(states()) is None


def test_every_condition_but_the_price_has_a_topic():
    assert {m.key for m in thesis.METRICS if m.key not in journal_comment.TOPIC_OF} == {m.key for m in thesis.METRICS if m.group == thesis.PRICE}
    assert set(journal_comment.TOPIC_OF) <= set(thesis.METRIC)


# ---------------------------------------------------------------------------
# The quarterly report
# ---------------------------------------------------------------------------
def test_a_quarterly_report_is_read_without_its_tables(monkeypatch):
    document = Document("q", "ABC, quarterly report", "u", documents._frozen(documents.parse_quarterly(QUARTER)))
    assert [p.place for p in document.passages] == ["Item 2: Results"]  # item 2 of a 10-Q is not "Properties"
    assert not any("10-Q" in p.text for p in document.passages)
    text = journal_comment.prose(document).passages[0].lines
    assert text == ("Results", "Revenue increased $10 million or 13% driven by higher prices.", "Costs fell.")

    fake = Fake(said(("Revenue increased 13% because of higher prices.", [2]), ("Revenue was 270 in 2026.", [2])), yes(1))
    (name, answer), = journal_comment.write_comment(fake, document, [journal_comment.REVENUE])
    assert name == "Revenue" and [s.text for s in answer.statements] == ["Revenue increased 13% because of higher prices."] and answer.dropped == 1


def test_a_passage_says_which_part_of_the_company_it_is_about():
    page = "".join(f"<p>{text}</p>" for text in (
        "Item 1. Financial Statements 3", "Item 6. Exhibits 90", "CONSOLIDATED RESULTS OF OPERATIONS", "Net income was $15.3 billion, up 6%.", "CORPORATE",
        "Quarterly results", "Net loss was $455 million, compared with a net income of $825 million a year before, and it came from lower rates and",
        "from sales of securities.", "Notes to Consolidated Financial Statements", "Accounting follows the rules."))
    found = [(p.place, p.lines[-1]) for p in documents._frozen(documents.parse_quarterly(page))]
    assert ("CONSOLIDATED RESULTS OF OPERATIONS", "Net income was $15.3 billion, up 6%.") in found
    assert any(place == "CORPORATE: Quarterly results" and line.endswith("lower rates and from sales of securities.") for place, line in found)
    assert found[-1][0] == "Notes to Consolidated Financial Statements"  # the segment does not go on into the notes
    lines = [Passage("CORPORATE: Quarterly results", ("Net loss was $455 million.",)), Passage("Item 2: RESULTS OF OPERATIONS", ("Net income was $15.3 billion.",))]
    fake = Fake(said(("Net loss was $455 million.", [1]), ("Corporate had a net loss of $455 million.", [1]), ("Net income was $15.3 billion.", [2])), yes(3))
    answer = harness._answer(harness.Run(fake), Document("q", "t", "", tuple(lines)), lines, "?")
    assert [s.text for s in answer.statements] == ["Corporate: Net loss was $455 million.", "Corporate had a net loss of $455 million.", "Net income was $15.3 billion."]


@pytest.mark.parametrize("text, lines, kept", [
    ("Revenue grew 7.3% over 9 years.", [1], None),  # a yearly rate told as the whole growth
    ("Revenue grew 7.3% a year over 9 years.", [1], "Revenue grew 7.3% a year over 9 years."),
    ("Equity is 8.2% of assets as stated in line [2], which is low per lines [1] and [2].", [2], "Equity is 8.2% of assets, which is low."),
    ("The margin was 48.8% in 2026 compared to 46.9% the year before.", [4], "The margin was 48.8% in 2026 compared to 46.9% the year before."),
    ("The margin was 48.8% in 2026 compared to 46.2% the year before.", [4], None),
    ("The margin was 46.9% in 2026.", [4], None)])
def test_rates_years_and_numbers_of_lines(text, lines, kept):
    source = [(line, "x") for line in ("Revenue +7.3% a year over 9 years.", "Equity to assets 8.2%.", "Figure | Sep 2024 | Sep 2025 | Sep 2026", "Margin | 46.2% | 46.9% | 48.8%")]
    found = harness.checked_by_code({"text": text, "lines": lines}, source)
    assert (found and found.text) == kept


def test_the_report_behind_a_page_of_sec_is_found(monkeypatch):
    rows = pd.DataFrame([{"form": "10-Q", "filed": "2026-08-01", "report_date": "2026-06-30", "url": "https://www.sec.gov/Archives/edgar/data/1/000000000126000002/q.htm"}])
    asked = []
    monkeypatch.setattr(sec_edgar, "get_cik", lambda ticker: "0000000001")
    monkeypatch.setattr(sec_edgar, "_registrant_filings", lambda cik, forms, wanted=0: rows)
    monkeypatch.setattr(sec_edgar, "parsed_document", lambda name, url, parser: asked.append((url, parser)) or parser(QUARTER))
    page = "https://www.sec.gov/Archives/edgar/data/1/000000000126000002/0000000001-26-000002-index.htm"
    assert documents.load_filing("abc", page).title == "ABC, quarterly report for 2026-06-30"
    assert asked == [(rows["url"][0], documents.parse_quarterly)]
    assert documents.load_filing("abc", page.replace("000002", "000009")) is None and documents.load_filing("abc", "") is None


# ---------------------------------------------------------------------------
# The journal
# ---------------------------------------------------------------------------
@pytest.fixture
def model(monkeypatch):
    """A local model that answers about revenue and proves it."""
    def answer(self, system, text, schema, max_tokens):
        kind = next(iter(schema["properties"]))
        return providers.Reply(said(("Revenue increased 13% because of higher prices.", [1])) if kind == "statements" else yes(1), 1, 1)

    document = Document("q", "AAPL, quarterly report", "https://sec.test/q", (Passage("Item 2", ("Revenue increased 13% driven by higher prices.",)),))
    monkeypatch.setattr(providers, "local_models", lambda: ["small"])
    monkeypatch.setattr(providers.Local, "ask", answer)
    monkeypatch.setattr(documents, "load_filing", lambda ticker, url: document)


def test_an_idea_gets_a_comment_that_stays_and_changes_nothing(reported, model):  # noqa: F811
    key = _add()
    before = journal.states(key)
    at = open_company("AAPL", "Journal")
    assert not [s for s in at.selectbox if s.label == "Model"]  # the model is not looked for before someone asks
    at.toggle(key=f"jc_{key}_open").set_value(True).run()
    at.button(key=f"jc_{key}_run").click().run()
    _clean(at)
    shown = " ".join(_texts(at))
    assert "Revenue increased 13% because of higher prices." in shown and "“Revenue increased 13% driven by higher prices.”" in shown
    assert "counted by code" in shown and "Not investment advice" in shown and "Revenue growth at least 5%" in shown
    pd.testing.assert_frame_equal(journal.states(key), before)
    at.toggle(key=f"jc_{key}_open").set_value(True).run()
    at.button(key=f"jc_{key}_run").click().run()
    assert len(panel.saved(key)) == 1  # one comment for each report
    at.button(key=f"jr_delete_{key}").click().run()
    assert panel.saved(key) == []


def test_ideas_without_a_report_or_with_price_conditions_say_why(monkeypatch):
    said_why = []
    monkeypatch.setattr(panel.st, "toggle", lambda *_, **__: True)
    monkeypatch.setattr(panel.st, "caption", said_why.append)
    idea = journal.Idea("i", "ABC", "ABC", "2026-01-01", 1.0, 1.0, "", None, None, "")
    panel._render_new(idea, states(("a", "2025-12-31", "Annual statements", "", "12%", "holding", "roe", None, "x")))
    panel._render_new(idea, states(("a", "2025-12-31", "10-K", "u", "12x", "holding", "pe", None, "x")))
    assert "filed with SEC yet" in said_why[0] and "about the price only" in said_why[1]


def test_a_damaged_comment_does_not_break_the_page(reported):  # noqa: F811
    key = _add()
    panel.user_store.save(panel.STORE, {key: [{"period": "2025-06-30", "report": "x", "parts": [["Revenue", {"statements": [{"bad": 1}]}]]}, "junk"]})
    at = open_company("AAPL", "Journal")
    _clean(at)
    assert any("can no longer be read" in t for t in _texts(at))


# ---------------------------------------------------------------------------
# Text of a report
# ---------------------------------------------------------------------------
@pytest.fixture
def report():
    years = pd.DataFrame({"Sep 2025": ["416.2"], "Sep 2026": ["478.8"]}, index=["Revenue"])
    facts = pd.DataFrame({"Line": ["Net income", "Goodwill"], "Amount": ["$132.2B", "No data"]})
    return Report("ABC", "company_dossier", draft="Our model gives $80.00 per share.\nFor: the rules found 2 of 3 reasons.\n", sections=[
        ReportSection("Ten years of finances", parts=[ReportSection("Ten years of results", ["USD billions."], table=years, table_index=True)]),
        ReportSection("Business", ["Sells phones."], metrics={"P/E": 20.0}, table=facts), ReportSection("Sources", ["SEC"])])


def test_a_report_becomes_lines_with_names_for_every_figure(report):
    found = {p.place: p.lines for p in report_text.as_document(report).passages}
    assert found == {"Findings": ("Our model gives $80.00 per share.",),
                     "Ten years of finances: Ten years of results": ("USD billions.", "Figure | Sep 2025 | Sep 2026", "Revenue | 416.2 | 478.8"),
                     "Business": ("Sells phones.", "P/E: 20.0x", "Net income. Amount: $132.2B", "Goodwill")}


def test_a_figure_of_another_year_or_from_nowhere_does_not_get_into_the_text(report):
    fake = Fake(said(("Additionally, our model gives $80.00 per share.", [1]), ("Our model gives $90.00 per share.", [1])), yes(1),
                said(("Revenue was 478.8 billion in 2025.", [3]), ("Revenue was 478.8 billion in 2026.", [3])), yes(1), said(), said())
    monkey = report_text.passages_for
    report_text.passages_for = lambda document, topic: [p for p in document.passages if p.place.endswith("Findings" if topic.name == "Value" else "results")]
    try:
        parts = report_text.write_text(fake, report)
    finally:
        report_text.passages_for = monkey
    text = report_text.as_paragraphs(parts, "m", "2027-01-02")
    assert text.splitlines() == ["AI draft by m, 2027-01-02, from the figures of this report.", "Value. Our model gives $80.00 per share.",
                                 "Business and results. Revenue was 478.8 billion in 2026."]
    assert "USD billions." in parts[1][1].statements[0].quote  # the unit belongs to the proof
    with pytest.raises(ValueError, match="left as it is"):
        report_text.write_text(Fake(*[said()] * 4), report)


def test_the_parts_named_for_a_paragraph_exist_in_the_dossier():
    titles = {name for _, builders in dossier.CHAPTERS for name, _ in builders}
    titles |= {"Findings", "Red flags today", "All checks by year", "The same by year", "Value", "Quality against the sector", "Risks and events"}
    assert {title for names in report_text.PARTS.values() for title in names} <= titles
    document = report_text.as_document(dossier.dossier(dossier.load("AAPL")))
    for topic in report_text.COMPANY:
        found = report_text.passages_for(document, topic)
        assert len(found) >= 4 and sum(len(p.text) for p in found) <= harness.MAX_CHARACTERS
    passport = report_text.as_document(dossier.passport_document(dossier.load("AAPL")))
    assert all(report_text.passages_for(passport, topic) for topic in report_text.COMPANY)


def test_a_group_of_companies_has_its_own_paragraphs():
    assert report_text.topics_of(Report("x", "sector")) is report_text.GROUP and report_text.topics_of(Report("x", "company")) is report_text.COMPANY


def test_the_builder_takes_the_draft_and_gives_the_old_text_back(monkeypatch):
    def answer(self, system, text, schema, max_tokens):
        kind = next(iter(schema["properties"]))
        line = next((i for i, row in enumerate(text.splitlines()) if row.startswith("[1] ")), 0)
        fact = text.splitlines()[line][4:] if kind == "statements" else ""
        return providers.Reply(said((fact, [1])) if kind == "statements" else yes(1), 1, 1)

    monkeypatch.setattr(providers, "local_models", lambda: ["small"])
    monkeypatch.setattr(providers.Local, "ask", answer)
    at = AppTest.from_file(MAIN, default_timeout=180)
    at.run()
    at.sidebar.radio(key=nav.NAV_KEY).set_value(nav.REPORTS).run()
    at.radio(key="reports_type").set_value("Passport").run()
    at.button(key="reports_passport_generate").click().run()
    prefix, field = "reports_passport", "reports_passport_c_conclusions"
    rules = at.text_area(key=field).value
    at.toggle(key=f"{prefix}_ai_open").set_value(True).run()
    at.button(key=f"{prefix}_ai_run").click().run()
    assert not at.exception and not at.error
    draft = at.text_area(key=field).value
    assert draft.startswith("AI draft by small") and len(draft.splitlines()) > 2 and draft != rules

    at.button(key=f"{prefix}_apply").click().run()
    outcome = at.session_state["reports_results"]["Passport"]
    assert "AI draft by small" in outcome["files"]["html"].decode() and "Not investment advice" in outcome["files"]["html"].decode()
    layout = report_builder.keep_own_text({"conclusions": "new rules"}, outcome)
    assert layout["conclusions"] == "new rules"  # old figures of a model do not get into a new report
    at.button(key=f"{prefix}_ai_back").click().run()
    assert not at.exception and at.text_area(key=field).value == rules and f"{prefix}_ai_back" not in [b.key for b in at.button]


def test_journal_panel_uses_the_comment():
    assert journal_panel.render_comment is panel.render_comment and GROWTH.metric in journal_comment.TOPIC_OF and MARGIN.metric in journal_comment.TOPIC_OF


def test_the_line_for_the_model_says_which_of_the_two_is_higher():
    section = ReportSection("Value", table=pd.DataFrame([["Our value against the price", "-51.6%", "+4.0%"], ["Price over a year", "-10.8%", "+1.0%"]],
                                                        columns=["Figure", "GOOGL", "MSFT"]))
    assert report_text._lines(section) == ["Our value against the price. GOOGL: -51.6%, price higher; MSFT: +4.0%, price lower",
                                           "Price over a year. GOOGL: -10.8%; MSFT: +1.0%"]


@pytest.mark.parametrize("text, line, kept", [
    ("Alphabet shows the largest discount.", "Our value against the price. GOOGL: -51.6%, price higher", False),
    ("The shares trade at a discount of 12%.", "The shares trade at a discount of 12% to peers.", True),
    ("The average P/E of the sector is 13.5.", "Middle P/E: 13.5, 17.6 in all sectors.", False),
    ("The middle P/E of the sector is 13.5.", "Middle P/E: 13.5, 17.6 in all sectors.", True),
])
def test_words_that_judge_a_price_have_to_stand_in_the_lines(text, line, kept):
    assert bool(harness.checked_by_code({"text": text, "lines": [1]}, [(line, "Value")])) is kept
