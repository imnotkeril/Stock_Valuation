"""Note after a report, comparison and sector as documents (SPEC AC70.1, AC70.2), offline."""

import re

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src.industry import sector_metrics as sm
from StockAnalysisSystem.src.models import report_review as review
from StockAnalysisSystem.src.pages import report_builder, reports
from StockAnalysisSystem.src.pages import report_templates as rt
from StockAnalysisSystem.src.pages.company_analysis import after_report_panel as after
from StockAnalysisSystem.src.pages.comparison import peer_passports as pp
from StockAnalysisSystem.src.pages.comparison import sector_guide as sg
from StockAnalysisSystem.src.utils import journal
from StockAnalysisSystem.src.utils.export import ChartSpec, Report, ReportSection, _column_widths, to_pdf_bytes
from StockAnalysisSystem.tests.test_after_report import reported  # noqa: F401 - fixture
from StockAnalysisSystem.tests.test_journal_page import GROWTH
from StockAnalysisSystem.tests.test_sector_guide import banks, sector  # noqa: F401 - fixture
from StockAnalysisSystem.tests.test_thesis import figures


def parts(report):
    return {block.title: block for block, level in report.blocks() if level == 2}


def finished(kind, report):
    """The document as the page delivers it."""
    return report_builder.arranged(report, report_builder.first_layout(kind, report))


def pages(report):
    return len(re.findall(rb"/Type /Page\b", report.render("pdf")))


def check(report):
    """Sources with dates, plain text, a disclaimer and three formats."""
    for block, _ in report.blocks():
        if (block.table is not None or block.image) and block.title != "All tables and charts":
            assert block.source and re.search(r"20\d\d", block.source), f"{block.title} has no source with a date"
        assert not any("could not be built" in text for text in block.text), block.title
        text = " ".join([*block.text, block.image_caption])
        assert "**" not in text and "\\$" not in text and "<" not in text, block.title
    for fmt in ("pdf", "html", "pptx"):
        assert len(report.render(fmt)) > 20_000
    assert "Not investment advice" in report.render("html").decode()


def year(start=100.0, step=0.1, days=366):
    index = pd.bdate_range(end="2026-12-22", periods=int(days * 5 / 7))
    return pd.DataFrame({"Close": start + step * np.arange(len(index))}, index=index)


# ---------------------------------------------------------------------------
# Note
# ---------------------------------------------------------------------------
def test_note_has_the_figures_of_the_page(reported):  # noqa: F811
    journal.add("AAPL", "Apple Inc.", "Grows", [GROWTH], figures(until="2025-06-30", start=2018), 100.0, 120.0)
    note = rt.load_note("AAPL")
    report = finished("Note", rt.note_document(note))
    check(report)
    assert [s.title for s in report.sections] == [title for title, _ in rt.NOTE]
    found = parts(report)
    lines = review.results(note.page.figures, note.page.report)["quarter"]
    pd.testing.assert_frame_equal(found["The quarter to Sep 30, 2025"].table, after.results_table(lines))
    assert list(found["What changed more than usual"].table["Figure"]) == [d.metric.name for d in review.deviations(note.page.figures, note.page.report)]
    assert found["Documents filed since the report before"].table["Event"].tolist() == ["Changed the auditor"]
    assert found["Idea of " + rt.day_text(journal.ideas("AAPL")[0].created)].text == ["No data: the idea was written after this report."]
    assert "New risks in the annual report" not in found  # a quarterly report has none
    assert 2 <= pages(report) <= 4


def test_note_lists_the_checked_conditions_of_an_idea(reported, monkeypatch):  # noqa: F811
    journal.add("AAPL", "Apple Inc.", "Grows", [GROWTH], figures(until="2025-06-30", start=2018), 100.0, 120.0)
    monkeypatch.setattr(review, "idea_states", lambda *_: pd.DataFrame([{"text": "Revenue grows", "state": "holds", "figure": "5%"}]))
    table = rt.note_document(rt.load_note("AAPL")).sections[-1].parts[0].table
    assert table.iloc[0].tolist() == ["Revenue grows", "holds", "5%"]


def test_note_conclusions_follow_the_report(reported):  # noqa: F811
    note = rt.load_note("AAPL")
    first = review.results(note.page.figures, note.page.report)["quarter"][0]
    lines = rt.note_conclusions(note).split("\n")
    assert lines[0].startswith(f"Revenue of the quarter: {after.fmt_money(first.now)}")
    assert any(line.startswith("Red flags that appeared or got worse: ") for line in lines)
    assert rt.note_conclusions(rt.load_note("AAPL", 3)) != rt.note_conclusions(note)


def test_note_without_filings_says_why():
    report = finished("Note", rt.note_document(rt.load_note("MSFT")))
    text = " ".join(t for block, _ in report.blocks() for t in block.text)
    for reason in ("a norm needs the quarterly reports", "no results release", "the list of documents filed between", "stored no value"):
        assert reason in text, reason
    assert "could not be built" not in text


def test_note_of_an_unknown_company_or_report():
    with pytest.raises(LookupError):
        rt.load_note("NOPE")
    with pytest.raises(LookupError, match="Only"):
        rt.load_note("MSFT", 7)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
def test_comparison_has_the_rows_of_the_passports():
    found = rt.load_peers(["AAPL", "JPM", "XOM", "AAPL"])
    report = finished("Comparison", rt.comparison_document(found))
    check(report)
    assert [s.title for s in report.sections] == [*(title for title, _ in rt.COMPARISON), "Sources"]
    table = parts(report)["Value"].table
    assert list(table.columns) == ["Figure", "AAPL", "JPM", "XOM", rt.BEST]
    for row in pp.value_rows(found.blocks):
        assert table.set_index("Figure").loc[row.name, ["AAPL", "JPM", "XOM"]].tolist() == list(row.texts)
    assert "different sectors" in parts(report)["Metrics of the sector"].text[0]
    assert "The rows are not equally important." in report.sections[0].text[-1]
    assert 4 <= pages(report) <= 8


def test_best_is_named_only_where_one_end_is_better():
    rows = [pp.Row("A", ["1", "2"], [1.0, 2.0]), pp.Row("B", ["1", "2"]), pp.Row("C", ["2", "2"], [2.0, 2.0])]
    table = rt.compared(rows, ["X", "Y"])
    best, _ = pp.best_and_worst(rows[0])
    assert table[rt.BEST].tolist() == [["X", "Y"][best[0]], "", ""]


def test_comparison_needs_two_companies_and_names_the_missing_one():
    with pytest.raises(LookupError, match="NOPE"):
        rt.load_peers(["AAPL", "NOPE"])
    report = rt.comparison_document(rt.load_peers(["AAPL", "JPM", "NOPE"]))
    assert report.metadata["missing"] == ["NOPE"]


def test_a_part_that_fails_leaves_the_others(monkeypatch):
    monkeypatch.setattr(pp, "histories", lambda *_: 1 / 0)
    report = rt.comparison_document(rt.load_peers(["AAPL", "JPM"]))
    assert any("could not be built" in text for text in parts(report)["History"].text)
    assert parts(report)["Value"].table is not None and parts(report)["Price over a year"].image


# ---------------------------------------------------------------------------
# Sector
# ---------------------------------------------------------------------------
@pytest.fixture
def scored(monkeypatch, sector):  # noqa: F811
    table = banks()
    cards = pd.DataFrame({"name": table["name"], "market_cap": table["market_cap"], "rating": range(50, 70), "pe": [10.0 + i for i in range(20)],
                          "revenue_growth_3y": 0.05, "roe": 0.1, "return_1y": 0.2, "volatility_1y": 0.3, "fcf_yield": None}, index=table.index)
    monkeypatch.setattr(rt, "load_scorecard", lambda: cards)
    return cards


@pytest.mark.parametrize("scheme", sm.SCHEMES)
def test_every_sector_becomes_a_document(scored, scheme):
    report = finished("Sector", rt.sector_document(rt.load_sector(scheme, lambda t: year(step=0.2 if t == "SPY" else 0.1))))
    check(report)
    assert [s.title for s in report.sections] == [*(title for title, _ in rt.SECTOR), "Sources"]
    assert 6 <= pages(report) <= 12


def test_sector_has_the_figures_of_the_guide(scored):
    found = rt.load_sector(sm.BANKS, lambda t: year())
    report = finished("Sector", rt.sector_document(found))
    shown = parts(report)
    pd.testing.assert_frame_equal(shown["Metrics of the sector"].table, sg.metrics_table(sm.BANKS, found.table))
    metric = next(m for m in found.metrics if m.better is not None)
    first, last = sg.ranking(found.table, metric, found.smallest)
    table = shown[metric.name].table
    assert table.iloc[0, 0] == f"{found.table['name'][first.index[0]]} ({first.index[0]})" and table.iloc[0, 3] == metric.text(last.iloc[0])
    assert shown["Highest rating in the sector"].table["Rating"].iloc[0] == "68"  # the best of those above one billion
    assert "3" in shown["How often it happened"].table.iloc[0].tolist()


def test_own_values_are_counted_only_on_request(scored, monkeypatch):
    read = []
    monkeypatch.setattr(pp, "load_bundle", lambda t: read.append(t) or {"financial_data": {}, "info": {}})
    monkeypatch.setattr(rt, "base_valuation", lambda *_: {"value_per_share": 12.0, "current_price": 10.0})
    plain = rt.load_sector(sm.BANKS, lambda t: year(), 5)
    assert not read and "Our value" not in parts(rt.sector_document(plain))["The 5 largest companies"].table
    table = parts(rt.sector_document(rt.load_sector(sm.BANKS, lambda t: year(), 5, value=True)))["The 5 largest companies"].table
    assert len(read) == 5 and table["Our value"].tolist() == ["$12.00"] * 5


def test_sector_without_the_universe(monkeypatch):
    monkeypatch.setattr(sg, "sector_data", lambda scheme: (pd.DataFrame(), "", 0, {}))
    with pytest.raises(LookupError, match="Market Screener"):
        rt.load_sector("Energy", lambda t: year())


def test_a_sector_without_prices_of_its_fund(scored):
    shown = parts(rt.sector_document(rt.load_sector("Energy", lambda t: pd.DataFrame())))
    assert shown["The fund of the sector against the market"].text[0].startswith("No data")


def test_year_of_a_history_that_is_a_few_days_short():
    assert rt._year(year(days=363))["return_1y"] == pytest.approx(rt.price_performance(year(days=363))["return_total"])
    assert rt._year(year(days=200))["return_1y"] is None and rt._year(pd.DataFrame())["return_1y"] is None


# ---------------------------------------------------------------------------
# Charts and tables
# ---------------------------------------------------------------------------
def test_points_leave_out_what_lies_outside():
    data = {"points": pd.DataFrame({"x": [0.1, 0.2, 9.0], "y": [1.0, 2.0, 3.0], "label": ["A", "", "C"], "name": ["a", "b", "c"]}), "names": ("X", "Y"),
            "percent": (True, False), "middle": (0.2, 2.0), "ranges": [(0.0, 0.5), (0.0, 4.0)]}
    spec = ChartSpec("points", data, "Two")
    assert spec.png()[:4] == b"\x89PNG"
    assert [list(trace.customdata) for trace in spec.figure().data] == [["b"], ["a"]]
    empty = ChartSpec("points", {**data, "ranges": [(50, 60), (50, 60)]}, "None")
    assert empty.png() is None


def test_columns_keep_words_whole_and_fill_the_page():
    widths = _column_widths([["Metric", "Why it matters", "Companies"], ["Margin", "A long sentence about what is left of each sale", "358"]], len, 180)
    assert sum(widths) == pytest.approx(180) and widths[1] == max(widths) and widths[2] > len("Companies")


def test_a_heading_goes_to_the_next_page_with_its_chart():
    chart = ChartSpec("bars", pd.DataFrame({"A": [1.0, 2.0]}, index=["x", "y"]), "Bars")
    filler = [ReportSection(f"Text {i}", text=["Words."] * 9) for i in range(3)]
    last = ReportSection("Chart")
    last.set_chart(chart, "")
    pdf = to_pdf_bytes(Report("T", "custom", "", [*filler, last]))
    assert len(re.findall(rb"/Type /Page\b", pdf)) == 2


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------
def _page():
    from StockAnalysisSystem.src.pages.reports import run_reports_page

    run_reports_page()


@pytest.mark.parametrize("kind", ["Note", "Comparison", "Sector"])
def test_page(kind, scored):
    at = AppTest.from_function(_page, default_timeout=180).run()
    at.radio(key="reports_type").set_value(kind).run()
    at.button(key=f"reports_{kind.lower()}_generate").click().run()
    assert not at.exception and not at.error and not at.warning
    outcome = at.session_state[reports.RESULTS_KEY][kind]
    assert set(outcome["files"]) >= {"pdf", "pptx", "html"}
    assert at.toggle(key=f"reports_{kind.lower()}_c_contents").value is (kind != "Note")
    assert at.text_area(key=f"reports_{kind.lower()}_c_conclusions").value
