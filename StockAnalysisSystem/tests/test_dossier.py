"""Dossier and passport as documents (SPEC AC70.1, AC70.2), offline."""

import io
import re
from datetime import date

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src.models import capital_allocation as ca
from StockAnalysisSystem.src.pages import dossier, report_builder, reports
from StockAnalysisSystem.src.pages.company_analysis import financials
from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.src.utils import filing_facts as ff
from StockAnalysisSystem.src.utils import journal, report_facts, report_layout, sec_edgar, sector_inputs
from StockAnalysisSystem.src.utils.export import ChartSpec, Report, ReportSection, to_pdf_bytes
from StockAnalysisSystem.tests.app_driver import open_company, open_section
from StockAnalysisSystem.tests.test_market_screener import snapshot  # noqa: F401 - fixture

CHAPTERS = ["The company on one page", "Business", "Industry and place in it", "Ten years of finances", "Where management puts the money", "Valuation",
            "Who thinks what", "Risks and red flags", "What would break the idea, and next events", "Sources"]


@pytest.fixture
def rated(snapshot):  # noqa: F811
    """AAPL takes the place of one company of the synthetic market."""
    snapshot = snapshot.rename(index={"T0": "AAPL"})
    snapshot.index.name = "symbol"
    UniverseStore().save_snapshot("2026-12-22", snapshot.reset_index().to_dict("records"))


def parts(report):
    return {block.title: block for block, level in report.blocks() if level == 2}


def finished(report):
    """The document as the page delivers it."""
    return report_builder.arranged(report, report_builder.first_layout("Dossier", report))


# ---------------------------------------------------------------------------
# Order, sources, disclaimer
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ticker", ["AAPL", "JPM", "XOM"])
def test_chapters_sources_and_files(ticker):
    report = finished(dossier.dossier(dossier.load(ticker)))
    assert [s.title for s in report.sections] == CHAPTERS
    for block, _ in report.blocks():
        if (block.table is not None or block.image) and block.title != "All tables and charts":
            assert block.source and re.search(r"20\d\d", block.source), f"{block.title} has no source with a date"
        assert not any("could not be built" in text for text in block.text), block.title
        text = " ".join([*block.text, block.image_caption])
        assert "**" not in text and "\\$" not in text and "-badge[" not in text and "<" not in text, block.title
    listed = "; ".join(parts(report)["All tables and charts"].table["Table or chart"])
    assert all(title in listed for title, block in parts(report).items() if block.source)
    for fmt in ("pdf", "html", "pptx"):
        assert len(report.render(fmt)) > 20_000
    html = report.render("html").decode()
    assert "Not investment advice" in html and "Source: " in html


def test_a_chapter_can_be_left_out_and_moved():
    report = dossier.dossier(dossier.load("AAPL"))
    short = report_layout.customise(report, ["Valuation", "The company on one page", "Sources"], "My words")
    assert [s.title for s in short.sections] == ["Valuation", "The company on one page", "Sources"]
    assert short.sections[1].text[0] == "My words" and len(report.sections[0].text) == 0
    listed = "; ".join(parts(short)["All tables and charts"].table["Table or chart"])
    assert "All methods" in listed and "Margins" not in listed  # only what is in the document
    without = report_layout.customise(report, ["Valuation"], "My words")
    assert [s.title for s in without.sections] == ["Conclusions", "Valuation"]


# ---------------------------------------------------------------------------
# The same figures as on the page
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ticker", ["AAPL", "JPM", "XOM"])
def test_figures_equal_those_of_the_page(ticker):
    found = parts(dossier.dossier(dossier.load(ticker)))
    main = found["Main figures"].table.set_index("Figure")["Today"]
    at = open_company(ticker, "Valuation", "Summary")
    shown = {m.label: m.value for m in at.metric}
    assert main["Our value"] == shown["Weighted fair value"] and main["Price"] == shown["Current price"]
    open_section(at, "Opinions", "Overall Picture")
    target = {m.label: m.value for m in at.metric}["Middle broker target"]
    assert main["Middle broker target"].startswith(target if target != "N/A" else "No data")
    methods = found["All methods"].table
    weights = methods["Weight"].str.rstrip("%").replace("-", "0").astype(float)
    assert weights.sum() == pytest.approx(100, abs=2)


def test_rating_and_passport_lines(rated):
    company = dossier.load("AAPL")
    table = parts(dossier.dossier(company))["Our rating"].table
    assert set(table.columns) == {"Part", "Metric", "Value", "In the sector", "In the market"} and len(table) > 10
    report = dossier.passport_document(company)
    assert [s.title for s in report.sections] == ["Value", "Quality against the sector", "Risks and events"]
    lines = pd.concat(s.table for s in report.sections).set_index("Field")["What the figures say"]
    assert lines["Fair value"].startswith(f"${company.fair:,.2f}")
    assert lines["Rating"].startswith(f"{company.blocks['rating'].data['rating']:.0f} of 100")
    assert "My idea" not in lines.index  # nothing written: no hint for the user in a document


# ---------------------------------------------------------------------------
# Conclusions
# ---------------------------------------------------------------------------
def test_conclusions_by_rules(rated):
    company = dossier.load("AAPL")
    text = dossier.conclusions(company)
    good, bad = dossier.reasons(company)
    assert 0 < len(good) <= 3 and 0 < len(bad) <= 3
    assert text.startswith(f"Our model gives ${company.fair:,.2f} per share")
    assert all(f"For {n}. {line}" in text for n, line in enumerate(good, 1)) and all(f"Against {n}. {line}" in text for n, line in enumerate(bad, 1))
    assert "What the price needs." in text and "What the price needs." not in dossier.conclusions(company, short=True)
    layout = report_builder.first_layout("Dossier", dossier.dossier(company))
    assert layout["conclusions"] == text


def test_a_company_without_reasons_says_so(monkeypatch):
    monkeypatch.setattr(dossier, "reasons", lambda company: ([], ["One thing."]))
    text = dossier.conclusions(dossier.load("AAPL"))
    assert "For: the rules found nothing." in text and "Against: the rules found 1 of 3 reasons." in text


# ---------------------------------------------------------------------------
# Failures and special data
# ---------------------------------------------------------------------------
def test_a_part_that_fails_does_not_stop_the_document(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("source is down")

    monkeypatch.setattr(dossier.brokers_panel, "targets_table", broken)
    monkeypatch.setattr(dossier.sensitivity_panel, "_run", broken)
    found = parts(dossier.dossier(dossier.load("AAPL")))
    for title in ("Broker targets", "Sensitivity"):
        assert found[title].text == ["No data: this part could not be built."] and found[title].table is None


def test_unknown_company():
    with pytest.raises(LookupError):
        dossier.load("NOPE1")


def test_own_scenarios_words_and_typed_figures():
    company = dossier.load("AAPL")
    journal.save_advantages("AAPL", "People stay with the brand")
    scheme = dossier.sector_metrics_panel.sm.scheme_of(company.info.get("sector"), company.info.get("industry"))
    sector_inputs.add("AAPL", scheme, sector_inputs.FIELDS[scheme][0].key, 12.0, date(2026, 9, 30), "Annual report, page 20")
    found = parts(dossier.dossier(company))
    assert "People stay with the brand" in found["Advantages in the author's words"].text
    typed = found["Figures typed in by hand"]
    assert sector_inputs.MARK in typed.table["Value"][0] and "page 20" in typed.table.iloc[0].to_string()


def test_segments_come_with_the_link_of_the_filing(monkeypatch):
    rows = [{"axis": "Product or service", "member": name, "start": f"{year - 1}-10-01", "end": f"{year}-09-30", "item": "Revenue", "value": value * year}
            for year in (2023, 2024) for name, value in (("Phones", 1e8), ("Services", 4e7))]
    history = pd.DataFrame({pd.Timestamp("2023-09-30"): {"Phones": 2e11, "Services": 8e10}, pd.Timestamp("2024-09-30"): {"Phones": 2.2e11, "Services": 9e10}})
    monkeypatch.setattr(ff, "segment_history", lambda *args: (history, history.sum()))
    monkeypatch.setattr(dossier.filing_panel, "segments_if_loaded", lambda ticker: {"url": "https://www.sec.gov/x.htm", "segments": rows, "previous_segments": []})
    found = parts(dossier.dossier(dossier.load("AAPL")))
    assert found["Products"].link == "https://www.sec.gov/x.htm" and found["Products"].chart.kind == "bars"
    assert list(found["Products"].table["Product or service"]) == ["Phones", "Services"]
    assert found["Products"].table["Of revenue"][0] == "71.0%"


def test_earnings_per_share_are_on_todays_shares(monkeypatch):
    """A split between two annual reports must not look like a fall of the profit per share."""
    ends = pd.to_datetime(["2019-12-31", "2020-12-31", "2021-12-31"])
    rows = [{"val": v, "form": "10-K", "fp": "FY", "start": f"{end.year}-01-01", "end": f"{end:%Y-%m-%d}", "filed": f"{end.year + 1}-02-01", "accn": str(end.year)}
            for end, v in zip(ends, (8.0, 2.2, 2.42))]
    facts = [{"cik": 1, "facts": {"us-gaap": {"EarningsPerShareDiluted": {"units": {"USD/shares": rows}}}}}]
    monkeypatch.setattr(report_facts, "get_facts", lambda ticker: facts)
    monkeypatch.setattr(sec_edgar, "get_annual_history", lambda ticker: pd.DataFrame([[8.0, 2.2, 2.42]], index=["Diluted EPS"], columns=ends))
    monkeypatch.setattr(financials.DataLoader, "get_company_extras", lambda self, ticker: {"splits": [["2020-08-31", 4.0]]})
    history = financials.annual_history("AAPL")
    assert history.loc["Diluted EPS"].tolist() == pytest.approx([2.0, 2.2, 2.42])
    (growth,) = sec_edgar.history_summary(history)
    assert growth["years"] == 2 and growth["cagr"] == pytest.approx(0.1, abs=0.001)
    assert ca.per_share_today(ca.AnnualFacts(facts), ("EarningsPerShareDiluted",), pd.Timestamp("2015-12-31"), pd.Series(dtype=float)) is None


@pytest.mark.parametrize("text, plain", [
    ("**Far** above \\$191.15 :red-badge[serious] <span class='x'>now</span>", "Far above $191.15 serious now"),
    ("[the report](https://www.sec.gov/a) :material/check: 5 < 6", "the report 5 < 6"), (":green[**up**] 3\\~4", "up 3~4")])
def test_clean(text, plain):
    assert dossier.clean(text) == plain


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------
def _nested():
    bars = pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, None]}, index=["2024", "2025"])
    section = ReportSection("Chapter", parts=[
        ReportSection("Bars", source="a filing, 2026", link="https://www.sec.gov/a", table=pd.DataFrame({"Name": ["x"], "Page": ["https://www.sec.gov/b"]})),
        ReportSection("Rows", source="a filing, 2026"), ReportSection("Ruler", source="a filing, 2026")])
    section.parts[0].set_chart(ChartSpec("bars", bars, "Bars", stacked=True, lines=("B",), marks={"Price": 2.0}))
    section.parts[1].set_chart(ChartSpec("rows", {"One": 1.0, "Two": -2.0}, "Rows", prefix="$"))
    section.parts[2].set_chart(ChartSpec("ruler", [{"row": "Ours", "low": 1, "high": 3, "points": {"Value": 2}}], "Ruler", marks={"Price": 2.5}))
    return Report("Test", sections=[section])


def test_parts_are_in_every_format():
    from pptx import Presentation

    report = _nested()
    assert all(part.image and part.image.startswith(b"\x89PNG") for part in report.sections[0].parts)
    html = report.render("html").decode()
    assert "<h3>Bars</h3>" in html and "<a href='https://www.sec.gov/a'>a filing, 2026</a>" in html and "<a href='https://www.sec.gov/b'>" in html
    assert b"https://www.sec.gov/a" in to_pdf_bytes(report)
    slides = Presentation(io.BytesIO(report.render("pptx"))).slides
    text = "\n".join(shape.text_frame.text for slide in slides for shape in slide.shapes if shape.has_text_frame)
    assert "Chapter" in text and "Ruler" in text and "a filing, 2026" in text
    assert report.to_dict()["sections"][0]["parts"][0]["source"] == "a filing, 2026"


def test_long_tables_of_sentences_go_on_over_slides():
    from pptx import Presentation

    table = pd.DataFrame({"Table": [f"Row {n}" for n in range(15)], "Source": ["A long sentence about the source of this table and its date"] * 15})
    slides = Presentation(io.BytesIO(Report("Test", sections=[ReportSection("Sources", table=table)]).render("pptx"))).slides
    cells = [row.cells[0].text for slide in slides for shape in slide.shapes if shape.has_table for row in shape.table.rows]
    assert [c for c in cells if c != "Table"] == list(table["Table"]) and len(slides) == 4


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------
def _page():
    from StockAnalysisSystem.src.pages.reports import run_reports_page

    run_reports_page()


@pytest.mark.parametrize("kind", ["Dossier", "Passport"])
def test_page(kind):
    at = AppTest.from_function(_page, default_timeout=180).run()
    at.radio(key="reports_type").set_value(kind).run()
    at.button(key=f"reports_{kind.lower()}_generate").click().run()
    assert not at.exception and not at.error
    outcome = at.session_state[reports.RESULTS_KEY][kind]
    assert set(outcome["files"]) >= {"pdf", "pptx", "html"}
    assert at.text_area(key=f"reports_{kind.lower()}_c_conclusions").value.startswith("Our model gives $")
    assert any("Source: " in c.value.replace("\\:", ":") for c in at.caption)
