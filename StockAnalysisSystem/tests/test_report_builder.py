"""Report builder: sections, own text, look, templates (offline, SPEC F30)."""

import io
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src import navigation as nav
from StockAnalysisSystem.src.utils import report_layout, user_store
from StockAnalysisSystem.src.utils.export import DEFAULT_COLOR, Branding, Report, ReportSection

MAIN = str(Path(__file__).resolve().parents[1] / "src" / "main.py")


def _png(size=(40, 20), fmt="PNG"):
    out = io.BytesIO()
    Image.new("RGB", size, "#aa2200").save(out, format=fmt)
    return out.getvalue()


@pytest.fixture
def report():
    return Report("Test report", sections=[
        ReportSection("Valuation Summary", metrics={"Current Price": 100.0, "Fair Value (weighted)": 80.0,
                                                    "Recommendation": "Sell"}),
        ReportSection("Risk", text=["Low."]),
        ReportSection("Data", table=pd.DataFrame({"a": [1, 2]}))])


def test_sections_order_comments_and_conclusions(report):
    changed = report_layout.customise(report, ["Data", "Risk", "Gone", "Data"], "One.\n\n Two. ", {"Risk": " my\nnote "})
    assert [s.title for s in changed.sections] == ["Conclusions", "Data", "Risk"]
    assert changed.sections[0].text == ["One.", "Two."] and changed.section("Risk").text == ["Low.", "Comment: my note"]
    assert report.section("Risk").text == ["Low."] and len(report.sections) == 3  # the original stays
    assert changed.disclaimer == report.disclaimer
    assert [s.title for s in report_layout.customise(report).sections] == [s.title for s in report.sections]


def test_draft_conclusions(report):
    draft = report_layout.draft_conclusions(report)
    assert "$80.00 per share, 20% below the price of $100.00" in draft and "Sell" in draft
    assert report_layout.draft_conclusions(Report("Empty")) == ""


def test_contents_and_look_in_html_and_pdf(report):
    look = Branding(author="Example & Co", color="#aa2200", logo=_png())
    changed = report_layout.customise(report, contents=True, branding=look, conclusions="Fine.")
    html = changed.to_html().decode()
    assert "<a href='#s1'>Conclusions</a>" in html and "id='s4'" in html and "#aa2200" in html
    assert "alt='Logo'" in html and "Example &amp; Co" in html
    pdf = changed.to_pdf()
    assert pdf.startswith(b"%PDF") and b"/Outlines" in pdf and pdf.count(b"/Subtype /Image") >= 1
    assert b"/Outlines" in report.to_pdf() and len(report.to_pdf()) < len(pdf)


def test_cyrillic_text_survives_in_the_pdf(report):
    pdf = report_layout.customise(report, conclusions="Вывод: акция дорогая.").to_pdf()
    assert b"DejaVu" in pdf and b"DejaVu" not in report.to_pdf()


def test_logo_checks():
    assert report_layout.check_logo(_png(fmt="JPEG")).startswith(b"\x89PNG")
    with Image.open(io.BytesIO(report_layout.check_logo(_png((3000, 1000))))) as image:
        assert max(image.size) == 800
    for bad in (b"text", _png(fmt="BMP"), b"0" * (report_layout.MAX_LOGO_BYTES + 1)):
        with pytest.raises(ValueError):
            report_layout.check_logo(bad)


def test_branding_round_trip_and_damaged_file():
    assert report_layout.load_branding() == Branding()
    report_layout.save_branding(Branding("Me", "#112233", _png()))
    loaded = report_layout.load_branding()
    assert (loaded.author, loaded.color) == ("Me", "#112233") and loaded.logo.startswith(b"\x89PNG")
    with pytest.raises(ValueError):
        report_layout.save_branding(Branding(color="red"))
    user_store.save(report_layout.BRANDING_FILE, {"color": "url(x)", "logo": "%%", "author": None})
    assert report_layout.load_branding() == Branding(color=DEFAULT_COLOR)


def test_templates_per_report_type():
    report_layout.save_template("Company", " Short  one ", ["B", "A"], False)
    assert report_layout.templates("Company") == {"Short one": {"sections": ["B", "A"], "contents": False}}
    assert report_layout.templates("Sector") == {}
    for name, sections in (("", ["A"]), ("x", [])):
        with pytest.raises(ValueError):
            report_layout.save_template("Company", name, sections, True)
    report_layout.delete_template("Company", "Short one")
    assert report_layout.templates("Company") == {}


def test_page_customises_and_reuses_a_template():
    at = AppTest.from_file(MAIN, default_timeout=180)
    at.run()
    at.sidebar.radio(key=nav.NAV_KEY).set_value(nav.REPORTS).run()
    at.button(key="reports_company_generate").click().run()
    assert not at.exception
    prefix = "reports_company"
    assert "fair value" in at.text_area(key=f"{prefix}_c_conclusions").value

    at.multiselect(key=f"{prefix}_c_sections").set_value(["Financial Risk", "Key Metrics"])
    at.text_area(key=f"{prefix}_c_conclusions").set_value("My own words")
    at.run()
    at.text_input(key=f"{prefix}_c_comment_Key Metrics").set_value("Check this")
    at.button(key=f"{prefix}_apply").click().run()
    outcome = at.session_state["reports_results"]["Company"]
    assert [s.title for s in outcome["report"].sections] == ["Conclusions", "Financial Risk", "Key Metrics"]
    html = outcome["files"]["html"].decode()
    assert "My own words" in html and "Comment: Check this" in html

    at.text_input(key=f"{prefix}_c_template_name").set_value("Short")
    at.button(key=f"{prefix}_c_template_save").click().run()
    assert at.selectbox(key=f"{prefix}_c_template").value == "Short"
    at.button(key=f"{prefix}_generate").click().run()
    assert not at.exception
    outcome = at.session_state["reports_results"]["Company"]
    assert [s.title for s in outcome["report"].sections] == ["Conclusions", "Financial Risk", "Key Metrics"]
    assert outcome["layout"]["conclusions"] == "My own words"  # same company: the user's text stays
    at.selectbox(key=f"{prefix}_c_template").set_value("All sections").run()
    assert len(at.multiselect(key=f"{prefix}_c_sections").value) > 4
