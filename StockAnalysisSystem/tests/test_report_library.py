"""Library of saved reports (SPEC F47): same bytes back, damaged entries, delete, and the page."""

import json

from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src.utils import report_library as library

FILES = {"pdf": b"%PDF-1", "csv": b"a,b"}
NAMES = {"pdf": "AAPL_report.pdf", "csv": "AAPL_report.csv"}


def test_saved_report_returns_the_same_bytes_newest_first():
    assert library.saved_reports() == []
    first = library.save("Company", "Apple / 2026: report?", FILES, NAMES)
    second = library.save("Sector", "Энергетика", {"csv": b"x"}, NAMES)
    assert library.saved_reports() == [second, first]
    assert {fmt: first.read(fmt) for fmt in first.files} == FILES


def test_damaged_entries_are_skipped_and_cannot_reach_other_folders():
    good = library.save("Company", "Good", FILES, NAMES)
    broken = library.library_dir() / "broken"
    broken.mkdir()
    (broken / library.META).write_text("{", encoding="utf-8")
    outside = library.library_dir() / "secret.txt"
    outside.write_text("keep", encoding="utf-8")
    meta = json.loads((good.folder / library.META).read_text(encoding="utf-8"))
    meta["files"]["json"] = "../secret.txt"
    (good.folder / library.META).write_text(json.dumps(meta), encoding="utf-8")
    (found,) = library.saved_reports()
    assert sorted(found.files) == ["csv", "pdf"]
    library.delete(found)
    assert outside.exists() and not good.folder.exists()


def test_delete_keeps_a_folder_with_other_files():
    item = library.save("Company", "Notes inside", FILES, NAMES)
    (item.folder / "my notes.txt").write_text("mine", encoding="utf-8")
    library.delete(item)
    assert [p.name for p in item.folder.iterdir()] == ["my notes.txt"]
    assert library.saved_reports() == []


def _page():
    from StockAnalysisSystem.src.pages.reports import run_reports_page
    run_reports_page()


def test_page_lists_and_deletes_a_saved_report():
    library.save("Company", "Apple report", FILES, NAMES)
    app = AppTest.from_function(_page, default_timeout=60).run()
    assert not app.exception
    assert app.selectbox(key="reports_library_pick").options[0].endswith("Apple report")
    app.button(key="reports_library_delete").click().run()
    assert not app.exception and library.saved_reports() == []
    assert not [box for box in app.selectbox if box.key == "reports_library_pick"]


def test_page_saves_a_generated_report():
    app = AppTest.from_function(_page, default_timeout=120).run()
    app.radio(key="reports_type").set_value("Company").run()
    app.button(key="reports_company_generate").click().run()
    app.button(key="reports_company_save").click().run()
    assert not app.exception and not app.error
    (saved,) = library.saved_reports()
    assert saved.report_type == "Company" and saved.read("pdf").startswith(b"%PDF")
