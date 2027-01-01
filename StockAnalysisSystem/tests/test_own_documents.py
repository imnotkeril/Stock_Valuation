"""Own opinions with links and PDFs, list of public letters (offline, SPEC AC57.3)."""

from datetime import date, timedelta

import pandas as pd
import pytest

from StockAnalysisSystem.src.pages.company_analysis.opinions import overview_panel
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import plain_text
from StockAnalysisSystem.src.utils import own_documents as own
from StockAnalysisSystem.src.utils import user_store
from StockAnalysisSystem.tests.app_driver import open_company, open_section

PDF = b"%PDF-1.7 test"
TODAY = date.today()


@pytest.fixture(autouse=True)
def folder(monkeypatch, tmp_path):
    monkeypatch.setattr(user_store, "USER_DIR", tmp_path)
    return tmp_path


def test_entry_with_pdf_is_saved_and_deleted_with_its_file(folder):
    entry = own.add("aapl", "  Some   Fund ", TODAY, 210.0, "https://example.com/a", "cheap", PDF, "..\\..\\evil<>.PDF")
    own.add("JPM", "Other", TODAY, 5)
    assert own.entries("AAPL") == [entry] and entry["author"] == "Some Fund" and entry["file_name"] == "evil__.pdf"
    stored = list((folder / "documents").iterdir())
    assert [p.name for p in stored] == [f"{entry['id']}.pdf"] and own.pdf_content(entry) == PDF
    own.delete(entry["id"])
    assert own.entries("AAPL") == [] and len(own.entries()) == 1 and not list((folder / "documents").iterdir())


@pytest.mark.parametrize("changes, words", [
    ({"author": " "}, "who"), ({"day": TODAY + timedelta(days=2)}, "future"), ({"target": -1}, "above zero"),
    ({"url": "javascript:alert(1)"}, "http"), ({"url": "https://a b.com"}, "http"), ({"url": "file:///c:/x"}, "http"),
    ({"pdf": b"MZ program"}, "not a PDF"), ({"target": None}, "Add a link")])
def test_what_is_wrong_is_named_and_nothing_is_stored(folder, changes, words):
    values = {"author": "Fund", "day": TODAY, "target": 10.0, **changes}
    with pytest.raises(ValueError, match=words):
        own.add("AAPL", **values)
    assert own.entries() == [] and not (folder / "documents").exists()


def test_large_file(monkeypatch):
    monkeypatch.setattr(own, "MAX_PDF_BYTES", 1024 ** 2)
    with pytest.raises(ValueError, match="larger than 1 MB"):
        own.check_pdf(PDF + b"0" * 1024 ** 2)


@pytest.mark.parametrize("name, safe", [("a/b/Report 2026.pdf", "Report 2026.pdf"), ("", "document.pdf"), ("..", "document.pdf"),
                                        ("Отчёт.pdf", "Отчёт.pdf"), ("x" * 200, "x" * 80 + ".pdf")])
def test_safe_name(name, safe):
    assert own.safe_name(name) == safe


def test_a_store_edited_by_hand_reaches_no_other_file(folder):
    (folder / "secret.pdf").write_bytes(PDF)
    assert own.pdf_content({"id": "../secret", "file": True}) is None and own.pdf_content({"id": "a" * 32, "file": True}) is None
    user_store.save(own.USER_FILE, {"entries": [{"id": "../secret", "ticker": "AAPL"}, "damaged", {}]})
    own.delete("../secret")
    assert (folder / "secret.pdf").exists() and own.entries() == []


def test_letters_are_links_only():
    letters = own.fund_letters()
    assert len(letters) >= 10 and all(r["url"].startswith("https://") and r["author"] and r["about"] for r in letters)


def test_only_fresh_targets_reach_the_picture():
    own.add("AAPL", "Fresh", TODAY, 200)
    own.add("AAPL", "Old", TODAY - timedelta(days=500), 300)
    own.add("AAPL", "Words", TODAY, notes="no target")
    mine = overview_panel.own_targets("AAPL")
    assert [m["author"] for m in mine] == ["Fresh"]
    figure = overview_panel.picture_figure(100, 90, None, pd.DataFrame(), None, mine)
    assert overview_panel.MINE in [t.name for t in figure.data]


def test_markdown_of_the_author_has_no_effect():
    assert plain_text("[x](http://a) *b* $1") == "\\[x\\](http\\://a) \\*b\\* \\$1"


def test_page_shows_adds_and_deletes():
    entry = own.add("AAPL", "Some Fund", TODAY, 210.0, "https://example.com/a", "cheap", PDF, "r.pdf")
    at = open_company("AAPL", "Opinions", "Letters and Documents")
    assert not at.exception, [e.value for e in at.exception]
    assert any("Some Fund" in m.value and "210.00" in m.value for m in at.markdown)

    form = "op_documents_form_AAPL_0"
    submit = next(b for b in at.button if b.label == "Save")
    submit.click().run()
    assert any("who" in e.value for e in at.error)
    at.text_input(key=f"{form}_who").set_value("Me")
    at.text_area(key=f"{form}_notes").set_value("my note")
    next(b for b in at.button if b.label == "Save").click().run()
    assert not at.exception and not at.error and {e["author"] for e in own.entries("AAPL")} == {"Me", "Some Fund"}
    assert at.text_input(key="op_documents_form_AAPL_1_who").value == ""

    at.button(key=f"op_documents_delete_{entry['id']}").click().run()
    assert len(own.entries("AAPL")) == 2, "it asks first"
    at.button(key=f"op_documents_yes_{entry['id']}").click().run()
    assert not at.exception and [e["author"] for e in own.entries("AAPL")] == ["Me"]
    open_section(at, "Opinions", "Overall Picture")
    assert not at.exception
