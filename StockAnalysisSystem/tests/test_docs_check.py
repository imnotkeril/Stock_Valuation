"""The documentation gate runs with the suite, and it notices a gap in the site."""

import shutil

import pytest

from StockAnalysisSystem.tools import docs_check


def test_documentation_is_complete(capsys):
    assert docs_check.main() == 0, capsys.readouterr().out


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A copy of the site without its pictures, which are only listed."""
    copy = tmp_path / "site"
    shutil.copytree(docs_check.SITE, copy, ignore=shutil.ignore_patterns("*.jpg"))
    monkeypatch.setattr(docs_check, "SITE", copy)
    return copy


def test_copy_of_the_site_passes(site):
    assert docs_check.check_site() == []


@pytest.mark.parametrize("page, old, new, message", [
    ("company/peers.md", "The company next to others", "A company next to others", "sections, Peers: 'what' of learning.json"),
    ("pages/home.md", "# Home", "# Home [[W:pages/Home]]", "docs/site/pages/home.md: placeholder left"),
])
def test_a_gap_is_found(site, page, old, new, message):
    path = site / page
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")
    assert any(message in failure for failure in docs_check.check_site())


def test_menu_and_pictures_are_checked(site):
    (site / "extra.md").write_text("# Extra", encoding="utf-8")
    (site / "reference" / "faq.md").unlink()
    (site / "img" / "unused.jpg").write_bytes(b"")
    found = "\n".join(docs_check.check_site())
    assert "docs/site/extra.md is not in the menu" in found
    assert "a page that does not exist: reference/faq.md" in found
    assert "docs/site/img/unused.jpg is shown nowhere" in found
