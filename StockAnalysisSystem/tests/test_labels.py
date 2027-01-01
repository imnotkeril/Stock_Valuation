"""Our result is a distance to the model value, never advice (SPEC F51)."""

import re
from pathlib import Path

import pytest

from StockAnalysisSystem.src.pages.reports import build_valuation_report
from StockAnalysisSystem.src.valuation import accuracy
from StockAnalysisSystem.src.valuation.base_valuation import get_recommendation
from StockAnalysisSystem.tests.app_driver import leaf_paths, open_company

SRC = Path(__file__).resolve().parents[1] / "src"
ADVICE = re.compile(r"\b(Strong [Bb]uy|Strong [Ss]ell|Buy|Sell|Hold|Reduce|Undervalued|Overvalued|Recommendations?)\b")
#: Words of brokers and of insider trades, not of this application
ALLOWED = {"utils/consensus.py", "utils/insider.py"}


def _strings(text):
    """String literals of a module without docstrings and comments."""
    import ast
    tree = ast.parse(text)
    documentation = {id(node.body[0].value) for node in ast.walk(tree)
                     if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                     and node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
    return [node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in documentation]


def test_no_page_or_export_gives_advice():
    found = {}
    for path in SRC.rglob("*.py"):
        name = path.relative_to(SRC).as_posix()
        if name in ALLOWED or name.startswith("data/"):
            continue
        hits = [s for s in _strings(path.read_text(encoding="utf-8")) if ADVICE.search(s)]
        if hits:
            found[name] = hits
    assert not found, found


def test_company_page_shows_advice_words_only_for_others():
    at = open_company("AAPL")
    for path in leaf_paths(at):
        if path[0] == "Opinions":
            continue
        texts = [e.value for e in list(at.markdown) + list(at.caption) + list(at.subheader)] + [m.label for m in at.metric]
        assert not [t for t in texts if ADVICE.search(str(t))], path


def test_valuation_report_uses_the_new_words():
    report = build_valuation_report("AAPL")
    summary = report.section("Valuation Summary")
    assert summary.metrics["Price vs Model"].endswith("model value")
    text = report.to_html().decode("utf-8")
    assert "3-5 years, not a one-year forecast" in text and not re.search(r"\b(Buy|Sell|Hold)\b", text)


@pytest.mark.parametrize("price, small", [(100, True), (143, True), (160, False), (66, False), (None, False)])
def test_a_gap_smaller_than_the_usual_miss_is_named(price, small):
    # Financials miss by 1.43 times: a value of 110 is within that of prices from 77 to 157
    assert accuracy.gap_is_small(110, price, "Financials") is small
    assert ("says little on its own" in accuracy.accuracy_note(110, "Financials", price)) is small
    assert accuracy.HORIZON_NOTE in accuracy.accuracy_note(110, "Financials", price)


@pytest.mark.parametrize("upside, label", [(25.1, "Far below model value"), (25, "Below model value"),
                                           (10, "Close to model value"), (-10, "Above model value"),
                                           (-25, "Far above model value")])
def test_band_edges(upside, label):
    assert get_recommendation(upside)["label"] == label
