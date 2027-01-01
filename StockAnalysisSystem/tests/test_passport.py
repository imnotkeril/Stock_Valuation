"""Passport: the company on one screen, every figure from its own section (offline, SPEC AC54.1, AC54.2)."""

import time

import pandas as pd
import pytest

from StockAnalysisSystem.src import navigation as nav
from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.pages.company_analysis import passport
from StockAnalysisSystem.src.pages.company_analysis.passport import Block
from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.tests.app_driver import open_company, open_section
from StockAnalysisSystem.tests.test_market_screener import snapshot  # noqa: F401 - fixture


@pytest.fixture
def blocks(monkeypatch):
    """The blocks as the page draws them, by name."""
    drawn, draw = {}, passport._draw

    def kept(place, name, block):
        drawn[name] = block
        draw(place, name, block)

    monkeypatch.setattr(passport, "_draw", kept)
    return drawn


@pytest.fixture
def rated(snapshot):  # noqa: F811
    """AAPL takes the place of one company of the synthetic market."""
    snapshot = snapshot.rename(index={"T0": "AAPL"})
    snapshot.index.name = "symbol"
    UniverseStore().save_snapshot("2026-12-22", snapshot.reset_index().to_dict("records"))


def _metrics(at):
    return {m.label: m.value for m in at.metric}


# ---------------------------------------------------------------------------
# The same figures as in the sections (AC54.2)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ticker", ["AAPL", "JPM", "XOM", "PLD"])
def test_figures_equal_those_of_the_sections(blocks, ticker):
    at = open_company(ticker, "Passport")
    assert not at.exception and not at.error and not at.warning
    assert set(blocks) == {"value", "needs", "rating", "flags", "opinions", "report", "strong", "weak", "idea", "styles"}
    value, needs, flags, opinions = (blocks[name].data for name in ("value", "needs", "flags", "opinions"))

    open_section(at, "Valuation", "Summary")
    shown = _metrics(at)
    assert shown["Weighted fair value"] == f"${value['fair']:,.2f}" and shown["Current price"] == f"${value['price']:,.2f}"
    assert any(value["label"] in m.value for m in at.markdown)
    if value["methods"] > 1:
        assert any(f"USD {value['low']:,.2f}" in m.value and f"USD {value['high']:,.2f}" in m.value for m in at.markdown)

    open_section(at, "Valuation", "Expectations")
    shown = _metrics(at)
    if needs["problem"]:
        assert shown["The price needs"] == "Out of range"
    else:
        needed = f"{needs['needed']:.1f}x" if needs["kind"] == "ffo" else f"{needs['needed']:.1%}"
        assert needed in [m.value for m in at.metric if m.label == "The price needs"]

    open_section(at, "Risk", "Red Flags")
    shown = _metrics(at)
    assert [shown[s.capitalize()] for s in (rf.SERIOUS, rf.WATCH, rf.CLEAR, rf.NO_DATA)] == \
           [str(flags[s]) for s in (rf.SERIOUS, rf.WATCH, rf.CLEAR, rf.NO_DATA)]

    open_section(at, "Opinions", "Overall Picture")
    target = _metrics(at)["Middle broker target"]
    assert target == (f"${opinions['median']:,.2f}" if opinions["count"] else "N/A")


def test_rating_and_metrics_equal_the_overview(blocks, rated):
    at = open_company("AAPL", "Passport")
    rating, strong = blocks["rating"].data, blocks["strong"].data["rows"]
    open_section(at, "Overview")
    assert _metrics(at)["Rating"] == f"{rating['rating']:.0f} / 100"
    table = next(d.value for d in at.dataframe if "Market" in d.value.columns and "Meaning" in d.value.columns).set_index("Metric")
    assert strong and all(table.at[r["Metric"], "Value"] == pytest.approx(r["Value"]) for r in strong)
    assert max(table["Sector"].dropna()) == pytest.approx(strong[0]["Sector"])


def test_reports_equal_the_section(blocks, monkeypatch):
    day = pd.Timestamp("2026-10-30")
    row = {"date": day, "timing": "After close", "estimate": 2.0, "reported": 2.1, "surprise": 5.0, "move": 0.031,
           "sector_move": None, "excess": None, "drift": None}
    found = {"upcoming": [{"event": "Ex-dividend date", "date": day, "days": 1},
                          {"event": "Earnings report", "date": pd.Timestamp("2027-02-02"), "days": 37}],
             "known": True, "reactions": pd.DataFrame([row, {**row, "date": pd.Timestamp("2026-07-30"), "move": -0.05}])}
    monkeypatch.setattr(passport, "load_events", lambda *_: found)
    block = passport.report_block("AAPL", "Technology")
    assert block.data["last"]["move"] == 0.031 and block.data["next"] == pd.Timestamp("2027-02-02")
    assert "Oct 30, 2026" in block.lines[0] and "expected 2.00 (+5.0%)" in block.lines[1] and "+3.1%" in block.lines[2]
    monkeypatch.setattr(passport, "load_events", lambda *_: {"upcoming": [], "known": False, "reactions": pd.DataFrame()})
    assert passport.report_block("AAPL", "Technology").lines == ["Last: no data", "Next: no date known"]


# ---------------------------------------------------------------------------
# Strongest and weakest
# ---------------------------------------------------------------------------
def test_strong_and_weak_metrics_come_from_their_own_half():
    table = pd.DataFrame({"Metric": list("abcdef"), "Value": [1, 2, 3, None, 5, 6], "Sector": [90, 70, 10, 99, None, 50]})
    strong, weak = passport.standing(table)
    assert strong["Metric"].tolist() == ["a", "b"] and weak["Metric"].tolist() == ["c"]
    assert passport.standing(table.iloc[:0])[0].empty


def test_metric_text_keeps_the_unit():
    assert passport.metric_text("ROE (%)", 31.24) == "ROE **31.2%**"
    assert passport.metric_text("Current ratio", 1.024) == "Current ratio **1.02**"


# ---------------------------------------------------------------------------
# Missing data
# ---------------------------------------------------------------------------
def test_without_a_value_the_reason_is_shown(blocks, monkeypatch):
    base = {"value_per_share": None, "current_price": 10.0, "recommendation": {"label": "N/A", "rationale": "Not enough data."},
            "valuation_methods": {"dcf": {"method": "DCF", "error": "Free cash flow is negative"}}}
    monkeypatch.setattr(passport, "price_and_value", lambda *_: {"base": base, "price": 10.0, "fair": None})
    block = passport.value_block("AAPL", {}, {}, pd.DataFrame())
    assert "No fair value" in block.lines[0] and "Not enough data" in block.lines[0]
    assert "Free cash flow is negative" in block.lines[1] and block.data["usual"] is None


def test_company_outside_the_rated_market_says_so(blocks, rated):
    at = open_company("JPM", "Passport")
    assert "not in the rated universe" in blocks["rating"].lines[0] and not blocks["rating"].data
    assert "not in the rated universe" in blocks["strong"].lines[0]
    assert not at.exception and not at.error


def test_quarterly_statements_ask_for_annual_ones():
    quarters = pd.DataFrame([[1.0] * 4], index=["revenue"], columns=pd.date_range("2025-03-31", periods=4, freq="QE")[::-1])
    block = passport.needs_block("AAPL", {"income_statement": quarters}, {})
    assert "annual financial statements" in block.lines[0] and not block.data


def test_a_broken_block_leaves_the_others(blocks, monkeypatch):
    def broken(*_):
        raise RuntimeError("no answer")

    monkeypatch.setattr(passport, "opinions_block", broken)
    at = open_company("AAPL", "Passport")
    assert [e.value for e in at.error] == ["The Who thinks what section could not be displayed: no answer"]
    assert {"value", "report", "flags"} <= set(blocks)


def test_ruler_needs_a_value_or_targets():
    usual = {"low": 60.0, "high": 160.0, "miss": 0.6}
    brokers = {"count": 3, "low": 90.0, "high": 130.0, "median": 110.0}
    assert passport.ruler_figure({"price": 100.0}, {}) is None
    only = passport.ruler_figure({"price": 100.0, "fair": None, "usual": None}, brokers)
    assert list(only.layout.yaxis.categoryarray) == ["Brokers"]
    both = passport.ruler_figure({"price": 100.0, "fair": 100.0, "usual": usual}, brokers)
    assert {t.name for t in both.data} == {"Our value", "Usual miss of our value", "Middle target", "Lowest and highest target"}


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def test_the_passport_opens_first_and_titles_open_the_sections(blocks):
    at = open_company("AAPL")
    assert at.session_state[nav.SECTION_KEY] == "Passport" and blocks
    for name, block in dict(blocks).items():
        open_section(at, "Passport")
        at.button(key=f"pass_open_{name}").click().run()
        assert at.session_state[nav.SECTION_KEY] == block.place[0], name
        if len(block.place) > 1:
            assert at.session_state[nav.TAB_KEYS[block.place[0]]] == block.place[1], name
        assert not at.exception and not at.error, name


def test_second_opening_is_fast(blocks):
    at = open_company("AAPL", "Passport")
    open_section(at, "Overview")
    start = time.perf_counter()
    open_section(at, "Passport")
    assert time.perf_counter() - start < 5


def test_the_whole_passport_is_available_as_data(monkeypatch):
    monkeypatch.setattr(passport, "standing_blocks", lambda _: (Block("s", ()), Block("w", ())))
    for name in ("value_block", "needs_block", "rating_block", "flags_block", "opinions_block", "report_block"):
        monkeypatch.setattr(passport, name, lambda *_, _name=name: Block(_name, (), data={"price": 1.0, "fair": 2.0}))
    found = passport.collect("AAPL", {}, {}, pd.DataFrame())
    assert set(found) == {"value", "needs", "rating", "flags", "opinions", "report", "strong", "weak", "idea", "styles"}
