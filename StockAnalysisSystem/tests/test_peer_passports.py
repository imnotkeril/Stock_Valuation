"""Passports side by side on Peer Comparison (SPEC AC69.1, AC69.2), offline."""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src import navigation as nav
from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.pages.company_analysis.passport import Block
from StockAnalysisSystem.src.pages.comparison import peer_passports as pp
from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.tests.app_driver import MAIN
from StockAnalysisSystem.tests.test_market_screener import snapshot  # noqa: F401 - fixture


# ---------------------------------------------------------------------------
# Marks
# ---------------------------------------------------------------------------
def test_best_and_worst_follow_the_direction():
    assert pp.best_and_worst(pp.Row("a", ["", "", ""], [1.0, 3.0, 2.0])) == ([1], [0])
    assert pp.best_and_worst(pp.Row("a", ["", "", ""], [1.0, 3.0, 1.0], higher=False)) == ([0, 2], [1])


@pytest.mark.parametrize("figures", [None, [1.0, None], [2.0, 2.0], [None, float("nan")]])
def test_nothing_is_marked_without_a_difference(figures):
    assert pp.best_and_worst(pp.Row("a", ["", ""], figures)) == ([], [])


def test_marks_become_colours_of_the_cells():
    html = pp.styled([pp.Row("Rating", ["80", "20"], [80.0, 20.0])], ["A", "B"]).to_html()
    assert pp.BEST in html and pp.WORST in html


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------
def blocks(fair=110.0, price=100.0, needed=0.10, kind="growth", serious=1, full=False, passed=5, enough=True, count=3, problem=None):
    flags = {rf.SERIOUS: serious, rf.WATCH: 1, rf.CLEAR: 8, rf.NO_DATA: 2, "names": ["Gross margin"] * serious, "full": full}
    return {
        "value": Block("", (), data={"price": price, "fair": fair, "label": "Fairly valued", "confidence": "High", "low": 90.0, "high": 120.0}),
        "needs": Block("", (), data={"kind": kind, "needed": needed, "ours": 0.05, "problem": problem} if kind else {}),
        "rating": Block("", (), data={"rating": 70.0, "sector_rating": None}), "flags": Block("", (), data=flags),
        "styles": Block("", (), data={"Value": {"passed": passed, "checks": 6, "missing": 0, "enough": enough, "fits": passed >= 5}}),
        "opinions": Block("", (), data={"count": count, "median": 120.0, "low": 100.0, "high": 130.0, "investors": None}),
        "report": Block("", (), data={})}


def by_name(rows):
    return {row.name: row for row in rows}


def test_value_rows_say_what_is_missing():
    rows = by_name(pp.value_rows([blocks(), blocks(fair=None)]))
    assert rows["Our value"].texts == ["$110.00", "No data"]
    gap = rows["Our value against the price"]
    assert gap.texts == ["+10.0%", "No data"] and gap.figures == [pytest.approx(0.10), None]


def test_the_need_is_compared_only_between_equal_kinds():
    same = by_name(pp.needs_rows([blocks(), blocks(needed=0.20)]))["The price needs"]
    assert same.texts == ["growth of 10.0%", "growth of 20.0%"] and pp.best_and_worst(same) == ([0], [1])  # the lower need is the easier one
    mixed = by_name(pp.needs_rows([blocks(), blocks(kind="return", needed=0.12)]))["The price needs"]
    assert mixed.texts[1] == "return of 12.0%" and mixed.figures is None
    empty = by_name(pp.needs_rows([blocks(), blocks(kind=None), blocks(problem="Too high")]))["The price needs"]
    assert empty.texts[1:] == ["No data", "Out of range"] and empty.figures[1:] == [None, None]


def test_flags_read_to_a_different_depth_are_not_marked():
    assert pp.best_and_worst(by_name(pp.flag_rows([blocks(serious=0), blocks(serious=3)]))["Serious flags"]) == ([0], [1])
    assert by_name(pp.flag_rows([blocks(serious=0), blocks(serious=3, full=True)]))["Serious flags"].figures is None


def test_styles_and_opinions():
    rows = by_name(pp.style_rows([blocks(), blocks(passed=2), blocks(enough=False)]))
    assert rows["Value"].texts == ["5 of 6, fits", "2 of 6", "No data"] and rows["Growth"].texts == ["No data"] * 3
    rows = by_name(pp.opinion_rows([blocks(), blocks(count=0)]))
    assert rows["Against the price"].texts == ["+20.0%", "No data"] and rows["Spread of the targets"].texts == ["25.0%", "No data"]


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
def years(first, values, margin=0.1):
    index = range(first, first + len(values))
    return pd.DataFrame({"revenue": values, "margin": margin, "return": 0.2}, index=index, dtype=float)


def test_history_starts_at_100_in_the_first_common_year():
    table, start, left_out = pp.indexed({"A": years(2018, [50, 100, 110]), "B": years(2019, [10, 20])}, pp.REVENUE)
    assert start == 2019 and left_out == [] and table.loc[2019].tolist() == [100, 100] and table.loc[2020].tolist() == [pytest.approx(110), 200]


def test_far_apart_lines_get_a_scale_of_equal_percentages():
    even, _, _ = pp.indexed({"A": years(2018, [50, 100]), "B": years(2018, [10, 20])}, pp.REVENUE)
    far, _, _ = pp.indexed({"A": years(2018, [50, 1000]), "B": years(2018, [10, 20])}, pp.REVENUE)
    assert pp.history_figure(even, ["A", "B"], False).layout.yaxis.type is None
    assert pp.history_figure(far, ["A", "B"], False).layout.yaxis.type == "log"


def test_history_leaves_out_what_can_not_be_indexed():
    table, start, left_out = pp.indexed({"A": years(2018, [50, 100]), "B": years(2018, [10, 20], margin=-0.2), "C": years(2018, [], 0.1)}, pp.MARGIN)
    assert list(table) == ["A"] and start == 2018 and left_out == ["B", "C"]
    assert pp.indexed({"B": years(2018, [10, 20], margin=-0.2)}, pp.MARGIN)[1] is None


def test_similar_companies_follow_an_update_of_the_universe(snapshot):  # noqa: F811
    """The list asked for before the first download must not stay empty after it."""
    def save(day, rows):
        rows.index.name = "symbol"
        UniverseStore().save_snapshot(day, rows.reset_index().to_dict("records"))

    save("2026-12-21", snapshot.drop(index="T0"))
    assert pp.similar_by_figures("T0") == []
    save("2026-12-22", snapshot)
    assert len(pp.similar_by_figures("T0")) == 5


def test_january_year_end_belongs_to_the_year_before():
    assert [pp.fiscal_year(pd.Timestamp(d)) for d in ("2026-01-25", "2025-12-31", "2025-06-30")] == [2025, 2025, 2025]
    assert pp.fiscal_year(pd.Timestamp("2025-05-31")) == 2024


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
@pytest.fixture
def page(monkeypatch):
    monkeypatch.setattr("StockAnalysisSystem.src.pages.comparison.peer_comparison.get_sector_peers",
                        lambda *a, **k: [{"symbol": s, "name": s} for s in ("JPM", "XOM")])
    at = AppTest.from_file(MAIN, default_timeout=600)
    at.run()
    at.sidebar.radio(key=nav.NAV_KEY).set_value(nav.PEER_COMPARISON).run()
    return at.button(key="peer_compare_main").click().run()


def test_page_shows_passports_and_keeps_its_tabs(page):
    assert not page.exception and not page.error
    tabs = ("Passports", "Performance Comparison", "Valuation Metrics", "Financial Metrics", "Growth Metrics", "Relative Valuation")
    assert tuple(t.label for t in page.tabs if t.label in tabs) == tabs
    shown = {row: table.value for table in page.table for row in table.value.index}
    assert list(shown["Our value"].columns) == ["AAPL", "JPM", "XOM"]
    assert shown["Our value"].loc["Our value"].str.startswith("$").all() and "Value" in shown
    assert any("different sectors" in c.value for c in page.caption)


def test_a_company_that_fails_leaves_the_others(monkeypatch, page):
    read = pp.load_bundle
    monkeypatch.setattr(pp, "load_bundle", lambda t: 1 / 0 if t == "XOM" else read(t))
    del page.session_state[f"{pp.KEY}kept"]
    page.run()
    assert not page.exception and any("No data for XOM" in c.value for c in page.caption)
    assert next(t.value for t in page.table if "Our value" in t.value.index).columns.tolist() == ["AAPL", "JPM"]
