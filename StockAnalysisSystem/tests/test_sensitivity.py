"""Sensitivity tornado and break-even (offline, SPEC AC27.7)."""

import pytest

from StockAnalysisSystem.src.models.sensitivity import analyse, display_table, operating_break_even
from StockAnalysisSystem.src.pages.reports import build_valuation_report
from StockAnalysisSystem.tests.app_driver import open_company

SPECS = {
    "rate": {"label": "Discount rate", "kind": "percent", "min": 0.05, "max": 0.20},
    "multiple": {"label": "Multiple", "kind": "number", "min": 1, "max": 40},
    "years": {"label": "Years", "kind": "int", "min": 3, "max": 15},
    "idle": {"label": "Idle", "kind": "number", "min": 0, "max": 10},
    "unknown": {"label": "Unknown", "kind": "number", "min": 0, "max": 10},
}
USED = {"rate": 0.10, "multiple": 10.0, "years": 5, "idle": 1.0, "unknown": None}


def model(overrides):
    p = {**USED, **overrides}
    return 5 / p["rate"] + 4 * p["multiple"] + p["years"]


def test_rows_sorted_by_effect_without_idle_assumptions():
    table = analyse(model, SPECS, USED, model({})).set_index("name")
    assert list(table.index) == ["rate", "multiple", "years"]
    assert table.at["rate", "value_low"] == pytest.approx(5 / 0.09 + 45) and table.at["multiple", "high"] == 11
    assert (table.at["years", "low"], table.at["years", "high"]) == (4, 6)
    assert table["needed"].isna().all()


def test_market_implied_values():
    table = analyse(model, SPECS, USED, model({}), price=120).set_index("name")
    assert model({"multiple": table.at["multiple", "needed"]}) == pytest.approx(120, rel=0.01)
    assert model({"rate": table.at["rate", "needed"]}) == pytest.approx(120, rel=0.01)
    unreachable = analyse(model, SPECS, USED, model({}), price=1000)
    assert unreachable["needed"].isna().all() and "Needed for the market price" not in display_table(unreachable)


def test_a_jump_over_the_price_is_not_a_solution():
    def jumps(overrides):
        return 100.0 if {**USED, **overrides}["rate"] < 0.12 else 50.0
    table = analyse(jumps, {"rate": SPECS["rate"]}, USED, 100.0, price=75)
    assert table.empty  # one point does not reach the jump
    wide = analyse(jumps, {"rate": SPECS["rate"]}, {"rate": 0.115}, 100.0, price=75)
    assert len(wide) == 1 and wide["needed"].isna().all()


def test_moves_stay_inside_the_allowed_range():
    table = analyse(model, SPECS, {**USED, "rate": 0.055}, 5 / 0.055 + 45)
    assert table.set_index("name").at["rate", "low"] == 0.05


def test_operating_break_even():
    point = operating_break_even(1000, 100, 0.4, interest=20)
    assert point["fall"] == pytest.approx(-0.25) and point["revenue"] == pytest.approx(750)
    assert point["interest_fall"] == pytest.approx(-0.2) and point["leverage"] == pytest.approx(4)
    loss = operating_break_even(1000, -40, 0.4)
    assert loss["fall"] == pytest.approx(0.1) and loss["leverage"] is None and loss["interest_fall"] is None
    assert operating_break_even(0, 1, 0.4) is None and operating_break_even(10, None, 0.4) is None


def test_risk_tab_runs_on_demand():
    at = open_company("AAPL", "Risk", "Stress Tests")
    assert any(m.label == "Break-even revenue" for m in at.metric)
    at.button(key="risk_sensitivity_run").click().run()
    assert not at.exception
    table = next(d.value for d in at.dataframe if "Moved to" in d.value.columns)
    assert len(table) >= 2 and "%" in " ".join(table["Used"])


def test_valuation_report_has_the_section():
    report = build_valuation_report("AAPL")
    section = report.section("Sensitivity")
    assert section is not None and section.image and len(section.table) >= 2
    assert b"Sensitivity" in report.to_html() and report.to_pdf().startswith(b"%PDF")
