"""Opinions section: overall picture and brokers (offline, SPEC F55)."""

import pandas as pd
import pytest

from StockAnalysisSystem.src.models import implied
from StockAnalysisSystem.src.pages.company_analysis.opinions import brokers_panel, overview_panel
from StockAnalysisSystem.src.utils import broker_targets
from StockAnalysisSystem.src.utils.data_loader import DataLoader
from StockAnalysisSystem.tests.app_driver import open_company

TODAY = pd.Timestamp("2026-12-27")


def _base(**changes):
    """A valuation whose cash flows are 100 a year for three years, growing by nothing in our model."""
    flows = [{"year": y, "growth": 0.0, "present_value": 100.0} for y in (1, 2, 3)]
    method = {"method": "DCF", "projections": flows, "enterprise_value": 1000.0, "equity_value": 800.0,
              "value_per_share": 80.0}
    return {"valuation_methods": {"dcf": method, "pe": {"value_per_share": 40.0}}, "value_per_share": 60.0,
            "valuation_summary": {"weights": {"dcf": 0.5, "pe": 0.5}}, **changes}


# ---------------------------------------------------------------------------
# Analysts' growth in our model
# ---------------------------------------------------------------------------
def test_foreign_growth_moves_every_later_flow():
    found = implied.value_with_growth(_base(), [0.10, 0.10])
    business = 100 * 1.1 + 100 * 1.21 + (1000 - 200) * 1.21
    assert found["method_value"] == pytest.approx(80 * (800 + business - 1000) / 800)
    assert found["value"] == pytest.approx(60 + 0.5 * (found["method_value"] - 80)) and found["ours"] == [0.0, 0.0]


def test_our_own_growth_changes_nothing():
    assert implied.value_with_growth(_base(), [0.0, 0.0])["value"] == pytest.approx(60)


@pytest.mark.parametrize("base, rates", [
    (_base(), []), ({}, [0.1]), (_base(value_per_share=None), [0.1]), (_base(), [0.1] * 3),
    (_base(valuation_summary={"weights": {"pe": 1.0}}), [0.1])])
def test_foreign_growth_needs_a_weighted_cash_flow_method(base, rates):
    assert implied.value_with_growth(base, rates) is None


# ---------------------------------------------------------------------------
# Where we differ
# ---------------------------------------------------------------------------
def test_gap_is_taken_apart_by_calculation():
    parts = overview_panel.gap_parts(target=110, fair=60, grown=70, equity_rate=0.10)
    assert parts == {"gap": 50, "time": pytest.approx(10), "growth": 10}
    assert overview_panel.gap_parts(110, 60, None, None) == {"gap": 50, "time": None, "growth": None}


@pytest.mark.parametrize("part, words", [(10, "**20%**"), (-10, "wider"), (0.1, "almost nothing"), (60, "more than the whole")])
def test_share_words(part, words):
    assert words in overview_panel.share_words(part, 50)
    assert words in overview_panel.share_words(-part, -50)


def test_difference_text_says_what_is_not_computed():
    summary = {"median": 110.0, "count": 5, "low": 90.0, "high": 130.0}
    grown = {"value": 70.0, "ours": [0.05, 0.04]}
    full = " ".join(overview_panel.difference_text(100, 60, summary, grown, [0.1, 0.08], 0.10, 0.09))
    assert "10.0% and 8.0%" in full and "5.0% and 4.0%" in full and "$70.00" in full and full.count("**20%**") == 2
    bank = " ".join(overview_panel.difference_text(100, 60, summary, None, [0.1], None, None))
    assert "does not start from revenue growth" in bank and "Time." not in bank and "discount rate is" not in bank
    assert "no revenue estimates" in " ".join(overview_panel.difference_text(100, 60, summary, None, [], None, None))
    close = overview_panel.difference_text(100, 108, summary, grown, [0.1], 0.1, 0.09)
    assert len(close) == 2 and "little to explain" in close[1]


def test_analyst_rates_stop_at_a_hole():
    def rates(*growth):
        return overview_panel._analyst_rates({"revenue_estimate": {p: {"growth": g} for p, g in zip(("0y", "+1y"), growth)}})

    assert rates(0.1, 0.2) == [0.1, 0.2] and rates(0.1, None) == [0.1] and rates(None, 0.2) == [] and rates() == []


def test_cost_of_equity_is_found_in_every_model():
    for assumptions in ({"cost_of_equity": 0.09}, {"wacc_components": {"cost_of_equity": 0.09}},
                        {"cost_of_capital": {"cost_of_equity": 0.09}}):
        assert overview_panel.cost_of_equity({"assumptions": assumptions}) == 0.09
    assert overview_panel.cost_of_equity({}) is None


# ---------------------------------------------------------------------------
# Brokers table and chart
# ---------------------------------------------------------------------------
@pytest.fixture
def current():
    return pd.DataFrame({
        "firm": ["UBS", "Baird", "Citigroup"], "date": pd.to_datetime(["2026-12-01", "2026-08-01", "2025-01-01"]),
        "grade": ["Buy", None, "Neutral"], "old_target": [100.0, None, 90.0], "target": [110.0, 105.0, 90.0],
        "change": [0.1, None, 0.0], "to_price": [0.1, 0.05, -0.1], "to_value": [0.5, 0.4, 0.2],
        "stale": [False, False, True]})


RECORD = pd.DataFrame({"firm": ["UBS"], "targets": [12], "since": [pd.Timestamp("2015-01-01")], "error": [0.12],
                       "no_change": [0.2], "touched": [0.75], "better": [True]})


@pytest.mark.parametrize("months, changes, record, firms", [
    (None, False, False, ["UBS", "Baird", "Citigroup"]), (12, False, False, ["UBS", "Baird"]), (3, False, False, ["UBS"]),
    (None, True, False, ["UBS"]), (None, False, True, ["UBS"])])
def test_filters(current, months, changes, record, firms):
    assert list(brokers_panel.filter_targets(current, RECORD, months, changes, record, TODAY)["firm"]) == firms


def test_table_names_what_is_missing(current):
    table = brokers_panel.targets_table(current, RECORD).set_index("Firm")
    assert table.at["UBS", "Usual miss"] == pytest.approx(12) and table.at["UBS", "Miss if price stays"] == pytest.approx(20)
    assert pd.isna(table.at["Baird", "Usual miss"]) and table.at["Baird", "Grade"] == "No data"
    assert pd.isna(table.at["Baird", "Change"]) and table.at["UBS", "Change"] == pytest.approx(10)
    assert table.at["Citigroup", "Status"] == "Older than 12 months"
    assert "Status" not in brokers_panel.targets_table(current.iloc[:2], RECORD)
    shown = brokers_panel.styled_targets(brokers_panel.targets_table(current, RECORD)).to_html()
    assert "Little history" in shown and "No data" in shown and "nan" not in shown and "+10.0%" in shown


def test_median_path_uses_only_what_was_known():
    history = pd.DataFrame({"date": pd.to_datetime(["2026-06-10", "2026-03-10", "2026-02-10", "2024-01-10"]),
                            "firm": ["A", "B", "A", "C"], "target": [200.0, 100.0, 50.0, 999.0]})
    path = broker_targets.median_path(history, pd.Timestamp("2026-02-01"))
    assert path[pd.Timestamp("2026-02-28")] == 50 and path[pd.Timestamp("2026-03-31")] == 75
    assert path.iloc[-1] == 150
    assert broker_targets.median_path(history.iloc[:0], TODAY).empty


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def _clean(at):
    assert not at.exception and not at.error and not at.warning


def test_overall_picture_page():
    at = open_company("AAPL", "Opinions", "Overall Picture")
    _clean(at)
    text = " ".join(m.value for m in at.markdown)
    assert "Where we differ and why" in text and "**Growth.**" in text and "**The rest**" in text
    assert "Middle broker target" in [m.label for m in at.metric]


def test_brokers_page_filters_and_record():
    at = open_company("AAPL", "Opinions", "Brokers")
    _clean(at)

    def firms():
        return set(next(d.value for d in at.dataframe if "To our value" in d.value)["Firm"])

    assert "Wells Fargo" not in firms() and "UBS" in firms()
    at.selectbox(key="op_brokers_age").set_value("Last 3 months").run()
    assert firms() == {"UBS"}
    assert any("How often the targets came true" in m.value for m in at.markdown)


def test_pages_without_broker_data(monkeypatch):
    monkeypatch.setattr(DataLoader, "get_broker_history", lambda self, ticker, force_refresh=False: {})
    at = open_company("AAPL", "Opinions", "Overall Picture")
    _clean(at)
    assert any("No firm has given a target" in c.value for c in at.caption)
    at = open_company("AAPL", "Opinions", "Brokers")
    _clean(at)
    assert any("no price target of a single firm" in c.value for c in at.caption)


def test_opinions_do_not_change_our_value(monkeypatch):
    def value():
        at = open_company("AAPL", "Opinions", "Overall Picture")
        return {m.label: m.value for m in at.metric}["Our fair value"]

    with_brokers = value()
    monkeypatch.setattr(DataLoader, "get_broker_history", lambda self, ticker, force_refresh=False: {})
    assert value() == with_brokers
