"""Bear, base and bull case (SPEC F63), offline."""

import json

import numpy as np
import pandas as pd
import pytest

from StockAnalysisSystem.src.models import scenarios as sc
from StockAnalysisSystem.src.pages import reports
from StockAnalysisSystem.src.pages.company_analysis import scenarios_panel as panel
from StockAnalysisSystem.src.utils import journal
from StockAnalysisSystem.src.utils.data_loader import DataLoader
from StockAnalysisSystem.src.utils.export import Report
from StockAnalysisSystem.src.utils.financial_data import build_financial_data
from StockAnalysisSystem.src.valuation.sector_factor import ValuationFactory
from StockAnalysisSystem.tests.app_driver import open_company
from StockAnalysisSystem.tests.test_returns_on_capital import B, figures

METHOD = {"AAPL": "dcf", "JPM": "excess_return", "XOM": "dcf", "NEE": "regulated_asset_base", "PLD": "dcf"}


def company(ticker):
    loader, factory = DataLoader(), ValuationFactory()
    info = loader.get_company_info(ticker)
    prices = loader.get_historical_prices(ticker, "2015-01-01", "2030-01-01")
    data = build_financial_data(company_info=info, price_data=prices, **{
        name: loader.get_financial_statements(ticker, kind, "annual") for name, kind in
        (("income_statement", "income"), ("balance_sheet", "balance"), ("cash_flow", "cash"))})
    model = factory.get_valuation_model(info["sector"], info.get("industry"))
    subsector = factory.get_default_subsector(ticker, info["sector"], data, info)
    base = factory.get_company_valuation(ticker, sector=info["sector"], subsector=subsector, financial_data=data)
    return factory, model, ticker, info["sector"], subsector, data, base


def years(**columns):
    """Ten fiscal years with the given figures, the rest unknown."""
    index = pd.date_range("2016-12-31", periods=10, freq="YE")
    return pd.DataFrame({key: columns.get(key, [np.nan] * 10) for key in sc.HISTORY_COLUMNS}, index=index, dtype=float)


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ticker", METHOD)
def test_base_is_our_own_value(ticker):
    args = company(ticker)
    found = sc.build(*args, years())
    ours = args[-1]["valuation_methods"][METHOD[ticker]]["value_per_share"]
    assert not found.problem and found.value(found.start(sc.BASE)) == ours
    assert found.value({}) == ours                                                # a missing number is the one of the model
    assert found.start(sc.BEAR) == found.start(sc.BULL) == found.start(sc.BASE)   # no past: nothing to start from


def test_bear_and_bull_start_from_the_quarters_of_the_own_past():
    growth, margin, capex = np.linspace(-0.20, 0.70, 10), np.linspace(0.01, 0.91, 10), np.linspace(0.001, 0.50, 10)
    found = sc.build(*company("AAPL"), years(growth=growth, margin=margin, capex=capex), rates=np.linspace(0.05, 0.14, 10))
    bear, base, bull = (found.start(case) for case in sc.CASES)
    assert bear["revenue_growth"] == pytest.approx(np.quantile(growth, 0.25)) and bull["margin"] == pytest.approx(np.quantile(margin, 0.75))
    assert bear["capex"] == pytest.approx(np.quantile(capex, 0.75)) and bull["discount_rate"] == pytest.approx(np.quantile(np.linspace(0.05, 0.14, 10), 0.25))
    assert found.value(bear) < found.value(base) < found.value(bull)
    assert bear["terminal_growth"] == base["terminal_growth"] == bull["terminal_growth"]


def test_a_quarter_on_the_wrong_side_keeps_the_base():
    row = sc.Assumption("margin", "Operating margin", 0.33, 1, sc.Past(0.24, 0.27, 0.30, 0.31, 0.33, 10))
    assert (row.start(sc.BEAR), row.start(sc.BASE), row.start(sc.BULL)) == (0.27, 0.33, 0.33)
    cost = sc.Assumption("discount_rate", "Cost", 0.10, -1, sc.Past(0.06, 0.07, 0.08, 0.09, 0.10, 10))
    assert (cost.start(sc.BEAR), cost.start(sc.BULL)) == (0.10, 0.07)


def test_outside_the_own_past():
    row = sc.Assumption("margin", "Operating margin", 0.30, 1, sc.Past(0.24, 0.27, 0.30, 0.31, 0.33, 10))
    assert row.outside(0.34) and row.outside(0.23) and not row.outside(0.33) and not row.outside(0.24)
    assert not sc.Assumption("x", "x", 0.3, 1).outside(5.0)                       # no past, no mark
    assert sc.past_of([0.1] * 4) is None and sc.past_of(None) is None


def test_margin_and_spending_by_hand():
    """One more point of margin is worth the present value of one percent of revenue after tax, also after the forecast."""
    args = company("AAPL")
    found, used = sc.build(*args, years()), args[-1]["valuation_methods"]["dcf"]
    revenue, more = sc.latest_revenue(args[-2]), 0.0
    for flow in used["projections"]:
        revenue *= 1 + flow["growth"]
        more += revenue * 0.01 * flow["discount_factor"]
    rate, terminal = used["discount_rate"], used["terminal_growth"]
    more += revenue * 0.01 * (1 + terminal) / (rate - terminal) * used["present_value_terminal"] / used["terminal_value"]
    shares = used["equity_value"] / used["value_per_share"]
    base = found.start(sc.BASE)
    tax = sc.effective_tax_rate(args[-2]["income_statement"])
    assert found.value({**base, "margin": base["margin"] + 0.01}) - found.value(base) == pytest.approx(more * (1 - tax) / shares)
    assert found.value({**base, "capex": base["capex"] + 0.01}) - found.value(base) == pytest.approx(-more / shares)


def test_growth_goes_through_the_model_itself():
    factory, model, ticker, sector, subsector, data, base = args = company("AAPL")
    found = sc.build(*args, years())
    run = factory.get_company_valuation(ticker, sector=sector, subsector=subsector, financial_data=data, revenue_growth=0.02, discount_rate=0.11)
    case = {**found.start(sc.BASE), "revenue_growth": 0.02, "discount_rate": 0.11}
    assert found.value(case) == pytest.approx(run["valuation_methods"]["dcf"]["value_per_share"])


def test_impossible_and_ruinous_cases():
    found = sc.build(*company("AAPL"), years())
    base = found.start(sc.BASE)
    assert found.value({**base, "terminal_growth": base["discount_rate"]}) is None
    assert found.value({**base, "margin": -2.0}) == 0.0                            # shareholders can not lose more than the shares


def test_financials_use_return_growth_payout_and_cost_of_equity():
    found = sc.build(*company("JPM"), years(roe=np.linspace(0.05, 0.14, 10)))
    assert [a.key for a in found.assumptions] == ["sustainable_roe", "terminal_growth", "payout_ratio", "cost_of_equity"]
    base = found.start(sc.BASE)
    assert found.value({**base, "sustainable_roe": base["sustainable_roe"] + 0.02}) > found.value(base)
    assert found.value({**base, "cost_of_equity": base["cost_of_equity"] + 0.01}) < found.value(base)


def test_no_method_says_why():
    args = list(company("AAPL"))
    args[-1] = {"valuation_methods": {"dcf": {"method": "DCF", "value_per_share": None, "error": "Free cash flow is negative"}}}
    assert sc.build(*args, years()).problem == "Free cash flow is negative"
    args[-1] = {"valuation_methods": {}}
    assert "No cash flow method" in sc.build(*args, years()).problem


def test_weighted_only_with_all_three():
    assert sc.weighted([10, 20, 30], [None, None, None]) is None
    assert sc.weighted([10, 20, 30], [25, 50, 20]) is None and sc.weighted([10, None, 30], [25, 50, 25]) is None
    assert sc.weighted([10, 20, 40], [25, 50, 25]) == 22.5


# ---------------------------------------------------------------------------
# Own years
# ---------------------------------------------------------------------------
def test_own_years_by_hand():
    table = sc.own_years(figures(flow={"Revenues": {2025: 120 * B}, "PaymentsOfDividendsCommonStock": {}},
                                 point={"StockholdersEquity": {2025: 74 * B}}))
    last = table.iloc[-1]
    assert len(table) == 10 and last["growth"] == pytest.approx(0.2) and last["margin"] == pytest.approx(20 / 120)
    assert last["capex"] == pytest.approx(6 / 120) and last["roe"] == pytest.approx(14 / 63)      # common equity 56 and 70
    assert last["equity_growth"] == pytest.approx(0.25) and pd.isna(last["payout"])              # no dividends tagged: unknown, not 0


def test_rates_of_past_years_move_with_the_treasury_yield_only():
    *_, data, base = company("AAPL")
    now = base["assumptions"]["risk_free_rate"]
    yields = pd.Series([now, now - 0.02], index=pd.to_datetime(["2024-12-31", "2025-12-30"]))
    found = panel.rates_of_past_years(data, base, "wacc", 0.09, yields, pd.Timestamp("2026-06-01").date())
    assert found[0] == pytest.approx(0.09) and 0.065 < found[1] < 0.09 and len(found) == 2       # years without a yield are left out
    assert panel.rates_of_past_years(data, base, "wacc", 0.09, pd.Series(dtype=float)) == []


# ---------------------------------------------------------------------------
# Journal and report
# ---------------------------------------------------------------------------
CONTENT = {"method": "DCF", "values": [80.0, 100.0, None], "chances": None,
           "rows": [{"name": "Operating margin", "values": [0.2, 0.25, 0.3], "past": [0.1, 0.2, 0.3]},
                    {"name": "Growth after the forecast", "values": [0.02, 0.02, 0.02], "past": None}]}


def test_saved_scenarios_are_exported_and_come_back():
    assert journal.scenarios("ABC") == []
    key = journal.save_scenarios("abc", 90.0, 95.0, CONTENT)
    newer = journal.save_scenarios("ABC", 91.0, 95.0, {**CONTENT, "values": [1.0, 2.0, 5.0], "chances": [25, 50, 25]})
    found = journal.scenarios("ABC")
    assert [s.id for s in found] == [newer, key] and found[1].values == (80.0, 100.0, None) and found[0].chances == (25, 50, 25)
    content = journal.export_json()
    journal.delete_scenarios(key)
    assert [s.id for s in journal.scenarios("ABC")] == [newer]
    assert journal.import_json(content) == {"added": 0, "skipped": 0} and len(journal.scenarios("ABC")) == 2
    damaged = json.loads(content)
    damaged["scenarios"][0]["content"]["values"] = [1, 2]
    with pytest.raises(ValueError, match="damaged"):
        journal.import_json(json.dumps(damaged))


def test_files_of_earlier_versions_still_import():
    content = json.loads(journal.export_json())
    del content["scenarios"]
    assert journal.import_json(json.dumps(content)) == {"added": 0, "skipped": 0}


def test_report_has_the_last_saved_scenarios_only():
    report = Report(title="x")
    reports.add_scenarios(report, "ABC")
    assert not report.sections
    journal.save_scenarios("ABC", 90.0, 95.0, CONTENT)
    journal.save_scenarios("ABC", 91.0, 95.0, {**CONTENT, "values": [1.0, 2.0, 5.0], "chances": [25, 50, 25]})
    reports.add_scenarios(report, "ABC")
    section = report.section("Own Scenarios")
    assert section.metrics["Base, per share"] == 2.0 and section.metrics["Weighted by own probabilities"] == 2.5
    assert "not part of the fair value" in section.text[0] and section.display_table().iloc[0]["Bear"] == "20.0%"
    assert report.to_html() and report.to_pdf()


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def metrics(at):
    return {m.label: m.value for m in at.metric if m.label.endswith(", per share")}


def test_page_changes_saves_and_goes_back():
    at = open_company("AAPL", "Valuation", "Scenarios")
    assert not at.exception and not at.warning and not at.error
    before = metrics(at)
    assert all(at.number_input(key=f"val_scen_chance_{case}").value is None for case in sc.CASES)
    at.number_input(key="val_scen_in_Base_revenue_growth").set_value(40.0).run()
    after = metrics(at)
    assert after["Base, per share"] != before["Base, per share"] and after["Bull, per share"] == before["Bull, per share"]
    at.button(key="val_scen_save").click().run()
    saved = journal.scenarios("AAPL")
    assert len(saved) == 1 and saved[0].rows[0]["values"][1] == 0.40 and any("Saved to the journal" in i.value for i in at.info)
    at.button(key="val_scen_reset").click().run()
    assert metrics(at) == before and not at.exception
    for case, chance in zip(sc.CASES, (25.0, 50.0, 25.0)):
        at.number_input(key=f"val_scen_chance_{case}").set_value(chance)
    at.run()
    assert any("Weighted by **your** probabilities" in m.value for m in at.markdown)


def test_past_and_saved_tables_show_gaps():
    assert "No data" in panel.past_text(None)
    journal.save_scenarios("ABC", 90.0, None, CONTENT)
    table = panel.saved_table(journal.scenarios("ABC")[0])
    assert table.iloc[-1].tolist()[:4] == ["Value per share", "$80.00", "$100.00", "No data"] and table.iloc[1, -1] == "No data"
