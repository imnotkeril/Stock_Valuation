"""Materials model: subsectors, scenario DCF and mine NAV against hand calculations (offline)."""

import pandas as pd
import pytest

from StockAnalysisSystem.src.utils.financial_data import build_financial_data
from StockAnalysisSystem.src.valuation.sector_factor import ValuationFactory
from StockAnalysisSystem.src.valuation.sector_specific.materials import MaterialsValuation


@pytest.fixture
def model(data_loader):
    return MaterialsValuation(data_loader)


def _company(industry="Gold", ebit=(200.0, 300.0, 400.0), tax=0.25, debt=100.0, ppe=900.0):
    """Revenue 1000 every year, average operating margin 30 %, capital 1000, net debt = debt (millions); 10 m shares."""
    dates = pd.to_datetime(["2023-12-31", "2024-12-31", "2025-12-31"])
    income = pd.DataFrame({d: {"Total Revenue": 1000.0, "Operating Income": e, "EBITDA": e + 50, "Pretax Income": e,
                               "Tax Provision": e * tax, "Net Income": e * (1 - tax)} for d, e in zip(dates, ebit)})
    balance = pd.DataFrame({d: {"Total Assets": 1500.0, "Stockholders Equity": 1000.0, "Total Debt": debt,
                                "Net PPE": ppe, "Working Capital": 100.0,
                                "Cash And Cash Equivalents": 0.0} for d in dates})
    cash = pd.DataFrame({d: {"Operating Cash Flow": 300.0, "Capital Expenditure": -50.0,
                             "Depreciation And Amortization": 50.0} for d in dates})
    income, balance, cash = income * 1e6, balance * 1e6, cash * 1e6
    info = {"symbol": "TST", "sector": "Basic Materials", "industry": industry, "shares_outstanding": 10e6,
            "current_price": 100.0, "market_cap": 1000e6, "beta": 1.0}
    return build_financial_data(company_info=info, price_data=None, income_statement=income, balance_sheet=balance,
                                cash_flow=cash)


@pytest.mark.parametrize("industry, subsector", [
    ("Gold", "precious_metals"), ("Other Precious Metals & Mining", "precious_metals"), ("Copper", "metals_mining"),
    ("Other Industrial Metals & Mining", "metals_mining"), ("Steel", "steel"), ("Coking Coal", "steel"),
    ("Chemicals", "commodity_chemicals"), ("Agricultural Inputs", "commodity_chemicals"),
    ("Specialty Chemicals", "specialty_chemicals"), ("Building Materials", "building_materials"),
    ("Lumber & Wood Production", "paper_packaging"), ("Packaging & Containers", "paper_packaging"),
    ("", "specialty_chemicals")])
def test_subsector_from_the_industry(model, industry, subsector):
    assert model.detect_subsector("ZZZZ", company_info={"industry": industry, "sector": "Basic Materials"}) == subsector


def test_packaging_goes_to_materials(data_loader):
    factory = ValuationFactory(data_loader)
    assert factory.get_model_key("Consumer Cyclical", "Packaging & Containers") == "Materials"
    assert factory.get_model_key("Industrials", "Specialty Industrial Machinery") == "Manufacturing"


def test_mine_nav_by_hand(model):
    # Average margin 30 % -> EBIT 300, after 25 % tax 225. Annuity 10 years at 10 %: 6.144567.
    # EV 1382.5276 - debt 100 = 1282.5276; / 10 shares = 128.25.
    options = {"methods": ["mine_nav"], "discount_rate": 0.10, "mine_life": 10}
    nav = model.get_valuation("TST", _company(), **options)["valuation_methods"]["mine_nav"]
    assert nav["annual_cash_flow"] == pytest.approx(225e6)
    assert nav["value_per_share"] == pytest.approx(128.2528, abs=1e-3)
    # Price +10 % adds 100 of revenue at no cost: EBIT 400 -> 300 after tax.
    up = model.get_valuation("TST", _company(), **options, commodity_price_change=0.10)["valuation_methods"]["mine_nav"]
    assert up["annual_cash_flow"] == pytest.approx(300e6)
    low = model.get_valuation("TST", _company(), **options, commodity_price_change=-0.40)["valuation_methods"]["mine_nav"]
    assert low["value_per_share"] is None


def _dcf(model, data=None, **options):
    options = {"discount_rate": 0.10, "terminal_growth": 0.0, "revenue_growth": 0.0, "price_swing": 0.0, **options}
    return model.get_valuation("TST", data or _company(), methods=["dcf"], **options)["valuation_methods"]["dcf"]


def test_scenario_dcf_by_hand(model):
    # No growth: 225 a year for ever at 10 % = 2250. Cash arrives in the middle of each year: x 1.1 ^ 0.5
    # = 2359.82; less debt 100 = 2259.82; 225.98 per share.
    assert _dcf(model)["value_per_share"] == pytest.approx(225.982, abs=1e-3)
    # Swing 10 %: EBIT 200 / 300 / 400 -> 150 / 225 / 300 after tax; the average is the base again.
    dcf = _dcf(model, price_swing=0.10)
    assert [s["value_per_share"] for s in dcf["scenarios"]] == pytest.approx([147.321, 225.982, 304.643], abs=1e-3)
    assert dcf["value_per_share"] == pytest.approx(225.982, abs=1e-3)


def test_growth_needs_capital(model):
    # Capital 900 PP&E + 100 working capital = 1000 = 1.0 of revenue. At 2 % growth for ever:
    # FCFF margin = 22.5 % - 0.02 / 1.02 x 1.0 = 20.5392 %; EV = 1000 x 1.02 x 0.205392 / 0.08 = 2618.75.
    dcf = _dcf(model, revenue_growth=0.02, terminal_growth=0.02)
    assert dcf["capital_per_revenue"] == pytest.approx(1.0)
    assert dcf["value_per_share"] == pytest.approx((2618.75 * 1.1 ** 0.5 - 100) / 10)


def test_scenario_value_is_never_below_zero(model):
    # Debt 1600: the low scenario, 1573.2 - 1600 < 0, counts as zero, not as a loss.
    dcf = _dcf(model, _company(debt=1600.0), price_swing=0.10)
    assert [s["value_per_share"] for s in dcf["scenarios"]] == pytest.approx([0.0, 75.982, 154.643], abs=1e-3)
    assert dcf["value_per_share"] == pytest.approx(0.5 * 75.982 + 0.25 * 154.643, abs=1e-3)
    assert _dcf(model, _company(debt=9000.0))["value_per_share"] is None


def test_low_tax_rate_is_not_carried_forward(model):
    result = model.get_valuation("TST", _company(tax=0.02), methods=["mine_nav"], discount_rate=0.10, mine_life=10)
    assert result["valuation_methods"]["mine_nav"]["annual_cash_flow"] == pytest.approx(300e6 * 0.79)
    assert any("federal rate" in note for note in result["notes"])


def test_commodity_growth_is_not_extrapolated(model):
    for industry, extrapolated in (("Gold", False), ("Specialty Chemicals", True)):
        data = _company(industry)
        data["income_statement"].loc["revenue" if "revenue" in data["income_statement"].index else "Total Revenue"] = (
            [1000e6, 1100e6, 1210e6] if data["income_statement"].columns[0] < data["income_statement"].columns[-1]
            else [1210e6, 1100e6, 1000e6])
        growth = model.get_valuation("TST", data)["assumptions"]["revenue_growth"]
        assert (growth == pytest.approx(0.10)) is extrapolated, (industry, growth)


def test_miners_have_no_perpetual_earnings_power(model):
    for subsector in model.SUBSECTORS:
        methods, miner = model.get_available_methods(subsector), subsector in ("precious_metals", "metals_mining")
        assert ("mine_nav" in methods) is miner and ("earnings_power" in methods) is not miner
        weights = model.get_default_weights(subsector)
        assert sum(w for k, w in weights.items() if k != "sum_of_parts") == pytest.approx(1.0)
        assert set(methods) == set(weights)
