"""Utilities model: subsectors and the rate base method against a hand calculation (offline)."""

import pandas as pd
import pytest

from StockAnalysisSystem.src.utils.financial_data import build_financial_data
from StockAnalysisSystem.src.valuation.sector_factor import ValuationFactory
from StockAnalysisSystem.src.valuation.sector_specific.energy_sector import EnergySectorValuation
from StockAnalysisSystem.src.valuation.sector_specific.utilities import UtilitiesValuation


@pytest.fixture
def model(data_loader):
    return UtilitiesValuation(data_loader)


def _company(industry="Utilities - Regulated Electric", ppe=(1000.0, 1050.0, 1100.0), deferred=100.0):
    """Net debt 600, 10 m shares, operating margin 25 % on revenue 400 (all in millions)."""
    dates = pd.to_datetime(["2023-12-31", "2024-12-31", "2025-12-31"])
    income = pd.DataFrame({d: {"Total Revenue": 400.0, "Operating Income": 100.0, "EBITDA": 150.0,
                               "Pretax Income": 80.0, "Tax Provision": 20.0, "Net Income": 60.0} for d in dates})
    balance = pd.DataFrame({d: {"Total Assets": 1300.0, "Stockholders Equity": 450.0, "Total Debt": 600.0,
                                "Net PPE": p, "Non Current Deferred Taxes Liabilities": deferred,
                                "Cash And Cash Equivalents": 0.0, "Working Capital": 0.0}
                            for d, p in zip(dates, ppe)})
    cash = pd.DataFrame({d: {"Operating Cash Flow": 120.0, "Capital Expenditure": -150.0, "Cash Dividends Paid": -40.0,
                             "Depreciation And Amortization": 50.0} for d in dates})
    info = {"symbol": "TST", "sector": "Utilities", "industry": industry, "shares_outstanding": 10e6,
            "current_price": 50.0, "market_cap": 500e6, "beta": 0.6}
    return build_financial_data(company_info=info, price_data=None, income_statement=income * 1e6,
                                balance_sheet=balance * 1e6, cash_flow=cash * 1e6)


def _rate_base(model, data=None, **options):
    options = {"allowed_roe": 0.10, "authorized_equity_ratio": 0.5, "cost_of_equity": 0.08, "rate_base_growth": 0.05,
               "terminal_growth": 0.02, "forecast_years": 3, **options}
    result = model.get_valuation("TST", data or _company(), methods=["regulated_asset_base"], **options)
    return result["valuation_methods"]["regulated_asset_base"]


@pytest.mark.parametrize("industry, subsector", [
    ("Utilities - Regulated Electric", "regulated_electric"), ("Utilities - Regulated Gas", "regulated_gas"),
    ("Utilities - Regulated Water", "regulated_water"), ("Utilities - Diversified", "diversified"),
    ("Utilities - Independent Power Producers", "independent_power"), ("Utilities - Renewable", "renewables"),
    ("Multi-Utilities", "diversified"), ("Gas Utilities", "regulated_gas"), ("", "regulated_electric")])
def test_subsector_from_the_industry(data_loader, model, industry, subsector):
    info = {"industry": industry, "sector": "Utilities"}
    assert model.detect_subsector("ZZZZ", company_info=info) == subsector
    assert ValuationFactory(data_loader).get_default_subsector("ZZZZ", "Utilities", {}, info) == subsector


def test_rate_base_by_hand(model):
    # Rate base 1100 - 100 = 1000, equity half = 500. ROE 10 %, Ke 8 %, growth 5 % for 3 years, then 2 %.
    # Payouts 500 x 5 % = 25, 26.25, 27.5625: PV 23.1481 + 22.5051 + 21.8800 = 67.5333.
    # Equity after 3 years 578.8125 x (10 % - 2 %) / (8 % - 2 %) = 771.75; PV 612.6400. Equity part 680.1733.
    # EV = 500 of debt funding + 680.1733 = 1180.1733; less debt 600 = 580.1733; / 10 = 58.02.
    method = _rate_base(model)
    assert method["rate_base"] == pytest.approx(1000e6)
    assert [p["payout"] for p in method["projections"]] == pytest.approx([25e6, 26.25e6, 27.5625e6])
    assert method["value_of_regulated_equity"] == pytest.approx(680.1733e6, rel=1e-5)
    assert method["value_per_share"] == pytest.approx(58.0173, abs=1e-3)


def test_growth_adds_value_only_above_the_cost_of_equity(model):
    fair = [_rate_base(model, allowed_roe=0.08, rate_base_growth=g)["value_per_share"] for g in (0.0, 0.05, 0.10)]
    assert fair == pytest.approx([40.0] * 3)  # equity is worth its book: 1000 - 600 = 400
    above = [_rate_base(model, rate_base_growth=g)["value_per_share"] for g in (0.0, 0.05, 0.10)]
    assert above[0] < above[1] < above[2]


def test_rate_base_growth_comes_from_net_ppe(model):
    grown = model.get_valuation("TST", _company(ppe=(1000.0, 1050.0, 1102.5)))["assumptions"]
    assert grown["rate_base_growth"] == pytest.approx(0.05) and grown["parameter_sources"]["rate_base_growth"] == "derived"
    fast = model.get_valuation("TST", _company(ppe=(500.0, 700.0, 1100.0)))["assumptions"]
    assert fast["rate_base_growth"] == pytest.approx(0.08)


def test_power_producer_is_not_valued_as_a_regulated_company(model):
    result = model.get_valuation("TST", _company("Utilities - Independent Power Producers"))
    assert set(result["valuation_methods"]) == {"dcf", "relative"}
    assert len(result["valuation_methods"]["dcf"]["scenarios"]) == 3
    assert "allowed_roe" not in result["assumptions"]
    assert result["valuation_methods"]["relative"]["multiples"]["ev_sales"]["weight"] == 0


def test_energy_model_has_no_utilities_left(model):
    assert "utilities" not in EnergySectorValuation.SUBSECTORS
    assert "regulated_asset_base" not in EnergySectorValuation.METHODS
    assert model.normalize_subsector("utilities") == "regulated_electric"
    for subsector in model.SUBSECTORS:
        weights = model.get_default_weights(subsector)
        assert set(weights) == set(model.get_available_methods(subsector)) and sum(weights.values()) == pytest.approx(1)
