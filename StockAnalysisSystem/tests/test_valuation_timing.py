"""Valuation date and non-operating investments (ADR-011), by hand and offline."""

from datetime import date, timedelta

import pandas as pd
import pytest

from StockAnalysisSystem.src.pages.company_analysis.page_helpers import dcf_projection
from StockAnalysisSystem.src.utils.financial_data import build_financial_data
from StockAnalysisSystem.src.valuation import timing
from StockAnalysisSystem.src.valuation.sector_specific.common import run_revenue_dcf
from StockAnalysisSystem.src.valuation.sector_specific.retail_sector import RetailSectorValuation
from StockAnalysisSystem.src.valuation.sector_specific.tech_sector import TechnologySectorValuation

years_since = timing.years_since  # conftest replaces the module attribute


def _company(sector, industry, capex=250.0, **balance_rows):
    """Revenue 1000, EBIT 200, tax 25 %, D&A 50, equity 1000, no debt; 10 m shares. Capex 250 = heavy investment."""
    dates = pd.to_datetime(["2023-12-31", "2024-12-31", "2025-12-31"])
    income = pd.DataFrame({d: {"Total Revenue": 1000.0, "Operating Income": 200.0, "EBITDA": 250.0,
                               "Pretax Income": 200.0, "Tax Provision": 50.0, "Net Income": 150.0} for d in dates})
    balance = pd.DataFrame({d: {"Total Assets": 1500.0, "Stockholders Equity": 1000.0, "Total Debt": 0.0,
                                "Cash And Cash Equivalents": 0.0, **balance_rows} for d in dates})
    cash = pd.DataFrame({d: {"Operating Cash Flow": 200.0, "Capital Expenditure": -capex,
                             "Depreciation And Amortization": 50.0} for d in dates})
    info = {"symbol": "TST", "sector": sector, "industry": industry, "shares_outstanding": 10e6,
            "current_price": 100.0, "market_cap": 1000e6, "beta": 1.0}
    return build_financial_data(company_info=info, price_data=None, income_statement=income * 1e6,
                                balance_sheet=balance * 1e6, cash_flow=cash * 1e6)


def test_flow_timing():
    assert timing.flow_timing(2, None) == [(1.0, 1.0), (1.0, 2.0)] and timing.terminal_time(2, None) == 2
    assert timing.flow_timing(3, 0.0) == [(1.0, 0.5), (1.0, 1.5), (1.0, 2.5)] and timing.terminal_time(3, 0.0) == 2.5
    # 40 % of the first year has passed: 60 % of its cash is still to come, on average in 0.3 years.
    assert timing.flow_timing(2, 0.4) == [pytest.approx((0.6, 0.3)), pytest.approx((1.0, 1.1))]


def test_perpetuity_value_does_not_jump_with_the_calendar():
    # 100 a year for ever at 10 % = 1000 at the start of a year; mid-year flows: 1048.8 on every fiscal year end.
    at_start = run_revenue_dcf(100, [0.0] * 5, [1.0] * 5, 0.10, 0.0, 0.0)["enterprise_value"]
    at_end = run_revenue_dcf(100, [0.0] * 5, [1.0] * 5, 0.10, 0.0, 1.0)["enterprise_value"]
    assert at_start == pytest.approx(1000 * 1.1 ** 0.5) and at_end == pytest.approx(at_start)


def test_years_since_is_limited_to_one_year():
    assert years_since(date.today() - timedelta(days=73)) == pytest.approx(0.2, abs=0.01)
    assert years_since("2001-12-31") == 1.0
    assert years_since(date.today() + timedelta(days=30)) == 0.0 and years_since("unknown") == 0.0


def test_sector_dcf_is_dated_and_counts_investments(data_loader):
    # FCF 150 a year for ever at 10 % = 1500, mid-year x 1.1 ^ 0.5, plus a stake of 30.
    data = _company("Consumer Cyclical", "Specialty Retail", capex=50.0, **{"Long Term Equity Investment": 30.0})
    dcf = RetailSectorValuation(data_loader).get_valuation(
        "TST", data, methods=["dcf"], discount_rate=0.10, terminal_growth=0.0, revenue_growth=0.0,
        forecast_years=5)["valuation_methods"]["dcf"]
    assert dcf["value_per_share"] == pytest.approx((1500 * 1.1 ** 0.5 + 30) / 10)


def test_technology_dcf_follows_the_same_rule(data_loader):
    data = _company("Technology", "Software", capex=50.0, **{"Long Term Equity Investment": 30.0})
    dcf = TechnologySectorValuation(data_loader).tech_sector_dcf(
        "TST", data, discount_rate=0.10, terminal_growth=0.0, growth_rate=0.0, forecast_years=5)
    assert dcf["value_per_share"] == pytest.approx((1500 * 1.1 ** 0.5 + 30) / 10)


@pytest.mark.parametrize("sector, expected", [
    ("Technology", 70.0), ("Industrials", 30.0), ("Utilities", 30.0), ("Real Estate", 0.0), ("Financial Services", 0.0)])
def test_investments_by_sector(sector, expected):
    rows = {"Long Term Equity Investment": 30.0, "Investmentin Financial Assets": 40.0}
    data = _company(sector, "", **rows)
    assert timing.non_operating_investments(data["balance_sheet"], sector) == pytest.approx(expected * 1e6)


def test_sold_investments_are_not_counted():
    data = _company("Technology", "", **{"Long Term Equity Investment": 30.0})
    balance = data["balance_sheet"].copy()
    latest = pd.Timestamp("2025-12-31")
    if latest in balance.columns:
        balance.loc["Long Term Equity Investment", latest] = float("nan")
    else:
        balance.loc[latest, "Long Term Equity Investment"] = float("nan")
    assert timing.non_operating_investments(balance, "Technology") == 0.0


def test_dcf_tab_uses_the_same_dates():
    plain = dcf_projection(100, 0.0, 0.10, 0.0, 5, 0.0, 10)
    dated = dcf_projection(100, 0.0, 0.10, 0.0, 5, 0.0, 10, elapsed=0.0)
    assert dated["value_per_share"] == pytest.approx(plain["value_per_share"] * 1.1 ** 0.5)
