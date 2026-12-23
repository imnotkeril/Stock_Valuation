"""Share count of companies with several share classes (offline)."""

import pandas as pd
import pytest

from StockAnalysisSystem.src.utils.financial_data import build_financial_data, company_share_count
from StockAnalysisSystem.src.valuation.base_valuation import BaseValuation


def _balance(shares):
    return pd.DataFrame({pd.Timestamp("2025-12-31"): {"Ordinary Shares Number": shares}})


@pytest.mark.parametrize("name, reported, implied, on_balance, expected", [
    ("two classes (Alphabet)", 5.888e9, 12.294e9, 12.088e9, 12.294e9),
    ("balance in class A units (Berkshire)", 1.404e9, 2.125e9, 1.4e6, 2.125e9),
    ("no balance count", 1.723e9, 1.864e9, None, 1.864e9),
    ("partnership units (Charter)", 0.114e9, 0.179e9, 0.127e9, 0.114e9),
    ("partnership units (Simon Property)", 0.322e9, 0.379e9, 0.325e9, 0.322e9),
    ("one class", 14.5e9, 14.51e9, 14.7e9, 14.5e9),
    ("market cap below the count", 1.0e9, 0.9e9, 1.0e9, 1.0e9),
])
def test_company_share_count(name, reported, implied, on_balance, expected):
    info = {"shares_outstanding": reported, "current_price": 100.0, "market_cap": implied * 100.0}
    balance = None if on_balance is None else _balance(on_balance)
    assert company_share_count(info, balance) == pytest.approx(expected), name


def test_count_uses_the_price_of_the_quote_not_the_latest_close():
    prices = pd.DataFrame({"Close": [50.0, 80.0]}, index=pd.date_range("2026-01-01", periods=2))
    info = {"shares_outstanding": 10.0, "current_price": 100.0, "market_cap": 1000.0}
    data = build_financial_data(company_info=info, price_data=prices)
    assert data["market_data"]["share_price"] == 80.0
    assert data["market_data"]["shares_outstanding"] == 10.0


def test_missing_inputs_keep_the_reported_count():
    assert company_share_count({"shares_outstanding": 5.0}) == 5.0
    assert company_share_count({"market_cap": 100.0, "current_price": 10.0}) is None


def test_equity_is_divided_by_all_classes():
    info = {"shares_outstanding": 50.0, "current_price": 10.0, "market_cap": 1000.0}
    data = build_financial_data(balance_sheet=_balance(99.0), company_info=info)
    assert BaseValuation()._per_share(2000.0, data) == pytest.approx(20.0)
