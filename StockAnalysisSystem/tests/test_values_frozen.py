"""
Frozen results of the valuation models on offline data (SPEC V5, rule R1).

Features of V5 show, explain and store values; none of them may move a value. Change these numbers only in a task
whose goal is the valuation method itself, and say so in the changelog. AAPL is recorded data, the others are synthetic.
"""

import pytest

from StockAnalysisSystem.src.utils.data_loader import DataLoader
from StockAnalysisSystem.src.utils.financial_data import build_financial_data
from StockAnalysisSystem.src.valuation.base_valuation import METHOD_VERSION, RECOMMENDATION_THRESHOLDS
from StockAnalysisSystem.src.valuation.sector_factor import ValuationFactory

FROZEN = {'AAPL': {'fair': 121.6928684,
          'upside': -34.02474907,
          'color': '#faa1a4',
          'confidence': 'High',
          'weights': {'dcf': 0.5, 'pe_multiple': 0.25, 'ev_ebitda': 0.25},
          'methods': {'dcf': 109.7379827, 'pe_multiple': 136.4173575, 'ev_ebitda': 130.878151}},
 'JPM': {'fair': 86.22138142,
         'upside': -28.14884881,
         'color': '#faa1a4',
         'confidence': 'High',
         'weights': {'excess_return': 0.35, 'justified_pb': 0.25, 'pe_multiple': 0.2, 'dividend_discount': 0.2},
         'methods': {'excess_return': 92.67379522,
                     'justified_pb': 87.41384711,
                     'pe_multiple': 81.93103448,
                     'dividend_discount': 77.72942211}},
 'XOM': {'fair': 73.93142853,
         'upside': -46.42650107,
         'color': '#b0bec5',
         'confidence': 'Low',
         'weights': {'dcf': 0.3636363636,
                     'sum_of_parts': 0.2727272727,
                     'relative': 0.2272727273,
                     'dividend_discount': 0.1363636364},
         'methods': {'dcf': 95.4042046,
                     'sum_of_parts': 54.09772835,
                     'relative': 81.62372093,
                     'dividend_discount': 43.51760538}},
 'NEE': {'fair': 46.60597563,
         'upside': -48.21558263,
         'color': '#faa1a4',
         'confidence': 'Medium',
         'weights': {'regulated_asset_base': 0.5, 'dividend_discount': 0.25, 'relative': 0.25},
         'methods': {'regulated_asset_base': 54.18877844, 'dividend_discount': 29.28334565, 'relative': 48.763}},
 'PLD': {'fair': 53.35712781,
         'upside': -19.15586696,
         'color': '#b0bec5',
         'confidence': 'Low',
         'weights': {'nav': 0.35, 'ffo_multiple': 0.3, 'dcf': 0.2, 'dividend_discount': 0.15},
         'methods': {'nav': 52.29391304,
                     'ffo_multiple': 80.31913043,
                     'dcf': 23.86758827,
                     'dividend_discount': 41.23334306}}}


def frozen_view(ticker):
    """The numbers of one valuation, without any wording."""
    loader = DataLoader()
    info = loader.get_company_info(ticker)
    prices = loader.get_historical_prices(ticker, "2015-01-01", "2030-01-01")
    statements = {name: loader.get_financial_statements(ticker, kind, "annual") for name, kind in
                  (("income_statement", "income"), ("balance_sheet", "balance"), ("cash_flow", "cash"))}
    data = build_financial_data(company_info=info, price_data=prices, **statements)
    result = ValuationFactory().get_company_valuation(ticker, sector=info["sector"], financial_data=data)
    weights = result["valuation_summary"]["weights"]
    return {
        "fair": result["value_per_share"], "upside": result["potential_upside"],
        "color": result["recommendation"]["color"], "confidence": result["recommendation"].get("confidence"),
        "weights": weights,
        "methods": {key: result["valuation_methods"][key]["value_per_share"] for key in weights},
    }


@pytest.mark.parametrize("ticker", ["AAPL", "JPM", "XOM", "NEE", "PLD"])
def test_values_do_not_move(ticker):
    view, frozen = frozen_view(ticker), FROZEN[ticker]
    assert (view["color"], view["confidence"]) == (frozen["color"], frozen["confidence"])
    assert view["fair"] == pytest.approx(frozen["fair"], rel=1e-6)
    assert view["upside"] == pytest.approx(frozen["upside"], rel=1e-6)
    assert view["weights"] == pytest.approx(frozen["weights"], rel=1e-6)
    assert view["methods"] == pytest.approx(frozen["methods"], rel=1e-6)


def test_new_values_need_a_new_method_version():
    """Change this date together with FROZEN: the value history marks the day the method changed."""
    assert METHOD_VERSION == "2026-12-23"


def test_bands_do_not_move():
    assert [band[0] for band in RECOMMENDATION_THRESHOLDS] == [25, 10, -10, -25, float("-inf")]

