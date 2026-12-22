"""Factor metrics and scorecard: hand-computed values, signs, missing data and ranking rules (SPEC F24)."""

import numpy as np
import pandas as pd
import pytest

from StockAnalysisSystem.src.config import SECTORS
from StockAnalysisSystem.src.scoring import scorecard as sc
from StockAnalysisSystem.src.scoring.metrics import METRIC_INFO, compute_metrics

BASE = {
    "sector": "Industrials", "secondary_class": False, "price": 50.0, "market_cap": 1000.0, "dividend_rate": 1.0,
    "eps_ttm": 4.0, "eps_forward": 5.0, "ma_200": 40.0, "high_52w": 62.5, "volatility_1y": 0.2, "momentum_12_1": 0.1,
    "revenue_0": 800.0, "revenue_1": 700.0, "revenue_3": 100.0, "gross_profit_0": 400.0, "gross_profit_1": 300.0,
    "operating_income_0": 200.0, "interest_expense_0": 20.0, "depreciation_0": 30.0,
    "net_income_0": 120.0, "net_income_1": 90.0, "net_income_2": 80.0, "net_income_3": 20.0,
    "total_assets_0": 1100.0, "total_assets_1": 900.0, "total_assets_2": 850.0, "total_assets_3": 800.0,
    "equity_0": 500.0, "equity_1": 300.0, "long_term_debt_0": 200.0, "long_term_debt_1": 200.0, "current_debt_0": 50.0,
    "current_debt_1": 60.0, "cash_0": 150.0, "current_assets_0": 300.0, "current_assets_1": 200.0,
    "current_liabilities_0": 150.0, "current_liabilities_1": 150.0, "operating_cash_flow_0": 150.0, "capex_0": 50.0,
    "buybacks_0": 30.0, "diluted_shares_0": 98.0, "diluted_shares_1": 100.0,
}


def _snapshot(*rows):
    frame = pd.DataFrame([{**BASE, **row} for row in rows])
    frame.index = [f"T{i}" for i in range(len(rows))]
    return frame


def _market(count=40, sector="Industrials", seed=0):
    rng = np.random.default_rng(seed)
    return _snapshot(*({"sector": sector, "net_income_0": rng.normal(100, 40), "volatility_1y": rng.uniform(.1, .6),
                        "market_cap": rng.uniform(500, 5000), "momentum_12_1": rng.normal(0, .2)}
                       for _ in range(count)))


def test_metrics_match_hand_calculation():
    m = compute_metrics(_snapshot({})).iloc[0]
    expected = {
        "roe": 120 / 400, "roa": 120 / 1000, "roic": 200 * 0.79 / (250 + 500 - 150), "gross_profitability": 0.4,
        "operating_margin": 0.25, "net_margin": 0.15, "earnings_yield": 0.12, "ffo_yield": 0.15, "fcf_yield": 0.10,
        "book_to_price": 0.5, "ebit_ev": 200 / 1100, "sales_ev": 800 / 1100, "revenue_growth_3y": 1.0,
        "profit_growth_3y": 0.1, "margin_change_3y": 0.15 - 0.2, "forward_eps_growth": 0.25,
        "debt_to_assets": 250 / 1100, "interest_coverage": 10.0, "current_ratio": 2.0, "equity_to_assets": 500 / 1100,
        "dividend_yield": 0.02, "net_buyback_yield": 0.03, "share_change_1y": -0.02, "accruals": -0.03,
        "cash_return": 0.15, "price_to_200d": 0.25, "from_high_52w": -0.2, "piotroski": 8.0,
    }
    for key, value in expected.items():  # F-score: only asset turnover fell (800/1100 < 700/900)
        assert m[key] == pytest.approx(value), key


def test_missing_and_meaningless_inputs_stay_missing():
    m = compute_metrics(_snapshot({"equity_0": -10.0, "interest_expense_0": None, "capex_0": None,
                                   "eps_ttm": -1.0, "diluted_shares_0": 1000.0, "gross_profit_1": None})).iloc[0]
    for key in ("roe", "book_to_price", "interest_coverage", "fcf_yield", "forward_eps_growth", "share_change_1y",
                "piotroski"):
        assert np.isnan(m[key]), key


def test_gross_profit_derived_from_cost_and_total_debt_fallback():
    m = compute_metrics(_snapshot({"gross_profit_0": None, "cost_of_revenue_0": 500.0, "long_term_debt_0": None,
                                   "long_term_debt_total_0": 170.0})).iloc[0]
    assert m["gross_profitability"] == pytest.approx(0.3)
    assert m["debt_to_assets"] == pytest.approx(220 / 1100)


def test_percentile_orientation_and_ties():
    assert sc.percentile(pd.Series([1.0, 2.0, 2.0, None])).tolist()[:3] == pytest.approx([100 / 6, 200 / 3, 200 / 3])
    assert sc.percentile(pd.Series([1.0, 2.0]), higher_is_better=False).tolist() == [75.0, 25.0]


@pytest.mark.parametrize("field, better, worse, block", [
    ("interest_expense_0", 5.0, 150.0, "safety"),  # high coverage is safe (the source project had it inverted)
    ("volatility_1y", 0.05, 0.9, "safety"),
    ("operating_cash_flow_0", 300.0, 10.0, "earnings_quality"),
    ("dividend_rate", 5.0, 0.0, "shareholder_yield"),
    ("momentum_12_1", 0.9, -0.9, "momentum"),
])
def test_direction_of_blocks(field, better, worse, block):
    market = _market()
    market.loc["T0"] = market.loc["T1"]
    market.loc["T0", field], market.loc["T1", field] = better, worse
    scores = sc.build_scorecard(market)
    assert scores.loc["T0", block] > scores.loc["T1", block]


def test_small_sector_is_ranked_against_the_market():
    metrics = pd.DataFrame({"roe": np.arange(30.0)})
    sectors = pd.Series(["Energy"] * 25 + ["Utilities"] * 5)
    ranks = sc.metric_percentiles(metrics, sectors)["roe"]
    assert ranks[24] == pytest.approx(98)  # best of 25 in its own sector
    assert ranks[25] == pytest.approx(25.5 / 30 * 100)  # market-wide rank, although last in its sector


def test_company_without_statements_gets_no_rating():
    market = _market()
    statements = [c for c in market.columns if c[-2:] in ("_0", "_1", "_2", "_3")]
    market.loc["T0", statements] = np.nan
    scores = sc.build_scorecard(market)
    assert np.isnan(scores.loc["T0", "rating"]) and scores.loc["T0", "momentum"] > 0
    assert scores.loc["T0", "coverage"] < 0.5
    assert scores["rating"].notna().sum() == 39


def test_thin_data_gives_blocks_but_no_rating():
    market = _market()
    history = ["revenue_3", "net_income_3", "net_income_2", "net_income_1", "eps_ttm", "diluted_shares_1",
               "gross_profit_0", "operating_income_0"]
    market.loc["T0", history] = np.nan
    row = sc.build_scorecard(market).loc["T0"]
    assert row[list(sc.BLOCKS)].notna().sum() >= sc.MIN_BLOCKS
    assert row["coverage"] < sc.MIN_COVERAGE and np.isnan(row["rating"])


def test_secondary_classes_are_not_scored():
    market = _market()
    market.loc["T3", "secondary_class"] = True
    assert "T3" not in sc.build_scorecard(market).index


def test_financials_use_their_own_metrics():
    scores = sc.build_scorecard(_market(sector="Financials"))
    assert scores["earnings_quality"].isna().all()
    assert scores["rating"].notna().all()
    layout = sc.block_metrics("Financials")
    assert not {"fcf_yield", "ebit_ev", "current_ratio", "interest_coverage"} & {m for v in layout.values() for m in v}


def test_scores_stay_in_range_and_order():
    scores = sc.build_scorecard(_market())
    columns = [*sc.BLOCKS, "rating", "sector_rating", *(f"profile_{p}" for p in sc.PROFILES)]
    assert scores[columns].min().min() >= 0 and scores[columns].max().max() <= 100
    assert scores["rating"].median() == pytest.approx(50)


def test_income_profile_lists_dividend_payers_only():
    market = _market()
    market.loc["T0", "dividend_rate"] = 0.5  # 1 %
    scores = sc.build_scorecard(market)
    assert np.isnan(scores.loc["T0", "profile_Income"]) and scores.loc["T0", "rating"] > 0
    assert scores["profile_Income"].notna().sum() == 39


def test_configuration_is_consistent():
    assert sum(sc.DEFAULT_WEIGHTS.values()) == pytest.approx(1)
    assert set(sc.DEFAULT_WEIGHTS) == set(sc.BLOCKS) == set(sc.BLOCK_LABELS)
    for _, weights in sc.PROFILES.values():
        assert sum(weights.values()) == pytest.approx(1) and set(weights) <= set(sc.BLOCKS)
    assert set(sc.SECTOR_BLOCKS) <= set(SECTORS)
    for sector in SECTORS:
        assert {m for names in sc.block_metrics(sector).values() for m in names} <= set(METRIC_INFO)
