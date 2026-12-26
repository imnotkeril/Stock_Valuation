"""Groups of similar companies and closest companies (offline, SPEC F48)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src import navigation as nav
from StockAnalysisSystem.src.pages.screening import similar_view as view
from StockAnalysisSystem.src.scoring import similar
from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.tests.test_scoring import _market

MAIN = str(Path(__file__).resolve().parents[1] / "src" / "main.py")


def _two_kinds(count=30, sector="Industrials"):
    """Half large steady dividend payers (A..), half small volatile companies (B..)."""
    rng = np.random.default_rng(1)
    rows = {}
    for number in range(count):
        big = number < count // 2
        base = {"market_cap": 100e9, "operating_margin": 0.3, "net_margin": 0.3, "revenue_growth_3y": 0.03,
                "earnings_yield": 0.07, "debt_to_assets": 0.4, "equity_to_assets": 0.4, "volatility_1y": 0.2,
                "dividend_yield": 0.03} if big else \
               {"market_cap": 5e9, "operating_margin": 0.05, "net_margin": 0.05, "revenue_growth_3y": 0.2,
                "earnings_yield": 0.01, "debt_to_assets": 0.1, "equity_to_assets": 0.7, "volatility_1y": 0.6,
                "dividend_yield": 0.0}
        rows[f"{'A' if big else 'B'}{number}"] = {k: v * rng.uniform(0.9, 1.1) for k, v in base.items()} | {"sector": sector}
    return pd.DataFrame.from_dict(rows, orient="index")


def test_two_kinds_of_companies_are_separated_and_described():
    result = similar.group_companies(_two_kinds(), "Industrials")
    groups = result["groups"]
    kinds = pd.crosstab(groups, groups.index.str[0])
    assert (kinds.min(axis=1) == 0).all()  # no group mixes the two kinds
    assert groups["A0"] == 1  # group 1 holds the largest companies
    assert result["medians"].loc[1, "market_cap"] > result["medians"].iloc[-1]["market_cap"]
    assert result["stable"]


def test_same_data_gives_same_groups_in_any_row_order():
    cards = _two_kinds()
    first = similar.group_companies(cards, "Industrials")["groups"]
    shuffled = similar.group_companies(cards.sample(frac=1, random_state=3), "Industrials")["groups"]
    pd.testing.assert_series_equal(first, shuffled)


def test_random_numbers_are_reported_as_blurry():
    cards = _two_kinds(60)
    rng = np.random.default_rng(5)
    for column in similar.characteristics("Industrials"):
        cards[column] = rng.uniform(0, 1, len(cards))
    assert not similar.group_companies(cards, "Industrials")["stable"]


def test_missing_data_and_small_sectors():
    cards = _two_kinds()
    cards.loc["A0", ["earnings_yield", "operating_margin"]] = None
    cards.loc["A1", "earnings_yield"] = np.inf  # one gap is accepted
    result = similar.group_companies(cards, "Industrials")
    assert "A0" not in result["groups"].index and "A1" in result["groups"].index and result["left_out"] == 1
    assert similar.closest_companies(cards, "A0").empty
    assert "A0" not in similar.closest_companies(cards, "A1", 40).index
    assert similar.group_companies(cards.head(19), "Industrials")["groups"].empty
    assert similar.group_companies(cards, "Energy")["groups"].empty


def test_closest_companies_are_of_the_same_kind_and_distance_is_in_places():
    cards = _two_kinds()
    closest = similar.closest_companies(cards, "A0")
    assert len(closest) == 10 and closest.index.str.startswith("A").all() and closest.is_monotonic_increasing
    ranks = similar.characteristic_ranks(cards, "Industrials")
    other = closest.index[0]
    assert closest.iloc[0] == pytest.approx((ranks.loc["A0"] - ranks.loc[other]).abs().mean() * 100)


def test_description_words():
    ranks = pd.Series({"market_cap": 0.9, "debt_to_assets": 0.2, "dividend_yield": 0.55, "volatility_1y": np.nan})
    assert similar.describe(ranks) == "Large, low debt"
    assert similar.describe(pd.Series({"market_cap": 0.5})) == "Close to the sector average"


@pytest.mark.parametrize("sector", ["Financials", "Real Estate", "Technology"])
def test_characteristics_have_words_and_labels(sector):
    keys = similar.characteristics(sector)
    assert len(keys) == 7 and set(keys) <= set(similar.WORDS)
    assert all(view.label(key) for key in keys)
    assert ("debt_to_assets" in keys) == (sector == "Technology")


def test_units_on_screen():
    table = view.in_units(pd.DataFrame({"market_cap": [2e9], "dividend_yield": [0.031]}, index=["X"]))
    assert table.loc["X", "Market cap ($B)"] == pytest.approx(2) and table.loc["X", "Dividend yield (%)"] == pytest.approx(3.1)


def test_page_shows_groups_and_explains_a_small_sector():
    data = _market(40)
    data["name"] = [f"Company {s}" for s in data.index]
    data["cap_rank"], data["in_sp500"], data["illiquid"] = range(1, 41), False, False
    data["no_fundamentals"], data["fiscal_year_end"] = False, "2025-12-31"
    data.index.name = "symbol"
    UniverseStore().save_snapshot("2026-12-22", data.reset_index().to_dict("records"))
    at = AppTest.from_file(MAIN, default_timeout=180)
    at.run()
    at.sidebar.radio(key=nav.NAV_KEY).set_value(nav.MARKET_SCREENER).run()
    assert not at.exception
    assert any("fewer than 20 companies" in i.value for i in at.info)  # no Technology in this snapshot
    at.selectbox(key="ms_similar_sector").set_value("Industrials").run()
    assert not at.exception and not at.error
    assert any(m.value.startswith("**Group 1**") for m in at.markdown)
    at.selectbox(key="ms_similar_ticker").set_value("T3").run()
    assert not at.exception
    table = next(d.value for d in at.dataframe if "Difference" in d.value.columns)
    assert table["Ticker"].iloc[0] == "T3" and len(table) == 11
