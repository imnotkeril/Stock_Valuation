"""Macro sensitivity, correlations and the market strip (offline, SPEC F41, F42, F44)."""

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src.models import market_links as links
from StockAnalysisSystem.src.pages import home
from StockAnalysisSystem.src.utils.data_loader import DataLoader
from StockAnalysisSystem.tests.offline import OfflineDataLoader

DAYS = pd.bdate_range("2021-12-20", "2026-12-18")  # both ends whole weeks


def _simulated(oil_beta=0.4, dollar_beta=0.0, days=DAYS):
    """A share built from known exposures: market beta 1.2, oil and dollar as given."""
    rng = np.random.default_rng(7)
    n = len(days)
    market, oil, dollar = rng.normal(0.0004, 0.01, n), rng.normal(0, 0.02, n), rng.normal(0, 0.003, n)
    real, inflation = rng.normal(0, 0.05, n), rng.normal(0, 0.03, n)
    share = 1.2 * market + oil_beta * oil + dollar_beta * dollar - 0.02 * real + rng.normal(0, 0.006, n)

    def level(r):
        return pd.Series(100 * np.exp(np.cumsum(r)), index=days)
    factors = {"DCOILWTICO": level(oil), "DTWEXBGS": level(dollar),
               "DFII10": pd.Series(2 + np.cumsum(real), index=days),
               "T10YIE": pd.Series(2 + np.cumsum(inflation), index=days)}
    return level(share), level(market), factors


def test_known_exposures_are_recovered():
    found = links.macro_sensitivity(*_simulated())
    effects = found["effects"]
    assert found["beta"] == pytest.approx(1.2, abs=0.1)
    assert effects.at["DCOILWTICO", "coefficient"] == pytest.approx(0.4, abs=0.05)
    assert effects.at["DCOILWTICO", "effect"] == pytest.approx(0.1 * effects.at["DCOILWTICO", "coefficient"])
    assert effects.at["DCOILWTICO", "clear"] and effects.at["DFII10", "clear"]
    assert effects.at["DFII10", "effect"] < 0
    assert (effects["low"] < effects["effect"]).all() and (effects["effect"] < effects["high"]).all()
    assert found["r2"] > found["r2_market"]


def test_short_history_missing_market_and_constant_factor_give_none():
    share, market, factors = _simulated()
    assert links.macro_sensitivity(share.iloc[-200:], market, factors) is None
    assert links.macro_sensitivity(share, pd.Series(dtype=float), factors) is None
    assert links.macro_sensitivity(share, market, {}) is None
    assert links.macro_sensitivity(share, market, {"DFII10": pd.Series(2.0, index=DAYS)}) is None


def test_missing_factor_is_left_out():
    share, market, factors = _simulated()
    del factors["T10YIE"]
    assert list(links.macro_sensitivity(share, market, factors)["effects"].index) == ["DFII10", "DCOILWTICO", "DTWEXBGS"]


def test_unfinished_week_and_negative_price_are_dropped():
    days = pd.bdate_range("2026-11-02", "2026-12-16")  # ends on a Wednesday
    level = pd.Series(np.arange(len(days)) + 10.0, index=days)
    changes = links.weekly_changes({"a": level}, {})
    assert changes.index[-1] == pd.Timestamp("2026-12-11")
    late = links.weekly_changes({"a": level, "b": level[:"2026-12-04"]}, {})
    assert late.index[-1] == pd.Timestamp("2026-12-04")
    level.loc["2026-11-20"] = -5.0  # oil closed below zero in April 2020
    dates = links.weekly_changes({"a": level}, {}).index
    assert pd.Timestamp("2026-11-20") not in dates and pd.Timestamp("2026-11-27") not in dates


def test_correlation_matrix_and_summary():
    share, market, _ = _simulated()
    rng = np.random.default_rng(1)
    alone = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(DAYS)))), index=DAYS)
    matrix = links.return_correlations({"A": share, "TWIN": share * 2, "ALONE": alone, "NEW": market.iloc[-30:]})
    assert matrix.at["A", "TWIN"] == pytest.approx(1) and abs(matrix.at["A", "ALONE"]) < 0.25
    assert np.isnan(matrix.at["A", "NEW"])  # six common weeks are not enough
    summary = links.correlation_summary(matrix, "A")
    assert summary["closest"][0] == "TWIN" and summary["most_independent"][0] == "ALONE"
    assert links.return_correlations({"A": share}).empty
    assert links.correlation_summary(matrix, "MISSING") is None


def _panel():
    from StockAnalysisSystem.src.pages.company_analysis.macro_panel import render_macro_sensitivity

    render_macro_sensitivity("TEST")


@pytest.fixture
def clear_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def test_panel_shows_effects_and_explains_missing_data(monkeypatch, clear_cache):
    share, market, factors = _simulated()
    prices = {"TEST": share, "SPY": market}
    monkeypatch.setattr(DataLoader, "get_historical_prices",
                        lambda self, ticker, *a, **k: prices[ticker].to_frame("Close"))
    monkeypatch.setattr(DataLoader, "get_fred_series", lambda self, code, **k:
                        factors[code].to_frame(code) if code in factors else pd.DataFrame())
    at = AppTest.from_function(_panel, default_timeout=60).run()
    assert not at.exception
    table = at.dataframe[0].value.set_index("Factor")
    assert table.at["Oil price (WTI)", "Reading"] == "Rises with it"
    assert any("not a forecast" in c.value for c in at.caption)

    del factors["T10YIE"]
    st.cache_data.clear()
    assert any("Expected inflation" in c.value and "Not available" in c.value for c in at.run().caption)
    factors.clear()
    assert any("not available right now" in c.value for c in at.run().caption) and not at.dataframe


def _correlations():
    import streamlit as st

    from StockAnalysisSystem.src.pages.comparison.correlation_view import render_correlations

    render_correlations(st.session_state["closes"], "A")


def test_correlation_view():
    share, market, _ = _simulated()
    at = AppTest.from_function(_correlations, default_timeout=60)
    at.session_state["closes"] = {"A": share, "B": market}
    at.run()
    assert not at.exception and {m.label: m.value for m in at.metric}["Moves most alike"] == "B"
    at.session_state["closes"] = {"A": share}
    at.run()
    assert any("At least two companies" in c.value for c in at.caption) and not at.metric


def test_market_strip(monkeypatch, clear_cache):
    days = pd.bdate_range("2026-12-17", periods=2)
    prices = {"^GSPC": [7000.0, 7070.0], "^VIX": [15.0, 16.5]}
    monkeypatch.setattr(DataLoader, "get_historical_prices", lambda self, ticker, *a, **k: pd.DataFrame(
        {"Close": prices[ticker]}, index=days) if ticker in prices else pd.DataFrame())
    data = home.market_strip()
    assert list(data.index) == ["^GSPC", "^VIX"]
    assert data.at["^GSPC", "change"] == pytest.approx(0.01) and data.at["^VIX", "change"] == pytest.approx(1.5)
    st.cache_data.clear()
    monkeypatch.setattr(DataLoader, "get_historical_prices", OfflineDataLoader.get_historical_prices)
    with pytest.raises(home._NoData):
        home.market_strip()
