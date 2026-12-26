"""Forecasting page: price models are last, marked as an experiment and measured against "no change" (F74)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src import navigation as nav
from StockAnalysisSystem.src.models.forecasting.time_series import TimeSeriesForecaster
from StockAnalysisSystem.src.pages import forecasting as page

SRC = Path(page.__file__).resolve().parents[1]


def _prices(values):
    return pd.DataFrame({"Close": values}, index=pd.bdate_range("2024-01-02", periods=len(values)))


def _random(n=400, seed=1):
    steps = np.random.default_rng(seed).normal(0, 0.012, n)
    return _prices(100 * np.exp(np.cumsum(steps)))


def test_forecasting_is_last_in_the_menu():
    assert list(nav.PAGES)[-1] == nav.FORECASTING


def test_a_steady_trend_beats_no_change():
    table = TimeSeriesForecaster().compare_with_no_change(_prices(100 * 1.002 ** np.arange(300)), ["linear"], horizon=20)
    row = table.iloc[0]
    assert row["error"] == pytest.approx(0, abs=1e-6)
    assert row["no_change"] == pytest.approx(np.mean(1 - 1.002 ** -np.arange(1.0, 21)))
    assert (row["better"], row["periods"]) == (6, 6)
    assert page.comparison_verdict(table)["outcome"] == "closer"


def test_a_trend_that_turns_loses_to_no_change():
    rising = 100 * 1.004 ** np.arange(200)
    table = TimeSeriesForecaster().compare_with_no_change(_prices(np.r_[rising, np.full(60, rising[-1])]), ["linear"], 60)
    assert table["periods"].iloc[0] == 2
    flat = TimeSeriesForecaster().compare_with_no_change(_prices(np.r_[rising, np.full(60, rising[-1])]), ["linear"], 60, 1)
    assert flat["no_change"].iloc[0] == 0 and flat["error"].iloc[0] > 0.05
    assert page.comparison_verdict(flat)["outcome"] == "worse"


def test_the_tested_period_is_not_seen_by_the_model():
    prices = _random()
    changed = prices.copy()
    changed.iloc[-20:] *= 3
    forecaster, seen = TimeSeriesForecaster(), []
    original = forecaster._run_price_model
    forecaster._run_price_model = lambda close, *args: seen.append(close.copy()) or original(close, *args)
    forecaster.compare_with_no_change(prices, ["random_walk"], 20, max_periods=1)
    forecaster.compare_with_no_change(changed, ["random_walk"], 20, max_periods=1)
    assert len(seen[0]) == 380 and seen[0].equals(seen[1])


def test_several_models_are_judged_by_their_average():
    table = TimeSeriesForecaster().compare_with_no_change(_random(), ["linear", "random_walk"], 20)
    assert set(table["model"]) == {"linear", "random_walk", "average"}
    average = table.set_index("model").loc["average"]
    assert page.comparison_verdict(table)["error"] == average["error"]


def test_no_verdict_on_a_short_history():
    table = TimeSeriesForecaster().compare_with_no_change(_random(150), ["linear"], 126)
    assert table.empty and page.comparison_verdict(table) is None


def _page_script():
    from StockAnalysisSystem.src.pages.forecasting import run_forecasting_page
    run_forecasting_page()


@pytest.mark.parametrize("factor, better, heading", [
    (0.5, 4, "Closer than"), (0.9, 2, "No better than assuming no change"), (2.0, 2, "Worse than assuming no change")])
def test_price_models_are_the_last_tab_and_say_how_they_did(monkeypatch, factor, better, heading):
    monkeypatch.setattr(page, "load_prices", lambda *args: _random(300))
    monkeypatch.setattr(page, "load_company_info", lambda ticker: {"name": "Test"})
    monkeypatch.setattr(TimeSeriesForecaster, "compare_with_no_change", lambda self, prices, models, horizon: pd.DataFrame(
        [{"model": "average", "error": 0.04 * factor, "no_change": 0.04, "better": better, "periods": 5}]))
    app = AppTest.from_function(_page_script, default_timeout=60).run()
    top = [tab.label for tab in app.tabs]
    assert top[0] == "Financial Metrics" and top[1] == "Scenarios"
    assert top[-1] == "Experimental: price models"
    app.button(key="fc_price_run").click().run()
    assert not app.exception
    shown = [box.value for box in list(app.info) + list(app.warning)]
    assert any(heading in text and "if you simply assume" in text for text in shown)


def test_no_other_part_of_the_app_uses_price_forecasts():
    """AC74.2: not in the passport, the valuation or the reports."""
    own = {"forecasting.py", "forecast_charts.py", "forecast_engine.py", "time_series.py", "ml_models.py", "__init__.py"}
    names = ("forecast_price", "forecast_stock_price", "models.forecasting", "run_price_forecast", "pages.forecasting import")
    users = [path.name for path in SRC.rglob("*.py") if path.name not in own
             and any(name in path.read_text(encoding="utf-8") for name in names)]
    assert users == []
