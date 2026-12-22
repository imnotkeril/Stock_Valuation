"""Macro context (offline, SPEC F29)."""

from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src import navigation as nav
from StockAnalysisSystem.src.industry.universe import SECTOR_ETFS
from StockAnalysisSystem.src.utils import macro
from StockAnalysisSystem.src.utils.data_loader import DataLoader

MAIN = str(Path(__file__).resolve().parents[1] / "src" / "main.py")


def _index(growth, months=40):
    """Monthly index growing by ``growth(i)`` (fraction per month), ending last month."""
    dates = pd.date_range(end=pd.Timestamp.now().normalize().replace(day=1) - pd.DateOffset(months=1),
                          periods=months, freq="MS")
    return pd.Series([1 + growth(i) for i in range(months)], index=dates).cumprod() * 100


def faster(i):
    return 0.001 + i * 0.0001


def slower(i):
    return 0.006 - i * 0.0001


def test_probability_matches_the_new_york_fed_table():
    assert macro.recession_probability(0.74882) == pytest.approx(0.1569, abs=5e-5)
    assert macro.recession_probability(-1) > 0.5 > macro.recession_probability(0)


def test_history_uses_monthly_average_and_skips_the_running_month():
    days = pd.date_range("2026-10-01", "2026-12-10", freq="D")
    spread = pd.Series([{10: 0.9, 11: 0.7, 12: -5}[d.month] for d in days], index=days)
    history = macro.recession_history(spread, today="2026-12-10")
    assert [str(m) for m in history.index] == ["2026-10", "2026-11"]
    assert history["spread"].tolist() == pytest.approx([0.9, 0.7])
    assert history["probability"].iloc[0] < history["probability"].iloc[1]


@pytest.mark.parametrize("growth, inflation, phase", [
    (faster, faster, macro.OVERHEAT), (faster, slower, macro.RECOVERY),
    (slower, faster, macro.STAGFLATION), (slower, slower, macro.SLOWDOWN)])
def test_regime_quadrants(growth, inflation, phase):
    regime = macro.current_regime(macro.regime_path(_index(growth), _index(inflation)))
    assert regime.phase == phase and regime.clear


def test_flat_growth_is_not_clear_and_short_history_gives_none():
    regime = macro.current_regime(macro.regime_path(_index(lambda i: 0.002), _index(faster)))
    assert not regime.clear
    assert macro.current_regime(macro.regime_path(_index(faster, 14), _index(faster, 14))) is None


def test_one_missing_month_is_bridged_two_are_not():
    full = _index(faster)
    pd.testing.assert_series_equal(macro.yearly_change(full.drop(full.index[-3])), macro.yearly_change(full), atol=0.05)
    assert len(macro.yearly_change(full.drop(full.index[-4:-2]))) < len(macro.yearly_change(full))


def test_tilts_name_known_sectors_once():
    for led, lagged in macro.SECTOR_TILTS.values():
        assert set(led + lagged) <= set(SECTOR_ETFS) and not set(led) & set(lagged)
    table = macro.tilt_table()
    assert list(table.index) == list(SECTOR_ETFS) and table.at["Energy", macro.STAGFLATION] == "Led"
    assert (table.loc["Real Estate"] == "").all()


@pytest.fixture
def fred(monkeypatch):
    days = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=500)
    data = {"T10Y2Y": pd.Series(0.2, index=days), "T10Y3M": pd.Series(0.74882, index=days),
            "INDPRO": _index(faster), "CPIAUCSL": _index(slower)}
    monkeypatch.setattr(DataLoader, "get_fred_series",
                        lambda self, code, **k: data[code].to_frame(code) if code in data else pd.DataFrame())
    st.cache_data.clear()
    yield data
    st.cache_data.clear()


def _macro_view():
    at = AppTest.from_file(MAIN, default_timeout=180)
    at.run()
    at.sidebar.radio(key=nav.NAV_KEY).set_value(nav.SECTOR_ANALYSIS).run()
    at.segmented_control(key="sector_view").set_value("Macro context").run()
    assert not at.exception
    return at


def test_home_and_sector_page_show_macro(fred):
    home = AppTest.from_file(MAIN, default_timeout=180)
    home.run()
    values = {m.label: m.value for m in home.metric}
    assert values["Recession probability"] == "16%" and values["10Y minus 3M"] == "+0.75 pp"
    assert values["Regime"] == macro.RECOVERY

    at = _macro_view()
    assert len(at.get("plotly_chart")) == 2 and not at.warning
    assert any("does not change any fair value" in i.value for i in at.info)


def test_partial_and_missing_data(fred):
    del fred["INDPRO"], fred["T10Y2Y"]
    at = _macro_view()
    values = {m.label: m.value for m in at.metric}
    assert values["Regime"] == "N/A" and values["10Y minus 2Y"] == "N/A" and values["Recession probability"] == "16%"
    assert any("Industrial production" in c.value for c in at.caption)
    fred.clear()
    at.run()
    assert any("not available right now" in w.value for w in at.warning) and len(at.dataframe) == 1
