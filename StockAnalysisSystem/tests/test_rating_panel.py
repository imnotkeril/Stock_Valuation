"""Rating panel and analyst consensus on the Overview tab (offline, SPEC AC27.1-27.2)."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src import navigation as nav
from StockAnalysisSystem.src.pages.company_analysis import rating_panel
from StockAnalysisSystem.src.scoring.scorecard import build_scorecard
from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.src.utils import consensus
from StockAnalysisSystem.src.utils.data_loader import DataLoader
from StockAnalysisSystem.tests.test_market_screener import snapshot  # noqa: F401 - fixture

MAIN = str(Path(__file__).resolve().parents[1] / "src" / "main.py")
ANALYST = {"target_low": 80, "target_mean": 110, "target_median": 112, "target_high": 140, "rating_mean": 2.1,
           "analysts": 24, "counts": {"strongBuy": 5, "buy": 10, "hold": 7, "sell": 1, "strongSell": 1}}


def _company(ticker: str) -> AppTest:
    at = AppTest.from_file(MAIN, default_timeout=600)
    at.run()
    at.sidebar.radio(key=nav.NAV_KEY).set_value(nav.COMPANY_ANALYSIS).run()
    at.sidebar.text_input(key="ca_search").input(ticker).run()
    assert not at.exception and not at.error
    return at


def test_consensus_figures():
    found = consensus.summarize(ANALYST, price=100, fair_value=90)
    assert found["target_upside"] == pytest.approx(0.10) and found["fair_value_upside"] == pytest.approx(-0.10)
    assert found["rating"] == "Buy" and found["analysts"] == 24 and not found["thin"]
    assert found["spread"] == pytest.approx(60 / 110) and found["counts"]["Hold"] == 7


def test_consensus_gaps():
    assert consensus.summarize({}, 100) == {} and consensus.summarize(None, 100) == {}
    assert consensus.summarize({"counts": dict.fromkeys(consensus.COUNT_LABELS, 0)}, 100) == {}
    thin = consensus.summarize({"target_mean": 50, "analysts": 2}, None)
    assert thin["thin"] and thin["target_upside"] is None and thin["rating"] is None


@pytest.mark.parametrize("mean, label", [(1.5, "Strong buy"), (1.51, "Buy"), (3, "Hold"), (4.6, "Strong sell"),
                                         (0, None), (None, None)])
def test_rating_words(mean, label):
    assert consensus.rating_label(mean) == label


def test_metric_table_shows_both_percentiles(snapshot):  # noqa: F811
    cards = build_scorecard(snapshot)
    table = rating_panel.metric_table(cards, "T0").set_index("Metric")
    assert table.at["ROE (%)", "Value"] == pytest.approx(cards.at["T0", "roe"] * 100)
    assert table.at["ROE (%)", "Sector"] == pytest.approx(cards.at["T0", "pct_roe"])
    market = cards["roe"].rank().sub(0.5) / cards["roe"].notna().sum() * 100
    assert table.at["ROE (%)", "Market"] == pytest.approx(market["T0"])
    assert "Lower is better" in table.at["Debt / assets (%)", "Meaning"]


def test_second_share_class_uses_the_rated_one(snapshot):  # noqa: F811
    snapshot["cik"] = range(1, 61)
    extra = snapshot.loc[["T0"]].rename(index={"T0": "T0B"})
    extra["secondary_class"] = True
    both = pd.concat([snapshot, extra])
    both.index.name = "symbol"
    UniverseStore().save_snapshot("2026-12-22", both.reset_index().to_dict("records"))
    cards = build_scorecard(UniverseStore().load_snapshot())
    assert rating_panel.rated_symbol("T0B", cards) == "T0"
    assert rating_panel.rated_symbol("T1", cards) == "T1" and rating_panel.rated_symbol("ZZZ", cards) is None


def test_overview_without_snapshot_explains_the_download():
    at = _company("AAPL")
    assert any("Ratings need the company universe" in i.value for i in at.info)
    labels = {m.label: m.value for m in at.metric}
    assert labels["Analysts"] == "24" and labels["Mean rating"] == "Buy" and labels["Our fair value"].startswith("$")


def test_overview_shows_the_rating_and_the_tab_fair_value(snapshot):  # noqa: F811
    data = snapshot.rename(index={"T0": "AAPL"})
    data.index.name = "symbol"
    UniverseStore().save_snapshot("2026-12-22", data.reset_index().to_dict("records"))
    at = _company("AAPL")
    labels = {m.label: m.value for m in at.metric}
    assert labels["Rating"].endswith("/ 100") and labels["Our fair value"] == labels["Fair value / share"]


def test_overview_of_a_company_outside_the_universe(snapshot):  # noqa: F811
    UniverseStore().save_snapshot("2026-12-22", snapshot.reset_index().to_dict("records"))
    assert any("not in the rated universe" in c.value for c in _company("JPM").caption)


class _Stock:
    """yfinance.Ticker stand-in with one failing block."""
    info = {"targetMeanPrice": 350.3, "numberOfAnalystOpinions": 38, "fullTimeEmployees": 167000}
    recommendations_summary = pd.DataFrame([{"period": "0m", "strongBuy": 6, "buy": 20, "hold": 12, "sell": 3,
                                             "strongSell": 3}])
    dividends = pd.Series([0.27], index=pd.DatetimeIndex(["2026-11-12 09:30"], tz="America/New_York"))
    splits = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    earnings_dates = pd.DataFrame({"EPS Estimate": [1.98, 2.92], "Reported EPS": [2.10, None],
                                   "Surprise(%)": [5.8, None]},
                                  index=pd.DatetimeIndex(["2026-11-02 16:00", "2027-01-28 16:00"],
                                                         tz="America/New_York"))

    @property
    def calendar(self):
        raise ValueError("no calendar")


def test_extras_are_parsed_and_a_failing_block_is_skipped(monkeypatch, data_loader):
    import yfinance

    monkeypatch.setattr(yfinance, "Ticker", lambda symbol: _Stock())
    extras = DataLoader._fetch_company_extras(data_loader, "AAPL")
    assert extras["analyst"] == {"target_mean": 350.3, "analysts": 38.0, "counts": {
        "strongBuy": 6, "buy": 20, "hold": 12, "sell": 3, "strongSell": 3}}
    assert extras["dividends"] == [["2026-11-12", 0.27]] and extras["employees"] == 167000
    assert extras["earnings"][0][0].startswith("2027-01-28T16:00") and extras["earnings"][1][2] == 2.10
    assert "calendar" not in extras and "splits" not in extras
