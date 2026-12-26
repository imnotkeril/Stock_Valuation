"""Watchlist and recent companies (offline, SPEC F28)."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src import navigation as nav
from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.src.utils import user_store, watchlist
from StockAnalysisSystem.tests.app_driver import open_company
from StockAnalysisSystem.tests.test_market_screener import snapshot  # noqa: F401 - fixture

MAIN = str(Path(__file__).resolve().parents[1] / "src" / "main.py")


def _symbols(entries):
    return [e["symbol"] for e in entries]


def test_add_remove_toggle():
    watchlist.add("aapl ", "Apple Inc.")
    watchlist.add("AAPL")
    watchlist.add("JPM")
    assert _symbols(watchlist.watched()) == ["AAPL", "JPM"] and watchlist.watched()[0]["name"] == "Apple Inc."
    watchlist.toggle("AAPL")
    watchlist.toggle("XOM")
    assert _symbols(watchlist.watched()) == ["JPM", "XOM"] and not watchlist.is_watched("aapl")


def test_recent_keeps_ten_without_duplicates():
    watchlist.add("KO")
    for i in range(12):
        watchlist.record_view(f"T{i}")
    watchlist.record_view("T5")
    assert _symbols(watchlist.recent())[:3] == ["T5", "T11", "T10"] and len(watchlist.recent()) == 10
    assert _symbols(watchlist.watched()) == ["KO"]


def test_damaged_file_is_ignored():
    user_store.save(watchlist.FILE, {"watchlist": "x", "recent": [1, {"name": "no symbol"}, {"symbol": "A"}]})
    assert watchlist.watched() == [] and _symbols(watchlist.recent()) == ["A"]


def test_star_on_the_company_page_fills_home(snapshot):  # noqa: F811
    data = snapshot.rename(index={"T0": "AAPL"})
    data.index.name = "symbol"
    UniverseStore().save_snapshot("2026-12-22", data.reset_index().to_dict("records"))
    at = open_company("AAPL")
    assert at.button(key="ca_watch").label == "Watch"
    at.button(key="ca_watch").click().run()
    assert at.button(key="ca_watch").label == "Watching" and _symbols(watchlist.recent()) == ["AAPL"]

    at.sidebar.radio(key=nav.NAV_KEY).set_value(nav.HOME).run()
    assert not at.exception
    row = at.dataframe[0].value.iloc[0]
    assert row["Ticker"] == "AAPL" and row["Rating"] > 0 and row["Price"] == data.at["AAPL", "price"]
    assert at.button(key="home_recent_AAPL")
    at.button(key="home_watch_remove").click().run()
    assert watchlist.watched() == [] and not any(s.value == "Watchlist" for s in at.subheader)


def test_home_without_snapshot_or_lists():
    at = AppTest.from_file(MAIN, default_timeout=180)
    at.run()
    assert not any(s.value in ("Watchlist", "Recently viewed") for s in at.subheader)
    watchlist.add("AAPL", "Apple Inc.")
    at.run()
    assert not at.exception and not at.warning
    assert any("after the company universe is downloaded" in c.value for c in at.caption)
