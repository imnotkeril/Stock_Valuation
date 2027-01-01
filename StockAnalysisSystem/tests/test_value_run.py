"""History tab and the S&P 500 run (SPEC AC52.3)."""

import threading

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src import navigation as nav
from StockAnalysisSystem.src.pages.company_analysis.value_history_panel import history_figure
from StockAnalysisSystem.src.universe import value_run
from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.src.utils import history_store as hs
from StockAnalysisSystem.tests.app_driver import MAIN, open_company
from StockAnalysisSystem.tests.offline import OfflineDataLoader
from StockAnalysisSystem.tests.test_history_store import RESULT
from StockAnalysisSystem.tests.test_scoring import _market

SYMBOLS = ["AAPL", "JPM", "MSFT", "XOM"]


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch):
    monkeypatch.setattr(value_run, "MIN_INTERVAL", 0.0)


@pytest.fixture
def market():
    data = _market(60)
    data.index = SYMBOLS + list(data.index[4:])
    data.index.name = "symbol"
    data["name"], data["cap_rank"] = data.index, range(1, 61)
    data["in_sp500"], data["illiquid"], data["no_fundamentals"] = data["cap_rank"] <= 4, False, False
    data["fiscal_year_end"] = "2025-12-31"
    UniverseStore().save_snapshot("2026-12-22", data.reset_index().to_dict("records"))


def _screener() -> AppTest:
    at = AppTest.from_file(MAIN, default_timeout=180)
    at.run()
    return at.sidebar.radio(key=nav.NAV_KEY).set_value(nav.MARKET_SCREENER).run()


def test_members_and_pending(market):
    assert value_run.members() == SYMBOLS
    hs.record("JPM", RESULT, "2026-12-01")
    assert value_run.pending(SYMBOLS, "2026-12-01") == ["AAPL", "MSFT", "XOM"]
    assert value_run.pending(SYMBOLS, "2026-12-02") == SYMBOLS


def test_no_snapshot_no_members():
    assert value_run.members() == []


def test_run_stores_what_the_company_page_shows(tmp_path):
    loader = OfflineDataLoader(cache_dir=str(tmp_path / "c"))
    assert value_run.run(["AAPL", "NOPE", "JPM"], loader) == ["NOPE"]
    ran = {s: hs.history(s)["fair_value"].iloc[0] for s in ("AAPL", "JPM")}
    hs.delete()
    for symbol, value in ran.items():
        open_company(symbol)
        assert hs.history(symbol)["fair_value"].iloc[0] == pytest.approx(value)


def test_stopped_run_keeps_the_finished_and_continues(tmp_path):
    loader = OfflineDataLoader(cache_dir=str(tmp_path / "c"))

    class Stop(BaseException):
        pass

    def stop(done, total, symbol):
        raise Stop

    with pytest.raises(Stop):
        value_run.run(SYMBOLS * 5, loader, stop)
    assert hs.symbols()
    rest = value_run.pending(SYMBOLS)
    assert value_run.run(rest, loader) == [] and hs.symbols() == set(SYMBOLS)


def test_incomplete_data_is_not_stored(tmp_path, monkeypatch):
    real = OfflineDataLoader.get_financial_statements
    monkeypatch.setattr(OfflineDataLoader, "get_financial_statements", lambda self, ticker, kind, period="annual":
                        pd.DataFrame() if kind == "cash" else real(self, ticker, kind, period))
    assert value_run.run(["AAPL"], OfflineDataLoader(cache_dir=str(tmp_path / "c"))) == ["AAPL"]
    assert hs.symbols() == set()


def test_run_stops_asking_when_the_provider_refuses(tmp_path, monkeypatch):
    asked = []

    def refuse(symbol, loader, factory):
        asked.append(symbol)
        raise ValueError("Too Many Requests")

    monkeypatch.setattr(value_run, "value_company", refuse)
    with pytest.raises(value_run.ProviderRefuses):
        value_run.run([f"S{i}" for i in range(60)], None)
    assert len(asked) < 6 + 6  # the limit plus what the other threads had started


def test_page_explains_a_refusal(market, monkeypatch):
    def refuse(*_):
        raise value_run.ProviderRefuses("Continue later.")

    monkeypatch.setattr(value_run, "run", refuse)
    at = _screener()
    at.button(key="ms_value_run").click().run()
    assert not at.exception and "Continue later." in [w.value for w in at.warning]


def test_many_threads_may_create_the_file():
    threads = [threading.Thread(target=hs.record, args=(f"S{i}", RESULT, "2026-12-01")) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(hs.symbols()) == 12


def test_button_values_the_rest_of_the_index(market):
    hs.record("XOM", RESULT)
    at = _screener()
    assert at.button(key="ms_value_run").label == "Continue with 3"
    at.button(key="ms_value_run").click().run()
    assert not at.exception and hs.symbols() == set(SYMBOLS)
    assert any("Valued today: 4 of 4" in m.value for m in at.markdown)
    assert "ms_value_run" not in [b.key for b in at.button]


def test_chart_marks_the_day_the_method_changed(monkeypatch):
    hs.record("A", RESULT, "2026-12-01")
    monkeypatch.setattr(hs, "METHOD_VERSION", "2027-01-01")
    hs.record("A", {**RESULT, "value_per_share": None, "valuation_summary": {}}, "2026-12-02")
    fig = history_figure(hs.history("A"), "A")
    assert [a.text for a in fig.layout.annotations] == ["Method changed"]
    assert pd.Timestamp(fig.layout.shapes[0].x0) == pd.Timestamp("2026-12-02")
    fair = next(t for t in fig.data if t.name == "Fair value")
    assert fair.y[0] == 80.0 and pd.isna(fair.y[1])


def test_history_tab_shows_and_deletes(monkeypatch):
    hs.record("AAPL", RESULT, "2026-12-01")
    hs.record("JPM", RESULT, "2026-12-01")
    at = open_company("AAPL", "Valuation", "History")
    assert len(at.dataframe[0].value) == 2
    at.button(key="val_history_delete_one").click().run()
    assert hs.symbols() == {"JPM"} and any("No stored days" in i.value for i in at.info)
