"""History of values per company and day (SPEC F52)."""

import sqlite3

import pandas as pd
import pytest
import streamlit as st

from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.src.utils import history_store as hs
from StockAnalysisSystem.src.utils import user_store
from StockAnalysisSystem.src.utils.data_loader import DataLoader
from StockAnalysisSystem.tests.app_driver import open_company
from StockAnalysisSystem.tests.offline import OfflineDataLoader

RESULT = {"current_price": 100.0, "value_per_share": 80.0, "model": "M", "assumptions": {"risk_free_rate": 0.05},
          "valuation_summary": {"min": 60.0, "max": 95.0},
          "recommendation": {"label": "Above model value", "confidence": "High"}}


def test_one_row_per_day_and_the_last_one_wins():
    assert hs.record("aapl", RESULT, "2026-12-01")
    assert hs.record("AAPL", {**RESULT, "current_price": 101.0}, "2026-12-01")
    assert hs.record("AAPL", RESULT, "2026-12-02")
    found = hs.history("AAPL")
    assert found["price"].tolist() == [101.0, 100.0]
    row = found.iloc[0]
    assert (row["fair_value"], row["low"], row["high"], row["risk_free_rate"]) == (80.0, 60.0, 95.0, 0.05)
    assert (row["label"], row["confidence"], row["method_version"]) == ("Above model value", "High", hs.METHOD_VERSION)


def test_no_price_is_not_stored_and_no_value_stays_empty():
    assert not hs.record("X", {**RESULT, "current_price": None}) and not hs.path().exists()
    hs.record("X", {"current_price": 5.0, "value_per_share": None}, "2026-12-01")
    assert hs.history("X")["fair_value"].isna().all()


def test_reading_without_a_file_creates_none():
    assert hs.history("AAPL").empty and hs.symbols() == set() and hs.delete() == 0
    assert not hs.path().exists()


def test_method_change_is_found(monkeypatch):
    hs.record("A", RESULT, "2026-12-01")
    monkeypatch.setattr(hs, "METHOD_VERSION", "2027-01-01")
    hs.record("A", RESULT, "2027-01-02")
    hs.record("A", RESULT, "2027-01-03")
    assert [f"{d:%Y-%m-%d}" for d in hs.method_changes(hs.history("A"))] == ["2027-01-02"]


def test_delete_one_or_all():
    for symbol in "ABC":
        hs.record(symbol, RESULT, "2026-12-01")
    assert hs.delete("a") == 1 and hs.symbols() == {"B", "C"}
    assert hs.delete() == 2 and hs.symbols() == set()


def test_migration_keeps_the_rows(monkeypatch):
    hs.record("A", RESULT, "2026-12-01")
    monkeypatch.setattr(hs, "MIGRATIONS", hs.MIGRATIONS + ("ALTER TABLE company_values ADD COLUMN note TEXT;",))
    assert "note" in hs.history("A").columns and len(hs.history("A")) == 1
    with sqlite3.connect(hs.path()) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == len(hs.MIGRATIONS)


def test_failed_migration_changes_nothing(monkeypatch):
    hs.record("A", RESULT, "2026-12-01")
    good = hs.MIGRATIONS
    monkeypatch.setattr(hs, "MIGRATIONS", good + ("ALTER TABLE company_values ADD COLUMN note TEXT; BROKEN SQL;",))
    with pytest.raises(sqlite3.Error):
        hs.history("A")
    monkeypatch.setattr(hs, "MIGRATIONS", good)
    assert "note" not in hs.history("A").columns and len(hs.history("A")) == 1


def test_newer_or_damaged_file_is_left_alone():
    hs.record("A", RESULT, "2026-12-01")
    with sqlite3.connect(hs.path()) as db:
        db.execute("PRAGMA user_version = 99")
    with pytest.raises(user_store.NewerFile):
        hs.record("A", RESULT)
    hs.path().write_bytes(b"not a database" * 100)
    before = hs.path().read_bytes()
    at = open_company("AAPL")  # the page still opens
    assert not at.exception and not at.error and hs.path().read_bytes() == before


def test_opening_a_company_records_the_value_shown():
    at = open_company("AAPL", "Valuation")
    found = hs.history("AAPL")
    assert len(found) == 1 and hs.symbols() == {"AAPL"}
    shown = next(m.value for m in at.metric if m.label == "Weighted fair value")
    assert shown == f"${found['fair_value'].iloc[0]:,.2f}"


def test_value_from_incomplete_data_is_not_recorded(monkeypatch):
    real = OfflineDataLoader.get_financial_statements
    monkeypatch.setattr(DataLoader, "get_financial_statements", lambda self, ticker, kind, period="annual":
                        pd.DataFrame() if kind == "balance" else real(self, ticker, kind, period))
    st.cache_data.clear()  # another test may have loaded this company
    at = open_company("AAPL")
    st.cache_data.clear()
    assert not at.exception and hs.symbols() == set()


def test_quarterly_statements_are_not_recorded():
    at = open_company("AAPL")
    hs.delete()
    at.sidebar.radio(key="ca_period").set_value("quarterly").run()
    at.sidebar.button(key="ca_analyze").click().run()
    assert hs.symbols() == set()


def test_market_snapshots_of_earlier_dates_stay():
    store = UniverseStore()
    for day, price in (("2026-12-01", 1.0), ("2026-12-02", 2.0), ("2026-12-02", 3.0)):
        store.save_snapshot(day, [{"symbol": "A", "price": price}])
    assert store.snapshot_dates() == ["2026-12-02", "2026-12-01"]
    assert store.load_snapshot("2026-12-01").loc["A", "price"] == 1.0
    assert store.load_snapshot().loc["A", "price"] == 3.0
