"""Wide universe: store, parsers, fiscal-year alignment and resumable refresh (offline, ADR-009)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
import requests

from StockAnalysisSystem.src import config
from StockAnalysisSystem.src.config import SECTORS
from StockAnalysisSystem.src.universe import build, sources
from StockAnalysisSystem.src.universe.store import UniverseStore

TODAY = date(2026, 12, 22)


@pytest.fixture
def store(tmp_path):
    return UniverseStore(tmp_path / "universe.db")


def _quote(symbol, cap=1e10, volume=1e6, **extra):
    return {"symbol": symbol, "quoteType": "EQUITY", "regularMarketPrice": 50.0, "marketCap": cap,
            "averageDailyVolume3Month": volume, "longName": f"{symbol} Inc.", **extra}


def _facts(rows):
    frame = pd.DataFrame(rows, columns=["cik", "item", "period_end", "value"])
    frame["period_end"] = pd.to_datetime(frame["period_end"])
    return frame


# -- sources ---------------------------------------------------------------
def test_yahoo_sector_names_cover_all_canonical_sectors():
    assert set(sources.YAHOO_SECTORS) == set(SECTORS)


def test_parse_quote_drops_non_equities_and_unpriced_rows():
    assert sources.parse_quote(_quote("AAA"), "Energy")["sector"] == "Energy"
    assert sources.parse_quote(_quote("AAA") | {"quoteType": "ETF"}, "Energy") is None
    assert sources.parse_quote(_quote("AAA") | {"regularMarketPrice": None}, "Energy") is None


def test_fetch_quotes_reads_all_pages(monkeypatch):
    pages = {0: [_quote("A")], 250: [_quote("B")], 500: [_quote("C")]}
    monkeypatch.setattr(sources, "_screen", lambda sector, offset: {"total": 501, "quotes": pages[offset]})
    assert [r["symbol"] for r in sources.fetch_quotes("Energy")] == ["A", "B", "C"]


def test_frame_specs_quarter_ends_and_no_future_balances():
    specs = sources.frame_specs(TODAY)
    ends = {s.period: s.period_end for s in specs}
    assert ends["CY2026Q1I"] == date(2026, 3, 31)
    assert ends["CY2025Q4I"] == date(2025, 12, 31)
    assert "CY2026Q4I" not in ends


def test_missing_sec_frame_is_empty_but_other_errors_raise(monkeypatch):
    spec = sources.frame_specs(TODAY)[0]

    def fail(status):
        response = requests.Response()
        response.status_code = status

        def fetch(url):
            raise requests.HTTPError(response=response)
        return fetch

    monkeypatch.setattr(sources.sec_edgar, "_fetch_json", fail(404))
    assert sources.fetch_frame(spec) == []
    monkeypatch.setattr(sources.sec_edgar, "_fetch_json", fail(403))
    with pytest.raises(requests.HTTPError):
        sources.fetch_frame(spec)


def test_parse_sp500_reads_first_table_only():
    text = ("{| class='wikitable'\n|| {{NyseSymbol|MMM}}\n|| {{NyseSymbol|BRK.B}}\n|| {{NasdaqSymbol|AAPL}}\n|}\n"
            "{| \n|| {{NyseSymbol|GONE}}\n|}")
    assert sources.parse_sp500(text) == {"MMM", "BRK-B", "AAPL"}


def test_price_statistics_by_hand():
    # +1 % every day: no volatility, no drawdown; 12-1 momentum spans 231 daily steps
    close = pd.Series(100 * 1.01 ** np.arange(253))
    stats = sources.price_statistics(close)
    assert stats["volatility_1y"] == pytest.approx(0, abs=1e-9)
    assert stats["max_drawdown_1y"] == 0
    assert stats["momentum_12_1"] == pytest.approx(1.01 ** 231 - 1)
    assert stats["return_1y"] == pytest.approx(1.01 ** 252 - 1)
    assert sources.price_statistics(close.iloc[:100]) == {}


# -- store -----------------------------------------------------------------
def test_store_prefers_first_concept_and_cleans_nan(store):
    store.save_frame("Backup", "CY2025", "revenue", 1, [(1, "2025-12-31", 90.0), (2, "2025-12-31", 70.0)])
    store.save_frame("Main", "CY2025", "revenue", 0, [(1, "2025-12-31", 100.0)])
    assert store.load_facts().set_index("cik")["value"].to_dict() == {1: 100.0, 2: 70.0}
    store.save_snapshot("2026-12-21", [{"symbol": "OLD", "x": 1}])
    store.save_snapshot("2026-12-22", [{"symbol": "NEW", "x": float("nan")}])
    assert store.snapshot_dates() == ["2026-12-22", "2026-12-21"]
    latest = store.load_snapshot()
    assert latest.attrs["as_of"] == "2026-12-22" and latest.loc["NEW", "x"] is None
    assert list(store.load_snapshot("2026-12-21").index) == ["OLD"]


def test_reading_an_absent_store_creates_no_file(store):
    assert store.load_snapshot().empty and store.load_facts().empty
    assert not store.path.exists()


# -- build -----------------------------------------------------------------
def test_fundamentals_align_fiscal_years_and_skip_interim_balances():
    table = build.fundamentals_table(_facts([
        (1, "net_income", "2026-09-26", 10.0), (1, "net_income", "2025-09-27", 8.0),
        (1, "total_assets", "2026-09-26", 200.0), (1, "total_assets", "2026-06-27", 999.0),
        (1, "total_assets", "2025-09-27", 180.0),
        (2, "net_income", "2024-12-31", 5.0),  # latest report too old
    ]), TODAY)
    assert list(table.index) == [1]
    row = table.loc[1]
    assert (row["net_income_0"], row["net_income_1"]) == (10.0, 8.0)
    assert (row["total_assets_0"], row["total_assets_1"]) == (200.0, 180.0)
    assert row["fiscal_year_end"] == "2026-09-26"


def test_assemble_flags_share_classes_liquidity_and_inherited_history(monkeypatch):
    monkeypatch.setattr(sources, "PREDECESSOR_CIKS", {30: 3})
    quotes = [sources.parse_quote(q, "Energy") for q in (
        _quote("GOOGL", 4e12, 3e7), _quote("GOOG", 4e12, 2e7), _quote("TINY", 4e8, 100), _quote("HOLD", 5e11))]
    fundamentals = pd.DataFrame({"net_income_0": [1.0, 3.0], "fiscal_year_end": ["2025-12-31"] * 2}, index=[1, 3])
    rows = {r["symbol"]: r for r in build.assemble(
        quotes, {"GOOGL": 1, "GOOG": 1, "HOLD": 30}, fundamentals, {"GOOGL": {"volatility_1y": 0.3}}, {"GOOGL"})}
    assert rows["GOOG"]["secondary_class"] and not rows["GOOGL"]["secondary_class"]
    assert rows["GOOG"]["cap_rank"] is None
    assert [rows[s]["cap_rank"] for s in ("GOOGL", "HOLD", "TINY")] == [1, 2, 3]
    assert rows["TINY"]["illiquid"] and rows["TINY"]["no_fundamentals"]
    assert rows["HOLD"]["net_income_0"] == 3.0
    assert rows["GOOGL"]["in_sp500"] and rows["GOOGL"]["volatility_1y"] == 0.3


@pytest.fixture
def online(monkeypatch):
    """Refresh with fake sources; returns the list of requested SEC frames."""
    requested = []
    monkeypatch.setattr(config, "OFFLINE_MODE", False)
    monkeypatch.setattr(sources, "fetch_quotes", lambda sector: [sources.parse_quote(_quote(sector[:4].upper()), sector)])
    monkeypatch.setattr(sources, "fetch_cik_map", lambda: {"ENER": 7})
    monkeypatch.setattr(sources, "fetch_sp500", lambda: {"ENER"})
    monkeypatch.setattr(sources, "fetch_closes", lambda batch: pd.DataFrame(
        {s: np.linspace(100, 120, 260) for s in batch}))
    monkeypatch.setattr(build.sec_edgar, "is_configured", lambda: True)

    def fetch_frame(spec):
        requested.append(spec)
        return [(7, spec.period_end.isoformat(), 1.0)] if spec.item == "net_income" else []

    monkeypatch.setattr(sources, "fetch_frame", fetch_frame)
    return requested


def test_refresh_resumes_after_failed_frames(online, store, monkeypatch):
    fetch = sources.fetch_frame

    def flaky(spec):
        if spec.item == "revenue":
            raise requests.ConnectionError("down")
        return fetch(spec)

    monkeypatch.setattr(sources, "fetch_frame", flaky)
    first = build.refresh_universe(store, TODAY)
    assert first["frames_failed"] > 0 and first["warnings"]
    online.clear()
    monkeypatch.setattr(sources, "fetch_frame", fetch)
    second = build.refresh_universe(store, TODAY)
    assert {s.item for s in online} == {"revenue"} and len(online) == first["frames_failed"]
    assert second["frames_failed"] == 0 and second["companies"] == len({s[:4].upper() for s in SECTORS})
    assert second["with_fundamentals"] == 1


def test_refresh_keeps_old_snapshot_when_a_sector_fails(online, store, monkeypatch):
    store.save_snapshot("2026-12-01", [{"symbol": "OLD"}])

    def broken(sector):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(sources, "fetch_quotes", broken)
    with pytest.raises(build.RefreshError):
        build.refresh_universe(store, TODAY)
    assert store.snapshot_dates() == ["2026-12-01"]


def test_offline_mode_never_refreshes(store, monkeypatch):
    monkeypatch.setattr(config, "OFFLINE_MODE", True)
    with pytest.raises(build.RefreshError, match="Offline"):
        build.refresh_universe(store, TODAY)
