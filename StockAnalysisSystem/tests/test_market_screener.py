"""Market Screener page, its filters and the scorecard export (offline, SPEC F25-F26)."""

import csv
import io
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src import navigation as nav
from StockAnalysisSystem.src.pages.screening import market_screener as ms
from StockAnalysisSystem.src.scoring import export
from StockAnalysisSystem.src.scoring.scorecard import build_scorecard
from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.tests.test_scoring import _market

MAIN = str(Path(__file__).resolve().parents[1] / "src" / "main.py")


@pytest.fixture
def snapshot():
    data = _market(60)
    data["name"] = [f"Company {s}" for s in data.index]
    data["cap_rank"] = range(1, 61)
    data["in_sp500"] = data["cap_rank"] <= 10
    data["illiquid"] = data["cap_rank"] == 60
    data["no_fundamentals"] = False
    data["fiscal_year_end"] = "2025-12-31"
    data.loc[data.index[30:], "sector"] = "Energy"
    data.index.name = "symbol"
    data.attrs["as_of"] = "2026-12-22"
    return data


@pytest.fixture
def cards(snapshot):
    return build_scorecard(snapshot)


@pytest.fixture
def stored(snapshot):
    UniverseStore().save_snapshot("2026-12-22", snapshot.reset_index().to_dict("records"))


def _open() -> AppTest:
    at = AppTest.from_file(MAIN, default_timeout=180)
    at.run()
    at.sidebar.radio(key=nav.NAV_KEY).set_value(nav.MARKET_SCREENER).run()
    assert not at.exception and not at.error
    return at


def test_filters(cards):
    assert len(ms.filter_companies(cards)) == 59  # the illiquid company is hidden
    assert len(ms.filter_companies(cards, include_illiquid=True)) == 60
    assert len(ms.filter_companies(cards, ms.SP500)) == 10
    assert len(ms.filter_companies(cards, "Next 2000")) == 0
    assert set(ms.filter_companies(cards, sectors=["Energy"])["sector"]) == {"Energy"}
    best = ms.filter_companies(cards, minimum=80)
    assert best["rating"].min() >= 80 and best["rating"].is_monotonic_decreasing


def test_metric_bounds_exclude_missing_values(cards):
    cards.loc["T0", "roe"] = None
    found = ms.filter_companies(cards, bounds={"roe": (0.1, 0.3)})
    assert "T0" not in found.index and found["roe"].between(0.1, 0.3).all()
    assert "T0" in ms.filter_companies(cards, bounds={"roe": (None, None)}).index


def test_display_table_shows_percent_points(cards):
    table = ms.display_table(cards, "Value", ["operating_margin", "current_ratio"])
    assert table["Operating margin (%)"].iloc[0] == pytest.approx(25)
    assert table["Current ratio"].iloc[0] == pytest.approx(2)
    assert "Value" in table.columns


def test_export_schema(cards):
    cards.loc["T0", "rating"] = float("nan")
    document = json.loads(export.to_json(cards))
    assert document["schema_version"] == "1.0" and document["as_of"] == "2026-12-22"
    assert "not investment advice" in document["disclaimer"]
    first = document["companies"][0]
    assert first["ticker"] == "T0" and first["rating"] is None and first["fair_value"] is None
    assert {"block_quality", "profile_long_term_quality", "coverage", "flags", "sector_rating"} <= set(first)
    assert next(c for c in document["companies"] if c["ticker"] == "T59")["flags"] == ["illiquid"]
    rows = list(csv.DictReader(io.StringIO(export.to_csv(cards).decode())))
    assert len(rows) == 60 and set(rows[0]) == set(first) and rows[0]["rating"] == ""


def test_page_without_snapshot_explains_the_download():
    at = _open()
    assert any("has not been downloaded" in info.value for info in at.info)


def test_page_filters_and_opens_a_company(stored):
    at = _open()
    assert any("59 companies" in m.value for m in at.markdown)
    at.selectbox(key="ms_list").set_value(ms.SP500).run()
    at.selectbox(key="ms_ranking").set_value("Defensive").run()
    at.multiselect(key="ms_metrics").set_value(["roe"]).run()
    assert not at.exception and any("10 companies" in m.value for m in at.markdown)
    assert {"Defensive", "ROE (%)"} <= set(at.dataframe[0].value.columns)
    at.slider(key="ms_minimum").set_value(95).run()
    at.number_input(key="ms_low_roe").set_value(500.0).run()
    assert any("No company matches" in info.value for info in at.info)
