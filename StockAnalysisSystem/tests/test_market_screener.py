"""Market Screener page, its filters and the scorecard export (offline, SPEC F25-F26)."""

import csv
import io
import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src import navigation as nav
from StockAnalysisSystem.src.pages.screening import market_screener as ms
from StockAnalysisSystem.src.scoring import export
from StockAnalysisSystem.src.scoring.compare import changes_csv, compare_scorecards, sector_medians, sector_standing
from StockAnalysisSystem.src.scoring.scorecard import build_scorecard
from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.src.utils import user_store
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


def test_preset_round_trip_through_the_page(stored):
    at = _open()
    at.multiselect(key="ms_metrics").set_value(["roe"]).run()
    at.number_input(key="ms_low_roe").set_value(12.0).run()
    at.selectbox(key="ms_list").set_value(ms.SP500).run()
    at.text_input(key="ms_preset_name").set_value("  My   list ").run()
    at.button(key="ms_preset_save").click().run()
    saved = user_store.load(ms.PRESETS_FILE)["My list"]
    assert saved["bounds"] == {"roe": [12.0, None]} and saved["list"] == ms.SP500

    at.selectbox(key="ms_preset").set_value(ms.CUSTOM).run()  # resets the filters
    assert at.selectbox(key="ms_list").value == ms.DEFAULT_LIST and not at.multiselect(key="ms_metrics").value
    at.selectbox(key="ms_preset").set_value("My list").run()
    assert at.selectbox(key="ms_list").value == ms.SP500 and at.number_input(key="ms_low_roe").value == 12.0
    at.button(key="ms_preset_delete").click().run()
    assert not at.exception and user_store.load(ms.PRESETS_FILE) == {}


def test_every_built_in_preset_opens(stored):
    at = _open()
    for name in ms.BUILT_IN_PRESETS:
        at.selectbox(key="ms_preset").set_value(name).run()
        assert not at.exception, name
    at.text_input(key="ms_preset_name").set_value(name).run()
    at.button(key="ms_preset_save").click().run()
    assert any("built-in" in w.value for w in at.warning)


def test_damaged_preset_values_are_ignored(monkeypatch):
    state = {}
    monkeypatch.setattr(ms.st, "session_state", state)
    ms.apply_preset({"list": "Russell 1000", "ranking": 5, "minimum": "x", "sectors": ["Nope", "Energy"],
                     "bounds": {"roe": ["a", 20], "nope": [1, 2], "roa": 3}})
    assert state["ms_list"] == ms.DEFAULT_LIST and state["ms_ranking"] == ms.OVERALL and state["ms_minimum"] == 0
    assert state["ms_sectors"] == ["Energy"] and state["ms_metrics"] == ["roe"]
    assert state["ms_low_roe"] is None and state["ms_high_roe"] == 20


def test_damaged_user_file_reads_as_empty():
    user_store.save("x", {"a": 1})
    (user_store.USER_DIR / "x.json").write_text("{broken", encoding="utf-8")
    assert user_store.load("x") == {} and user_store.load("missing") == {}


def test_sector_standing_is_oriented():
    medians = pd.DataFrame({"roe": [0.1, 0.2, 0.3], "debt_to_assets": [0.1, 0.2, None]}, index=["A", "B", "C"])
    standing = sector_standing(medians)
    assert list(standing["roe"]) == [-1, 0, 1]
    assert standing.at["A", "debt_to_assets"] == 1 and pd.isna(standing.at["C", "debt_to_assets"])


def test_sector_median_needs_five_companies(cards):
    cards.loc[cards.index[34:], "sector"] = "Utilities"  # Energy keeps four companies
    assert sector_medians(cards, ["roe"])["roe"].isna().to_dict() == {
        "Energy": True, "Industrials": False, "Utilities": False}


def test_sector_figures(cards):
    heat = ms.heatmap_figure(cards).data[0]
    assert set(heat.y) == set(cards["sector"]) and len(heat.x) == len(ms.HEATMAP_METRICS)
    assert len(ms.map_figure(cards, "roe", "roa", "Energy").data[0].x) == 30
    assert len(ms.map_figure(cards, "roe", "roa").data[0].x) == 2
    assert len(ms.map_figure(cards, "roe", "roe").data[0].x) == 2


def test_compare_scorecards(cards):
    old = cards.drop(index="T5").copy()
    old.attrs["as_of"] = "2026-12-01"
    new = cards.drop(index="T6").copy()
    old.loc["T1", ["rating", "quality"]] = [new.at["T1", "rating"] - 10, new.at["T1", "quality"] - 40]
    old.loc["T2", "rating"] = float("nan")
    old.loc["T3", "fiscal_year_end"] = "2024-12-31"
    changes = compare_scorecards(old, new)
    assert (changes["from"], changes["added"], changes["removed"]) == ("2026-12-01", ["T5"], ["T6"])
    assert changes["newly_rated"] == ["T2"] and changes["no_longer_rated"] == []
    row = changes["companies"].loc["T1"]
    assert row["rating_change"] == pytest.approx(10) and row["main_driver"] == "Quality +40"
    assert changes["companies"]["new_report"].sum() == 1
    rows = {r["ticker"]: r["status"] for r in csv.DictReader(io.StringIO(changes_csv(changes).decode()))}
    assert (rows["T5"], rows["T6"], rows["T2"], rows["T1"]) == ("added", "removed", "newly rated", "in both")


def test_page_shows_what_changed(stored, snapshot):
    assert any("one snapshot so far" in info.value for info in _open().info)
    earlier = snapshot.drop(index="T7").copy()
    earlier["price"] = earlier["price"] * 0.9
    UniverseStore().save_snapshot("2026-12-01", earlier.reset_index().to_dict("records"))
    at = _open()
    assert not at.exception and any("Added: 1, removed: 0" in m.value for m in at.markdown)


def test_any_two_dates_can_be_compared(stored, snapshot):
    for day, dropped in (("2026-12-01", "T7"), ("2026-12-10", "T8")):
        UniverseStore().save_snapshot(day, snapshot.drop(index=dropped).reset_index().to_dict("records"))
    at = _open()
    at.selectbox(key="ms_changes_to").set_value("2026-12-10").run()
    assert at.selectbox(key="ms_changes_from").options == ["2026-12-01"] and not at.exception
    assert any("2026-12-01 to 2026-12-10.** Added: 1, removed: 1" in m.value for m in at.markdown)
