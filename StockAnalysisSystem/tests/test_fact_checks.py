"""Errors of the SEC frames are taken out before anything is counted."""

from datetime import date

import pandas as pd
import pytest

from StockAnalysisSystem.src.universe import build, fact_checks, sources
from StockAnalysisSystem.src.universe.store import UniverseStore

DAY, BEFORE = "2025-12-31", "2024-12-31"


def facts(*rows):
    return pd.DataFrame(rows, columns=["cik", "item", "priority", "period_end", "value"])


def values(frame, item="revenue"):
    rows = frame[frame["item"] == item]
    return dict(zip(rows["period_end"].astype(str).str[:10], rows["value"]))


def bank(assets=200e9):
    """Total revenue until the year before, then the fees only."""
    return [(2, "revenue", 0, BEFORE, 9.6e9), (2, "revenue", 1, BEFORE, 1.5e9), (2, "revenue", 1, DAY, 1.66e9), (2, "net_income", 0, DAY, 2.9e9),
            (2, "total_assets", 0, DAY, assets)]


def test_profit_of_the_proxy_statement_is_not_used():
    rows = facts((1, "revenue", 1, DAY, 9e9), (1, "net_income", 0, DAY, 3511.0), (1, "net_income", 0, BEFORE, 2852.0), (1, "revenue", 1, BEFORE, 7e9),
                 (1, "net_income", 1, BEFORE, 2.9e9))
    assert values(fact_checks.clean(rows), "net_income") == {BEFORE: 2.9e9}  # the next concept, or nothing
    assert fact_checks.to_confirm(rows) == [(1, BEFORE), (1, DAY)]


def test_profit_is_compared_with_the_assets_too():
    rows = facts((5, "total_assets", 0, DAY, 1.2e9), (5, "net_income", 0, DAY, -446.2), (5, "net_income", 1, DAY, -446.2e6),
                 (6, "total_assets", 0, DAY, 3.2e9), (6, "revenue", 1, DAY, 0.9e9), (6, "net_income", 0, DAY, 1.9e10),
                 (7, "total_assets", 0, DAY, 2e8), (7, "revenue", 0, DAY, 0.0), (7, "net_income", 0, DAY, -6e8))
    found = fact_checks.clean(rows)
    assert found[found["item"] == "net_income"].set_index("cik")["value"].to_dict() == {5: -446.2e6, 7: -6e8}
    assert fact_checks.to_confirm(rows) == [(5, DAY), (6, DAY)]


def test_the_annual_report_decides():
    rows = facts((1, "revenue", 1, DAY, 9e9), (1, "net_income", 0, DAY, 3511.0), (1, "net_income", fact_checks.CONFIRMED, DAY, 3.5114e9),
                 (3, "revenue", 0, DAY, 1e9), (3, "net_income", 0, DAY, 200000.0), (3, "net_income", fact_checks.CONFIRMED, DAY, 200000.0))
    found = fact_checks.clean(rows)
    assert found[found["item"] == "net_income"].set_index("cik")["value"].to_dict() == {1: 3.5114e9, 3: 200000.0}  # a profit near zero can be true
    assert fact_checks.to_confirm(rows) == []


def test_usual_figures_stay():
    rows = facts((1, "revenue", 0, DAY, 1e9), (1, "revenue", 1, DAY, 0.95e9), (1, "revenue", 1, BEFORE, 0.9e9), (1, "net_income", 0, DAY, -2e6),
                 (1, "net_income", 0, BEFORE, 0.0), (4, "net_income", 0, DAY, 500.0))
    found = fact_checks.clean(rows)
    assert values(found) == {DAY: 1e9, BEFORE: 0.9e9} and len(found) == 5


def test_fees_of_a_bank_are_not_its_revenue():
    assert values(fact_checks.clean(facts(*bank()))) == {BEFORE: 9.6e9}
    # never a total: small against the assets and no current assets
    only_fees = [row for row in bank() if row[2] != 0 or row[1] != "revenue"]
    assert values(fact_checks.clean(facts(*only_fees))) == {}
    assert values(fact_checks.clean(facts(*only_fees, (2, "current_assets", 0, DAY, 1e9)))) == {BEFORE: 1.5e9, DAY: 1.66e9}
    assert values(fact_checks.clean(facts(*[row for row in only_fees if row[1] != "total_assets"]))) == {BEFORE: 1.5e9, DAY: 1.66e9}


def test_an_industrial_company_keeps_its_contract_revenue():
    rows = facts((9, "revenue", 0, BEFORE, 1.4e9), (9, "revenue", 1, BEFORE, 1.1e9), (9, "revenue", 1, DAY, 1.6e9), (9, "total_assets", 0, DAY, 3e9),
                 (9, "current_assets", 0, DAY, 1e9))
    assert values(fact_checks.clean(rows)) == {BEFORE: 1.4e9, DAY: 1.6e9}


def test_fees_tagged_as_all_revenue():
    def lender(fees):
        return facts((8, "revenue", 0, BEFORE, 9e8), (8, "revenue", 0, DAY, fees), (8, "total_assets", 0, DAY, 1e10))

    assert values(fact_checks.clean(lender(4.7e7))) == {}
    assert values(fact_checks.clean(lender(3e8))) == {BEFORE: 9e8, DAY: 3e8}


@pytest.fixture
def store(tmp_path):
    db = UniverseStore(tmp_path / "universe.db")
    for cik, item, priority, end, value in bank() + [(1, "revenue", 1, DAY, 9e9), (1, "net_income", 0, DAY, 3511.0)]:
        db.save_frame(f"{item}{priority}", end, item, priority, [(cik, end, value)])
    return db


def test_both_ways_of_reading_the_store_agree(store):
    everything = store.load_facts()
    assert values(everything[everything["cik"] == 2]) == {BEFORE: 9.6e9}
    some = store.facts_of([2], ["revenue"])
    assert values(some) == {BEFORE: 9.6e9} and set(some["item"]) == {"revenue"} and list(some) == list(everything)
    assert store.facts_of([1], ["net_income"]).empty


def test_confirmation_asks_once_and_survives_a_failure(store, monkeypatch):
    asked = []

    def annual(cik, concept):
        asked.append((cik, concept))
        if len(asked) == 1:
            raise OSError("down")
        return [(cik, BEFORE, 2.8e9), (cik, DAY, 3.5114e9)]

    monkeypatch.setattr(sources, "fetch_annual", annual)
    assert build.confirm_profits(store, {2}) == 0 and not asked  # companies outside the list are not asked for
    assert build.confirm_profits(store, {1, 2}) == 1 and store.facts_of([1], ["net_income"]).empty
    assert build.confirm_profits(store, {1, 2}) == 0 and build.confirm_profits(store, {1, 2}) == 0
    assert asked == [(1, "NetIncomeLoss")] * 2
    assert values(store.facts_of([1], ["net_income"]), "net_income") == {DAY: 3.5114e9}


def test_annual_figures_come_from_annual_reports_only(monkeypatch):
    def fact(form, value, start="2025-01-01", filed="2026-02-17"):
        return {"form": form, "start": start, "end": DAY, "val": value, "filed": filed}

    payload = {"units": {"USD": [fact("DEF 14A", 3511, filed="2026-04-16"), fact("10-K", 3.5e9), fact("10-K/A", 3.5114e9, filed="2026-03-01"),
                                 fact("10-K", 9e8, start="2025-10-01")]}}
    monkeypatch.setattr(sources.sec_edgar, "_fetch_json", lambda url: payload if url.endswith("CIK0000000001/us-gaap/NetIncomeLoss.json") else {})
    assert sources.fetch_annual(1, "NetIncomeLoss") == [(1, DAY, 3.5114e9)]
    assert date.fromisoformat(DAY)
