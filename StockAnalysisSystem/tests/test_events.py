"""Upcoming events and price reactions to earnings reports (offline, SPEC AC27.4)."""

import pandas as pd
import pytest

from StockAnalysisSystem.src.utils import events
from StockAnalysisSystem.tests.app_driver import open_company

DAYS = pd.bdate_range("2026-03-02", periods=12)  # Monday
CLOSE = pd.Series([100, 100, 110, 99, 99, 99, 99, 99, 108.9, 99, 99, 99.0], DAYS)
SECTOR = pd.Series([50, 50, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51.0], DAYS)


def _one(time: str, reported=1.1):
    return events.earnings_reactions([[time, 1.0, reported, 10.0]], CLOSE, SECTOR)


def test_after_close_moves_the_next_day():
    row = _one("2026-03-03T16:05:00-05:00").iloc[0]
    assert row["timing"] == "After close" and row["move"] == pytest.approx(0.10)
    assert row["sector_move"] == pytest.approx(0.02) and row["excess"] == pytest.approx(0.08)
    assert row["drift"] == pytest.approx(99 / 110 - 1)


def test_before_open_moves_the_same_day():
    row = _one("2026-03-04T07:00:00-05:00").iloc[0]
    assert row["timing"] == "Before open" and row["move"] == pytest.approx(0.10)


def test_friday_evening_moves_monday():
    row = _one("2026-03-06T17:00:00-05:00").iloc[0]
    assert row["move"] == pytest.approx(0) and row["date"] == pd.Timestamp("2026-03-06")


def test_unknown_time_uses_the_two_day_move():
    row = _one("2026-03-04T00:00:00").iloc[0]
    assert row["timing"] == "Unknown" and row["move"] == pytest.approx(99 / 100 - 1)


def test_other_time_zones_are_converted():
    assert _one("2026-03-03T21:05:00+00:00").iloc[0]["timing"] == "After close"


def test_reports_outside_the_history_and_unpublished_ones_are_skipped():
    assert _one("2020-03-03T16:05:00-05:00").empty and _one("2026-03-17T16:05:00-04:00").empty
    assert _one("2026-03-03T16:05:00-05:00", reported=None).empty
    assert events.reaction_summary(_one("bad")) == {}


def test_summary():
    rows = [["2026-03-03T16:05:00-05:00", 1.0, 1.1, 10], ["2026-03-05T07:00:00-05:00", 1.0, 0.9, -10]]
    found = events.reaction_summary(events.earnings_reactions(rows, CLOSE))
    assert (found["reports"], found["beats"], found["misses"], found["beat_rate"]) == (2, 1, 1, 0.5)
    assert found["after_beat"] == pytest.approx(0.10) and found["after_miss"] == pytest.approx(-0.10)


def test_upcoming_events_are_sorted_and_not_past():
    extras = {"calendar": {"earnings": "2027-01-29", "ex_dividend": "2026-11-12", "dividend_payment": "2026-12-22"},
              "earnings": [["2027-01-28T16:00:00-05:00", 2.9, None, None], ["2026-11-02T16:00:00-05:00", 1, 1, 0]]}
    found = events.upcoming_events(extras, pd.Timestamp("2026-12-22 15:00"))
    assert [(e["event"], e["days"]) for e in found] == [("Dividend payment", 0), ("Earnings report", 37)]
    assert events.upcoming_events({}) == []


def test_overview_section():
    at = open_company("AAPL", "Reports and News", "Earnings and Dates")
    labels = [m.label for m in at.metric]
    assert "Typical move" in labels and "Reports above estimates" in labels
