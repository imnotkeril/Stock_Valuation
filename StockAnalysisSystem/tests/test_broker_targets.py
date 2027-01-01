"""Broker targets: share basis around a split, one house per firm, stale rule, record and estimates (F55)."""

import numpy as np
import pandas as pd
import pytest

from StockAnalysisSystem.src.utils import broker_targets as bt

SPLIT = [(pd.Timestamp("2020-08-31"), 4.0)]
TODAY = pd.Timestamp("2026-06-30")


def _payload(*rows, splits=()):
    """Rows of (day, firm, target) or (day, firm, target, old target, target action, grade)."""
    full = [(*row, *(None, "Maintains", "Buy")[len(row) - 3:]) for row in rows]
    return {"grades": [[f"{day}T10:00:00", firm, grade, "", "main", action, target, old]
                       for day, firm, target, old, action, grade in full], "splits": [list(s) for s in splits]}


def _prices(start="2019-01-01", end="2026-06-30", value=100.0):
    days = pd.bdate_range(start, end)
    return pd.DataFrame({"Close": np.full(len(days), value)}, index=days)


# --- share basis (recorded from Yahoo, Apple around the 4:1 split of 2020-08-31) -------------------
@pytest.mark.parametrize("day, published, price, expected", [
    ("2020-07-31", 480.00, 106.3, 120.0),     # DA Davidson, old basis
    ("2020-08-05", 121.25, 110.1, 121.25),    # Wells Fargo, already restated before the split
    ("2020-08-25", 600.00, 124.8, 150.0),     # Wedbush, old basis
    ("2020-08-25", 132.50, 124.8, 132.5),     # Cowen on the same day, already restated
    ("2020-09-01", 480.00, 134.2, 120.0),     # Deutsche Bank, old figure still on the old basis
    ("2020-09-17", 135.00, 110.3, 135.0),
])
def test_targets_around_the_apple_split(day, published, price, expected):
    assert bt.on_todays_basis(published, pd.Timestamp(day), SPLIT, price) == pytest.approx(expected)


def test_far_from_a_split_the_basis_is_not_guessed():
    # 480 before the split is 120 of today even when the price was four times lower
    assert bt.on_todays_basis(480.0, pd.Timestamp("2019-06-03"), SPLIT, 30.0) == pytest.approx(120.0)


def test_months_before_a_split_an_unclear_target_is_dropped():
    assert bt.on_todays_basis(95.0, pd.Timestamp("2020-06-23"), SPLIT, 91.6) is None  # Apple, restated without a sign
    assert bt.on_todays_basis(400.0, pd.Timestamp("2020-06-23"), SPLIT, 91.6) == pytest.approx(100.0)


def test_an_optimistic_target_after_a_two_for_one_split_stays():
    assert bt.on_todays_basis(160.0, pd.Timestamp("2020-09-10"), [(pd.Timestamp("2020-08-31"), 2.0)], 100.0) == 160.0


def test_spin_off_ratios_are_applied_but_never_undone():
    spin = [(pd.Timestamp("2022-04-11"), 1.324)]
    assert bt.on_todays_basis(30.0, pd.Timestamp("2022-03-20"), spin, 10.0) == pytest.approx(30 / 1.324)


def test_zero_means_no_target():
    assert bt.on_todays_basis(0.0, TODAY, [], 100.0) is None


# --- names ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("names", [
    ("Deutsche Bank", "Deutsche bank"), ("KeyBanc", "Keybanc", "KeyBanc Capital Markets"),
    ("Cowen & Co.", "TD Cowen"), ("SunTrust Robinson Humphrey", "Truist Securities"),
    ("BNP Paribas", "BNP Paribas Exane", "Exane BNP Paribas"), ("B of A Securities", "Bank of America"),
    ("SVB Leerink", "SVB Securities", "Leerink Partners", "Leerink Swann"), ("Evercore ISI Group", "ISI Group"),
    ("JMP Securities", "Citizens Capital Markets", "Citizens"), ("JP Morgan", "JPMorgan"),
    ("Redburn Partners", "Redburn Atlantic", "Rothschild & Co"),
])
def test_spellings_of_one_house(names):
    assert len({bt.house(name) for name in names}) == 1


def test_different_houses_stay_apart():
    names = ("TD Securities", "TD Cowen", "Credit Suisse", "UBS", "MKM Partners", "Roth Capital", "Capital One",
             "Citigroup", "Citizens", "Morgan Stanley", "JP Morgan", "Wells Fargo", "William Blair")
    assert len({bt.house(name) for name in names}) == len(names)


# --- table ---------------------------------------------------------------------------------------
def test_last_target_of_every_firm_against_price_and_value():
    history = bt.target_history(_payload(
        ("2026-06-01", "UBS", 120.0, 110.0, "Raises", "Neutral"), ("2026-02-02", "UBS", 110.0),
        ("2025-06-15", "Barclays", 90.0), ("2026-05-05", "Baird", 0.0, 0.0, "", "Hold"),
        ("2026-03-03", "Baird", 130.0)), _prices())
    table = bt.current_targets(history, 100.0, 80.0, TODAY).set_index("firm")
    assert list(table.index) == ["UBS", "Baird", "Barclays"]
    ubs = table.loc["UBS"]
    assert (ubs["to_price"], ubs["to_value"], ubs["change"]) == pytest.approx((0.2, 0.5, 120 / 110 - 1))
    assert ubs["grade"] == "Neutral"
    assert table.loc["Baird", "target"] == 130 and table.loc["Baird", "grade"] == "Hold"  # the later note has no target
    assert table["stale"].to_dict() == {"UBS": False, "Baird": False, "Barclays": True}
    assert bt.target_summary(table) == {"count": 2, "median": 125.0, "low": 120.0, "high": 130.0}


def test_a_withdrawn_target_is_not_shown():
    history = bt.target_history(_payload(("2026-06-01", "UBS", 0.0, 0.0, "Removes", "Hold"), ("2026-02-02", "UBS", 110.0)),
                                _prices())
    assert bt.current_targets(history, 100.0, 80.0, TODAY).empty


def test_the_day_twelve_months_ago_is_not_stale_yet():
    history = bt.target_history(_payload(("2025-06-30", "UBS", 1.0), ("2025-06-29", "Baird", 1.0)), None)
    assert bt.current_targets(history, 100.0, None, TODAY)["stale"].tolist() == [False, True]


def test_no_data_gives_empty_tables():
    history = bt.target_history({}, _prices())
    current = bt.current_targets(history, 100.0, 80.0, TODAY)
    assert history.empty and current.empty and bt.target_summary(current)["count"] == 0
    results = bt.outcomes(history, _prices())
    assert bt.record(results).empty and bt.record_of_all(results) is None
    assert bt.estimate_changes({}) == [] and bt.revenue_estimates({}) == []


# --- record --------------------------------------------------------------------------------------
def _jump(day="2024-06-03", before=100.0, after=120.0):
    prices = _prices("2023-01-02", "2025-12-31", before)
    prices.loc[prices.index >= day, "Close"] = after
    return prices


def test_outcome_of_one_target_by_hand():
    prices = _jump()
    prices["High"], prices["Low"] = prices["Close"], prices["Close"]
    prices.loc["2024-03-01", "High"] = 151.0  # one day above the target of 150
    history = bt.target_history(_payload(("2024-01-10", "UBS", 150.0), ("2024-01-10", "Baird", 160.0),
                                         ("2024-01-10", "Barclays", 90.0)), prices)
    results = bt.outcomes(history, prices).set_index("firm")
    assert results.loc["UBS", "error"] == pytest.approx(abs(120 / 150 - 1))
    assert results.loc["UBS", "no_change"] == pytest.approx(0.2)
    assert results["touched"].to_dict() == {"UBS": True, "Baird": False, "Barclays": False}


def test_targets_younger_than_a_year_are_not_judged():
    prices = _jump()
    history = bt.target_history(_payload(("2025-03-03", "UBS", 130.0), ("2022-01-10", "UBS", 130.0)), prices)
    assert bt.outcomes(history, prices).empty  # the first is too young, the prices begin after the second


def test_record_needs_five_targets():
    prices = _jump()
    months = pd.bdate_range("2023-07-03", "2024-04-30", freq="BMS")
    rows = [(f"{day:%Y-%m-%d}", "UBS", 120.0) for day in months[:5]] + [(f"{day:%Y-%m-%d}", "Baird", 300.0) for day in months[:4]]
    results = bt.outcomes(bt.target_history(_payload(*rows), prices), prices)
    table = bt.record(results)
    assert table["firm"].tolist() == ["UBS"] and table.loc[0, "targets"] == 5
    everyone = bt.record_of_all(results)
    assert (everyone["targets"], everyone["firms"]) == (9, 2)


# --- estimates -----------------------------------------------------------------------------------
def test_estimate_changes():
    payload = {"eps_trend": {"0y": {"current": 9.0, "7daysAgo": 9.0, "30daysAgo": 9.5, "90daysAgo": 10.0, "currency": "USD"},
                             "+1y": {"current": 0.5, "90daysAgo": -1.0}, "0q": {"current": None}},
               "eps_revisions": {"0y": {"upLast30days": 2.0, "downLast30days": 7.0}},
               "revenue_estimate": {"0y": {"avg": 100.0, "low": 90.0, "high": 120.0, "growth": 0.1, "numberOfAnalysts": 30.0}}}
    year, following = bt.estimate_changes(payload)
    assert year["change_90"] == pytest.approx(-0.1) and (year["up_30"], year["down_30"]) == (2, 7)
    assert year["eps"][60] is None and following["change_90"] is None  # from a loss no percentage
    assert bt.revenue_estimates(payload)[0]["analysts"] == 30
