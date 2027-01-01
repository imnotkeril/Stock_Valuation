"""Figures as they were known on each day (SPEC rule R3), offline."""

import pandas as pd
import pytest

from StockAnalysisSystem.src.models.trailing import TrailingYears
from StockAnalysisSystem.src.utils import point_in_time as pit
from StockAnalysisSystem.tests.test_thesis import quarterly_facts

ITEMS = ("revenue", "total_equity", "diluted_shares")


def _company(rows, cik=1):
    """Facts out of ``(concept, unit, start, end, value, filing, form, filed)``."""
    tagged = {}
    for concept, unit, start, end, value, accession, form, filed in rows:
        row = {"end": end, "val": value, "accn": accession, "form": form, "filed": filed, "fp": "FY"}
        tagged.setdefault(concept, {"units": {}})["units"].setdefault(unit, []).append({**row, "start": start} if start else row)
    return TrailingYears([{"cik": cik, "facts": {"us-gaap": tagged}}])


def _annual(year, revenue, shares, filed, form="10-K", **earlier):
    """An annual report with the years it repeats: ``y2020=(revenue, shares)``."""
    years = {year: (revenue, shares), **{int(name[1:]): values for name, values in earlier.items()}}
    accession = f"{filed}-{form}"
    return [(concept, unit, f"{y}-01-01", f"{y}-12-31", value, accession, form, filed)
            for y, (sales, count) in years.items()
            for concept, unit, value in (("Revenues", "USD", sales), ("NetIncomeLoss", "USD", sales / 10),
                                         ("WeightedAverageNumberOfDilutedSharesOutstanding", "shares", count))]


def _on(table, *days):
    return pit.on_days(table, pd.DatetimeIndex(days))


def test_a_figure_counts_from_the_day_of_its_filing():
    table = pit.known_figures(_company([*_annual(2020, 100.0, 10.0, "2021-02-20"), *_annual(2021, 120.0, 10.0, "2022-02-20")]), ITEMS)
    revenue = _on(table, "2021-02-19", "2021-02-20", "2022-02-19", "2022-02-20")["revenue"]
    assert pd.isna(revenue.iloc[0]) and revenue.tolist()[1:] == [100.0, 100.0, 120.0]


def test_a_restatement_counts_only_from_the_restated_filing():
    rows = [*_annual(2020, 100.0, 10.0, "2021-02-20"), *_annual(2020, 80.0, 10.0, "2021-06-01", form="10-K/A"),
            *_annual(2021, 120.0, 10.0, "2022-02-20", y2020=(75.0, 10.0))]
    table = pit.known_figures(_company(rows), ITEMS)
    assert _on(table, "2021-05-31", "2021-06-01", "2022-02-19", "2022-02-20")["revenue"].tolist() == [100.0, 80.0, 80.0, 120.0]
    assert 75.0 not in table["value"].tolist()  # the past year as told later is never shown as known in the past


def test_twelve_months_move_with_every_quarter():
    years = TrailingYears([quarterly_facts(growth=0.10)])
    table = pit.known_figures(years, ITEMS)
    revenue = table[table["item"] == "revenue"]
    assert len(revenue) >= 12 and revenue["value"].is_monotonic_increasing and (revenue["filed"] > revenue["end"]).all()
    last = revenue.iloc[-1]
    assert last["value"] == pytest.approx(years.level("revenue", last["end"]))


def test_an_out_of_date_figure_is_a_gap():
    table = pit.known_figures(_company(_annual(2020, 100.0, 10.0, "2021-02-20")), ITEMS)
    end = pd.Timestamp("2020-12-31")
    found = _on(table, end + pd.Timedelta(days=pit.STALE_DAYS), end + pd.Timedelta(days=pit.STALE_DAYS + 1))["revenue"]
    assert found.iloc[0] == 100.0 and pd.isna(found.iloc[1])


def test_the_apple_split_of_2020():
    """Counts as Apple reported them; 4 for 1 on Aug 31, 2020."""
    def quarter(end, start, shares, accession, form, filed):
        return [("NetIncomeLoss", "USD", start, end, 1e9, accession, form, filed),
                ("WeightedAverageNumberOfDilutedSharesOutstanding", "shares", start, end, shares, accession, form, filed)]

    years = _company([*quarter("2019-09-28", "2018-09-30", 4_648_913_000, "a", "10-K", "2019-10-31"),
                      *quarter("2020-06-27", "2020-03-29", 4_354_788_000, "b", "10-Q", "2020-07-31"),
                      *quarter("2020-09-26", "2019-09-29", 17_528_214_000, "c", "10-K", "2020-10-30")])
    table = pit.known_figures(years, ["diluted_shares"], [["2014-06-09", 7.0], ["2020-08-31", 4.0]])
    days = pd.DatetimeIndex(["2020-08-28", "2020-08-31", "2020-10-30"])
    known = pit.on_days(table, days)
    assert known["diluted_shares"].tolist() == [4 * 4_354_788_000, 4 * 4_354_788_000, 17_528_214_000]
    close = pd.Series([499.23 / 4, 129.04, 108.86], index=days)  # Yahoo restates the prices before the split
    value = pit.market_value(known, close, 17_528_214_000 * 108.86)
    assert value.iloc[0] == pytest.approx(499.23 * 4_354_788_000)  # the real value of that day, no jump at the split
    assert value.iloc[1] / value.iloc[0] == pytest.approx(129.04 * 4 / 499.23)


def test_another_class_of_shares_gives_no_market_value():
    days = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
    close = pd.Series([360.0, 362.0], index=days)
    known = pd.DataFrame({"diluted_shares": [1.4e6, 1.4e6]}, index=days)  # Berkshire counts A shares
    assert pit.market_value(known, close, 7.8e11).empty
    assert pit.market_value(known, close, None).empty and pit.market_value(known.drop(columns="diluted_shares"), close, 1.0).empty


def test_a_count_in_the_wrong_unit_is_left_out():
    days = pd.DatetimeIndex(["2022-01-03", "2023-01-03", "2024-01-02"])
    known = pd.DataFrame({"diluted_shares": [100.0, 100_000.0, 100.0]}, index=days)
    value = pit.market_value(known, pd.Series(10.0, index=days), 1000.0)
    assert value.index.tolist() == [days[0], days[2]] and value.tolist() == [1000.0, 1000.0]


def test_without_filings_there_is_nothing():
    table = pit.known_figures(TrailingYears([]), ITEMS)
    days = pd.DatetimeIndex(["2024-01-02"])
    assert table.empty and list(table.columns) == pit.COLUMNS
    assert pit.on_days(table, days, ITEMS).isna().all().all() and len(pit.on_days(table, days, ITEMS).columns) == 3
    assert pit.market_value(pit.on_days(table, days), pd.Series([1.0], index=days), 1.0).empty


def test_splits_of_the_loader():
    found = pit.split_series([["2020-08-31T00:00:00-04:00", 4.0], ["2014-06-09", 7.0]])
    assert found.tolist() == [7.0, 4.0] and found.index[1] == pd.Timestamp("2020-08-31") and pit.split_series(None).empty
