"""Base rates of revenue growth (SPEC AC53.3)."""

import numpy as np
import pandas as pd
import pytest

from StockAnalysisSystem.src.models import base_rates as br


def _company(cik, values, first=2000, month=12):
    return pd.DataFrame({"cik": cik, "period_end": [pd.Timestamp(first + i, month, 28) for i in range(len(values))],
                         "value": np.array(values, float) * 1e9})


def test_growth_is_the_yearly_rate_over_the_horizon():
    found = br.growth_observations(_company(1, [2 * 1.1 ** i for i in range(6)]))
    assert found[["years", "start"]].values.tolist() == [[3, 2000], [5, 2000], [3, 2001], [3, 2002]]
    assert found["growth"].tolist() == pytest.approx([0.1] * 4)


def test_small_zero_and_negative_revenue_is_left_out():
    assert br.growth_observations(_company(1, [0.9, 1, 1, 1])).empty
    assert br.growth_observations(_company(1, [2, 2, 2, 0])).empty
    assert br.growth_observations(_company(1, [2, 2, 2, -3])).empty


def test_unit_errors_and_reporting_company_changes_are_dropped():
    assert br.growth_observations(_company(1, [2, 2000, 2.1, 2.2])).empty
    assert len(br.growth_observations(_company(1, [2, 9.9, 9.9, 9.9]))) == 1  # a large acquisition stays


def test_a_missing_year_is_not_replaced_by_a_neighbour():
    gap = _company(1, [2, 2, 2, 2, 2]).drop(index=3)
    assert br.growth_observations(gap).query("start == 2000").empty


def test_table_shares():
    data = pd.concat([_company(i, [2, 2, 2, 2 * (1 + g) ** 3]) for i, g in enumerate([0.0, 0.055, 0.105, 0.205])])
    table = br.build_table(br.growth_observations(data)).set_index("growth")["share"]
    assert (table[0.05], table[0.10], table[0.20], table[0.21]) == (0.75, 0.5, 0.25, 0.0)


@pytest.fixture
def small(tmp_path):
    path = tmp_path / "t.csv"
    rows = [(5, 1000000000, g, s, 100, 40, 2006, 2020) for g, s in ((-0.10, 0.9), (0.10, 0.4), (0.50, 0.0))]
    rows += [(5, 5000000000, 0.1, 0.4, 99, 40, 2006, 2020)]
    path.write_text("# x built 2026-01-02 by y\n" + pd.DataFrame(rows, columns=[
        "years", "size_from", "growth", "share", "observations", "companies", "first_start", "last_start"]).to_csv(index=False))
    return path


def test_lookup_interpolates_and_names_the_group(small):
    found = br.lookup(2e9, 0.30, 5, small)
    assert found["share"] == pytest.approx(0.2) and found["size"] == "$1-5 billion" and not found["beyond"]
    assert br.lookup(2e9, 0.9, 5, small)["beyond"] and br.as_of(small) == "2026-01-02"


@pytest.mark.parametrize("revenue, growth, years", [(6e9, 0.1, 5), (0.5e9, 0.1, 5), (None, 0.1, 5), (2e9, None, 5),
                                                    (2e9, float("nan"), 5), (2e9, 0.1, 10)])
def test_lookup_says_nothing_without_enough_data(small, revenue, growth, years):
    assert br.lookup(revenue, growth, years, small) is None


def test_shipped_table_is_complete_and_plausible():
    table = pd.read_csv(br.FILE, comment="#")
    assert len(table) == len(br.HORIZONS) * len(br.SIZES) * len(br.THRESHOLDS)
    assert (table["observations"] >= br.MIN_OBSERVATIONS).all()
    for _, part in table.groupby(["years", "size_from"]):
        assert part.sort_values("growth")["share"].is_monotonic_decreasing
    # The figures shown to the owner before the build, to one point
    for revenue, growth, share in ((2e9, 0.05, 0.55), (2e9, 0.10, 0.28), (10e9, 0.10, 0.18), (50e9, 0.15, 0.056),
                                   (200e9, 0.20, 0.016)):
        assert br.lookup(revenue, growth, 5)["share"] == pytest.approx(share, abs=0.011)
