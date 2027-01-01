"""Similar situations and their test on history (SPEC AC64.1, AC64.2)."""

import numpy as np
import pandas as pd
import pytest

from StockAnalysisSystem.src.models import similar_cases as sc

T = pd.Timestamp


def made_cases(years=range(2012, 2024), companies=80, link=0.0, seed=0, sector="Technology"):
    """Cases whose outcome follows ``growth`` with the strength ``link``."""
    rng = np.random.default_rng(seed)
    out = []
    for year in years:
        values = {f: rng.uniform(0, 1, companies) for f in sc.FEATURES}
        rows = pd.DataFrame({"as_of": T(year, 6, 30), "symbol": [f"C{i}" for i in range(companies)], "sector": sector, **values})
        for name in sc.OUTCOMES:
            rows[name] = link * (rows["growth"] - 0.5) + rng.normal(0, 0.1, companies)
        out.append(rows)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------
# Characteristics and outcomes
# ---------------------------------------------------------------------------
def snapshot(**columns):
    base = {"sector": ["Technology", "Technology", "Financials"], "market_cap": [100.0, 300.0, 200.0], "revenue_0": [133.1, 50.0, 80.0],
            "revenue_1": [121.0, 50.0, 80.0], "revenue_2": [110.0, 50.0, 80.0], "revenue_3": [100.0, 0.0, 80.0],
            "operating_income_0": [26.62, 5.0, None], "operating_income_1": [12.1, 5.0, None], "operating_income_2": [11.0, None, None],
            "operating_income_3": [10.0, None, None], "net_income_0": [1.0, 1.0, 16.0], "net_income_1": [1.0, 1.0, 8.0],
            "net_income_2": [1.0, 1.0, 8.0], "net_income_3": [1.0, 1.0, 8.0], "long_term_debt_0": [30.0, None, 500.0],
            "total_assets_0": [200.0, 100.0, 1000.0], "equity_0": [90.0, 50.0, 100.0], "fiscal_year_end": "2020-03-31"}
    return pd.DataFrame({**base, **columns}, index=["A", "B", "BANK"])


def test_characteristics_of_one_day():
    found = sc.describe(snapshot())
    assert found.loc["A", "growth"] == pytest.approx(0.10) and found.loc["A", "margin_gap"] == pytest.approx(0.20 - 0.10)
    assert found.loc["A", "debt"] == pytest.approx(0.15) and found.loc["A", "multiple"] == pytest.approx(100 / 133.1)
    assert found["size"].tolist() == [0.5, 1.0, 1.0]
    # no revenue three years ago, one earlier margin only, no debt line: missing and not zero
    assert found.loc["B", ["growth", "margin_gap", "debt"]].isna().all()
    # a bank: net margin, equity to assets, price to book
    assert found.loc["BANK", ["margin_gap", "debt", "multiple"]].tolist() == pytest.approx([0.10, 0.10, 2.0])


def prices(**paths):
    days = pd.bdate_range("2012-01-02", "2020-12-31")
    return pd.DataFrame({name: 100 * (1 + yearly) ** ((days - days[0]).days / 365.25) for name, yearly in paths.items()}, index=days)


def test_outcomes_are_against_the_sector_and_end_in_time():
    total = prices(A=0.10, B=0.20, BANK=0.05)
    days = {T(y, 6, 30): snapshot(fiscal_year_end=f"{y}-03-31", market_cap=[100.0 * 2 ** (y - 2012), 300.0, 200.0]) for y in range(2012, 2021)}
    cases = sc.build_cases(days, total).set_index(["as_of", "symbol"])
    first = cases.loc[T("2012-06-30")]
    assert first.loc["A", "return_3y"] == pytest.approx(-0.05, abs=1e-3) and first.loc["B", "return_3y"] == pytest.approx(0.05, abs=1e-3)
    assert first.loc["BANK", "return_3y"] == 0 and first.loc["A", "revenue_3y"] == pytest.approx(0)
    assert cases.loc[T("2017-06-30"), "return_3y"].notna().all() and cases.loc[T("2018-06-30"), "return_3y"].isna().all()
    assert cases.loc[T("2015-06-30"), "return_5y"].notna().all() and cases.loc[T("2016-06-30"), "return_5y"].isna().all()
    # the multiple against its own past: two earlier years at least, only earlier ones
    assert cases.loc[T("2013-06-30"), "multiple_gap"].isna().all()
    assert cases.loc[(T("2014-06-30"), "A"), "multiple_gap"] == pytest.approx(np.log(4 / 1.5))
    assert cases.loc[(T("2014-06-30"), "B"), "multiple_gap"] == pytest.approx(0)


def test_returns_use_no_day_after_the_end():
    total = prices(A=0.10)
    changed = total.copy()
    changed.loc["2015-07-01":] *= 5
    for table in (total, changed):
        assert sc.total_returns(table, T("2012-06-30"), 3)["A"] == pytest.approx(0.10, abs=1e-3)
    assert sc.total_returns(total, T("2018-06-30"), 3).empty


# ---------------------------------------------------------------------------
# Choice of similar cases
# ---------------------------------------------------------------------------
def test_only_finished_cases_of_other_companies_of_the_sector():
    cases = pd.concat([made_cases(companies=300), made_cases(sector="Energy", seed=1)], ignore_index=True)
    day = T("2018-06-30")
    pool = sc.known_cases(cases, "Technology", day, "return_3y")
    assert pool["as_of"].max() == T("2015-06-30") and set(pool["sector"]) == {"Technology"}
    assert sc.known_cases(cases, "Technology", day, "return_5y")["as_of"].max() == T("2013-06-30")
    target = cases[(cases["as_of"] == day) & (cases["symbol"] == "C3") & (cases["sector"] == "Technology")]
    found = sc.similar(pool, target)[0]
    assert sc.MIN_CASES <= len(found) <= sc.MAX_CASES and "C3" not in set(found["symbol"])
    for _, own in found.groupby("symbol"):
        assert (own["as_of"].dt.year.sort_values().diff().dropna() >= sc.APART).all()
    assert found["distance"].is_monotonic_increasing and found["distance"].max() <= sc.MAX_DISTANCE


def test_too_few_cases_give_no_answer():
    cases = made_cases(years=range(2016, 2021), companies=sc.MIN_CASES)  # without the company itself one is missing
    target = cases[(cases["as_of"] == T("2020-06-30"))].head(1)
    assert sc.similar(sc.known_cases(cases, "Technology", T("2020-06-30"), "return_3y"), target)[0].empty
    assert sc.similar(cases.iloc[:0], target)[0].empty


def test_a_case_with_two_gaps_is_not_compared():
    cases = made_cases()
    pool = sc.known_cases(cases, "Technology", T("2020-06-30"), "return_3y")
    target = cases[cases["as_of"] == T("2020-06-30")].head(1)
    assert len(sc.similar(pool, target.assign(debt=np.nan))[0]) >= sc.MIN_CASES
    assert sc.similar(pool, target.assign(debt=np.nan, growth=np.nan))[0].empty


# ---------------------------------------------------------------------------
# Test on history
# ---------------------------------------------------------------------------
def test_the_test_finds_a_link_that_is_there():
    answers = sc.ask(made_cases(companies=150, link=0.6), "return_3y")
    years = sc.by_year(answers)
    found = sc.verdict(years)
    assert len(years) >= 7 and found["power"] and found["ic"] > 0.2 and (years["spread"] > 0).all()
    assert sc.by_sector(answers)["ic"].iloc[0] == pytest.approx(found["ic"])


def test_the_test_finds_nothing_in_noise():
    powers = [sc.verdict(sc.by_year(sc.ask(made_cases(companies=150, seed=s), "return_3y")))["power"] for s in range(5)]
    assert not any(powers)


def test_verdict_needs_every_condition():
    good = pd.DataFrame({"ic": [0.1, 0.12, 0.11, 0.1, 0.09, 0.1, 0.12], "skill": [0.02] * 7})
    assert sc.verdict(good)["power"]
    assert not sc.verdict(good.assign(skill=0.005))["power"]
    assert not sc.verdict(good.assign(ic=[0.3, 0.3, 0.3, 0.3, 0.3, -0.01, -0.01]))["checks"]["positive"]
    assert not sc.verdict(good.iloc[:0])["power"]


def test_later_outcomes_do_not_change_an_answer():
    cases = made_cases(companies=100, link=0.3)
    changed = cases.copy()
    changed.loc[changed["as_of"] > T("2015-06-30"), "return_3y"] += 5
    day = T("2018-06-30")
    one, two = (rows[rows["as_of"] == day].reset_index(drop=True) for rows in (sc.ask(c, "return_3y") for c in (cases, changed)))
    pd.testing.assert_frame_equal(one.drop(columns="outcome"), two.drop(columns="outcome"))
