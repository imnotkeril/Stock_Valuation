"""Section Similar Situations: examples with an honest label (offline, SPEC AC64.1, AC64.2)."""

import numpy as np
import pandas as pd
import pytest

from StockAnalysisSystem.src.models import similar_cases as sc
from StockAnalysisSystem.src.pages.company_analysis import similar_cases_panel as panel
from StockAnalysisSystem.tests.app_driver import open_company
from StockAnalysisSystem.tests.test_market_screener import snapshot  # noqa: F401 - fixture
from StockAnalysisSystem.tests.test_passport import rated  # noqa: F401 - fixture
from StockAnalysisSystem.tests.test_similar_cases import made_cases

T = pd.Timestamp


def stored(cases):
    path = sc.cases_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    cases.to_parquet(path)


def close_cases(companies=60, sector="Technology", **changes):
    """Cases that differ little, so that every company finds them close."""
    cases = made_cases(years=range(2012, 2024), companies=companies, sector=sector)
    return cases.assign(multiple=5.0, **changes)


@pytest.fixture
def company(monkeypatch):
    """AAPL as a row in the middle of the cases."""
    row = pd.DataFrame({"as_of": [T("2026-12-22")], "symbol": "AAPL", "sector": "Technology", **{f: [0.5] for f in sc.FEATURES}, "multiple": 5.0})
    monkeypatch.setattr(sc, "today", lambda *args: row)
    return row


def page(at):
    return " ".join(e.value for kind in (at.info, at.caption, at.markdown, at.subheader) for e in kind)


def table(at, word):
    return next(d.value for d in at.dataframe if word in d.value.columns)


def open_it():
    at = open_company("AAPL", "Valuation", "Similar Situations")
    assert not at.exception and not at.error and not at.warning
    return at


def test_label_and_cases_are_shown(rated, company):  # noqa: F811
    stored(close_cases())
    at = open_it()
    assert panel.LABEL in at.info[0].value and "did **not** tell" in at.info[0].value
    assert panel.SURVIVORS in page(at) and "not investment advice" in page(at)
    examples = table(at, "Situation of")
    assert len(examples) == panel.EXAMPLES and examples["Situation of"].str.fullmatch(r"June 20(1\d|2[0-3])").all()
    outcomes = table(at, "Middle case").set_index("Outcome")
    found = sc.similar(sc.known_cases(sc.load_cases(), "Technology", T("2026-12-22"), "return_3y"), company)[0]
    assert outcomes.loc["Share, 3 years", "Middle case"] == f"{found['return_3y'].median():+.1%}"
    assert outcomes.loc["Share, 3 years", "Ahead of the sector"] == f"{(found['return_3y'] > 0).sum()} of {len(found)}"


@pytest.mark.parametrize("prepare, words", [
    (lambda: None, "not on this computer"), (lambda: stored(close_cases(companies=20, sector="Energy")), "Few similar situations")])
def test_without_enough_cases_nothing_is_drawn(rated, company, prepare, words):  # noqa: F811
    prepare()
    at = open_it()
    assert words in page(at) and panel.LABEL in at.info[0].value
    assert not any("Situation of" in d.value.columns or "Middle case" in d.value.columns for d in at.dataframe)


def test_without_the_universe_the_reason_is_named():
    assert "download it once" in page(open_it())


def test_too_few_characteristics_are_named(rated, company, monkeypatch):  # noqa: F811
    stored(close_cases())
    monkeypatch.setattr(sc, "today", lambda *args: company.assign(growth=np.nan, debt=np.nan))
    assert "Missing: Revenue growth a year, 3 years; Debt / assets." in page(open_it())


def test_an_outcome_of_few_cases_has_no_figures():
    cases = close_cases().head(40)
    cases.loc[10:, "return_5y"] = np.nan
    found = panel.outcome_table(cases).set_index("Outcome")
    assert found.loc["Share, 5 years", "Cases"] == 10 and (found.loc["Share, 5 years"].iloc[1:] == panel.NONE).all()
    assert len(panel.outcome_figure(cases, pd.Series(dtype=str)).data) == 2


def test_figures_of_today_follow_the_rules_of_the_cases(snapshot):  # noqa: F811
    """Same day, same reports: the row of today equals the row of the cases."""
    days = {T(year, 6, 30): snapshot.assign(market_cap=pd.to_numeric(snapshot["market_cap"]) * 1e9 * 1.1 ** (year - 2020), fiscal_year_end=f"{year - 1}-12-31")
            for year in range(2020, 2027)}
    prices = pd.DataFrame(100.0, index=pd.bdate_range("2020-01-01", "2026-12-01"), columns=snapshot.index)
    large = {day: rows[~rows["secondary_class"].astype(bool) & (rows["market_cap"] >= sc.MIN_MARKET_CAP)] for day, rows in days.items()}
    cases = sc.build_cases(large, prices)
    last = T("2026-06-30")
    symbol = large[last].index[0]
    expected = cases[(cases["as_of"] == last) & (cases["symbol"] == symbol)].reset_index(drop=True)
    found = sc.today(days[last], cases, symbol, last)
    pd.testing.assert_frame_equal(found, expected[found.columns], check_dtype=False)
    assert found["multiple_gap"].notna().all()
    assert sc.today(days[last], cases, "NOT THERE", last).empty
