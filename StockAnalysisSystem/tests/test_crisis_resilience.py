"""Results in past crises (SPEC F46): fiscal years, one concept per comparison, wording."""

import pandas as pd
import pytest

from StockAnalysisSystem.src.models.crisis_resilience import CRISES, by_fiscal_year, crisis_effect, crisis_table
from StockAnalysisSystem.src.pages.company_analysis.crisis_panel import effect_text, recovery_text
from StockAnalysisSystem.src.utils import sec_edgar as sec

COVID = CRISES[1]


def series(values, month_day="12-31"):
    return pd.Series({pd.Timestamp(f"{year}-{month_day}"): float(v) for year, v in values.items()})


def test_fiscal_year_ending_in_january_belongs_to_the_year_before():
    values = by_fiscal_year(pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2021-01-30", "2022-01-01", "2022-06-30"])))
    assert values.to_dict() == {2020: 1.0, 2021: 2.0, 2022: 3.0}


def test_worst_year_and_recovery():
    effect = crisis_effect([series({2019: 100, 2020: 80, 2021: 90, 2022: 99, 2023: 104})], COVID)
    assert effect["change"] == pytest.approx(-0.2)
    assert (effect["worst_year"], effect["recovered"]) == (2020, 2023)
    assert effect_text(effect) == "-20.0% (2020)" and recovery_text(effect) == "2023"


def test_not_recovered_yet_no_fall_loss_and_negative_base():
    assert recovery_text(crisis_effect([series({2019: 100, 2020: 80, 2021: 90})], COVID)) == "Not by 2021"
    assert recovery_text(crisis_effect([series({2019: 100, 2020: 101, 2021: 120})], COVID)) == "No fall"
    assert effect_text(crisis_effect([series({2019: 100, 2020: -5, 2021: 90})], COVID)) == "Negative (2020)"
    assert effect_text(crisis_effect([series({2019: -1, 2020: 5, 2021: 9})], COVID)) == "Base year not positive"


def test_a_comparison_never_mixes_two_concepts():
    old, new = series({2018: 50, 2019: 60}), series({2019: 100, 2020: 95, 2021: 110})
    assert crisis_effect([old, new], COVID)["base"] == 100
    assert crisis_effect([old, series({2020: 95, 2021: 110})], COVID) is None


def test_table_skips_crises_without_data():
    rows = crisis_table({"Revenue": [series({2019: 100, 2020: 80, 2021: 90})]})
    assert [row["crisis"].name for row in rows] == ["COVID-19"]
    assert list(rows[0]["effects"]) == ["Revenue"]
    assert crisis_table({}) == []


def test_concept_history_keeps_concepts_apart_and_uses_the_predecessor(monkeypatch):
    def entry(year, value):
        return {"end": f"{year}-12-31", "start": f"{year}-01-01", "val": value, "filed": f"{year + 1}-02-01",
                "form": "10-K", "fp": "FY"}

    facts = {"facts": {"us-gaap": {"Revenues": {"units": {"USD": [entry(2017, 1.0)]}},
                                   "SalesRevenueNet": {"units": {"USD": [entry(2016, 2.0)]}}}}}
    monkeypatch.setattr(sec, "get_cik", lambda ticker: "0000000001")
    monkeypatch.setattr(sec, "PREDECESSOR_CIKS", {1: 2})
    monkeypatch.setattr(sec, "_cached_json", lambda name, url: facts if name == "facts_0000000002" else {"facts": {}})
    history = sec.get_concept_history("X")
    assert list(history) == ["Revenue"]
    assert [s.tolist() for s in history["Revenue"]] == [[1.0], [2.0]]
