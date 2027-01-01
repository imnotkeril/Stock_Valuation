"""Price and fair value at the end of past years (SPEC AC62.3), offline."""

from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from StockAnalysisSystem.src.pages.company_analysis import value_history_panel as panel
from StockAnalysisSystem.src.utils import rates
from StockAnalysisSystem.src.valuation import past_values as pv
from StockAnalysisSystem.src.valuation import timing
from StockAnalysisSystem.tests.app_driver import open_company

years_since = timing.years_since  # conftest replaces the module attribute
B = 1e9
FLOW = {"Revenues": 100, "CostOfRevenue": 60, "OperatingIncomeLoss": 20, "NetIncomeLoss": 15, "IncomeTaxExpenseBenefit": 4, "InterestExpense": 1,
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest": 19,
        "DepreciationDepletionAndAmortization": 5, "NetCashProvidedByUsedInOperatingActivities": 21, "PaymentsToAcquirePropertyPlantAndEquipment": 6}
POINT = {"Assets": 150, "Liabilities": 80, "StockholdersEquity": 70, "AssetsCurrent": 60, "LiabilitiesCurrent": 30,
         "CashAndCashEquivalentsAtCarryingValue": 20, "LongTermDebtNoncurrent": 25, "LongTermDebtCurrent": 5}


def company(years=range(2011, 2026), growth=0.05, drop=(), restate=None):
    """10-K reports of a growing company, one billion shares; ``restate = (year, factor, filed)`` adds a 10-K/A."""
    tagged = {}

    def put(concept, unit, value, **row):
        tagged.setdefault(concept, {"units": {unit: []}})["units"][unit].append({"val": value, **row})

    def report(year, factor, **filing):
        size = B * factor * (1 + growth) ** (year - 2011)
        for concept, value in {**FLOW, **POINT}.items():
            if concept not in drop:
                put(concept, "USD", value * size, end=f"{year}-12-31", **({"start": f"{year}-01-01"} if concept in FLOW else {}), **filing)
        put("WeightedAverageNumberOfDilutedSharesOutstanding", "shares", B, start=f"{year}-01-01", end=f"{year}-12-31", **filing)

    for year in years:
        report(year, 1.0, accn=f"a{year}", form="10-K", filed=f"{year + 1}-02-15")
    if restate:
        report(restate[0], restate[1], accn="restated", form="10-K/A", filed=restate[2])
    return {"cik": 1, "facts": {"us-gaap": tagged}}


class Loader:
    """What ``count`` asks for."""

    def __init__(self, start="2010-01-01", info=None, rate=3.0, splits=None):
        self.days = pd.bdate_range(start, f"{date.today().year - 1}-12-31")
        self.info = {"sector": "Industrials", "industry": "Specialty Industrial Machinery", "market_cap": 300 * B, **(info or {})}
        self.rate, self.splits = rate, splits

    def get_company_info(self, ticker):
        return self.info

    def get_company_extras(self, ticker):
        return {"splits": self.splits, "dividends": [[f"{y}-06-15", 2.0] for y in range(2010, 2030)]}

    def get_historical_prices(self, ticker, start=None, end=None):
        steps = np.sin(np.arange(len(self.days)) / 15) * (0.004 if ticker == "ABC" else 0.002)
        close = 300 * np.exp(np.cumsum(steps - steps.mean()))
        return pd.DataFrame({"Close": close, "Adj Close": close}, index=self.days)

    def get_macro_indicators(self, names, start=None, end=None):
        frame = pd.DataFrame({"DGS10": self.rate}, index=self.days) if self.rate else pd.DataFrame()
        return dict.fromkeys(names, frame)


@pytest.fixture
def count(monkeypatch):
    monkeypatch.setattr(timing, "years_since", years_since)

    def run(facts, loader=None):
        monkeypatch.setattr(pv.report_facts, "get_facts", lambda ticker: facts)
        return {value.day[:4]: value for value in pv.count("ABC", loader or Loader())}
    return run


def test_every_year_end_since_2015(count):
    found = count([company()])
    assert list(found) == [str(year) for year in range(2015, date.today().year)]
    known = [v for v in found.values() if int(v.day[:4]) <= 2026]
    assert all(v.fair_value > 0 and v.low <= v.fair_value <= v.high and not v.why for v in known)
    assert found["2020"].fiscal_year_end == "2019-12-31" and found["2020"].risk_free_rate == 0.03
    assert found["2020"].beta == pytest.approx(2.0, abs=0.2)


def test_only_reports_filed_by_then_count(count):
    plain = count([company()])
    later = count([company(restate=(2018, 0.5, "2020-01-05"))])
    assert later["2019"].fair_value == pytest.approx(plain["2019"].fair_value)      # restated five days after the day
    sooner = count([company(restate=(2018, 0.5, "2019-12-05"))])
    assert sooner["2019"].fair_value != pytest.approx(plain["2019"].fair_value)     # the same restatement before the day
    short = count([company(years=range(2011, 2020))])
    assert short["2019"].fair_value == pytest.approx(plain["2019"].fair_value)      # what came later changes nothing


def test_value_of_a_year_uses_the_day_and_its_rate(count):
    cheap, dear = count([company()], Loader(rate=1.0)), count([company()], Loader(rate=5.0))
    assert cheap["2022"].fair_value > dear["2022"].fair_value


def test_the_past_day_and_rate_end_with_the_block(monkeypatch):
    monkeypatch.setattr(timing, "years_since", years_since)
    day = pd.Timestamp("2018-12-31")
    with pytest.raises(RuntimeError), pv.as_of(day, 0.027):
        assert timing.years_since("2018-06-30") == pytest.approx(0.504, abs=0.01) and rates.risk_free_rate().rate == 0.027
        raise RuntimeError
    assert timing.PAST_DAY.get() is None and rates.PAST_RATE.get() is None
    assert timing.years_since(date.today() - timedelta(days=73)) == pytest.approx(0.2, abs=0.01)


def test_a_split_later_on_does_not_change_the_value_of_the_company(count):
    """Counts filed before the split are restated, so price x shares stays the market value of the day."""
    facts = company()
    for row in facts["facts"]["us-gaap"]["WeightedAverageNumberOfDilutedSharesOutstanding"]["units"]["shares"]:
        if row["filed"] < "2020-08-31":
            row["val"] = B / 4
    split = count([facts], Loader(splits=[["2020-08-31", 4.0]]))
    plain = count([company()])
    assert split["2018"].fair_value == pytest.approx(plain["2018"].fair_value)


@pytest.mark.parametrize("facts, loader, year, why", [
    ([], None, "2020", "SEC has no annual reports"),
    ([company(years=range(2019, 2026))], None, "2018", "no annual report had been filed yet"),
    ([company(years=range(2011, 2017))], None, "2022", "the last annual report known then was for the year to Dec 2016"),
    ([company(drop=("PaymentsToAcquirePropertyPlantAndEquipment",))], None, "2020", "capital expenditure"),
    ([company(drop=("LongTermDebtNoncurrent", "LongTermDebtCurrent"))], None, "2020", "its debt was not found"),
    ([company()], Loader(rate=None), "2020", "Treasury yield"),
    ([company()], Loader(start="2018-06-01"), "2017", "not traded yet"),
    ([company()], Loader(info={"market_cap": 30_000 * B}), "2020", "another class of shares"),
])
def test_a_year_without_a_value_says_why(count, facts, loader, year, why):
    found = count(facts, loader)[year]
    assert found.fair_value is None and why in found.why


def test_stored_and_loaded():
    values = [pv.PastValue("2024-12-31", 100.0, 90.0, 80.0, 110.0, 0.04, 1.1, "2023-12-31"), pv.PastValue("2025-12-31", 120.0, why="reason")]
    assert pv.load("ABC").empty
    pv.save("abc", values)
    pv.save("abc", values)
    table = pv.load("ABC")
    assert len(table) == 2 and table["fair_value"].iloc[0] == 90.0 and pd.isna(table["fair_value"].iloc[1]) and table["why"].iloc[1] == "reason"
    assert pv.out_of_date(table, date(2026, 5, 1)) == "" and "year has ended" in pv.out_of_date(table, date(2027, 1, 1))
    assert "method has changed" in pv.out_of_date(table.assign(method_version="old"))


def test_button_counts_and_stores(monkeypatch):
    calls = []

    def counted(ticker, loader, progress):
        calls.append(ticker)
        progress(0.5, "Counting 2020")
        return [pv.PastValue(f"{day:%Y-%m-%d}", 100.0, 80.0, 70.0, 95.0, 0.04, 1.0, f"{day.year - 1}-12-31") for day in pv.year_ends()]

    monkeypatch.setattr(pv, "count", counted)
    at = open_company("AAPL", "Valuation", "History")
    assert not calls and any("We did not publish these values" in c.value for c in at.caption)  # nothing runs by itself
    at.button(key="val_past_count").click().run()
    assert calls == ["AAPL"] and not at.exception and len(pv.load("AAPL")) == len(pv.year_ends())
    at.run()
    assert calls == ["AAPL"] and any("Counted on" in c.value for c in at.caption)  # the stored result stays


def test_a_failed_run_keeps_the_stored_result(monkeypatch):
    pv.save("AAPL", [pv.PastValue("2025-12-31", 100.0, 80.0)])
    monkeypatch.setattr(pv, "count", lambda *_: [pv.PastValue("2025-12-31", 100.0, why="the Treasury yield of the day could not be loaded")])
    notes = []
    monkeypatch.setattr(panel, "st", SimpleNamespace(progress=lambda *_: SimpleNamespace(progress=print, empty=lambda: None), info=notes.append))
    panel._count("AAPL")
    assert pv.load("AAPL")["fair_value"].tolist() == [80.0] and "Nothing was stored" in notes[0]


def test_table_shows_gaps_as_no_data():
    pv.save("ABC", [pv.PastValue("2024-12-31", 100.0, 80.0, 70.0, 95.0, 0.04, 1.0, "2023-12-31"), pv.PastValue("2025-12-31", 120.0, why="reason")])
    shown = panel.past_table(pv.load("ABC"))
    assert shown["Value by today's method"].tolist() == ["No data", "$80.00"] and shown["Price against the value"].tolist() == ["No data", "+25%"]
