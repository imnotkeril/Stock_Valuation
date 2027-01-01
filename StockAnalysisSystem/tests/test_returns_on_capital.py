"""Returns on capital, multiples against the own past, repayment of debt and financial stability (SPEC F62), offline."""

import numpy as np
import pandas as pd
import pytest

from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.models import returns_on_capital as roc
from StockAnalysisSystem.src.models.trailing import Figures, TrailingYears
from StockAnalysisSystem.src.pages.company_analysis import journal_panel, multiples_history_panel, returns_panel
from StockAnalysisSystem.src.utils.data_loader import DataLoader
from StockAnalysisSystem.tests.app_driver import open_company

B = 1e9
FLOW = {"OperatingIncomeLoss": 20 * B, "NetIncomeLoss": 14 * B, "Revenues": 100 * B, "DepreciationDepletionAndAmortization": 5 * B,
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest": 20 * B, "IncomeTaxExpenseBenefit": 5 * B,
        "NetCashProvidedByUsedInOperatingActivities": 18 * B, "PaymentsToAcquirePropertyPlantAndEquipment": 6 * B}
POINT = {"StockholdersEquity": 60 * B, "CashAndCashEquivalentsAtCarryingValue": 10 * B, "LongTermDebtNoncurrent": 50 * B,
         "Goodwill": 15 * B, "IntangibleAssetsNetExcludingGoodwill": 5 * B, "PreferredStockValue": 4 * B,
         **{f"LongTermDebtMaturitiesRepaymentsOfPrincipalIn{name}": amount * B for name, amount in
            (("NextTwelveMonths", 4), ("YearTwo", 5), ("YearThree", 2), ("YearFour", 3), ("YearFive", 1))}}


def figures(years=range(2014, 2026), sector="Industrials", industry="Machinery", flow=None, point=None, drop=()):
    """Annual reports; ``flow`` and ``point`` change amounts by year: ``{concept: {year: value}}``."""
    tagged = {}

    def put(concept, unit, value, **row):
        tagged.setdefault(concept, {"units": {unit: []}})["units"][unit].append({"val": value, "form": "10-K", "fp": "FY", **row})

    for year in years:
        filing = {"accn": f"0000000001-{year % 100}-000001", "filed": f"{year + 1}-02-15", "end": f"{year}-12-31"}
        for concept, value in FLOW.items():
            if concept not in drop:
                put(concept, "USD", (flow or {}).get(concept, {}).get(year, value), start=f"{year}-01-01", **filing)
        for concept, value in POINT.items():
            if concept not in drop:
                put(concept, "USD", (point or {}).get(concept, {}).get(year, value), **filing)
        put("WeightedAverageNumberOfDilutedSharesOutstanding", "shares", B, start=f"{year}-01-01", **filing)
    return Figures(TrailingYears([{"cik": 1, "facts": {"us-gaap": tagged}}]), rf.YahooYears({}), rf.company_kinds(sector, industry))


# ---------------------------------------------------------------------------
# Return on capital
# ---------------------------------------------------------------------------
def test_roic_by_hand():
    table = roc.returns_by_year(figures(point={"StockholdersEquity": {2025: 80 * B}}))
    last = table.iloc[-1]
    assert last["profit"] == pytest.approx(20 * B * 0.75)                     # the tax rate of the year, 5 of 20
    assert last["capital"] == pytest.approx((104 + 124) / 2 * B)               # average of 54 + 60 - 10 and 54 + 80 - 10; 4 are due within a year
    assert last["return"] == pytest.approx(15 / 114)
    assert last["return"] == pytest.approx(last["margin"] * last["turnover"])
    assert roc.economic_profit(table, 0.10).iloc[-1] == pytest.approx((15 - 11.4) * B)
    assert len(table) == 10 and table.index.is_monotonic_increasing


def test_the_first_year_has_no_average():
    table = roc.returns_by_year(figures(range(2024, 2026)))
    assert [end.year for end in table.index] == [2025]


def test_unknown_debt_is_not_zero_but_a_company_without_debt_has_none():
    never = roc.returns_by_year(figures(drop=[c for c in POINT if c.startswith("LongTermDebt")]))
    assert never["capital"].iloc[-1] == pytest.approx(50 * B)
    source = figures()
    for end in source.sec.points["LongTermDebtNoncurrent"]:
        if end.year >= 2024:
            source.sec.points["LongTermDebtNoncurrent"][end] = {}
    assert [end.year for end in roc.returns_by_year(source).index][-1] == 2023


def test_more_cash_than_capital_gives_no_return():
    table = roc.returns_by_year(figures(point={"CashAndCashEquivalentsAtCarryingValue": dict.fromkeys(range(2014, 2026), 200 * B)}))
    assert table["return"].isna().all() and table["profit"].notna().all()


def test_a_loss_is_not_taxed():
    concept = "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"
    table = roc.returns_by_year(figures(flow={"OperatingIncomeLoss": {2025: -8 * B}, concept: {2025: -9 * B}}))
    assert table["profit"].iloc[-1] == -8 * B


def test_banks_get_return_on_tangible_equity():
    found = figures(sector="Financials", industry="Banks - Diversified")
    table = roc.returns_by_year(found)
    assert roc.is_lender(found.kinds)
    assert table["capital"].iloc[-1] == pytest.approx((60 - 4 - 15 - 5) * B) and table["return"].iloc[-1] == pytest.approx(14 / 36)


def test_return_on_new_capital():
    grown = figures(flow={"OperatingIncomeLoss": {2025: 32 * B}}, point={"StockholdersEquity": {2024: 100 * B, 2025: 100 * B}})
    table = roc.returns_by_year(grown)
    found = roc.return_on_new_capital(table, 3)
    assert found.capital == pytest.approx(40 * B) and found.profit == pytest.approx((32 * 0.75 - 15) * B)
    assert found.rate == pytest.approx(9 / 40)
    still = roc.return_on_new_capital(roc.returns_by_year(figures()), 5)
    assert still.rate is None and "did not grow" in still.why
    assert "fewer than 6 years" in roc.return_on_new_capital(roc.returns_by_year(figures(range(2022, 2026))), 5).why


# ---------------------------------------------------------------------------
# Multiples
# ---------------------------------------------------------------------------
def _weeks(found, price=200.0, market_cap=200 * B, start="2015-06-01", until="2026-06-30"):
    close = pd.Series(price, index=pd.bdate_range(start, until))
    return roc.multiples_by_week(found, close, None, market_cap)


def test_multiples_by_hand():
    last = _weeks(figures()).iloc[-1]
    assert last["pe"] == pytest.approx(200 / 14) and last["ps"] == pytest.approx(2.0) and last["pfcf"] == pytest.approx(200 / 12)
    assert last["pb"] == pytest.approx(200 / 56)
    assert last["ev_ebitda"] == pytest.approx((200 + 54 + 4 - 10) / 25)


def test_multiples_use_the_report_known_that_week():
    table = _weeks(figures(flow={"NetIncomeLoss": {2025: 28 * B}}))["pe"]
    assert table[:"2026-02-13"].iloc[-1] == pytest.approx(200 / 14) and table["2026-02-20":].iloc[0] == pytest.approx(200 / 28)


def test_a_loss_is_a_gap():
    table = _weeks(figures(flow={"NetIncomeLoss": {2020: -B}}))["pe"]
    assert table["2021-03-01":"2022-02-10"].isna().all() and table["2022-03-01":].notna().all()


def test_multiples_by_kind_of_company():
    def keys(sector, industry):
        return [m.key for m in roc.multiples_for(rf.company_kinds(sector, industry))]

    assert keys("Financials", "Banks - Diversified") == ["pb", "ptbv", "pe"]
    assert keys("Real Estate", "REIT - Industrial")[0] == "pffo" and "pe" not in keys("Real Estate", "REIT - Industrial")
    assert keys("Technology", "Software") == ["pe", "ev_ebitda", "ps", "pb", "pfcf"]


def test_band_and_place():
    weeks = pd.date_range("2016-01-01", periods=520, freq="W-FRI")
    series = pd.Series(np.arange(520.0), index=weeks)
    found = roc.band(series, 10)
    assert found.median == pytest.approx(259.5, abs=1) and found.low < found.median < found.high
    assert found.place == pytest.approx(519 / 520, abs=0.01)
    series.iloc[-1] = np.nan
    gone = roc.band(series, 10)
    assert gone.now is None and gone.place is None and gone.median is not None
    assert roc.band(series.iloc[:50], 5).median is None                     # less than two years of weeks
    assert roc.band(series.iloc[:200], 10).median is None and roc.band(series.iloc[:200], 5).median is not None


def test_place_in_words():
    assert multiples_history_panel.place_text("P/E", roc.Band(10, 500, 30.0, 10.0, 15.0, 20.0, 0.9)).startswith("P/E is now higher than in 90%")
    assert multiples_history_panel.place_text("P/E", roc.Band(10, 500, 9.0, 10.0, 15.0, 20.0, 0.2)).startswith("P/E is now lower than in 80%")
    assert "zero or negative" in multiples_history_panel.place_text("P/E", roc.Band(10, 500, None, 10.0, 15.0, 20.0))
    assert "only 40 weeks" in multiples_history_panel.place_text("P/E", roc.Band(10, 40, 9.0))


def test_without_filings_or_shares_there_are_no_multiples():
    empty = Figures(TrailingYears([]), rf.YahooYears({}), frozenset())
    assert _weeks(empty).empty and _weeks(figures(), market_cap=None).empty


# ---------------------------------------------------------------------------
# Debt and stability
# ---------------------------------------------------------------------------
def test_debt_wall_against_cash():
    wall = roc.debt_wall(figures().sec)
    assert [v / B for v in wall.due] == [4, 5, 2, 3, 1] and wall.end.year == 2025
    assert wall.covered(3 * B) == 0 and wall.covered(10 * B) == 2 and wall.covered(99 * B) == 5
    assert wall.covered(None) is None
    gap = roc.DebtWall(wall.end, (1.0, None, 1.0, 1.0, 1.0), None)
    assert gap.covered(100.0) == 1                                            # what follows an unknown year is not promised
    assert roc.debt_wall(figures(drop=[c for c in POINT if "Maturities" in c]).sec) is None


@pytest.mark.parametrize("equity, long_term, loans, kind", [(90, 0, 0, "absolute"), (60, 30, 0, "normal"), (60, 10, 15, "strained"),
                                                            (50, 10, 5, "critical")])
def test_type_of_financial_stability(equity, long_term, loans, kind):
    current = 130 - equity - long_term
    rows = {"Total Assets": 130, "Current Assets": 70, "Total Liabilities Net Minority Interest": current + long_term,
            "Current Liabilities": current, "Stockholders Equity": equity, "Inventory": 20, "Current Debt": loans}
    found = roc.financial_stability(pd.DataFrame({pd.Timestamp("2025-12-31"): rows}, dtype=float))
    assert found.kind == kind and found.own == equity - 60


def test_stability_needs_inventories():
    rows = {"Total Assets": 130, "Current Assets": 70, "Total Liabilities Net Minority Interest": 60, "Current Liabilities": 30,
            "Stockholders Equity": 70}
    assert roc.financial_stability(pd.DataFrame({pd.Timestamp("2025-12-31"): rows}, dtype=float)) is None


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
@pytest.fixture
def with_filings(monkeypatch):
    found = {"AAPL": figures(), "JPM": figures(sector="Financials", industry="Banks - Diversified")}
    monkeypatch.setattr(journal_panel, "_figures", lambda ticker, *_: found[ticker])
    monkeypatch.setattr(DataLoader, "get_historical_prices", _prices(DataLoader.get_historical_prices))


def _prices(original):
    def run(self, ticker, start_date=None, *args, **kwargs):
        if start_date and ticker in ("AAPL", "JPM") and pd.Timestamp(start_date).year < 2018:
            days = pd.bdate_range(start_date, "2026-06-30")
            cap = self.get_company_info(ticker)["market_cap"]
            return pd.DataFrame({"Close": cap / B}, index=days)
        return original(self, ticker, start_date, *args, **kwargs)
    return run


def test_returns_tab(with_filings):
    at = open_company("AAPL", "Financials", "Returns on Capital")
    assert not at.exception and not at.error
    assert any(m.label.startswith("ROIC, year to") and m.value == "14.4%" for m in at.metric)
    assert any("today's" in c.value and "WACC" in c.value for c in at.caption)
    at = open_company("JPM", "Financials", "Returns on Capital")
    assert any(m.label.startswith("ROTCE, year to") for m in at.metric) and not any("ROIC, year" in m.label for m in at.metric)


def test_returns_tab_without_figures(monkeypatch):
    monkeypatch.setattr(journal_panel, "_figures", lambda *_: Figures(TrailingYears([]), rf.YahooYears({}), frozenset()))
    at = open_company("AAPL", "Financials", "Returns on Capital")
    assert not at.exception and any(i.value.startswith("No data") for i in at.info)


def test_balance_sheet_shows_debt_and_stability(with_filings):
    at = open_company("AAPL", "Financials", "Balance Sheet")
    texts = [m.value for m in at.markdown]
    assert not at.exception and any("the cash covers the repayments of the first 2 years" in t for t in texts)
    assert any("Type of financial stability" in t for t in texts)
    at = open_company("JPM", "Financials", "Balance Sheet")
    assert any(i.value.startswith("Does not apply to banks") for i in at.info)


def test_history_tab_shows_multiples(with_filings):
    at = open_company("AAPL", "Valuation", "History")
    assert not at.exception and not at.error
    assert any("P/E is now" in m.value for m in at.markdown)
    at.session_state["val_multiples_pick"] = "ps"
    at.run()
    assert any("P/S is now" in m.value for m in at.markdown)


def test_chart_is_green_above_and_red_below_the_cost():
    table = pd.DataFrame({"return": [0.05, 0.20]}, index=pd.to_datetime(["2024-12-31", "2025-12-31"]))
    colors = returns_panel.returns_chart(table, 0.09, "ROIC", "WACC").data[0].marker.color
    assert list(colors) == [returns_panel.NEGATIVE, returns_panel.POSITIVE]
