"""Where the money goes (SPEC F61), offline."""

import numpy as np
import pandas as pd
import pytest

from StockAnalysisSystem.src.models import capital_allocation as ca
from StockAnalysisSystem.src.pages.company_analysis import capital_allocation_panel as panel
from StockAnalysisSystem.src.utils import report_facts
from StockAnalysisSystem.tests.app_driver import open_company

B, M = 1e9, 1e6
CHANGE = ca.TOTALS["change"][0]
FLOW = {"NetCashProvidedByUsedInOperatingActivities": 100 * B, "NetCashProvidedByUsedInInvestingActivities": -40 * B,
        "NetCashProvidedByUsedInFinancingActivities": -50 * B, CHANGE: 9 * B,
        "PaymentsToAcquirePropertyPlantAndEquipment": 20 * B, "PaymentsToAcquireBusinessesNetOfCashAcquired": 5 * B,
        "ProceedsFromIssuanceOfLongTermDebt": 10 * B, "RepaymentsOfLongTermDebt": 12 * B,
        "ProceedsFromShortTermDebt": 8 * B, "RepaymentsOfShortTermDebt": 6 * B,
        "PaymentsForRepurchaseOfCommonStock": 30 * B, "PaymentsOfDividends": 15 * B, "ShareBasedCompensation": 4 * B,
        "GoodwillImpairmentLoss": 1 * B}
SHARES = {"StockRepurchasedDuringPeriodShares": 300 * M}
POINT = {"Goodwill": 30 * B, "Assets": 120 * B}


def facts(years=range(2014, 2026), drop=(), outstanding=lambda year: (3000 - 200 * (year - 2014)) * M, filed=None, **change):
    """Annual reports; ``change``: ``{concept: {year: value}}``, None takes the figure away."""
    tagged = {}

    def put(concept, unit, year, value, **row):
        value = change.get(concept, {}).get(year, value)
        if concept in drop or value is None:
            return
        tagged.setdefault(concept, {"units": {unit: []}})["units"][unit].append(
            {"val": value, "form": "10-K", "fp": "FY", "accn": f"1-{year}", "filed": (filed or {}).get(year, f"{year + 1}-02-15"), "end": f"{year}-12-31", **row})

    for year in years:
        for concept, value in FLOW.items():
            put(concept, "USD", year, value, start=f"{year}-01-01")
        for concept, value in SHARES.items():
            put(concept, "shares", year, value, start=f"{year}-01-01")
        for concept, value in POINT.items():
            put(concept, "USD", year, value)
        put("CommonStockSharesOutstanding", "shares", year, outstanding(year))
    return [{"cik": 1, "facts": {"us-gaap": tagged}}]


def close(level=100.0):
    return pd.Series(level, index=pd.bdate_range("2013-06-01", "2026-06-30"), dtype=float)


NO_SPLITS = pd.Series(dtype=float)


# ---------------------------------------------------------------------------
# Sources and uses
# ---------------------------------------------------------------------------
def test_parts_add_up_to_the_change_of_cash():
    flows = ca.flows_by_year(ca.AnnualFacts(facts()))
    assert len(flows) == 10 and flows.index.is_monotonic_increasing
    last = flows.iloc[-1]
    assert flows[list(ca.FLOW_KEYS)].sum(axis=1).tolist() == pytest.approx(flows["change"].tolist())
    assert last["capex"] == -20 * B and last["other_investing"] == pytest.approx(-15 * B)
    assert last["short_debt"] == 2 * B                                             # 8 borrowed less 6 repaid within the year
    assert last["other_financing"] == pytest.approx((-50 - (10 - 12 + 2 - 30 - 15)) * B) and last["other"] == pytest.approx(-1 * B)


def test_a_part_without_a_name_is_missing_and_stands_in_the_rest():
    flows = ca.flows_by_year(ca.AnnualFacts(facts(PaymentsToAcquireBusinessesNetOfCashAcquired={2025: None})))
    assert np.isnan(flows["acquisitions"].iloc[-1]) and flows["other_investing"].iloc[-1] == pytest.approx(-20 * B)
    table = panel.flows_table(flows)
    assert table.iloc[:, 0]["Companies bought"] == "No data" and table.columns[0] == "Dec 2025"
    assert ca.totals(flows)["acquisitions"] == -45 * B


def test_a_year_without_totals_is_left_out():
    flows = ca.flows_by_year(ca.AnnualFacts(facts(**{CHANGE: {2020: None}})))
    assert 2020 not in {end.year for end in flows.index} and len(flows) == 9
    assert ca.flows_by_year(ca.AnnualFacts([])).empty


def test_the_newest_filing_counts_and_quarters_do_not():
    data = facts()
    rows = data[0]["facts"]["us-gaap"]["PaymentsToAcquirePropertyPlantAndEquipment"]["units"]["USD"]
    rows.append({"val": 22 * B, "form": "10-K", "filed": "2026-02-15", "start": "2024-01-01", "end": "2024-12-31"})
    rows.append({"val": 5 * B, "form": "10-K", "filed": "2027-02-15", "start": "2024-10-01", "end": "2024-12-31"})
    rows.append({"val": 1 * B, "form": "10-Q", "filed": "2027-02-15", "start": "2024-01-01", "end": "2024-12-31"})
    assert ca.flows_by_year(ca.AnnualFacts(data))["capex"].iloc[-2] == -22 * B


def test_continuing_business_is_used_when_the_total_has_no_name():
    data = facts(drop=("NetCashProvidedByUsedInOperatingActivities",))
    data[0]["facts"]["us-gaap"]["NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"] = {"units": {"USD": [
        {"val": 90 * B, "form": "10-K", "filed": "2026-02-15", "start": "2025-01-01", "end": "2025-12-31"}]}}
    flows = ca.flows_by_year(ca.AnnualFacts(data))
    assert len(flows) == 1 and flows["operating"].iloc[0] == 90 * B and flows["other"].iloc[0] == pytest.approx(9 * B)


# ---------------------------------------------------------------------------
# Buybacks
# ---------------------------------------------------------------------------
def buybacks(data, prices=None, splits=NO_SPLITS):
    source = ca.AnnualFacts(data)
    return ca.buybacks_by_year(source, source.ends()[-10:], close() if prices is None else prices, splits)


def test_average_price_and_new_shares_by_hand():
    last = buybacks(facts()).iloc[-1]
    assert last["average"] == 100.0 and last["market"] == 100.0                    # 30 billion for 300 million shares
    assert last["issued"] == pytest.approx(100 * M)                                # 300 bought, only 200 fewer at the end
    found = ca.summarize_buybacks(buybacks(facts()))
    assert (found.years, found.average, found.market) == (10, 100.0, 100.0)
    assert "33% of the buybacks only made up for them" in panel.dilution_text(buybacks(facts()))


def test_no_price_without_both_figures():
    table = buybacks(facts(StockRepurchasedDuringPeriodShares={2025: None}, PaymentsForRepurchaseOfCommonStock={2024: None}))
    assert table["average"].iloc[-2:].isna().all() and table["issued"].iloc[-1:].isna().all()
    assert "not tagged" in table["problem"].iloc[-1] and "no buybacks" in table["problem"].iloc[-2]
    assert ca.summarize_buybacks(table).years == 8
    none = buybacks(facts(drop=("StockRepurchasedDuringPeriodShares",)))
    assert ca.summarize_buybacks(none) is None and panel.dilution_text(none) is None


def test_cash_and_shares_that_do_not_belong_together_give_no_price():
    table = buybacks(facts(StockRepurchasedDuringPeriodShares={2025: 300_000}))     # counted in thousands by mistake
    assert np.isnan(table["average"].iloc[-1]) and "do not belong together" in table["problem"].iloc[-1]


def test_counts_filed_before_a_split_are_restated():
    splits = pd.Series({pd.Timestamp("2025-06-01"): 4.0})
    table = buybacks(facts(), prices=close(25.0), splits=splits)
    assert table["average"].iloc[-2] == 25.0 and table["shares"].iloc[-2] == 1200 * M
    assert table["problem"].iloc[-1] is not None                                   # filed after the split: 300 million at 100 dollars do not fit 25


def test_without_prices_the_average_stays_and_the_market_is_unknown():
    table = buybacks(facts(), prices=pd.Series(dtype=float))
    assert table["average"].iloc[-1] == 100.0 and table["market"].isna().all()
    assert ca.summarize_buybacks(table).market is None


# ---------------------------------------------------------------------------
# Acquisitions
# ---------------------------------------------------------------------------
def test_goodwill_and_what_was_written_off():
    source = ca.AnnualFacts(facts(GoodwillImpairmentLoss={y: None for y in range(2014, 2025)}))
    table = ca.goodwill_by_year(source, source.ends()[-10:])
    assert table["share"].iloc[-1] == 0.25 and table["impairment"].count() == 1
    text = panel.acquisitions_text(table)
    assert "$50.00B went to buying companies in 10 fiscal years" in text and "25% of all assets" in text and "$1.00B of goodwill was written off" in text
    empty = ca.goodwill_by_year(ca.AnnualFacts([]), source.ends()[-2:])
    assert "name no payments" in panel.acquisitions_text(empty) and "no goodwill" in panel.acquisitions_text(empty)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ticker", ["AAPL", "JPM"])
def test_tab(ticker, monkeypatch):
    monkeypatch.setattr(report_facts, "get_facts", lambda _: facts())
    at = open_company(ticker, "Management", "Where the Money Goes")
    assert not at.exception and not at.error and not at.warning
    text = " ".join(m.value for m in at.markdown)
    assert "brought in" in text and "New debt" in at.dataframe[0].value.index
    assert ("For a bank" in " ".join(c.value for c in at.caption)) == (ticker == "JPM")


def test_tab_without_reports_says_so(monkeypatch):
    monkeypatch.setattr(report_facts, "get_facts", lambda _: [])
    at = open_company("AAPL", "Management", "Where the Money Goes")
    assert any("needs annual reports filed with SEC" in i.value for i in at.info) and not at.exception
