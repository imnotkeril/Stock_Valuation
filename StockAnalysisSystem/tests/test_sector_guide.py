"""Sector guide and the tab Industry Metrics (SPEC AC67.1, AC67.2), offline."""

from datetime import date

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src import navigation as nav
from StockAnalysisSystem.src.industry import sector_metrics as sm
from StockAnalysisSystem.src.pages.company_analysis import sector_metrics_panel as panel
from StockAnalysisSystem.src.pages.comparison import sector_guide as sg
from StockAnalysisSystem.src.utils import sector_inputs as si
from StockAnalysisSystem.tests.app_driver import MAIN, open_company
from StockAnalysisSystem.tests.test_sector_metrics import annual

METRIC = sm.by_key(sm.BANKS)


def banks(count=20):
    """Made-up banks: ROTCE rises from 1 %, price to tangible book value with it."""
    table = pd.DataFrame({"name": [f"Bank {i}" for i in range(count)], "market_cap": [5e8 if i % 2 else 5e9 for i in range(count)]},
                         index=pd.Index([f"B{i}" for i in range(count)], name="symbol"))
    for key in METRIC:
        table[key] = [0.01 * (i + 1) for i in range(count)]
    return table


@pytest.fixture
def sector(monkeypatch):
    def data(scheme):
        table = banks()
        for key in sm.by_key(scheme):
            table[key] = [0.01 * (i + 1) for i in range(len(table))]
        return table, "2026-12-22", 0, {"Net loss": (3, 20)}
    monkeypatch.setattr(sg, "sector_data", data)


def open_guide(scheme):
    at = AppTest.from_file(MAIN, default_timeout=180)
    at.run()
    at.sidebar.radio(key=nav.NAV_KEY).set_value(nav.SECTOR_ANALYSIS).run()
    at.session_state["sector_view"] = "Sector guide"
    at.run()
    return at.selectbox(key="sector_guide_scheme").set_value(scheme).run()


def clean(at):
    return not [e.value for e in [*at.exception, *at.error, *at.warning]]


# ---------------------------------------------------------------------------
# Words, methods, pairs
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("scheme", sm.SCHEMES)
def test_every_sector_has_words_methods_and_a_pair(scheme):
    assert len(sg.GUIDES[scheme].flags) >= 3 and len(sg.GUIDES[scheme].lives_on) > 100
    methods = sg.methods_table(scheme)
    assert len(methods) and methods["Methods and their weights"].str.contains("%").all()
    assert set(sg.PAIRS[scheme]) <= set(sm.by_key(scheme))


def test_banks_start_with_return_against_price():
    assert sg.PAIRS[sm.BANKS] == ("rotce", "price_to_tangible")
    assert sg.methods_table(sm.BANKS)["Kind of company"].str.contains("nsur").sum() == 0


# ---------------------------------------------------------------------------
# Tables and chart
# ---------------------------------------------------------------------------
def test_leaders_follow_the_better_side():
    first, last = sg.ranking(banks(), METRIC["rotce"])
    assert list(first.index[:2]) == ["B19", "B18"] and last.index[0] == "B0"
    first, last = sg.ranking(banks(), METRIC["efficiency"])  # lower costs are better
    assert first.index[0] == "B0" and last.index[0] == "B19"
    first, _ = sg.ranking(banks(), METRIC["price_to_tangible"])  # no better side: the highest first
    assert first.index[0] == "B19"


def test_lists_leave_small_companies_out_and_never_overlap():
    first, last = sg.ranking(banks(), METRIC["rotce"], 1e9)
    assert all(int(t[1:]) % 2 == 0 for t in [*first.index, *last.index])
    first, last = sg.ranking(banks(7), METRIC["rotce"])
    assert len(first) == len(last) == 3 and not set(first.index) & set(last.index)


def test_table_of_what_matters():
    table = sg.metrics_table(sm.BANKS, banks()).set_index("Metric")
    assert table.at["ROTCE", "Middle company"] == "10.5%" and table.at["ROTCE", "Companies"] == "20"
    few = sg.metrics_table(sm.BANKS, banks(4)).set_index("Metric")
    assert (few["Middle company"] == "No data").all()
    assert sg.metrics_table("Energy", pd.DataFrame()).set_index("Metric").at["Debt / EBITDA of the worst year", "Middle company"] == "Differs by company"


def test_chart_marks_the_company_and_counts_what_is_outside():
    table = banks(60)
    fig, count, outside = sg.pair_chart(table, METRIC["rotce"], METRIC["price_to_tangible"], own="B59")
    assert count == 60 and [t.name for t in fig.data] == ["Companies of the sector", "B59"]
    assert fig.layout.xaxis.range[1] >= 0.60 and outside == 2  # the own company is always inside
    assert sg.pair_chart(banks(4), METRIC["rotce"], METRIC["price_to_tangible"])[0] is None


def test_troubles_count_only_companies_that_report():
    rows = pd.DataFrame({"net_income_0": [-1, 5, 5, 5, 5, None], "dividends_paid_0": [1, 9, 1, 1, 1, 1], "depreciation_0": [0] * 5 + [None],
                         "operating_income_0": [1, 9, 9, 9, 9, 9], "interest_expense_0": [2, 1, 1, 1, 1, None]})
    found = sg.troubles(rows, "Energy")
    assert found["Net loss"] == (1, 5) and found["Dividends above net income"] == (2, 5) and found["Interest above operating income"] == (1, 5)
    assert "Negative free cash flow" not in found
    assert "Interest above operating income" not in sg.troubles(rows, sm.BANKS)
    assert "Dividends above FFO" in sg.troubles(rows, "Real Estate")


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("scheme", [sm.BANKS, "Technology", "Energy"])
def test_guide_page(sector, scheme):
    at = open_guide(scheme)
    assert clean(at)
    titles = [s.value for s in at.subheader]
    assert titles[1:] == ["What matters here", "Leaders and laggards", "Two metrics at once", "What usually goes wrong", "How we value these companies"]
    assert any("not investment advice" in c.value for c in at.caption)
    assert at.selectbox(key=f"sector_guide_x_{scheme}").value == sg.PAIRS[scheme][0]


def test_guide_without_the_universe(monkeypatch):
    monkeypatch.setattr(sg, "sector_data", lambda scheme: (pd.DataFrame(), "", 0, {}))
    at = open_guide("Utilities")
    assert clean(at) and any("company universe" in i.value for i in at.info)
    assert "What usually goes wrong" in [s.value for s in at.subheader]


def test_changing_the_sector_changes_the_pair(sector):
    at = open_guide(sm.BANKS)
    at.selectbox(key="sector_guide_x_Banks").set_value("efficiency").run()
    assert at.selectbox(key="sector_guide_x_Banks").value == "efficiency"
    at.selectbox(key="sector_guide_scheme").set_value("Energy").run()
    assert clean(at) and at.selectbox(key="sector_guide_x_Energy").value == sg.PAIRS["Energy"][0]
    assert at.selectbox(key="sector_guide_metric_Energy").value == "fcf_yield"


@pytest.fixture
def company(monkeypatch, sector):
    years = {y: {"Revenues": 100 + i, "NetIncomeLoss": 20, "OperatingIncomeLoss": 30, "NetCashProvidedByUsedInOperatingActivities": 30,
                 "PaymentsToAcquirePropertyPlantAndEquipment": 5, "ResearchAndDevelopmentExpense": 8, "CostOfRevenue": 60}
             for i, y in enumerate(range(2018, 2026))}
    monkeypatch.setattr(panel, "AnnualFacts", lambda _facts: annual(years))


def test_industry_metrics_of_a_company(company):
    at = open_company("AAPL", "Business", "Industry Metrics")
    assert clean(at)
    table = at.table[0].value
    assert list(table.columns)[:5] == [f"Dec {y}" for y in range(2021, 2026)]
    assert table.at["Research to revenue", "Dec 2025"] == "7.5%" and table.at["Research to revenue", "Sector, middle company"] == "10.5%"
    assert table.at["Research to revenue", "Against the sector"] == "Higher than 35% of 20"
    assert table.at["Orders not delivered yet to revenue", "Dec 2025"] == "No data"
    assert any("Orders not delivered yet" in c.value and "does not name" in c.value for c in at.caption)


def test_typing_a_figure_in(company):
    at = open_company("AAPL", "Business", "Industry Metrics")
    at.button(key="ov_ind_save").click().run()
    assert any("Not saved. Enter a number" in c.value for c in at.caption) and si.entries("AAPL") == []
    at.number_input(key="ov_ind_value").set_value(112.5)
    at.text_input(key="ov_ind_source").input("10-K, page 31")
    at.button(key="ov_ind_save").click().run()
    row = at.table[-1].value.loc["Net revenue retention"]
    assert row["Value"] == "112.5%" and row["Date"] == date.today().isoformat() and row["Source"] == "10-K, page 31 (typed in by hand)"
    entry = si.entries("AAPL")[0]
    at.button(key=f"ov_ind_remove_{entry['id']}").click().run()
    assert at.table[-1].value.at["Net revenue retention", "Value"] == "No data"


def test_company_without_reports_at_sec():
    at = open_company("AAPL", "Business", "Industry Metrics")
    assert clean(at) and any("no annual reports" in i.value for i in at.info)


def test_standing_in_words():
    table = banks()
    assert panel.standing(METRIC["rotce"], 0.105, table, "X") == "Better than 50% of 20"
    assert panel.standing(METRIC["efficiency"], 0.015, table, "X") == "Better than 95% of 20"
    assert panel.standing(METRIC["rotce"], None, table, "X") == "" and panel.standing(METRIC["rotce"], 0.1, banks(3), "X") == ""
