"""Formula under the figure (SPEC AC72.1): the record of every ratio gives the figure of the page, and its words calculate to it."""

import math
import re

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src.pages.company_analysis import page_helpers as ph
from StockAnalysisSystem.src.utils import provenance as pv
from StockAnalysisSystem.tests.app_driver import open_company

EXTRA = {"fcf_yield", "cash_conversion", "capex_to_revenue", "book_value_per_share"}


def shown(company):
    """Every ratio the pages show for the company."""
    ratios = ph.get_company_ratios(company["financial_data"], company["company_info"], company.get("price_data"))
    return {key: value for values in ratios.values() for key, value in values.items()}


def calculated(record):
    """The figure out of the printed inputs: words replaced by full numbers, calculated by Python alone."""
    done = {}
    for step in record.steps:
        text = record.text(step, lambda s: f"({done.get(s.name, s.value)!r})")
        done[step.name] = eval(text.replace("×", "*").replace("^", "**"), {"__builtins__": {}})
    return done[record.steps[-1].name]


def check(company):
    found = shown(company)
    for key, value in found.items():
        record = ph.ratio_record(key, company["financial_data"], company["company_info"])
        assert record is not None, key
        assert record.value == pytest.approx(value, rel=1e-9, abs=1e-12), key
        assert calculated(record) == pytest.approx(value, rel=1e-9, abs=1e-12), key
        assert record.inputs and not re.search(r"\[\d+\]", "".join(record.text(s) for s in record.steps)), key
    return found


def facts_for(company, change=None):
    """SEC figures of the year before a split: every input of every record under its first concept."""
    tagged = {}
    for key in pv.FORMULAS:
        record = pv.record(key, company["financial_data"], company["company_info"])
        for given in record.inputs if record else []:
            if given.end is None or given.item not in pv.CONCEPTS:
                continue
            concept = pv.CONCEPTS[given.item][0]
            row = {"end": f"{given.end:%Y-%m-%d}", "val": (change or {}).get(given.item, given.value), "form": "10-K", "fp": "FY",
                   "filed": f"{given.end + pd.Timedelta(days=35):%Y-%m-%d}", "accn": f"0000320193-{given.end:%y}-000001"}
            if not given.point:
                row["start"] = f"{given.end - pd.Timedelta(days=364):%Y-%m-%d}"
            tagged.setdefault(concept, {"units": {"USD": []}})["units"]["USD"].append(row)
    return [{"cik": 320193, "facts": {"us-gaap": tagged}}]


# ---------------------------------------------------------------------------
# The same figure
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["aapl", "msft"])
def test_every_ratio_of_a_company_is_recalculated(request, name):
    company = request.getfixturevalue(name)
    found = check(company)
    assert len(found) >= 40


def test_every_ratio_of_every_kind_of_company(any_synthetic_company):
    assert check(any_synthetic_company)


def test_all_ratios_have_a_formula():
    assert set(ph.RATIO_DEFINITIONS) == set(pv.FORMULAS) - EXTRA and len(pv.FORMULAS) >= 40


def test_forty_metrics_lead_to_a_concept_and_a_filing(aapl):
    facts, linked = facts_for(aapl), 0
    for key in shown(aapl):
        sources = [s for given in ph.ratio_record(key, aapl["financial_data"], aapl["company_info"]).inputs if (s := pv.find_source(facts, given))]
        assert all(s.same and s.url.startswith("https://www.sec.gov/Archives/edgar/data/320193/") for s in sources)
        linked += bool(sources)
    assert linked >= 40


# ---------------------------------------------------------------------------
# Words
# ---------------------------------------------------------------------------
def test_the_formula_shows_its_steps(aapl):
    record = ph.ratio_record("roe", aapl["financial_data"], aapl["company_info"])
    assert [(s.name, record.text(s)) for s in record.steps] == [
        ("Average shareholders' equity", "(Shareholders' equity + Shareholders' equity the year before) / 2"),
        ("Return on Equity", "Net income / Average shareholders' equity")]
    assert record.text(ph.ratio_record("revenue_growth", aapl["financial_data"]).steps[-1]) is not None
    growth = ph.ratio_record("revenue_growth", aapl["financial_data"])
    assert growth.text(growth.steps[-1]) == "(Revenue - Revenue the year before) / Revenue the year before"
    flow = ph.ratio_record("fcf_margin", aapl["financial_data"])
    assert flow.text(flow.steps[0]) == "Operating cash flow - Capital expenditure"
    years = ph.ratio_record("revenue_cagr", aapl["financial_data"])
    assert years.text(years.steps[-1]) == "(Revenue, last year / Revenue, first year)^(1 / Years between them) - 1"


def test_a_total_that_is_not_the_sum_stays_whole(aapl):
    cash = aapl["financial_data"]["cash_flow"]
    cash.loc["Free Cash Flow"] = cash.loc["Free Cash Flow"] * 0.9
    record = ph.ratio_record("fcf_margin", aapl["financial_data"])
    assert [s.name for s in record.steps] == ["FCF Margin"] and "Free cash flow" in [i.name for i in record.inputs]
    assert pv.find_source(facts_for(aapl), next(i for i in record.inputs if i.item == "free_cash_flow")) is None


def test_no_record_without_the_figures(aapl):
    data = aapl["financial_data"]
    data["income_statement"] = data["income_statement"].drop(index=["Net Income"], errors="ignore")
    data["balance_sheet"].loc["Stockholders Equity"] = -1.0
    assert ph.ratio_record("pb_ratio", data) is None and ph.ratio_record("roe", data) is None
    assert ph.ratio_record("unknown", data) is None and pv.record("roe", None) is None and pv.record("roe", {}) is None


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------
END = pd.Timestamp("2025-09-30")


def entry(value, filed="2025-11-01", accn="0000000001-25-000001", end="2025-09-27", start="2024-09-29", form="10-K"):
    row = {"end": end, "val": value, "filed": filed, "accn": accn, "form": form, "fp": "FY"}
    return {**row, "start": start} if start else row


def company_facts(**concepts):
    return [{"cik": 7, "facts": {"us-gaap": {name: {"units": {"USD": rows}} for name, rows in concepts.items()}}}]


def test_the_first_report_with_the_figure():
    revenue = pv.Input("Revenue", 100.0, end=END, item="revenue")
    facts = company_facts(Revenues=[
        entry(100.0, "2026-11-01", "0000000001-26-000009"), entry(100.0), entry(100.0, start="2025-06-29"), entry(100.0, form="10-Q"),
        entry(55.0, end="2024-09-28", start="2023-10-01")])
    source = pv.find_source(facts, revenue)
    assert source == pv.Source("Revenues", 100.0, "10-K", "2025-11-01",
                               "https://www.sec.gov/Archives/edgar/data/7/000000000125000001/0000000001-25-000001-index.htm", True)


def test_another_figure_in_the_report_is_told():
    revenue = pv.Input("Revenue", 97.0, end=END, item="revenue", source="Yahoo Finance: Operating Revenue")
    source = pv.find_source(company_facts(Revenues=[entry(100.0)]), revenue)
    assert source.value == 100.0 and not source.same
    better = pv.find_source(company_facts(Revenues=[entry(100.0)], SalesRevenueNet=[entry(97.0)]), revenue)
    assert better.concept == "SalesRevenueNet" and better.same


def test_two_concepts_of_one_report_make_a_balance():
    cash = pv.Input("Cash and short-term investments", 30.0, end=END, item="cash_and_short_term_investments", point=True)
    day = {"start": None}
    facts = company_facts(CashAndCashEquivalentsAtCarryingValue=[entry(10.0, **day)], MarketableSecuritiesCurrent=[entry(20.0, **day)])
    assert pv.find_source(facts, cash).concept == "CashAndCashEquivalentsAtCarryingValue + MarketableSecuritiesCurrent"
    apart = company_facts(CashAndCashEquivalentsAtCarryingValue=[entry(10.0, **day)],
                          MarketableSecuritiesCurrent=[entry(20.0, accn="0000000001-26-000002", **day)])
    assert not pv.find_source(apart, cash).same


def test_a_quote_has_no_report(aapl):
    record = ph.ratio_record("ps_ratio", aapl["financial_data"], aapl["company_info"])
    price = next(i for i in record.inputs if i.end is None)
    assert price.source == pv.QUOTE and pv.find_source(facts_for(aapl), price) is None


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def test_buttons_stand_under_the_figures_they_explain():
    at = open_company("AAPL", "Financials", "Income Statement")
    metrics = {m.label: m.value for m in at.metric}
    keys = {b.key for b in at.button if str(b.key).startswith("how_")}
    assert keys == {"how_gross_margin", "how_operating_margin", "how_ebitda_margin", "how_net_margin"}
    at.button(key="how_gross_margin").click().run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert f"Gross Margin of AAPL: {metrics['Gross margin']}" in text and "Gross profit / Revenue" in text
    table = next(d.value for d in at.dataframe if "Concept in the report" in d.value.columns)
    assert list(table["Input"]) == ["Gross profit", "Revenue"] and table["Period"].str.startswith("Year to 20").all()


@pytest.mark.parametrize("tab, keys", [
    ("Balance Sheet", {"how_current_ratio", "how_debt_to_equity", "how_debt_to_assets", "how_book_value_per_share"}),
    ("Cash Flow", {"how_cash_conversion", "how_fcf_margin", "how_capex_to_revenue", "how_fcf_yield"})])
def test_buttons_of_the_other_statements(tab, keys):
    at = open_company("AAPL", "Financials", tab)
    assert not at.exception and {b.key for b in at.button if str(b.key).startswith("how_")} == keys


def test_a_button_is_left_out_when_the_figure_is_another(aapl):
    calls = []

    class Place:
        def button(self, *args, **kwargs):
            calls.append(kwargs["key"])

    value = shown(aapl)["net_margin"]
    for figure in (value, value * 1.01, None):
        ph.how_button(Place(), "net_margin", figure, "AAPL", aapl["financial_data"], aapl["company_info"])
    assert calls == ["how_net_margin"]


def _dialog():
    import streamlit as st

    from StockAnalysisSystem.src.pages.company_analysis import page_helpers as helpers

    helpers.show_how("AAPL", st.session_state["record"])


def _open(record):
    at = AppTest.from_function(_dialog, default_timeout=30)
    at.session_state["record"] = record
    return at.run()


def test_the_dialog_tells_inputs_reports_and_differences(aapl, monkeypatch):
    record = ph.ratio_record("roe", aapl["financial_data"], aapl["company_info"])
    monkeypatch.setattr(ph.report_facts, "get_facts", lambda ticker: facts_for(aapl, {"net_income": 1e9}))
    at = _open(record)
    assert not at.exception
    table = at.dataframe[0].value
    assert list(table["Input"]) == [i.name for i in record.inputs]
    assert set(table["Concept in the report"]) == {"NetIncomeLoss", "StockholdersEquity"} and table["Link"].str.startswith("https://www.sec.gov/").all()
    assert any("the report has \\$1.00B under NetIncomeLoss" in c.value for c in at.caption)


def test_the_dialog_works_without_sec(aapl, monkeypatch):
    def refuse(ticker):
        raise ConnectionError("no answer")

    monkeypatch.setattr(ph.report_facts, "get_facts", refuse)
    at = _open(ph.ratio_record("pe_ratio", aapl["financial_data"], aapl["company_info"]))
    assert not at.exception and "SEC gave no figures" in at.info[0].value
    assert math.isfinite(ph.ratio_record("pe_ratio", aapl["financial_data"]).value)


def test_the_table_opens_the_clicked_row(aapl, monkeypatch):
    opened = []
    monkeypatch.setattr(ph, "show_how", lambda ticker, record: opened.append((ticker, record.key)))
    monkeypatch.setattr(ph.st, "dataframe", lambda *args, **kwargs: None)
    monkeypatch.setattr(ph.st, "session_state", {"clicks": {"row": 1, "label": ph.HOW}})
    keys = ["roe", "roa"]
    table = ph.benchmark_table({"profitability": {k: v for k, v in shown(aapl).items() if k in keys}}, {}, keys)
    ph.how_table(table, keys, "clicks", "AAPL", aapl["financial_data"], aapl["company_info"])
    assert opened == [("AAPL", "roa")]
