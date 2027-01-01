"""Business section: money flow, products and orders, advantages, own words (SPEC F66), offline."""

import json

import pandas as pd
import pytest

from StockAnalysisSystem.src.models import advantages as adv
from StockAnalysisSystem.src.models import money_flow as mf
from StockAnalysisSystem.src.models.capital_allocation import AnnualFacts
from StockAnalysisSystem.src.pages import reports
from StockAnalysisSystem.src.pages.company_analysis import business, filing_panel
from StockAnalysisSystem.src.universe import industry as ind
from StockAnalysisSystem.src.universe import sources
from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.src.utils import filing_facts as ff
from StockAnalysisSystem.src.utils import journal
from StockAnalysisSystem.tests.app_driver import open_company

END = pd.Timestamp("2025-12-31")


def income(**rows):
    return pd.DataFrame({END: {name.replace("_", " "): value for name, value in rows.items()}})


SHOP = dict(Operating_Revenue=1000.0, Cost_Of_Revenue=600.0, Gross_Profit=400.0, Research_And_Development=50.0, Selling_General_And_Administration=150.0,
            Operating_Income=180.0, Interest_Expense_Non_Operating=30.0, Pretax_Income=170.0, Tax_Provision=40.0,
            Net_Income_Including_Noncontrolling_Interests=130.0, Net_Income=120.0)


def balanced(flow):
    """Every point between gets as much as it gives, and the lines add up to net income."""
    into, out = {}, {}
    for a in mf.links(flow):
        assert a.value > 0
        out[a.source] = out.get(a.source, 0) + a.value
        into[a.target] = into.get(a.target, 0) + a.value
    assert all(into[n] == pytest.approx(out[n]) for n in into if n in out)
    assert flow.revenue - sum(v for step in flow.steps for _, v in step.lines) == pytest.approx(flow.net)
    return into, out


# ---------------------------------------------------------------------------
# Money flow
# ---------------------------------------------------------------------------
def test_company_flow_adds_up():
    flow = mf.flow_of(income(**SHOP), END)
    into, _ = balanced(flow)
    assert mf.in_steps(flow) and flow.net == 120
    assert into["Other running costs"] == 20 and into["Share of other owners"] == 10
    assert (mf.OTHER_INCOME, -20.0) in flow.steps[2].lines            # other income of 20 next to interest of 30


def test_loss_is_money_in_against_money_out():
    flow = mf.flow_of(income(Operating_Revenue=100.0, Cost_Of_Revenue=30.0, Gross_Profit=70.0, Research_And_Development=120.0,
                             Operating_Income=-50.0, Pretax_Income=-45.0, Tax_Provision=-5.0, Net_Income=-40.0), END)
    into, out = balanced(flow)
    assert not mf.in_steps(flow) and out[mf.LOSS] == 40 and into[mf.ALL_MONEY] == 150
    assert "lost $40.0" in business.flow_sentence(flow)


def test_profit_after_an_operating_loss():
    flow = mf.flow_of(income(Operating_Revenue=100.0, Cost_Of_Revenue=95.0, Operating_Income=-10.0, Pretax_Income=20.0, Tax_Provision=5.0,
                             Net_Income=15.0), END)
    into, _ = balanced(flow)
    assert into[mf.NET] == 15 and flow.steps[0].left == 5


def test_bank_and_insurer_have_their_own_lines():
    bank = income(Operating_Revenue=180.0, Interest_Income=190.0, Interest_Expense=95.0, Net_Interest_Income=95.0, Salaries_And_Wages=54.0,
                  Pretax_Income=72.0, Tax_Provision=15.0, Net_Income=57.0)
    flow = mf.flow_of(bank, END, frozenset({"bank", "financial"}), provision=14.0)
    into, out = balanced(flow)
    assert dict(flow.parts) == {"Net interest income": 95.0, "Fees and other income": 85.0} and out["Interest earned"] == 190
    assert into["Credit losses"] == 14 and into["Other running costs"] == 40
    unknown = mf.flow_of(bank, END, frozenset({"bank", "financial"}))
    assert "Other running costs and credit losses" in dict(unknown.steps[0].lines)   # said, not shown as zero
    released = mf.flow_of(bank, END, frozenset({"bank", "financial"}), provision=-6.0)
    assert balanced(released)[1]["Credit losses"] == 6

    insurer = mf.flow_of(income(Operating_Revenue=87.0, Net_Policyholder_Benefits_And_Claims=55.0, Pretax_Income=14.0, Tax_Provision=3.0,
                                Net_Income=11.0), END, frozenset({"insurer", "financial"}))
    assert balanced(insurer)[0]["Claims of customers"] == 55


def test_flow_needs_revenue_and_profit():
    assert mf.flow_of(income(Pretax_Income=1.0, Net_Income=1.0), END) is None
    assert mf.flow_of(income(Operating_Revenue=0.0, Pretax_Income=1.0, Net_Income=1.0), END) is None
    assert mf.flow_of(pd.DataFrame(), END) is None


def test_products_in_front():
    flow = mf.flow_of(income(**SHOP), END)
    shown = mf.with_products(flow, {"Phones": 600.0, "Services": 300.0})
    assert dict(shown.parts) == {"Phones": 600.0, "Services": 300.0, mf.OTHER_LINES: 100.0}
    balanced(shown)
    assert mf.with_products(flow, {"Phones": 600.0, "All products": 1000.0}) is flow  # counted twice
    close = mf.with_products(flow, {"Phones": 600.0, "Services": 403.0})
    assert sum(v for _, v in close.parts) == pytest.approx(1000)


def test_same_quarter_of_the_year_before():
    quarters = [pd.Timestamp(d) for d in ("2026-09-30", "2026-06-30", "2026-03-31", "2025-12-31", "2025-09-30")]
    assert mf.same_period_before(quarters, quarters[0]) == quarters[4]
    assert mf.same_period_before(quarters[:4], quarters[0]) is None


def test_amount_of_the_filings_for_a_quarter():
    def row(start, end, val, filed="2026-02-01"):
        return {"start": start, "end": end, "val": val, "filed": filed}

    companies = [{"facts": {"us-gaap": {"ProvisionForLoanLeaseAndOtherLosses": {"units": {"USD": [
        row("2025-01-01", "2025-12-31", 14.0), row("2025-01-01", "2025-09-30", 9.0), row("2025-07-01", "2025-09-30", 3.4),
        row("2025-07-01", "2025-09-30", 3.5, "2026-03-01")]}}}}}]
    names = ("ProvisionForLoanLeaseAndOtherLosses",)
    assert mf.filed_amount(companies, names, "2025-12-31", 12) == 14
    assert mf.filed_amount(companies, names, "2025-09-30", 3) == 3.5                  # the newest filing
    assert mf.filed_amount(companies, names, "2025-12-31", 3) == 5                    # the year less nine months
    assert mf.filed_amount(companies, names, "2024-12-31", 12) is None


# ---------------------------------------------------------------------------
# Products, regions, orders
# ---------------------------------------------------------------------------
def segment(member, end, value, axis="Product or service"):
    return {"axis": axis if member else "", "member": member, "item": "revenue", "end": end, "concept": "Revenues", "value": value}


NEW = [segment(m, e, v) for e, values in (("2024-12-31", (400, 200, 300, 100)), ("2025-12-31", (600, 200, 300, 110)))
       for m, v in zip(("Products", "Services", "Phones", "Computers"), values)]
NEW += [segment("", "2024-12-31", 600), segment("", "2025-12-31", 800), segment("Products", "2025-12-31", 600), segment("Tablets", "2025-12-31", 190)]


def test_history_leaves_subtotals_out():
    old = [segment("Phones", "2023-12-31", 250), segment("Phones", "2024-12-31", 299), segment("Gone", "2023-12-31", 9), segment("", "2023-12-31", 500)]
    table, company = ff.segment_history(NEW, old, "Product or service")
    assert list(table.index) == ["Phones", "Services", "Tablets", "Computers"]       # "Products" is the sum of three of them
    assert table.loc["Phones"].tolist() == [250, 300, 300] and company.tolist() == [500, 600, 800]
    assert ff.largest_line(table, company) == ("Phones", 0.375)


def test_dependence_is_marked_above_half():
    rows = [segment("Us", "2025-12-31", 70, "Region"), segment("Other Countries", "2025-12-31", 130, "Region"), segment("", "2025-12-31", 200)]
    table, company = ff.segment_history(rows, [], "Region")
    assert ff.largest_line(table, company) == ("Us", 0.35)                            # "Other" is not one region
    assert "depends" not in filing_panel.dependence_text("Region", table, company)
    table.loc["Us"] = 110
    assert "55% of revenue. **The company depends on it.**" in filing_panel.dependence_text("Region", table, company)
    assert ff.segment_history([], [], "Region")[0].empty


def tagged(**concepts):
    return [{"facts": {"us-gaap": {name: {"units": {"USD": [
        {"val": v, "form": "10-K", "filed": f"{int(y) + 1}-02-01", "end": f"{y}-12-31", **({} if point else {"start": f"{y}-01-01"})}
        for y, v in years.items()]}} for name, (point, years) in concepts.items()}}}]


def test_orders_only_when_reported_now():
    cash = (False, {"2023": 1.0, "2024": 1.0, "2025": 1.0})
    sales = (False, {"2023": 90.0, "2024": 100.0, "2025": 110.0})
    now = AnnualFacts(tagged(NetCashProvidedByUsedInOperatingActivities=cash, Revenues=sales,
                             RevenueRemainingPerformanceObligation=(True, {"2024": 500.0, "2025": 550.0})))
    table = business.backlog_by_year(now)
    assert table["backlog"].tolist() == [500, 550] and table["revenue"].tolist() == [100, 110]
    stopped = AnnualFacts(tagged(NetCashProvidedByUsedInOperatingActivities=cash, Revenues=sales,
                                 RevenueRemainingPerformanceObligation=(True, {"2023": 500.0})))
    assert business.backlog_by_year(stopped).empty and business.backlog_by_year(AnnualFacts([])).empty


# ---------------------------------------------------------------------------
# Advantages
# ---------------------------------------------------------------------------
def store_facts(years=(2023, 2024, 2025), companies=range(1, 8)):
    return pd.DataFrame([(c, item, pd.Timestamp(f"{y}-12-31"), value) for c in companies for y in years
                         for item, value in (("revenue", 100.0 * c), ("gross_profit", 10.0 * c * c))], columns=["cik", "item", "period_end", "value"])


def test_revenue_share_leaves_unreported_years_out():
    facts = store_facts()
    late = facts[(facts["period_end"].dt.year < 2025) | facts["cik"].isin([6, 7])]   # only two have reported 2025
    share = adv.revenue_share(late, 7)
    assert list(share.index) == [2023, 2024] and share["share"].iloc[0] == pytest.approx(700 / 2800) and share["companies"].iloc[0] == 7
    assert adv.revenue_share(facts, 99).empty and adv.revenue_share(store_facts(companies=range(1, 4)), 1).empty


def test_place_in_the_industry():
    found = adv.place(store_facts(), 5, "gross_profit")
    assert (found.year, found.above, found.companies) == (2025, 4, 6) and found.value == pytest.approx(0.5)
    assert adv.place(store_facts(), 5, "capex") is None


def test_gross_profit_from_its_parts():
    facts = pd.DataFrame([(1, "revenue", END, 100.0), (1, "cost_of_revenue", END, 60.0), (2, "revenue", END, 100.0), (2, "cost_of_revenue", END, 50.0),
                          (2, "gross_profit", END, 45.0)], columns=["cik", "item", "period_end", "value"])
    gross = adv.with_gross_profit(facts).query("item == 'gross_profit'").set_index("cik")["value"]
    assert gross.to_dict() == {1: 40.0, 2: 45.0}


def test_margin_in_bad_years():
    def series(values):
        return pd.Series(values, index=pd.to_datetime([f"{y}-12-31" for y in range(2019, 2024)]), dtype=float)

    found = adv.margin_in_crises({"Revenue": [series([100, 80, 100, 100, 100])], "Operating income": [series([20, 8, 15, 15, 12])]})
    assert [(b.crisis.base_year, b.worst_year, round(b.before, 2), round(b.worst, 2)) for b in found] == [(2019, 2020, 0.2, 0.1), (2021, 2023, 0.15, 0.12)]
    assert adv.margin_in_crises({}) == []


def test_industry_from_the_store(monkeypatch):
    assert "universe" in ind.load("ABC", "Widgets").why
    store = UniverseStore()
    for item in ("revenue", "gross_profit"):
        store.save_frame(item, "CY2025", item, 0, [(c, "2025-12-31", 100.0 * c) for c in range(1, 8)])
    pages = []
    monkeypatch.setattr(ind.config, "OFFLINE_MODE", False)
    monkeypatch.setattr(ind, "_screen", lambda name, offset: pages.append(name) or {
        "total": 8, "quotes": [{"symbol": f"T{c}", "quoteType": "EQUITY"} for c in range(1, 8)] + [{"symbol": "FUND", "quoteType": "ETF"}]})
    monkeypatch.setattr(sources, "fetch_cik_map", lambda: {f"T{c}": c for c in range(1, 8)})
    found = ind.load("T3", "Widgets")
    assert found.own == 3 and found.listed == 7 and set(found.facts["cik"]) == set(range(1, 8)) and not found.why
    assert ind.load("T4", "Widgets").own == 4 and pages == ["Widgets"]                # the list is kept
    assert "SEC" in ind.load("FOREIGN", "Widgets").why

    frames = {f"frame_{ind.RESEARCH}_{year}": {"data": [{"cik": c, "end": f"{year}-12-31", "val": 7.0} for c in range(1, filed + 1)]}
              for year, filed in ((2025, 2), (2024, 7))}                              # only two have reported 2025
    monkeypatch.setattr(ind.sec_edgar, "_cached_json", lambda name, url: frames.get(name))
    assert ind.with_research(found).query("item == 'research'").groupby("period_end").size().tolist() == [7, 2]

    def down(name, offset):
        raise OSError("no network")

    monkeypatch.setattr(ind, "_screen", down)
    assert ind.load("T3", "Other widgets").why.startswith("Yahoo")


# ---------------------------------------------------------------------------
# Own words
# ---------------------------------------------------------------------------
def test_own_words_are_kept_exported_and_removed():
    assert journal.advantages("AAPL") is None
    journal.save_advantages("aapl", "  Strong brand.  ")
    assert journal.advantages("AAPL")[1] == "Strong brand."
    file = journal.export_json()
    journal.save_advantages("AAPL", "Second thought.")
    journal.save_advantages("MSFT", "")
    journal.import_json(file)
    assert journal.advantages("AAPL")[1] == "Second thought."                         # a text that is here stays
    journal.save_advantages("AAPL", "")
    assert journal.advantages("AAPL") is None
    journal.import_json(file)
    assert journal.advantages("AAPL")[1] == "Strong brand."
    damaged = {**json.loads(file), "advantages": [{"symbol": "AAPL", "changed": "yesterday", "text": "x"}]}
    with pytest.raises(ValueError, match="damaged"):
        journal.import_json(json.dumps(damaged))


def test_report_marks_the_text_as_an_opinion():
    report = reports.Report(title="AAPL")
    reports.add_advantages(report, "AAPL")
    assert not report.sections
    journal.save_advantages("AAPL", "Strong brand.")
    reports.add_advantages(report, "AAPL")
    section = report.sections[0]
    assert section.text[0].startswith("Opinion of the author") and section.text[1] == "Strong brand."


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ticker", ["AAPL", "JPM"])
def test_how_it_earns(ticker):
    at = open_company(ticker, "Business", "How It Earns")
    assert not at.exception and not at.error and not at.warning
    lines = at.dataframe[0].value.set_index("Line")
    assert lines.loc["REVENUE", "Percent of revenue"] == "100.0%" and "NET INCOME" in lines.index
    assert ("Net interest income" in lines.index) == (ticker == "JPM")
    at.radio(key="ov_biz_unit").set_value(business.PERCENT).run()
    assert not at.exception and not at.error


def test_advantages_and_own_words():
    at = open_company("AAPL", "Business", "Advantages")
    assert not at.exception and not at.error and not at.warning
    table = at.table[0].value
    assert table.index[0] == "Return on capital above its cost" and "years" in table["The company"].iloc[0]
    assert any("Share of the industry revenue" in i.value for i in at.info)
    at.text_area(key="ov_biz_words_AAPL").set_value("Habit of the customers.").run()
    at.button(key="ov_biz_save").click().run()
    assert journal.advantages("AAPL")[1] == "Habit of the customers." and not at.exception
