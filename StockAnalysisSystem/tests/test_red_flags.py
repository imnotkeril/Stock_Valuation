"""Red flags by year (SPEC AC58.1, AC58.3) and officers from report signatures, offline."""

from datetime import date

import pandas as pd
import pytest

from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.utils import officers as of
from StockAnalysisSystem.src.utils import sec_edgar as sec

TODAY = date(2026, 6, 30)
END = pd.Timestamp("2025-12-31")
B = 1e9

#: A steady company in the units of the statements
INCOME = {"Total Revenue": 100 * B, "Cost Of Revenue": 60 * B, "Gross Profit": 40 * B, "Operating Income": 20 * B,
          "EBIT": 20 * B, "Interest Expense": 2 * B, "Net Income": 14 * B, "Reconciled Depreciation": 5 * B,
          "Diluted Average Shares": 1 * B, "Selling General And Administration": 10 * B}
BALANCE = {"Total Assets": 200 * B, "Stockholders Equity": 80 * B, "Current Assets": 60 * B, "Current Liabilities": 40 * B,
           "Cash And Cash Equivalents": 20 * B, "Accounts Receivable": 10 * B, "Inventory": 10 * B, "Goodwill": 20 * B,
           "Net PPE": 80 * B, "Long Term Debt": 45 * B, "Current Debt": 5 * B}
CASH = {"Operating Cash Flow": 20 * B, "Capital Expenditure": -7 * B, "Repurchase Of Capital Stock": -3 * B}


def company(years=4, **changes):
    """Statements newest first; ``changes`` = {row: values newest first, in billions}, underscores for spaces."""
    changes = {k.replace("_", " "): v for k, v in changes.items()}
    columns = [END - pd.DateOffset(years=i) for i in range(years)]
    out = {}
    for name, rows in (("income_statement", INCOME), ("balance_sheet", BALANCE), ("cash_flow", CASH)):
        table = {row: [value] * years for row, value in rows.items()}
        for row, values in changes.items():
            if row in table:
                table[row] = [None if v is None else v * B for v in values] + table[row][len(values):]
        out[name] = pd.DataFrame(table, index=columns).T
    return out


def cell(key, sector="Industrials", industry="Machinery", end=END, **changes):
    return rf.assess(company(**changes), sector=sector, industry=industry, today=TODAY).cells[key][end]


def facts(**items):
    """Company facts: ``concept=[(end, value, accession, filed)]``; flows get a start one year earlier."""
    flows = {c for concepts in rf.FLOWS.values() for c in concepts}
    tagged = {}
    for concept, rows in items.items():
        entries = [{"end": end, "val": value, "accn": accession, "filed": filed, "form": "10-K", "fp": "FY",
                    **({"start": f"{pd.Timestamp(end) - pd.DateOffset(years=1) + pd.DateOffset(days=1):%Y-%m-%d}"}
                       if concept in flows else {})} for end, value, accession, filed in rows]
        tagged[concept] = {"units": {"shares" if "Shares" in concept else "USD": entries}}
    return {"cik": 42, "facts": {"us-gaap": tagged}}


def events(*rows, since="2016-01-01", foreign=False):
    table = pd.DataFrame([{"filed": pd.Timestamp(f), "form": form, "code": code, "event": "Event", "url": "u"}
                          for f, form, code in rows], columns=["filed", "form", "code", "event", "url"])
    table = table.sort_values("filed", ascending=False)
    table.attrs.update(since=since, foreign=foreign)
    return table


# ---------------------------------------------------------------------------
# Statement checks
# ---------------------------------------------------------------------------
def test_a_steady_company_has_no_flag():
    flags = rf.assess(company(), sector="Industrials", industry="Machinery", today=TODAY)
    states = {check.key: flags.cells[check.key][END].state for check in rf.CHECKS if check.run}
    assert set(states.values()) == {rf.CLEAR, rf.NOT_APPLICABLE}, states
    assert flags.revenue_falls == 0


@pytest.mark.parametrize("key, changes", [
    ("net_debt", {"Long_Term_Debt": [170]}),  # (175 - 20) / 25 = 6.2
    ("net_debt", {"Operating_Income": [-10], "EBIT": [-10]}),  # no EBITDA to pay the debt from
    ("coverage", {"Interest_Expense": [11]}),
    ("maturities", {"Current_Debt": [34]}),  # 20 cash + 13 free cash flow
    ("current_ratio", {"Current_Assets": [31]}),
    ("cash_burn", {"Operating_Cash_Flow": [-1, -1]}),
    ("operating_margin", {"Operating_Income": [-6, -6]}),
    ("gross_margin", {"Gross_Profit": [34.9]}),
    ("profit_cash", {"Net_Income": [16, 15, 14], "Operating_Cash_Flow": [18, 19, 20]}),
    ("receivables", {"Accounts_Receivable": [11.1]}),
    ("inventory", {"Inventory": [11.1]}),
    ("goodwill", {"Goodwill": [101]}),
    ("accruals", {"Operating_Cash_Flow": [-7]}),
    ("dilution", {"Diluted_Average_Shares": [1.06]}),
])
def test_limits(key, changes):
    found = cell(key, **changes)
    assert found.state == rf.SERIOUS and found.figure and found.detail
    assert found.source == "Yahoo Finance, fiscal year to 2025-12-31"


@pytest.mark.parametrize("key, changes", [
    ("net_debt", {"Long_Term_Debt": [160]}), ("coverage", {"Interest_Expense": [10]}), ("maturities", {"Current_Debt": [33]}),
    ("current_ratio", {"Current_Assets": [32]}), ("gross_margin", {"Gross_Profit": [35.1]}),
    ("receivables", {"Accounts_Receivable": [11]}), ("dilution", {"Diluted_Average_Shares": [1.05]}),
    ("profit_cash", {"Net_Income": [15, 14], "Operating_Cash_Flow": [19, 20]}),
])
def test_just_inside_the_limits(key, changes):
    assert cell(key, **changes).state == rf.CLEAR


def test_the_first_bad_year_is_watched():
    assert cell("cash_burn", Operating_Cash_Flow=[-1]).state == rf.WATCH
    assert cell("operating_margin", Operating_Income=[-6]).state == rf.WATCH


def test_low_capital_spending_needs_three_years():
    assert cell("underinvestment", Capital_Expenditure=[-4, -4, -4]).state == rf.WATCH
    assert cell("underinvestment", Capital_Expenditure=[-4, -4, -7]).state == rf.CLEAR


def test_missing_figures_are_no_data_and_not_zero():
    found = cell("receivables", Accounts_Receivable=[None])
    assert found.state == rf.NO_DATA and found.figure == ""
    assert cell("inventory", Inventory=[None]).state == rf.NO_DATA  # other years have it
    assert cell("inventory", Inventory=[None] * 4).state == rf.NOT_APPLICABLE  # a service company
    assert cell("goodwill", Goodwill=[None] * 4).state == rf.CLEAR


def test_the_first_year_has_nothing_to_compare_with():
    flags = rf.assess(company(years=3), sector="Industrials", today=TODAY)
    assert flags.cells["dilution"][flags.ends[0]].state == rf.NO_DATA


def test_quarterly_statements_are_not_read_as_years():
    data = company()
    for frame in data.values():
        frame.columns = [END - pd.DateOffset(months=3 * i) for i in range(4)]
    assert rf.assess(data, today=TODAY).ends == []


def test_a_short_fiscal_year_is_not_compared():
    data = company()
    for frame in data.values():
        frame.columns = [END, END - pd.DateOffset(years=2), END - pd.DateOffset(years=3), END - pd.DateOffset(years=4)]
    assert rf.assess(data, sector="Industrials", today=TODAY).cells["gross_margin"][END].state == rf.NO_DATA


# ---------------------------------------------------------------------------
# Kinds of companies
# ---------------------------------------------------------------------------
def test_a_bank_has_its_own_checks():
    flags = rf.assess(company(), [facts(
        NetIncomeLoss=[("2025-12-31", 10 * B, "a", "2026-02-01"), ("2024-12-31", 9 * B, "a", "2026-02-01")],
        Assets=[("2025-12-31", 1000 * B, "a", "2026-02-01"), ("2024-12-31", 1000 * B, "a", "2026-02-01")],
        InterestIncomeExpenseNet=[("2025-12-31", 20 * B, "a", "2026-02-01"), ("2024-12-31", 20 * B, "a", "2026-02-01")],
        NoninterestIncome=[("2025-12-31", 10 * B, "a", "2026-02-01")],
        NoninterestExpense=[("2025-12-31", 22 * B, "a", "2026-02-01")],
        ProvisionForLoanLeaseAndOtherLosses=[("2025-12-31", 4 * B, "a", "2026-02-01"),
                                             ("2024-12-31", 1 * B, "a", "2026-02-01")],
    )], "Financial Services", "Banks - Regional", today=TODAY)
    now = {key: flags.cells[key][END].state for key in ("net_debt", "current_ratio", "receivables", "beneish", "bank_costs",
                                                        "provisions", "bad_loans", "tier1", "goodwill")}
    assert {now[k] for k in ("net_debt", "current_ratio", "receivables", "beneish")} == {rf.NOT_APPLICABLE}
    assert now["bank_costs"] == rf.SERIOUS and flags.cells["bank_costs"][END].figure == "73%"
    assert now["provisions"] == rf.WATCH and now["goodwill"] == rf.CLEAR
    assert now["bad_loans"] == now["tier1"] == rf.NO_DATA


def test_bank_checks_do_not_touch_others():
    assert cell("bank_costs").state == rf.NOT_APPLICABLE
    assert "bank" not in rf.company_kinds("Financials", "Insurance - Life")
    assert not rf.company_kinds("Financials", "Financial Data & Stock Exchanges")


def test_a_reit_is_not_judged_by_debt_to_ebitda_and_its_new_shares_are_watched():
    changes = {"Long_Term_Debt": [300], "Diluted_Average_Shares": [1.2]}
    assert cell("net_debt", "Real Estate", "REIT - Industrial", **changes).state == rf.NOT_APPLICABLE
    assert cell("dilution", "Real Estate", "REIT - Industrial", **changes).state == rf.WATCH


@pytest.mark.parametrize("sector, industry, key, changes", [
    ("Consumer Defensive", "Discount Stores", "current_ratio", {"Current_Assets": [20]}),
    ("Utilities", "Utilities - Regulated Electric", "current_ratio", {"Current_Assets": [20]}),
    ("Utilities", "Utilities - Regulated Electric", "maturities", {"Current_Debt": [40]}),
    ("Healthcare", "Biotechnology", "operating_margin", {"Operating_Income": [-60, -60]}),
    ("Energy", "Oil & Gas E&P", "gross_margin", {"Gross_Profit": [20]}),
])
def test_what_is_usual_for_a_trade_is_only_watched(sector, industry, key, changes):
    assert cell(key, sector, industry, **changes).state == rf.WATCH
    assert cell(key, **changes).state == rf.SERIOUS


def test_utilities_may_carry_more_debt():
    changes = {"Long_Term_Debt": [170]}
    assert cell("net_debt", **changes).state == rf.SERIOUS
    assert cell("net_debt", "Utilities", "Utilities - Regulated Electric", **changes).state == rf.CLEAR


def test_negative_equity_from_buybacks_is_watched_and_from_losses_serious():
    """McDonald's bought back more than its equity; an airline after years of losses did not."""
    bought = cell("debt_equity", Stockholders_Equity=[-5], Repurchase_Of_Capital_Stock=[-10, -10, -10, -10])
    assert bought.state == rf.WATCH and "buybacks" in bought.detail
    assert cell("debt_equity", Stockholders_Equity=[-5], Repurchase_Of_Capital_Stock=[0, 0, 0, 0]).state == rf.SERIOUS
    lost = cell("debt_equity", Stockholders_Equity=[-5], Repurchase_Of_Capital_Stock=[-10, -10, -10, -10],
                Net_Income=[-9, -9, -9, 2])
    assert lost.state == rf.SERIOUS


def test_little_equity_is_treated_like_negative_equity():
    changes = {"Stockholders_Equity": [2]}
    assert cell("debt_equity", Repurchase_Of_Capital_Stock=[-10, -10, -10, -10], **changes).state == rf.WATCH
    assert cell("debt_equity", Repurchase_Of_Capital_Stock=[0, 0, 0, 0], **changes).state == rf.SERIOUS


# ---------------------------------------------------------------------------
# SEC figures
# ---------------------------------------------------------------------------
def test_a_share_split_is_not_dilution():
    """2019 stands in the old count in the report of 2020 and in the new count in the report of 2021."""
    found = rf.assess({}, [facts(
        NetIncomeLoss=[(f"{y}-12-31", B, a, f) for y, a, f in ((2018, "19", "2019-02-01"), (2019, "20", "2020-02-01"),
                                                               (2020, "21", "2021-02-01"))],
        WeightedAverageNumberOfDilutedSharesOutstanding=[
            ("2018-12-31", 100, "19", "2019-02-01"), ("2018-12-31", 100, "20", "2020-02-01"),
            ("2019-12-31", 101, "20", "2020-02-01"), ("2019-12-31", 404, "21", "2021-02-01"),
            ("2020-12-31", 408, "21", "2021-02-01")])], "Technology", today=TODAY)
    shares = {end.year: found.cells["dilution"][end] for end in found.ends}
    assert shares[2018].state == rf.NO_DATA
    assert (shares[2019].figure, shares[2020].figure) == ("+1.0%", "+1.0%")


def test_sec_reaches_further_back_and_the_cell_links_to_the_first_report():
    data = facts(NetIncomeLoss=[("2020-12-31", 5 * B, "0000000042-21-000001", "2021-02-01"),
                                ("2020-12-31", 5 * B, "0000000042-22-000001", "2022-02-01")],
                 Goodwill=[("2020-12-31", 60 * B, "0000000042-21-000001", "2021-02-01")],
                 Assets=[("2020-12-31", 100 * B, "0000000042-21-000001", "2021-02-01")])
    flags = rf.assess(company(), [data], "Industrials", today=TODAY)
    old = flags.cells["goodwill"][flags.ends[0]]
    assert flags.ends[0].year == 2020 and old.state == rf.SERIOUS and old.source.startswith("SEC")
    assert old.url == "https://www.sec.gov/Archives/edgar/data/42/000000004221000001/0000000042-21-000001-index.htm"


def test_fiscal_years_of_both_sources_are_one_column():
    """Yahoo dates Apple's year by the end of the month, SEC by its last Saturday."""
    data = facts(NetIncomeLoss=[("2025-12-27", 5 * B, "a", "2026-02-01")])
    flags = rf.assess(company(), [data], "Industrials", today=TODAY)
    assert [f"{e:%Y-%m-%d}" for e in flags.ends[-2:]] == ["2024-12-31", "2025-12-27"]
    assert flags.cells["goodwill"][flags.ends[-1]].figure == "10%"


def test_quarters_inside_an_annual_report_are_ignored():
    data = facts(NetIncomeLoss=[("2025-12-31", 5 * B, "a", "2026-02-01")])
    data["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"].append(
        {"end": "2025-09-30", "start": "2025-07-01", "val": B, "accn": "a", "filed": "2026-02-01", "form": "10-K", "fp": "FY"})
    assert len(rf.assess({}, [data], today=TODAY).ends) == 1


# ---------------------------------------------------------------------------
# Documents, market, price
# ---------------------------------------------------------------------------
def test_a_restatement_stands_in_the_year_it_was_filed():
    flags = rf.assess(company(), events=events(("2024-05-01", "8-K", "4.02"), ("2026-02-15", "NT 10-K", ""),
                                               ("2025-03-01", "UPLOAD", "")), today=TODAY)
    unreliable = {getattr(k, "year", k): c.state for k, c in flags.cells["unreliable"].items()}
    assert unreliable == {2022: rf.CLEAR, 2023: rf.CLEAR, 2024: rf.SERIOUS, 2025: rf.CLEAR, rf.NOW: rf.CLEAR}
    assert flags.cells["late"][rf.NOW].state == rf.SERIOUS and flags.current("late").state == rf.SERIOUS
    assert flags.current("letters").state == rf.WATCH  # the last full year still counts
    assert flags.current("unreliable").state == rf.CLEAR


def test_years_outside_the_filing_list_and_foreign_companies_are_no_data():
    short = rf.assess(company(), events=events(since="2024-06-01"), today=TODAY).cells["auditor"]
    assert [short[k].state for k in list(short)[-3:]] == [rf.NO_DATA, rf.CLEAR, rf.CLEAR]
    abroad = rf.assess(company(), events=events(foreign=True), today=TODAY)
    assert abroad.current("auditor").state == rf.NO_DATA and abroad.current("late").state == rf.CLEAR
    assert rf.assess(company(), today=TODAY).current("auditor").state == rf.NO_DATA


def _officers(count, since="2023-07-05"):
    change = {"role": "CEO", "before": "A", "after": "B", "filed": "2025-01-01", "url": "u"}
    return {"changes": [change] * count, "since": since, "reports": 12}


def test_more_than_two_new_officers_in_three_years():
    states = [rf.assess(company(), officers=o, today=TODAY).current("officers").state
              for o in (_officers(2), _officers(3), _officers(1, "2025-05-01"), _officers(3, "2025-05-01"), None)]
    assert states == [rf.CLEAR, rf.SERIOUS, rf.NO_DATA, rf.SERIOUS, rf.NO_DATA]


def test_short_positions():
    states = [rf.assess(short=s, today=TODAY).current("short").state for s in ({"of_float": 0.21}, {"of_float": 0.2}, {}, {"of_float": 0.0})]
    assert states == [rf.SERIOUS, rf.CLEAR, rf.NO_DATA, rf.NO_DATA]


def _trades(*rows):
    table = pd.DataFrame(rows, columns=["date", "code", "plan"])
    table.attrs["filings"] = 9
    return table


@pytest.mark.parametrize("rows, state", [
    ([("2025-09-01", "S", False), ("2026-05-01", "S", False)], rf.WATCH),
    ([("2025-09-01", "S", False), ("2026-05-01", "S", False), ("2026-05-02", "P", False)], rf.CLEAR),
    ([("2025-09-01", "S", True), ("2026-05-01", "S", True)], rf.CLEAR),  # a plan made long before says little
    ([("2026-05-01", "S", False)], rf.CLEAR),
    ([], rf.CLEAR),
])
def test_insiders_who_only_sell(rows, state):
    assert rf.assess(insiders=_trades(*rows), today=TODAY).current("insiders").state == state


def test_unread_insider_reports_are_no_data():
    assert rf.assess(insiders=pd.DataFrame(columns=["date", "code", "plan"]), today=TODAY).current("insiders").state == rf.NO_DATA


def test_a_high_price_needs_growth():
    def state(price, **changes):
        return rf.assess(company(**changes), price=price, shares=1 * B, today=TODAY).current("price").state

    assert state(14 * 41) == rf.WATCH and state(14 * 39) == rf.CLEAR
    assert state(14 * 41, Total_Revenue=[111]) == rf.CLEAR
    foreign = rf.assess(company(), price=14, shares=B, events=events(foreign=True), today=TODAY)
    assert foreign.current("price").state == rf.NO_DATA  # TSMC: price in dollars, profit in Taiwan dollars
    assert state(14 * 41, Net_Income=[-1]) == rf.NOT_APPLICABLE and state(None) == rf.NO_DATA


# ---------------------------------------------------------------------------
# Value trap
# ---------------------------------------------------------------------------
def test_value_trap_needs_a_low_price_and_a_reason():
    fine = rf.assess(company(), sector="Industrials", today=TODAY)
    bad = rf.assess(company(Interest_Expense=[11], Goodwill=[101]), sector="Industrials", today=TODAY)
    one = rf.assess(company(Goodwill=[101]), sector="Industrials", today=TODAY)
    falling = rf.assess(company(Total_Revenue=[97, 98, 99, 100]), sector="Industrials", today=TODAY)
    assert rf.value_trap(fine, 100, 50) is None and rf.value_trap(one, 100, 50) is None
    assert "2 serious flags" in rf.value_trap(bad, 100, 50) and "3 years" in rf.value_trap(falling, 100, 50)
    assert rf.value_trap(bad, 100, 100) is None and rf.value_trap(bad, None, 50) is None


def test_the_words_give_no_advice():
    bad = rf.assess(company(Interest_Expense=[11], Goodwill=[101]), sector="Industrials", today=TODAY)
    words = " ".join([rf.value_trap(bad, 100, 50), *(f"{c.name} {c.rule} {c.note}" for c in rf.CHECKS)]).lower()
    assert not any(word in words for word in ("avoid", "should", "recommend", "do not buy"))


def test_every_check_has_cells_and_a_place_in_the_summary():
    flags = rf.assess(company(), sector="Industrials", today=TODAY)
    assert sorted(k for keys in flags.summary().values() for k in keys) == sorted(c.key for c in rf.CHECKS)
    assert all(flags.cells[c.key] for c in rf.CHECKS)
    empty = rf.assess(today=TODAY)
    assert empty.ends == [] and not empty.summary()[rf.SERIOUS] and rf.value_trap(empty, 100, 50) is None


# ---------------------------------------------------------------------------
# Officers
# ---------------------------------------------------------------------------
def certificate(name, title):
    return (f"<p>Exhibit 31</p><p>I, {name}, certify that:</p><p>1. I have reviewed; the registrant&#8217;s other certifying "
            f"officer and I</p>{'<p>text</p>' * 80}<p>/s/ {name}</p><p>{title}</p>")


def test_certificate_gives_name_and_role():
    assert of.parse_certificate(certificate("Brian R. Niccol", "chairman and chief executive officer")) == {
        "role": "CEO", "name": "Brian R. Niccol"}
    assert of.parse_certificate(certificate("Cathy R. Smith", "Principal Financial Officer"))["role"] == "CFO"
    assert of.parse_certificate("<p>no certificate</p>") is None


def test_certificate_links_of_an_index_page():
    page = ('<tr><td>4</td><td>EX-31.1</td><td><a href="/a/x311.htm">x</a></td></tr>'
            '<tr><td>6</td><td>EX-32</td><td><a href="/a/x32.htm">x</a></td></tr>')
    assert of.certificate_links(page) == ["/a/x311.htm"]


def _report(filed, ceo, cfo="Ann Lee"):
    names = [{"role": "CEO", "name": n} for n in ceo.split("+") if n] + [{"role": "CFO", "name": cfo}]
    return {"filed": filed, "url": filed, "officers": names}


def test_changes_between_reports():
    found = of.changes([_report("2025-05-01", "New Boss", "Bob Ray, Jr."), _report("2024-02-01", "Timothy D. Cook"),
                        _report("2024-05-01", "Tim Cook"), _report("2024-08-01", ""), _report("2025-08-01", "New Boss", "Bob Ray")])
    assert [(c["role"], c["before"], c["after"], c["filed"]) for c in found] == [
        ("CEO", "Tim Cook", "New Boss", "2025-05-01"), ("CFO", "Ann Lee", "Bob Ray, Jr.", "2025-05-01")]


def test_a_second_signature_is_no_change():
    """Exxon Mobil and its new holding reported together once and four people signed."""
    assert of.changes([_report("2026-05-01", "D Woods"), _report("2026-08-01", "D Woods+J Chapman"),
                       _report("2026-11-01", "D Woods")]) == []


def test_officers_need_half_of_the_reports(monkeypatch):
    filings = [{"filed": f"2025-0{i}-01", "accession": f"1-25-{i}", "form": "10-Q"} for i in range(1, 6)]
    monkeypatch.setattr(sec, "get_cik", lambda ticker: "0000000042")
    monkeypatch.setattr(sec, "list_filings", lambda *a, **k: filings)
    signed = [{"role": "CEO", "name": "A Boss"}]
    monkeypatch.setattr(of, "_read", lambda f: signed if f["filed"] < "2025-04" else None)
    found = of.get_officer_changes("TST", today=TODAY)
    assert (found["reports"], found["since"], found["changes"]) == (3, "2025-01-01", [])
    monkeypatch.setattr(of, "_read", lambda f: signed if f["filed"] < "2025-03" else None)
    assert of.get_officer_changes("TST", today=TODAY) is None
