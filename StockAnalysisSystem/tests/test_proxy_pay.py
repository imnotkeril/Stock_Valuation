"""Pay of the chief executive from the proxy statement (SPEC F61), offline."""

import pandas as pd

from StockAnalysisSystem.src.models.capital_allocation import AnnualFacts
from StockAnalysisSystem.src.pages.company_analysis import pay_panel as panel
from StockAnalysisSystem.src.utils import proxy_pay as pp
from StockAnalysisSystem.src.utils import report_facts
from StockAnalysisSystem.tests.app_driver import open_company


def context(name, start, end, **axes):
    members = "".join(f'<xbrldi:explicitMember dimension="ecd:{axis}">{member}</xbrldi:explicitMember>' for axis, member in axes.items())
    return (f'<xbrli:context id="{name}"><xbrli:entity><xbrli:segment>{members}</xbrli:segment></xbrli:entity><xbrli:period>'
            f"<xbrli:startDate>{start}</xbrli:startDate><xbrli:endDate>{end}</xbrli:endDate></xbrli:period></xbrli:context>")


def amount(name, ctx, text, extra=""):
    return f'<ix:nonFraction name="{name}" contextRef="{ctx}" unitRef="usd" {extra}>{text}</ix:nonFraction>'


def name(ctx, text):
    return f'<ix:nonNumeric name="ecd:PeoName" contextRef="{ctx}">{text}</ix:nonNumeric>'


def document(body):
    return ('<html xmlns="http://www.w3.org/1999/xhtml" xmlns:ix="http://www.xbrl.org/2013/inlineXBRL" xmlns:xbrli="http://www.xbrl.org/2003/instance" '
            f'xmlns:xbrldi="http://xbrl.org/2006/xbrldi"><body>{body}</body></html>')


def two_chiefs():
    """Calhoun left during 2024, Ortberg came: as in the proxy statement of Boeing."""
    year = {y: (f"{y}-01-01", f"{y}-12-31") for y in (2023, 2024, 2025)}
    body = "".join(context(f"y{y}", *days) for y, days in year.items())
    body += "".join(context(f"c{y}", *days, IndividualAxis="ba:DavidCalhounMember") for y, days in year.items())
    body += "".join(context(f"o{y}", *days, IndividualAxis="ba:RobertKOrtbergMember") for y, days in year.items())
    body += context("other", *year[2024], IndividualAxis="ba:BrianWestMember", ExecutiveCategoryAxis="ecd:NonPeoNeoMember")
    body += context("part", *year[2024], AdjToCompAxis="ecd:EquityAwardsMember")
    for y, pay in {"c2023": 32_770_519, "c2024": 15_050_812, "o2024": 18_388_629, "o2025": 23_581_389}.items():
        body += amount("ecd:PeoTotalCompAmt", y, f"{pay:,}")
    body += amount("ecd:PeoTotalCompAmt", "o2023", "-") + amount("ecd:PeoTotalCompAmt", "c2025", "0")
    body += amount("ecd:PeoActuallyPaidCompAmt", "c2024", "23,875,735", 'sign="-"') + amount("ecd:PeoActuallyPaidCompAmt", "o2024", "19,904,513")
    body += amount("ecd:PeoTotalCompAmt", "other", "9") + amount("ecd:PeoActuallyPaidCompAmt", "part", "5")
    for y, (own, peers, income) in {2023: (122, 142, -2222), 2024: (83, 162, -11817), 2025: (101, 230, 2235)}.items():
        body += amount("ecd:TotalShareholderRtnAmt", f"y{y}", own) + amount("ecd:PeerGroupTotalShareholderRtnAmt", f"y{y}", peers)
        body += amount("us-gaap:NetIncomeLoss", f"y{y}", abs(income), 'scale="6"' + (' sign="-"' if income < 0 else ""))
    return document(body + name("o2025", "Robert K.  Ortberg") + name("c2025", "David Calhoun"))


def test_two_chief_executives_in_one_year():
    pay = pp.table_of(pp.parse_pay(two_chiefs()))
    people = [(end.year, who, awarded) for end, who, awarded in pay.chiefs[["end", "name", "awarded"]].values]
    assert sorted(people) == [(2023, "David Calhoun", 32_770_519), (2024, "David Calhoun", 15_050_812),
                              (2024, "Robert K. Ortberg", 18_388_629), (2025, "Robert K. Ortberg", 23_581_389)]
    assert pay.totals.loc["2024-12-31"].tolist() == [33_439_441, -3_971_222]
    assert pay.years["return"].tolist() == [122, 83, 101] and pay.years["net_income"].tolist() == [-2222e6, -11817e6, 2235e6]


def rows(*more):
    out = [["awarded", "2024-01-01", "2024-12-31", "", 10e6], ["paid", "2024-01-01", "2024-12-31", "", 12e6],
           ["awarded", "2025-01-01", "2025-12-31", "", 11e6], ["net_income", "2025-01-01", "2025-12-31", "", 2235.0]]
    return out + [list(r) for r in more]


def test_returns_counted_from_the_start_of_the_table():
    pay = pp.table_of(rows(("return", "2023-12-31", "2024-12-31", "", 110.0), ("return", "2023-12-31", "2025-12-31", "", 150.0)))
    assert pay.years["return"].tolist() == [110.0, 150.0]


def test_names():
    pay = pp.table_of(rows(("name", "2025-03-01", "2025-12-31", "", "Mr.Swan")))
    assert pay.chiefs["name"].tolist() == ["Chief executive", "Mr. Swan"]
    both = pp.table_of(rows(("awarded", "2025-01-01", "2025-12-31", "GelsingerMember", 5e6), ("name", "2024-01-01", "2024-12-31", "", "Mr. Gelsinger"),
                            ("awarded", "2025-01-01", "2025-12-31", "LipBuTanMember", 7e6)))
    last = both.chiefs[both.chiefs["end"] == "2025-12-31"]
    assert set(last["name"]) == {"Mr. Gelsinger", "Lip Bu Tan"} and both.totals["awarded"].iloc[-1] == 12e6   # the sum without a name is not added


def test_nothing_to_show():
    assert pp.table_of([]) is None and pp.table_of([["awarded", "2025-01-01", "2025-12-31", "", 0.0]]) is None
    assert pp.parse_pay("<html><body>No tags</body></html>") == []


def test_net_income_comes_from_the_annual_reports():
    facts = AnnualFacts([{"facts": {"us-gaap": {"ProfitLoss": {"units": {"USD": [
        {"val": 2235e6, "form": "10-K", "filed": "2026-02-01", "start": "2025-01-01", "end": "2025-12-31"}]}}}}}])
    pay = pp.with_reported_income(pp.table_of(rows()), facts)
    assert pd.isna(pay.years["net_income"].iloc[0]) and pay.years["net_income"].iloc[1] == 2235e6


def test_the_newest_statement_with_a_table_is_read(monkeypatch):
    filings = pd.DataFrame([{"form": "DEF 14A", "filed": day, "url": f"https://www.sec.gov/Archives/edgar/data/1/{i:018d}/x.htm"}
                            for i, day in enumerate(("2026-09-01", "2026-04-01", "2025-04-01"))])
    asked = []
    monkeypatch.setattr(pp.sec_edgar, "get_cik", lambda ticker: "0000000001")
    monkeypatch.setattr(pp.sec_edgar, "_registrant_filings", lambda cik, forms: filings)
    monkeypatch.setattr(pp.sec_edgar, "parsed_document", lambda key, url, parser: asked.append(key) or (rows() if len(asked) == 2 else []))
    monkeypatch.setattr(report_facts, "get_facts", lambda ticker: [])
    assert pp.get_pay("ABC").filed == "2026-04-01" and len(asked) == 2


def test_summary_says_what_moved_together():
    pay = pp.table_of(pp.parse_pay(two_chiefs()))
    text = " ".join(panel.summary(pay))
    assert "$101 in 3 years, in the peer group $230" in text and "$23.58M was awarded." in text
    assert "Since the first year" not in text                                       # a loss has no growth
    steps = pd.Series([1.0, 2.0, 3.0, 2.0]), pd.Series([1.0, 2.0, 1.0, 0.5])
    assert panel.same_way(*steps) == (2, 3) and panel.same_way(steps[0][:3], steps[1]) is None


def test_tab(monkeypatch):
    monkeypatch.setattr(pp, "get_pay", lambda ticker: pp.table_of(pp.parse_pay(two_chiefs()), "2026-03-06", "https://www.sec.gov/x"))
    at = open_company("AAPL", "Management", "CEO Pay")
    assert not at.exception and not at.error and not at.warning
    table = at.dataframe[0].value
    assert len(table) == 4 and table["Actually paid"].tolist().count("No data") == 2
    assert any("more than one chief executive" in c.value for c in at.caption)


def test_tab_without_a_statement(monkeypatch):
    monkeypatch.setattr(pp, "get_pay", lambda ticker: None)
    at = open_company("AAPL", "Management", "CEO Pay")
    assert any("no proxy statement" in i.value for i in at.info) and not at.exception
