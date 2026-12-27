"""Twelve months to every quarter end, conditions of an idea and the journal store (SPEC AC60.1, AC60.2), offline."""

import json
import math
import sqlite3
from datetime import date

import pandas as pd
import pytest

from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.models import thesis as th
from StockAnalysisSystem.src.models import trailing as tr
from StockAnalysisSystem.src.models.thesis import LEAST, MOST, Condition
from StockAnalysisSystem.src.utils import history_store, journal, report_facts
from StockAnalysisSystem.tests.test_red_flags import B, company

QUARTER_ENDS = ("03-31", "06-30", "09-30", "12-31")
FILED_AFTER = (30, 30, 30, 45)
#: Concept -> amount a quarter of the first year; every year is ``growth`` larger
FLOWS = {"Revenues": 10 * B, "OperatingIncomeLoss": 3 * B, "NetIncomeLoss": 2 * B, "InterestExpense": 0.2 * B,
         "DepreciationDepletionAndAmortization": 0.5 * B, "NetCashProvidedByUsedInOperatingActivities": 2.6 * B,
         "PaymentsToAcquirePropertyPlantAndEquipment": 0.6 * B, "PaymentsOfDividends": 0.5 * B, "GrossProfit": 5 * B}
POINTS = {"Assets": 100 * B, "StockholdersEquity": 40 * B, "CashAndCashEquivalentsAtCarryingValue": 5 * B,
          "LongTermDebtNoncurrent": 25 * B, "AssetsCurrent": 30 * B, "LiabilitiesCurrent": 20 * B}


def quarterly_facts(until="2025-12-31", growth=0.10, start=2020, change=None):
    """
    Facts as SEC publishes them: 10-Q with the quarter and the year to date, 10-K with the year only, each with the figures of a
    year before. ``change(concept, year, quarter, value)`` may alter the amount of a single quarter.
    """
    tagged = {}

    def amount(concept, year, quarter):
        value = FLOWS[concept] * (1 + growth) ** (year - start)
        return change(concept, year, quarter, value) if change else value

    def put(concept, unit, **row):
        tagged.setdefault(concept, {"units": {unit: []}})["units"][unit].append(row)

    for year in range(start, int(until[:4]) + 1):
        for q, tail in enumerate(QUARTER_ENDS):
            end = f"{year}-{tail}"
            if end > until:
                break
            form = "10-K" if q == 3 else "10-Q"
            filing = {"accn": f"0000000042-{year % 100}-{q:06d}", "form": form, "fp": "FY" if q == 3 else f"Q{q + 1}",
                      "filed": f"{pd.Timestamp(end) + pd.Timedelta(days=FILED_AFTER[q]):%Y-%m-%d}"}
            for y in (year - 1, year):
                last = f"{y}-{tail}"
                for concept in FLOWS:
                    quarters = [amount(concept, y, i) for i in range(q + 1)]
                    put(concept, "USD", start=f"{y}-01-01", end=last, val=sum(quarters), **filing)
                    if q in (1, 2):
                        put(concept, "USD", start=f"{y}-{('04', '07')[q - 1]}-01", end=last, val=quarters[-1], **filing)
                put("WeightedAverageNumberOfDilutedSharesOutstanding", "shares", start=f"{y}-01-01", end=last, val=B, **filing)
            for concept, value in POINTS.items():
                put(concept, "USD", end=end, val=value, **filing)
    return {"cik": 42, "facts": {"us-gaap": tagged}}


def figures(sector="Industrials", industry="Machinery", yahoo=None, **options):
    return tr.Figures(tr.TrailingYears([quarterly_facts(**options)]), rf.YahooYears(yahoo or {}), rf.company_kinds(sector, industry))


# ---------------------------------------------------------------------------
# Twelve months
# ---------------------------------------------------------------------------
def test_twelve_months_at_a_quarter_end():
    found = figures(until="2025-09-30")
    report = found.reports(1)[0]
    assert (f"{report.end:%Y-%m-%d}", report.form, report.filed, report.annual) == ("2025-09-30", "10-Q", "2025-10-30", False)
    assert report.url == "https://www.sec.gov/Archives/edgar/data/42/000000004225000002/0000000042-25-000002-index.htm"
    year = found.years(report)[0]
    quarter = 10 * B * 1.1 ** 4
    assert year("revenue") == pytest.approx(quarter + 3 * quarter * 1.1)  # Q4 of 2024 and three quarters of 2025
    assert year.growth("revenue") == pytest.approx(0.10) and year("total_assets") == 100 * B
    assert year("diluted_shares") == B  # an average is not added up
    assert year.before(3)("revenue") == pytest.approx(year("revenue") / 1.1 ** 3)


def test_a_fiscal_year_is_taken_as_reported():
    found = figures(until="2025-12-31")
    report = found.reports(1)[0]
    assert report.annual and report.label == "Year to Dec 31, 2025"
    assert found.years(report)[0]("revenue") == pytest.approx(40 * B * 1.1 ** 5)


def test_an_old_report_does_not_see_later_filings():
    def raised(concept, year, quarter, value):
        return value * (3 if year == 2025 else 1)

    found = figures(change=raised)
    old = found.reports(8)[-1]
    assert f"{old.end:%Y-%m-%d}" == "2024-03-31"
    sec = found.sec.known(old.filed)
    assert max(sec.ends) == old.end and sec.level("revenue", pd.Timestamp("2025-03-31")) is None
    assert len(found.reports(100)) == 24 and [r.end for r in found.sec.known(old.filed).reports(1)] == [old.end]


def test_restated_parts_give_no_figure():
    facts = quarterly_facts(until="2025-06-30")
    for row in facts["facts"]["us-gaap"]["Revenues"]["units"]["USD"]:
        if row["filed"] > "2025-01-31" and row["end"].startswith("2024"):  # a business was sold: the past looks smaller now
            row["val"] *= 0.6
    sec = tr.TrailingYears([facts])
    end = pd.Timestamp("2025-06-30")
    assert sec.level("revenue", end) is None and sec.pair("revenue", end) is None
    assert sec.level("net_income", end) == pytest.approx(2 * B * 1.1 ** 4 * (2 + 2 * 1.1))


def test_without_sec_the_annual_statements_answer():
    found = tr.Figures(tr.TrailingYears([]), rf.YahooYears(company()), rf.company_kinds("Industrials", "Machinery"))
    reports = found.reports()
    assert [r.form for r in reports] == ["Annual statements"] * 4 and not reports[0].filed
    assert found.years(reports[0])[0].source.name == rf.YAHOO


INLINE = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:ix="http://www.xbrl.org/2013/inlineXBRL" xmlns:xbrli="http://www.xbrl.org/2003/instance"
 xmlns:xbrldi="http://xbrl.org/2006/xbrldi"><body>
<ix:header><ix:resources>
<xbrli:context id="ytd"><xbrli:entity><xbrli:identifier>1</xbrli:identifier></xbrli:entity><xbrli:period>
<xbrli:startDate>2025-01-01</xbrli:startDate><xbrli:endDate>2025-09-30</xbrli:endDate></xbrli:period></xbrli:context>
<xbrli:context id="day"><xbrli:period><xbrli:instant>2025-09-30</xbrli:instant></xbrli:period></xbrli:context>
<xbrli:context id="part"><xbrli:entity><xbrli:segment><xbrldi:explicitMember dimension="a:B">c:D</xbrldi:explicitMember></xbrli:segment>
</xbrli:entity><xbrli:period><xbrli:startDate>2025-01-01</xbrli:startDate><xbrli:endDate>2025-09-30</xbrli:endDate></xbrli:period></xbrli:context>
<xbrli:unit id="u"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>
<xbrli:unit id="s"><xbrli:measure>xbrli:shares</xbrli:measure></xbrli:unit>
<xbrli:unit id="ps"><xbrli:divide><xbrli:unitNumerator><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unitNumerator>
<xbrli:unitDenominator><xbrli:measure>xbrli:shares</xbrli:measure></xbrli:unitDenominator></xbrli:divide></xbrli:unit>
</ix:resources></ix:header>
<ix:nonFraction name="us-gaap:Revenues" contextRef="ytd" unitRef="u" scale="6">1,234</ix:nonFraction>
<ix:nonFraction name="us-gaap:Revenues" contextRef="part" unitRef="u" scale="6">500</ix:nonFraction>
<ix:nonFraction name="us-gaap:NetIncomeLoss" contextRef="ytd" unitRef="u" scale="6" sign="-">20</ix:nonFraction>
<ix:nonFraction name="us-gaap:Assets" contextRef="day" unitRef="u" scale="6">9,000</ix:nonFraction>
<ix:nonFraction name="us-gaap:EarningsPerShareDiluted" contextRef="ytd" unitRef="ps">1.5</ix:nonFraction>
<ix:nonFraction name="own:Thing" contextRef="ytd" unitRef="u">7</ix:nonFraction></body></html>"""


def test_figures_read_from_a_report():
    assert report_facts.parse_figures(INLINE) == [
        ["Revenues", "USD", "2025-01-01", "2025-09-30", 1234e6], ["NetIncomeLoss", "USD", "2025-01-01", "2025-09-30", -20e6],
        ["Assets", "USD", "", "2025-09-30", 9000e6]]


def test_a_report_that_sec_left_out_of_its_table_is_added(monkeypatch):
    full, old = quarterly_facts(until="2025-09-30"), quarterly_facts(until="2025-06-30")
    accession = "0000000042-25-000002"
    page = f"https://www.sec.gov/Archives/edgar/data/42/{accession.replace('-', '')}/q3.htm"
    known = page.replace("000002/q3", "000001/q2")
    listed = pd.DataFrame([{"form": "10-Q", "filed": "2025-10-30", "url": page}, {"form": "10-Q", "filed": "2025-07-30", "url": known},
                           {"form": "10-Q", "filed": "2019-07-30", "url": page.replace("25000002", "19000002")}])
    rows = [[concept, unit, r.get("start", ""), r["end"], r["val"]] for concept, c in full["facts"]["us-gaap"].items()
            for unit, entries in c["units"].items() for r in entries if r["accn"] == accession]
    asked = []
    monkeypatch.setattr(report_facts.sec_edgar, "get_facts", lambda ticker: [old])
    monkeypatch.setattr(report_facts.sec_edgar, "_registrant_filings", lambda cik, forms: listed)
    monkeypatch.setattr(report_facts.sec_edgar, "parsed_document", lambda name, url, parser: asked.append(url) or rows)
    sec = tr.TrailingYears(report_facts.get_facts("ABC", date(2025, 11, 1)))
    assert asked == [page]  # neither the known nor the old one
    report, end = sec.reports(1)[0], pd.Timestamp("2025-09-30")
    assert (report.end, report.filed, report.form) == (end, "2025-10-30", "10-Q")
    assert sec.level("revenue", end) == pytest.approx(tr.TrailingYears([full]).level("revenue", end))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("key, value", [
    ("revenue_growth", 0.10), ("revenue_growth_3y", 0.10), ("profit_growth", 0.10), ("eps_growth", 0.10), ("gross_margin", 0.5),
    ("operating_margin", 0.3), ("net_margin", 0.2), ("roe", 2 * 4 * 1.1 ** 5 / 40), ("roa", 2 * 4 * 1.1 ** 5 / 100),
    ("roic", 12 * 1.1 ** 5 * 0.79 / 60), ("net_debt_ebitda", 20 / (14 * 1.1 ** 5)), ("interest_coverage", 15),
    ("debt_equity", 25 / 40), ("current_ratio", 1.5), ("equity_to_assets", 0.4), ("fcf_margin", 0.2), ("cash_conversion", 1.3),
    ("share_change", 0.0), ("dividend_growth", 0.10), ("payout_ratio", 0.25), ("returned", 0.25)])
def test_figures_of_the_metrics(key, value):
    found = figures()
    reading, source = th.read(key, found.years(found.reports(1)[0]))
    assert reading.value == pytest.approx(value) and reading.detail and source == rf.SEC


def test_price_metrics_need_a_price():
    found = figures()
    years = found.years(found.reports(1)[0])
    earned = 8 * 1.1 ** 5
    assert th.read("pe", years, {"price": 100})[0].value == pytest.approx(100 / earned)
    assert th.read("price_to_value", years, {"price": 80, "fair_value": 100})[0].value == pytest.approx(0.8)
    assert th.read("pe", years)[0] is None and th.read("price_to_value", years, {"price": 80, "fair_value": None})[0] is None


def test_missing_and_senseless_figures():
    def year(**changes):
        return [rf.year_of(rf.YahooYears(company(**changes)), pd.Timestamp("2025-12-31"), frozenset())]

    assert th.read("rd_share", year())[0] is None
    assert th.read("net_debt_ebitda", year(EBIT=[-10], Operating_Income=[-10]))[0].text == "no EBITDA"
    assert th.read("net_debt_ebitda", year(Long_Term_Debt=[5]))[0].text == "net cash"
    assert th.read("roe", year(Stockholders_Equity=[-5]))[0] is None
    assert th.read("roic", year(Long_Term_Debt=[None], Current_Debt=[None]))[0] is None  # unknown debt is not zero
    assert math.isinf(th.read("debt_equity", year(Stockholders_Equity=[-5]))[0].value)


def test_about_25_metrics_and_each_kind_has_its_own():
    assert 25 <= len(th.METRICS) <= 30 and len(th.METRIC) == len(th.METRICS)
    names = {kind: {m.key for m in th.applicable(rf.company_kinds(*kind))} for kind in (
        ("Financials", "Banks - Diversified"), ("Real Estate", "REIT - Industrial"), ("Technology", "Software"))}
    bank, estate, plain = names.values()
    assert "cost_income" in bank and not bank & {"operating_margin", "net_debt_ebitda", "current_ratio"}
    assert "ffo_growth" in estate and "payout_ratio" not in estate and not plain & {"cost_income", "ffo_growth"}


# ---------------------------------------------------------------------------
# States
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("direction, limit, value, state", [
    (LEAST, 0.28, 0.28, th.HOLDING), (LEAST, 0.28, 0.252, th.WEAKENING), (LEAST, 0.28, 0.2519, th.BROKEN),
    (MOST, 2.0, 2.0, th.HOLDING), (MOST, 2.0, 2.2, th.WEAKENING), (MOST, 2.0, 2.21, th.BROKEN),
    (LEAST, 0.0, -0.001, th.BROKEN), (MOST, 0.0, 0.0, th.HOLDING), (MOST, 2.0, math.inf, th.BROKEN),
    (LEAST, 5.0, math.inf, th.HOLDING), (LEAST, 0.28, None, th.NO_DATA), (LEAST, -0.10, -0.105, th.WEAKENING)])
def test_the_band_is_a_tenth_of_the_limit(direction, limit, value, state):
    assert th.judge(Condition("roe", direction, limit), value) == state


def test_state_tells_the_figure_and_never_guesses():
    found = figures()
    report = found.reports(1)[0]
    held, missing = th.check_report([Condition("operating_margin", LEAST, 0.28), Condition("rd_share", LEAST, 0.05)], report,
                                    found.years(report))
    assert (held.state, held.figure, held.source) == (th.HOLDING, "30.0%", rf.SEC) and "Operating profit" in held.detail
    assert (missing.state, missing.value, missing.figure) == (th.NO_DATA, None, "no data") and missing.detail


def test_condition_in_words():
    assert Condition("operating_margin", LEAST, 0.28).text == "Operating margin at least 28%"
    assert Condition("net_debt_ebitda", MOST, 2.0).text == "Net debt / EBITDA at most 2x"
    assert Condition("interest_margin", LEAST, 0.021).text == "Net interest margin at least 2.1%"


# ---------------------------------------------------------------------------
# Proposal
# ---------------------------------------------------------------------------
def test_proposed_limits_are_round_and_hold_today():
    metric = th.METRIC["operating_margin"]
    assert th.propose_limit(metric, [0.302, 0.284, 0.279]) == 0.28  # the middle of the past, rounded down
    assert th.propose_limit(metric, [0.25, 0.284, 0.30]) == 0.25  # already lower today
    assert th.propose_limit(metric, [0.302, 0.284, 0.121], cyclical=True) == 0.12
    assert th.propose_limit(metric, [-0.2, 0.1]) is None and th.propose_limit(metric, []) is None
    assert th.propose_limit(th.METRIC["net_debt_ebitda"], [0.0, 0.0]) == 1.0  # room for some debt
    assert th.propose_limit(th.METRIC["net_debt_ebitda"], [2.1, 1.8, 1.9]) == 2.5
    assert th.propose_limit(th.METRIC["interest_coverage"], [30, 40]) == 5.0
    assert th.propose_limit(th.METRIC["share_change"], [-0.02, -0.03]) == 0.0
    assert th.propose_limit(th.METRIC["share_change"], [0.01, 0.62, 0.40]) is None  # allows everything
    assert th.propose_limit(th.METRIC["revenue_growth"], [0.151, 0.064, 0.02]) == 0.03  # half: growth slows down


@pytest.mark.parametrize("sector, industry, has", [
    ("Industrials", "Machinery", {"revenue_growth", "operating_margin", "roic", "net_debt_ebitda", "share_change"}),
    ("Real Estate", "REIT - Industrial", {"ffo_growth", "ffo_payout", "net_debt_ebitda"}),
    ("Utilities", "Utilities - Regulated Electric", {"roe", "interest_coverage", "payout_ratio"}),
    ("Energy", "Oil & Gas Integrated", {"net_debt_ebitda", "fcf_margin"}),
    ("Financials", "Banks - Diversified", {"roe", "equity_to_assets", "revenue_growth"})])
def test_draft_by_kind_of_company(sector, industry, has):
    found = figures(sector, industry)
    report = found.reports(1)[0]
    conditions = th.draft(found.years(report), found.kinds)
    assert 3 <= len(conditions) <= 5 and has <= {c.metric for c in conditions}
    assert {s.state for s in th.check_report(conditions, report, found.years(report))} == {th.HOLDING}
    assert not any(c.disproves for c in conditions)  # that choice is the user's


def test_draft_for_every_synthetic_company(any_synthetic_company):
    info, data = any_synthetic_company["company_info"], any_synthetic_company["financial_data"]
    found = tr.load_figures("NONE", data, info)
    years = found.years(found.reports(1)[0])
    conditions = th.draft(years, found.kinds)
    assert 3 <= len(conditions) <= 5, info["industry"]
    assert {s.state for s in th.check_report(conditions, found.reports(1)[0], years)} == {th.HOLDING}


def test_a_loss_maker_is_not_asked_for_a_margin(make_company):
    company = make_company("biotech_loss")
    found = tr.load_figures("TBIO", company["financial_data"], company["company_info"])
    metrics = {c.metric for c in th.draft(found.years(found.reports(1)[0]), found.kinds)}
    assert "revenue_growth" in metrics and not metrics & {"operating_margin", "roic"}


# ---------------------------------------------------------------------------
# Journal
# ---------------------------------------------------------------------------
GOOD = [Condition("operating_margin", LEAST, 0.28, disproves=True), Condition("net_debt_ebitda", MOST, 2.0)]


def write(until="2025-06-30", conditions=GOOD, **options):
    return journal.add("abc", "ABC Inc.", "  Cheap and growing. ", conditions, figures(until=until, **options), 100.0, 120.0)


def test_an_idea_is_stored_with_price_value_and_states():
    key = write()
    idea = journal.ideas("ABC")[0]
    assert (idea.id, idea.symbol, idea.price, idea.fair_value, idea.text, idea.open) == (key, "ABC", 100.0, 120.0, "Cheap and growing.", True)
    assert [(c.metric, c.limit, c.disproves) for c in idea.conditions] == [("operating_margin", 0.28, True), ("net_debt_ebitda", 2.0, False)]
    table = journal.states(key)
    assert table["state"].tolist() == [th.HOLDING] * 2 and set(table["period"]) == {"2025-06-30"}
    assert table["url"].str.startswith("https://www.sec.gov/").all() and set(table["form"]) == {"10-Q"}


@pytest.mark.parametrize("conditions, words", [
    ([Condition("operating_margin", LEAST, 0.28)], "prove you wrong"),
    ([Condition("operating_margin", LEAST, 0.60, disproves=True)], "broken already"),
    ([Condition("rd_share", LEAST, 0.05, disproves=True)], "no figure"),
    ([GOOD[0], Condition("operating_margin", LEAST, 0.20)], "keep one"),
    ([Condition("nonsense", LEAST, 0.28, disproves=True)], "needs a figure"),
    ([Condition("roe", LEAST, math.nan, disproves=True)], "needs a figure"), ([], "prove you wrong")])
def test_an_idea_that_can_not_be_proved_wrong_is_refused(conditions, words):
    with pytest.raises(ValueError, match=words):
        write(conditions=conditions)
    assert journal.ideas() == []


def weaker(concept, year, quarter, value):
    """Operating profit falls from the third quarter of 2025 on, more in the fourth."""
    falls = {2: 0.55, 3: 0.2}
    return value * falls.get(quarter, 1) if concept == "OperatingIncomeLoss" and year == 2025 else value


def test_every_new_report_adds_a_line_and_old_ones_stay():
    key = write()
    before = journal.states(key)
    assert journal.update(key, figures(until="2025-06-30")) == 0
    later = figures(until="2025-12-31", change=weaker)
    assert journal.update(key, later) == 4 and journal.update(key, later) == 0
    table = journal.states(key)
    pd.testing.assert_frame_equal(table.head(2), before)
    margin = table[table["metric"] == "operating_margin"]
    assert margin["period"].tolist() == ["2025-06-30", "2025-09-30", "2025-12-31"]
    assert margin["state"].tolist() == [th.HOLDING, th.WEAKENING, th.BROKEN]
    assert journal.count_states(table) == {th.HOLDING: 1, th.WEAKENING: 0, th.BROKEN: 1, th.NO_DATA: 0}


def test_the_store_refuses_to_change_a_state():
    key = write()
    with pytest.raises(sqlite3.IntegrityError, match="never changed"), journal._connect() as db:
        db.execute("UPDATE states SET state='holding'")
    with pytest.raises(sqlite3.IntegrityError, match="begins anew"), journal._connect() as db:
        db.execute("UPDATE conditions SET bound=0")
    assert len(journal.states(key)) == 2


def test_no_data_is_tried_again_and_kept():
    key = write()
    gap = quarterly_facts(until="2025-09-30")
    gap["facts"]["us-gaap"]["OperatingIncomeLoss"]["units"]["USD"] = [
        r for r in gap["facts"]["us-gaap"]["OperatingIncomeLoss"]["units"]["USD"] if r["end"] != "2025-09-30"]
    broken = tr.Figures(tr.TrailingYears([gap]), rf.YahooYears({}), frozenset())
    assert journal.update(key, broken) == 2 and journal.update(key, broken) == 0
    assert journal.count_states(journal.states(key))[th.NO_DATA] == 2
    assert journal.update(key, figures(until="2025-09-30")) == 2
    margin = journal.states(key).query("metric == 'operating_margin'")
    assert margin["state"].tolist() == [th.HOLDING, th.NO_DATA, th.HOLDING]


def test_price_conditions_use_the_days_after_the_report():
    conditions = [GOOD[0], Condition("price_to_value", MOST, 0.9)]
    key = write(conditions=conditions)
    result = {"current_price": 95.0, "value_per_share": 100.0}
    history_store.record("ABC", {**result, "current_price": 50.0}, "2025-10-01")  # before the report
    history_store.record("ABC", result, "2025-11-05")
    history_store.record("ABC", {**result, "current_price": 60.0}, "2025-12-05")
    journal.update(key, figures(until="2025-12-31"), {"price": 200.0, "fair_value": 100.0})
    price = journal.states(key).query("metric == 'price_to_value'")
    assert price["figure"].tolist() == ["83.3%", "95.0%", "200.0%"]
    assert price["state"].tolist() == [th.HOLDING, th.WEAKENING, th.BROKEN]


def test_an_edited_limit_is_a_new_condition():
    key = write()
    old = journal.get(key).conditions
    changed = Condition("operating_margin", LEAST, 0.25, True, old[0].id)
    journal.edit(key, "New text", [changed, old[1]], figures(until="2025-09-30"))
    idea = journal.get(key)
    assert idea.text == "New text" and {c.limit for c in idea.conditions} == {0.25, 2.0}
    table = journal.states(key)
    assert len(table) == 3 and table["ended"].notna().sum() == 1 and set(journal.latest(table)["bound"]) == {0.25, 2.0}
    with pytest.raises(ValueError, match="prove you wrong"):
        journal.edit(key, "", [old[1]], figures(until="2025-09-30"))
    assert len(journal.get(key).conditions) == 2


def test_an_idea_with_a_broken_condition_can_still_be_edited():
    key = write()
    later = figures(until="2025-12-31", change=weaker)
    journal.update(key, later)
    journal.edit(key, "It broke", journal.get(key).conditions, later)
    assert journal.get(key).text == "It broke" and len(journal.states(key)) == 6


def test_close_reopen_delete():
    key = write()
    with pytest.raises(ValueError):
        journal.close(key, "whatever")
    journal.close(key, journal.WRONG, "Margins")
    idea = journal.get(key)
    assert not idea.open and (idea.outcome, idea.lesson) == (journal.WRONG, "Margins")
    assert journal.ideas(only_open=True) == [] and journal.update(key, figures()) == 0
    with pytest.raises(ValueError, match="closed"):
        journal.edit(key, "", idea.conditions, figures())
    journal.reopen(key)
    assert journal.get(key).open
    journal.delete(key)
    assert journal.ideas() == [] and journal.states(key).empty


def test_reading_an_empty_journal_creates_no_file():
    assert journal.ideas() == [] and journal.states("x").empty and json.loads(journal.export_json())["ideas"] == []
    assert not journal.path().exists()


def test_export_and_import_give_the_same_journal(monkeypatch, tmp_path):
    first = write()
    journal.update(first, figures(until="2025-12-31", change=weaker))
    journal.edit(first, "x", [Condition("roe", LEAST, 0.10, True)], figures())
    second = write()
    journal.close(second, journal.RIGHT, "Patience")
    text, tables = journal.export_json(), [journal.states(k) for k in (first, second)]
    assert journal.import_json(text) == {"added": 0, "skipped": 2}
    monkeypatch.setattr(journal.user_store, "USER_DIR", tmp_path / "other")
    assert journal.import_json(text) == {"added": 2, "skipped": 0}
    for key, table in zip((first, second), tables):
        order = {"by": ["condition", "period"], "ignore_index": True}  # the file keeps the lines of a condition together
        pd.testing.assert_frame_equal(journal.states(key).sort_values(**order), table.sort_values(**order))
    again = json.loads(journal.export_json())
    assert again["ideas"] == json.loads(text)["ideas"]


def _damaged(change):
    data = json.loads(journal.export_json())
    change(data["ideas"][0])
    return json.dumps(data)


@pytest.mark.parametrize("change", [
    lambda i: i.update(id="../../x"), lambda i: i.update(symbol="<b>"), lambda i: i.update(price="much"),
    lambda i: i.update(created="2025-99-01"), lambda i: i.pop("conditions"), lambda i: i.update(name=5),
    lambda i: i["conditions"][0].update(metric="nonsense"), lambda i: i["conditions"][0].update(bound=None),
    lambda i: i["conditions"][0]["states"][0].update(url="javascript:alert(1)"),
    lambda i: i["conditions"][0]["states"][0].update(url="https://www.sec.gov.evil.com/"),
    lambda i: i["conditions"][0]["states"][0].update(state="great"),
    lambda i: i["conditions"].append(i["conditions"][0])])
def test_a_damaged_file_adds_nothing(change, monkeypatch, tmp_path):
    write()
    text = _damaged(change)
    monkeypatch.setattr(journal.user_store, "USER_DIR", tmp_path / "other")
    with pytest.raises(ValueError, match="damaged"):
        journal.import_json(text)
    assert journal.ideas() == []


@pytest.mark.parametrize("text", ["", "no", "[]", "{}", '{"format": "stock-idea-journal", "version": 99, "ideas": []}'])
def test_a_foreign_file_is_refused(text):
    with pytest.raises(ValueError):
        journal.import_json(text)
