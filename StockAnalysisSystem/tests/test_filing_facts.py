"""Annual report facts and the past-accuracy note (offline, synthetic filing)."""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src.utils import filing_facts as ff
from StockAnalysisSystem.src.utils import sec_edgar as sec
from StockAnalysisSystem.src.valuation import accuracy

SEGMENT, PRODUCT = "us-gaap:StatementBusinessSegmentsAxis", "srt:ProductOrServiceAxis"


def _context(name, dims=(), start="2025-01-01", end="2025-12-31"):
    members = "".join(f'<xbrldi:explicitMember dimension="{a}">{m}</xbrldi:explicitMember>' for a, m in dims)
    return (f'<xbrli:context id="{name}"><xbrli:entity><xbrli:segment>{members}</xbrli:segment></xbrli:entity>'
            f"<xbrli:period><xbrli:startDate>{start}</xbrli:startDate><xbrli:endDate>{end}</xbrli:endDate>"
            "</xbrli:period></xbrli:context>")


def _fact(context, text, concept="us-gaap:Revenues", scale="6", extra=""):
    return f'<ix:nonFraction name="{concept}" contextRef="{context}" scale="{scale}" {extra}>{text}</ix:nonFraction>'


SUPPLY = "We depend on a small number of suppliers for critical parts and any interruption could delay our deliveries."
RIVALS = "Competition in our markets is intense and rivals with greater resources may cut prices and take our customers."
TARIFFS = "New tariffs announced this year raise the cost of imported components and may reduce demand for our products."
PANDEMIC = "The pandemic closed our factories for several weeks and another outbreak might close them again for longer."


def _report(risks, facts=""):
    contexts = "".join([
        _context("total"), _context("total0", start="2024-01-01", end="2024-12-31"),
        _context("a", [(SEGMENT, "x:CloudServicesSegmentMember")]),
        _context("a0", [(SEGMENT, "x:CloudServicesSegmentMember")], "2024-01-01", "2024-12-31"),
        _context("b", [("srt:ConsolidationItemsAxis", "us-gaap:OperatingSegmentsMember"), (SEGMENT, "x:DevicesMember")]),
        _context("cross", [(SEGMENT, "x:DevicesMember"), (PRODUCT, "x:PhoneMember")]),
        _context("quarter", [(SEGMENT, "x:DevicesMember")], "2025-10-01", "2025-12-31")])
    body = "".join(f"<p>{r}</p>" for r in risks)
    return ('<?xml version="1.0" encoding="UTF-8"?><html xmlns="http://www.w3.org/1999/xhtml" '
            'xmlns:ix="http://www.xbrl.org/2013/inlineXBRL" xmlns:xbrli="http://www.xbrl.org/2003/instance" '
            'xmlns:xbrldi="http://xbrl.org/2006/xbrldi"><body>'
            f'<div style="display:none"><ix:header>{contexts}</ix:header></div>'
            "<p>Item 1A. Risk Factors</p><p>Item 1B. Unresolved Staff Comments</p>"  # table of contents
            f"<p>See Item 1A for details.</p><p>Item 1A. Risk Factors</p>{body}<p>Item 1B. Unresolved Staff Comments</p>"
            f"<p>{facts}</p></body></html>").encode()


FACTS = "".join([
    _fact("total", "1,000"), _fact("total0", "800"), _fact("a", "600"), _fact("a0", "400"), _fact("b", "400"),
    _fact("cross", "300"), _fact("quarter", "90"),
    _fact("a", "150", "us-gaap:OperatingIncomeLoss"), _fact("b", "20", "us-gaap:OperatingIncomeLoss", extra='sign="-"')])


def test_segments_come_from_one_axis_and_full_years():
    rows = ff.parse_segments(_report([SUPPLY], FACTS))
    table = ff.segment_table(rows, "Segment").set_index("member")
    assert list(table.index) == ["Cloud Services", "Devices"]
    assert table.loc["Cloud Services", "revenue"] == pytest.approx(600e6)
    assert table.loc["Cloud Services", "share"] == pytest.approx(0.6)
    assert table.loc["Cloud Services", "growth"] == pytest.approx(0.5)
    assert table.loc["Cloud Services", "margin"] == pytest.approx(0.25)
    assert table.loc["Devices", "revenue"] == pytest.approx(400e6)  # not the quarter, not the product split
    assert table.loc["Devices", "operating_income"] == pytest.approx(-20e6)
    assert pd.isna(table.loc["Devices", "growth"])
    assert ff.segment_table(rows, "Region").empty and ff.segment_table([], "Segment").empty


def test_member_names_read_as_words():
    assert ff._label("aapl:IPhoneMember") == "iPhone"
    assert ff._label("x:WearablesHomeandAccessoriesMember") == "Wearables Home and Accessories"
    assert ff._label("x:ThailandOperationsMember") == "Thailand Operations"
    assert ff._label("x:EuropeMiddleEastSegmentMember") == "Europe Middle East"


def test_risk_factors_skip_contents_and_join_page_breaks():
    first, second = SUPPLY[:60], SUPPLY[60:].strip()
    found = ff.risk_factors(_report([RIVALS, first, "17", "Table of Contents", second, "Short heading"]))
    assert found == [RIVALS, SUPPLY]


def test_risk_changes_ignore_rewording_and_merging():
    reworded = SUPPLY.replace("could delay", "might delay")
    changes = ff.risk_factor_changes([reworded, TARIFFS, RIVALS], [RIVALS, SUPPLY, PANDEMIC])
    assert changes["added"] == [TARIFFS] and changes["removed"] == [PANDEMIC]
    assert ff.risk_factor_changes([SUPPLY + " " + RIVALS], [SUPPLY, RIVALS])["removed"] == []
    assert not ff.risk_factor_changes([SUPPLY], [])["available"]


def test_stability_needs_five_years_and_counts_losses():
    years = pd.date_range("2019-12-31", periods=6, freq="YE")
    history = pd.DataFrame([[10, 20, -5, 10, 15, 30], [100] * 6, [None] * 3 + [50] * 3],
                           index=["Operating income", "Revenue", "Free cash flow"], columns=years)
    table = ff.profitability_stability(history).set_index("ratio")
    assert list(table.index) == ["Operating margin"]
    row = table.loc["Operating margin"]
    assert row["median"] == pytest.approx(0.125) and row["worst"] == pytest.approx(-0.05)
    assert row["latest"] == pytest.approx(0.30) and row["loss_years"] == 1
    assert ff.profitability_stability(pd.DataFrame()).empty


# ---------------------------------------------------------------------------
# Finding the reports
# ---------------------------------------------------------------------------
def _listing(*rows):
    return {"form": [r[0] for r in rows], "filingDate": [r[1] for r in rows], "reportDate": [r[2] for r in rows],
            "primaryDocDescription": ["" for _ in rows], "accessionNumber": [f"0-{r[1]}" for r in rows],
            "primaryDocument": [f"{r[2]}.htm" for r in rows]}


@pytest.fixture
def edgar(monkeypatch):
    pages = {
        sec.TICKERS_URL: {"0": {"cik_str": 1, "ticker": "BANK"}, "1": {"cik_str": 2, "ticker": "HOLD"}},
        sec.SUBMISSIONS_URL.format(cik="0000000001"): {"filings": {
            "recent": _listing(("424B2", "2026-03-01", ""), ("10-K", "2026-02-10", "2025-12-31")),
            "files": [{"name": "CIK0000000001-submissions-001.json"}, {"name": "never-read.json"}]}},
        sec.OLDER_FILINGS_URL.format(name="CIK0000000001-submissions-001.json"):
            _listing(("10-K", "2025-02-10", "2024-12-31")),
        sec.SUBMISSIONS_URL.format(cik="0000000002"): {"filings": {"recent": _listing(("8-K", "2026-06-01", "2026-06-01"))}},
        sec.SUBMISSIONS_URL.format(cik="0000000003"): {"filings": {"recent": _listing(("10-K", "2026-02-20", "2025-12-31"))}},
    }
    monkeypatch.setenv(sec.USER_AGENT_ENV, "Test Runner test@example.org")
    monkeypatch.setattr(sec.config, "OFFLINE_MODE", False)
    monkeypatch.setattr(sec, "PREDECESSOR_CIKS", {2: 3})
    monkeypatch.setattr(sec, "_fetch_json", lambda url: pages[url])
    documents = {"2025-12-31.htm": _report([RIVALS, TARIFFS], FACTS), "2024-12-31.htm": _report([RIVALS, PANDEMIC])}
    calls = []

    def fetch(url):
        calls.append(url)
        return documents[url.rsplit("/", 1)[-1]]

    monkeypatch.setattr(ff, "_fetch_document", fetch)
    return calls


def test_annual_reports_read_older_pages_and_the_predecessor(edgar):
    assert list(sec.get_annual_reports("BANK")["report_date"]) == ["2025-12-31", "2024-12-31"]
    held = sec.get_annual_reports("HOLD")
    assert list(held["report_date"]) == ["2025-12-31"] and "/data/3/" in held["url"].iloc[0]
    assert sec.get_annual_reports("NONE").empty


def test_facts_are_cached(edgar):
    first = ff.get_filing_facts("BANK")
    assert first["risks"]["added"] == [TARIFFS] and first["risks"]["removed"] == [PANDEMIC]
    assert ff.get_filing_facts("BANK")["segments"] == first["segments"]
    assert len(edgar) == 2
    assert ff.get_filing_facts("NONE") == {}


def test_unreadable_report_gives_no_facts(edgar, monkeypatch):
    def broken(url):
        raise ConnectionError("down")

    monkeypatch.setattr(ff, "_fetch_document", broken)
    assert ff.get_filing_facts("HOLD") == {}


def _panel_script():
    from StockAnalysisSystem.src.pages.company_analysis.filing_panel import render_filing_facts
    render_filing_facts("BANK", "segments")
    render_filing_facts("BANK", "risks")


def test_panel_loads_on_click(edgar):
    at = AppTest.from_function(_panel_script, default_timeout=60).run()
    assert not edgar
    at.button(key="ov_filing_segments_BANK").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.button  # gone in the same run, otherwise the open tab would reset
    assert len(at.dataframe) == 1
    assert [e.label for e in at.expander] == ["New paragraphs: 1", "Removed paragraphs: 1"]


# ---------------------------------------------------------------------------
# Past accuracy
# ---------------------------------------------------------------------------
def test_typical_range_is_a_factor_up_and_down():
    found = accuracy.typical_range(155.0, "Unknown sector")
    assert found["low"] == pytest.approx(100.0) and found["high"] == pytest.approx(240.25)
    assert accuracy.typical_range(143.0, "Financial Services")["low"] == pytest.approx(100.0)
    assert accuracy.typical_range(None, "Energy") is None and accuracy.typical_range(-5, "Energy") is None


def _result(sector, **values):
    return {"sector": sector, "value_per_share": 100.0, "valuation_summary": {"weights": {k: 0.5 for k in values}},
            "valuation_methods": {**{k: {"method": k.upper(), "value_per_share": v} for k, v in values.items()},
                                  "unused": {"method": "Unused", "value_per_share": 9999.0}}}


@pytest.mark.parametrize("high, level", [(160, "agree"), (161, "differ"), (299, "differ"), (300, "argue")])
def test_agreement_is_the_highest_weighted_method_to_the_lowest(high, level):
    found = accuracy.method_agreement(_result("Technology", dcf=high, relative=100))
    assert (found["level"], found["ratio"]) == (level, pytest.approx(high / 100))
    assert "DCF" in found["note"] and "RELATIVE" in found["note"] and "Unused" not in found["note"]


def test_agreement_promises_accuracy_only_where_the_test_showed_it():
    shown = accuracy.method_agreement(_result("Financial Services", dcf=100, relative=100))
    assert shown["color"] == "green" and "1.33 times when methods agreed" in shown["note"]
    silent = accuracy.method_agreement(_result("Industrials", dcf=100, relative=100))
    assert silent["color"] == "gray" and "did not show" in silent["note"]
    for past in accuracy.AGREEMENT_MISS.values():
        assert past["agree"] < past["argue"]


def test_one_method_confirms_nothing_and_no_value_has_no_note():
    assert accuracy.method_agreement(_result("Technology", dcf=100))["level"] == "one"
    assert accuracy.method_agreement(_result("Technology", dcf=100, relative=None))["level"] == "one"
    assert accuracy.method_agreement({**_result("Technology", dcf=100), "value_per_share": None}) is None
    assert accuracy.method_agreement({}) is None


def test_note_names_the_range_and_is_not_a_forecast():
    note = accuracy.accuracy_note(143.0, "Financials")
    assert "1.43 times" in note and "USD 100.00" in note and "not a one-year forecast" in note
    assert accuracy.accuracy_note(None, "Financials") == ""
