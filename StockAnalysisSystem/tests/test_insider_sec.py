"""Insider transactions from SEC Form 4, short interest and funds (offline, SPEC AC56.4-56.5)."""

from datetime import date

import pandas as pd
import pytest
import requests

from StockAnalysisSystem.src.utils import insider, ownership, sec_edgar

TODAY = date(2026, 12, 27)
CIK = "0000000009"


def _trade(day, code, shares, price="10", after="1000", side="D", note=""):
    link = f'<footnoteId id="{note}"/>' if note else ""
    return (f"<nonDerivativeTransaction><securityTitle><value>Common Stock</value>{link}</securityTitle><transactionDate>"
            f"<value>{day}</value></transactionDate><transactionCoding><transactionCode>{code}</transactionCode>"
            f"</transactionCoding><transactionAmounts><transactionShares><value>{shares}</value></transactionShares>"
            f"<transactionPricePerShare><value>{price}</value></transactionPricePerShare><transactionAcquiredDisposedCode>"
            f"<value>{side}</value></transactionAcquiredDisposedCode></transactionAmounts><postTransactionAmounts>"
            f"<sharesOwnedFollowingTransaction><value>{after}</value></sharesOwnedFollowingTransaction>"
            f"</postTransactionAmounts></nonDerivativeTransaction>")


def _form(*trades, name="Doe Jane", owner="1", role="<isOfficer>1</isOfficer><officerTitle>CFO</officerTitle>", box="0", notes="",
          issuer=CIK, extra=""):
    return (f"<SEC-DOCUMENT><XML><?xml version=\"1.0\"?><ownershipDocument><issuer><issuerCik>{issuer}</issuerCik></issuer>"
            f"<reportingOwner><reportingOwnerId><rptOwnerCik>{owner}</rptOwnerCik><rptOwnerName>{name}</rptOwnerName>"
            f"</reportingOwnerId><reportingOwnerRelationship>{role}</reportingOwnerRelationship></reportingOwner>{extra}"
            f"<aff10b5One>{box}</aff10b5One><nonDerivativeTable>{''.join(trades)}</nonDerivativeTable>"
            f"<footnotes>{notes}</footnotes></ownershipDocument></XML></SEC-DOCUMENT>")


def _table(*forms):
    """Table from (text, form, filed) tuples."""
    return insider.transactions_table([{**insider.parse_form4(text), "form": form, "filed": filed, "url": "u"}
                                       for text, form, filed in forms])


def test_one_filing():
    found = insider.parse_form4(_form(_trade("2026-12-01", "S", 100), _trade("2026-12-01", "A", 50, price="0", side="A")))
    assert (found["name"], found["role"], found["issuer"]) == ("Doe Jane", "CFO", CIK)
    assert found["trades"] == [["2026-12-01", "S", -100, 10, 1000, False], ["2026-12-01", "A", 50, None, 1000, False]]


@pytest.mark.parametrize("role, word", [("<isDirector>true</isDirector>", "Director"), ("<isOfficer>1</isOfficer>", "Officer"),
                                        ("<isTenPercentOwner>1</isTenPercentOwner>", "Owner above 10%"), ("", "Other")])
def test_role(role, word):
    assert insider.parse_form4(_form(role=role))["role"] == word


def test_group_of_persons_and_a_filing_without_a_table():
    second = "<reportingOwner><reportingOwnerId><rptOwnerName>B</rptOwnerName></reportingOwnerId></reportingOwner>"
    assert insider.parse_form4(_form(extra=second))["name"] == "Doe Jane and others"
    with pytest.raises(ValueError):
        insider.parse_form4("<html>an old paper form</html>")


def test_sales_under_a_plan():
    note = '<footnote id="F1">Under a Rule 10b5-1 trading plan</footnote>'
    marked = insider.parse_form4(_form(_trade("2026-12-01", "S", 1, note="F1"), _trade("2026-12-01", "S", 2), box="1", notes=note))
    assert [t[5] for t in marked["trades"]] == [True, False], "the note names the trade"
    whole = insider.parse_form4(_form(_trade("2026-12-01", "S", 1), _trade("2026-12-01", "F", 2), box="true"))
    assert [t[5] for t in whole["trades"]] == [True, False], "the box counts for trades on the market only"


def test_amendment_replaces_and_a_group_counts_once():
    table = _table((_form(_trade("2026-12-01", "S", 100)), "4", "2026-12-02"),
                   (_form(_trade("2026-12-01", "S", 120)), "4/A", "2026-12-05"),
                   (_form(_trade("2026-11-01", "P", 7), owner="2", name="Fund A"), "4", "2026-11-02"),
                   (_form(_trade("2026-11-01", "P", 7), owner="3", name="Fund B"), "4", "2026-11-02"),
                   (_form(_trade("2026-10-01", "S", 5), _trade("2026-10-01", "S", 5)), "4", "2026-10-02"))
    assert table["shares"].tolist() == [-120, -7, -5, -5], "two equal sales of one person are two sales"
    assert table["date"].is_monotonic_decreasing


def test_summary():
    table = _table((_form(_trade("2026-12-01", "S", 100), _trade("2026-12-02", "P", 10, side="A"),
                          _trade("2026-12-02", "M", 999, side="A"), _trade("2025-11-01", "S", 5000)), "4", "2026-12-02"),
                   (_form(_trade("2026-12-01", "S", 30), box="1", owner="2", name="Roe Max"), "4", "2026-12-02"))
    found = insider.summarize(table, today=TODAY)
    assert found["purchases"] == {"trades": 1, "people": 1, "shares": 10, "value": 100}
    assert found["sales"] == {"trades": 1, "people": 1, "shares": 100, "value": 1000}
    assert found["plan_sales"] == {"trades": 1, "people": 1, "shares": 30, "value": 300}
    assert insider.summarize(insider.transactions_table([]), today=TODAY)["purchases"]["trades"] == 0


@pytest.fixture
def edgar(monkeypatch, tmp_path):
    """EDGAR with documents by accession number; an unknown one fails."""
    texts = {}
    monkeypatch.setattr(sec_edgar.config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(sec_edgar.config, "OFFLINE_MODE", False)
    monkeypatch.setattr(sec_edgar, "is_configured", lambda: True)
    monkeypatch.setattr(sec_edgar, "get_cik", lambda ticker: CIK)
    monkeypatch.setattr(sec_edgar, "list_filings", lambda cik, forms, since, max_pages: [
        {"form": "4", "filed": "2026-12-02", "accession": a} for a in ("a", "b", "c")])
    monkeypatch.setattr(sec_edgar, "_fetch_text", lambda url: texts[url.rsplit("/", 1)[1].removesuffix(".txt")])
    return texts


def test_company(edgar):
    edgar.update(a=_form(_trade("2026-12-01", "S", 100)), b=_form(_trade("2026-12-01", "P", 9), issuer="0000000077"))
    found = insider.get_insider_transactions("AAPL", TODAY)
    assert found["shares"].tolist() == [-100], "trades in other companies are not this company's"
    assert found.attrs == {"filings": 3, "unread": 1} and found["url"][0].endswith("/a-index.htm")


def test_unknown_company(monkeypatch):
    monkeypatch.setattr(sec_edgar, "get_cik", lambda ticker: None)
    assert insider.get_insider_transactions("ZZZ").empty and insider.get_insider_transactions("").empty


def test_a_refusal_stops_further_requests(monkeypatch):
    calls = []

    class Refused:
        status_code = 429

        def raise_for_status(self):
            raise requests.HTTPError("429", response=self)

    monkeypatch.setattr(sec_edgar, "_REFUSAL", {"until": 0.0, "response": None})
    monkeypatch.setattr(sec_edgar.requests, "get", lambda *a, **k: calls.append(1) or Refused())
    for _ in range(3):
        with pytest.raises(requests.HTTPError) as error:
            sec_edgar._fetch_text("https://www.sec.gov/x")
        assert error.value.response.status_code == 429
    assert len(calls) == 1 and sec_edgar.refused()


# ---------------------------------------------------------------------------
# Short interest and funds
# ---------------------------------------------------------------------------
def test_short_interest():
    found = ownership.short_interest({"short": {
        "sharesShort": 120, "sharesShortPriorMonth": 100, "floatShares": 1000, "shortRatio": 3.5,
        "dateShortInterest": 1797292800, "sharesShortPreviousMonthDate": 1794528000}})
    assert found == {"shares": 120, "of_float": 0.12, "change": pytest.approx(0.2), "days_to_cover": 3.5,
                     "date": "2026-12-15", "previous_date": "2026-11-13"}
    assert ownership.short_interest({}) == {} and ownership.short_interest({"short": {"shortRatio": 1}}) == {}


def test_holders():
    rows = [{"Holder": "Small", "pctHeld": 0.01, "Shares": 1, "Date Reported": "2026-09-30"},
            {"Holder": "TRUST-Large", "pctHeld": 0.05, "Shares": 5, "Value": 50, "pctChange": -0.1, "Date Reported": "2026-10-31"},
            {"Holder": None}]
    found = ownership.holders({"funds": rows}, "funds")
    assert found["holder"].tolist() == ["Large", "Small"] and pd.isna(found["value"][1]) and found["date"][0] == "2026-10-31"
    assert ownership.holders({}, "institutions").empty
    assert ownership.overall({"short": {"heldPercentInsiders": 0.02}}) == {"insiders": 0.02, "institutions": None}


def test_ownership_is_cached_and_survives_a_missing_block(monkeypatch, tmp_path):
    import yfinance as yf

    from StockAnalysisSystem.src.utils.data_loader import DataLoader
    from StockAnalysisSystem.tests.offline import ORIGINAL_METHODS

    class Ticker:
        info = {"sharesShort": 5, "shortName": "Apple"}
        institutional_holders = pd.DataFrame({"Holder": ["A"], "Shares": [1], "Date Reported": [pd.Timestamp("2026-09-30")]})

        @property
        def mutualfund_holders(self):
            raise RuntimeError("down")

    monkeypatch.setattr(yf, "Ticker", lambda symbol: Ticker())
    loader = DataLoader()
    monkeypatch.setattr(loader, "_cache_path", lambda name: tmp_path / name)
    monkeypatch.setattr(loader, "offline", False)
    get = ORIGINAL_METHODS["get_ownership"]
    found = get(loader, "AAPL")
    assert found == {"short": {"sharesShort": 5.0},
                     "institutions": [{"Holder": "A", "Shares": 1.0, "Date Reported": "2026-09-30"}]}
    monkeypatch.setattr(yf, "Ticker", lambda symbol: pytest.fail("asked twice"))
    assert get(loader, "AAPL") == found
