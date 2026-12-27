"""Event feed from the SEC filing list (SPEC AC58.2), offline."""

from datetime import date

import pytest

from StockAnalysisSystem.src.utils import sec_edgar as sec
from StockAnalysisSystem.src.utils import sec_events as ev

TODAY = date(2026, 12, 27)
CIK = "0000000042"


def page(*rows):
    """Filing list in the column form of SEC from ``(form, filed, report date, items)``."""
    return {"form": [r[0] for r in rows], "filingDate": [r[1] for r in rows], "reportDate": [r[2] for r in rows],
            "items": [r[3] for r in rows], "accessionNumber": [f"0000000042-26-{i:06d}" for i in range(len(rows))],
            "fileNumber": [""] * len(rows)}


RECENT = page(("8-K", "2026-11-05", "2026-11-03", "2.02,9.01"), ("8-K", "2026-10-02", "2026-09-30", "4.01,5.02,9.01"),
              ("8-K/A", "2026-09-01", "2026-08-28", "4.02"), ("8-K", "2026-08-01", "", "9.01"), ("4", "2026-07-01", "", ""),
              ("NT 10-K", "2026-03-02", "2025-12-31", ""), ("10-K/A", "2026-02-02", "2025-12-31", ""),
              ("UPLOAD", "2026-01-15", "", ""), ("CORRESP", "2026-01-10", "", ""), ("8-K", "2026-01-05", "2026-01-05", "6.99"))


@pytest.fixture
def sec_list(monkeypatch, tmp_path):
    """SEC client that answers from ``responses`` (url: JSON) and caches in a folder of the test."""
    responses = {sec.TICKERS_URL: {"0": {"cik_str": 42, "ticker": "TST", "title": "Test"}},
                 sec.SUBMISSIONS_URL.format(cik=CIK): {"filings": {"recent": RECENT, "files": []}}}

    def fetch(url):
        if url not in responses:
            raise OSError("not found")
        return responses[url]

    monkeypatch.setattr(sec, "_fetch_json", fetch)
    monkeypatch.setattr(sec.config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(sec.config, "OFFLINE_MODE", False)
    monkeypatch.setenv(sec.USER_AGENT_ENV, "Test test@example.com")
    return responses


def test_events_in_plain_words_newest_first(sec_list):
    events = ev.get_events("TST", today=TODAY)
    assert events["filed"].is_monotonic_decreasing
    assert events["event"].tolist() == [
        "Published results", "Changed the auditor", "Change of directors or managers, or of their pay",
        "Earlier financial statements can no longer be relied on (added to an earlier report)", "Annual report is late",
        "Corrected or completed annual report", "Letter from SEC staff to the company", "Letter from the company to SEC staff",
        "Other report, item 6.99"]
    assert events.attrs == {"since": "2016-12-27", "complete": True, "foreign": False}


def test_date_is_the_day_of_the_event_and_the_link_leads_to_the_filing(sec_list):
    first = ev.get_events("TST", today=TODAY).iloc[0]
    assert (f"{first['date']:%Y-%m-%d}", f"{first['filed']:%Y-%m-%d}") == ("2026-11-03", "2026-11-05")
    assert first["url"] == "https://www.sec.gov/Archives/edgar/data/42/000000004226000000/0000000042-26-000000-index.htm"


@pytest.mark.parametrize("code", ["4.01", "4.02"])
@pytest.mark.parametrize("form", ev.FORMS_8K)
def test_auditor_and_unreliable_statements_are_always_serious(code, form):
    filing = {"form": form, "filed": "2026-01-01", "report_date": "", "accession": "1-26-1", "items": f"9.01, {code}"}
    (event,) = ev.events_of(filing, CIK)
    assert event["weight"] == ev.SERIOUS and event["date"] == "2026-01-01"


def test_ambiguous_items_are_not_serious_and_say_why():
    """Walmart filed item 3.01 for its move to Nasdaq, Visa item 2.04 for bonds it redeemed itself."""
    for code in ("2.04", "3.01"):
        assert ev.ITEMS[code][1] == ev.WATCH and ev.ITEM_NOTES[code]


def test_an_item_named_twice_is_one_event():
    filing = {"form": "8-K", "filed": "2026-01-01", "report_date": "", "accession": "1-26-1", "items": "8.01,8.01"}
    assert len(ev.events_of(filing, CIK)) == 1


def bank(sec_list, pages):
    """A registrant whose list continues on older pages, one per year back from 2025."""
    files = []
    for i in range(pages):
        name, year = f"CIK{CIK}-submissions-{i + 1:03d}.json", 2025 - i
        files.append({"name": name, "filingFrom": f"{year}-01-01", "filingTo": f"{year}-12-31"})
        sec_list[sec.OLDER_FILINGS_URL.format(name=name)] = page(("8-K", f"{year}-06-01", f"{year}-06-01", "4.01"))
    sec_list[sec.SUBMISSIONS_URL.format(cik=CIK)] = {"filings": {"recent": RECENT, "files": files}}
    return files


def test_older_pages_are_read(sec_list):
    bank(sec_list, 12)
    events = ev.get_events("TST", today=TODAY)
    assert (events["filed"].dt.year < 2026).sum() == 9  # 2025 to 2017, the first of June 2016 is out
    assert events.attrs["complete"]


def test_the_list_says_from_which_day_it_is_complete(sec_list, monkeypatch):
    bank(sec_list, 12)
    monkeypatch.setattr(ev, "MAX_PAGES", 3)
    events = ev.get_events("TST", today=TODAY)
    assert events.attrs == {"since": "2022-12-31", "complete": False, "foreign": False}
    assert events["filed"].min().year == 2023


def test_a_page_that_fails_shortens_the_list(sec_list):
    files = bank(sec_list, 5)
    del sec_list[sec.OLDER_FILINGS_URL.format(name=files[1]["name"])]
    events = ev.get_events("TST", today=TODAY)
    assert events.attrs == {"since": "2024-12-31", "complete": False, "foreign": False}
    assert events["filed"].min().year == 2025  # older pages did load, but a gap before them would hide events


@pytest.mark.parametrize("ticker", ["TST", "NOPE", ""])
def test_no_list_is_not_the_same_as_no_events(sec_list, ticker):
    del sec_list[sec.SUBMISSIONS_URL.format(cik=CIK)]
    events = ev.get_events(ticker, today=TODAY)
    assert events.empty and list(events.columns) == ev.COLUMNS and events.attrs["since"] is None


def test_a_foreign_company_is_marked_and_does_not_look_quiet(sec_list):
    """TSMC files 20-F and 6-K: an empty list there does not mean that the auditor stayed."""
    sec_list[sec.SUBMISSIONS_URL.format(cik=CIK)] = {"filings": {"recent": page(("6-K", "2026-11-10", "2026-11-10", ""),
                                                                              ("20-F", "2026-04-16", "2025-12-31", "")), "files": []}}
    events = ev.get_events("TST", today=TODAY)
    assert events.empty and events.attrs["foreign"] and events.attrs["complete"]


def test_the_company_before_a_new_holding_is_included(sec_list, monkeypatch):
    monkeypatch.setattr(sec, "PREDECESSOR_CIKS", {42: 7})
    sec_list[sec.SUBMISSIONS_URL.format(cik="0000000007")] = {"filings": {"recent": page(
        ("8-K", "2020-05-01", "2020-05-01", "2.06")), "files": []}}
    last = ev.get_events("TST", today=TODAY).iloc[-1]
    assert last["event"] == "Important write-down" and "/data/7/" in last["url"]


def test_names_are_facts_without_advice():
    names = [name for name, _ in ev.ITEMS.values()] + [name for name, _, _ in ev.FORMS.values()]
    assert not any(word in name.lower() for name in names for word in ("buy", "sell ", "avoid", "danger"))
    assert {w for _, w in ev.ITEMS.values()} | {f[1] for f in ev.FORMS.values()} == {ev.SERIOUS, ev.WATCH, ev.NORMAL}
