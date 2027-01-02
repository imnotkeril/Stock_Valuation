"""Date of the shareholder meeting from the proxy statement (SPEC AC27.4), offline."""

import pandas as pd
import pytest

from StockAnalysisSystem.src.pages.company_analysis import events_panel as panel
from StockAnalysisSystem.src.utils import events, sec_edgar
from StockAnalysisSystem.src.utils import shareholder_meeting as sm
from StockAnalysisSystem.src.utils.shareholder_meeting import Meeting
from StockAnalysisSystem.tests.app_driver import open_company

PAGE = """<html><body><div style="display:none"><ix:header>to be held on March 1, 2026</ix:header></div>
<p>The Annual Meeting of Example, Inc. will be held by live webcast, on Thursday, January 21, 2027, at 2:00 p.m. Pacific time.</p>
<p>Important Notice Regarding the Availability of Proxy Materials for the Shareholder Meeting</p><p>TO BE HELD</p><p>JANUARY 21, 2027</p>
<p>Shares held by the directors as of January 15, 2027, awards held on January 15, 2027, and units held at January 15, 2027.</p>
<p>The 2028 meeting is expected to be held on January 20, 2028.</p></body></html>"""


def test_only_a_day_on_which_the_meeting_is_held_counts():
    held = sm.parse_meeting(PAGE)
    assert held == ["2027-01-21", "2027-01-21", "2028-01-20"]  # not the day of the shares, not the hidden header
    assert sm.choose(held, "2026-12-09", "2026-08-30") == pd.Timestamp("2027-01-21")  # the list gives the end of the fiscal year


@pytest.mark.parametrize("held, listed, day", [
    (["2027-01-21", "2027-01-22"], "2027-01-22", "2027-01-22"),  # the list decides between two days of the text
    (["2027-01-21", "2027-01-22"], "", None),
    ([], "2027-01-21", None),  # the list alone is not enough
    (["2026-01-20", "2028-01-20"], "", None)])
def test_an_unclear_day_is_no_day(held, listed, day):
    found = sm.choose(held, "2026-12-09", listed)
    assert found == (pd.Timestamp(day) if day else None)


def test_the_newest_statement_with_a_day_is_taken(monkeypatch):
    rows = [{"filed": filed, "report_date": "", "url": f"https://www.sec.gov/Archives/edgar/data/1/{i:018d}/x.htm"}
            for i, filed in enumerate(("2026-12-09", "2025-12-04"))]
    monkeypatch.setattr(sm.proxy_pay, "statements", lambda ticker: rows)
    monkeypatch.setattr(sec_edgar, "parsed_document", lambda name, url, parser: None if url == rows[0]["url"] else ["2026-01-15"])
    assert sm.get_meeting("ABC") == Meeting(pd.Timestamp("2026-01-15"), "2025-12-04", rows[1]["url"])
    monkeypatch.setattr(sm.proxy_pay, "statements", lambda ticker: [])
    assert sm.get_meeting("ABC") is None


def test_the_list_of_dates_says_where_the_meeting_comes_from():
    today = pd.Timestamp.now().normalize()
    others = [{"event": "Earnings report", "date": today + pd.Timedelta(days=30), "days": 30}]
    coming, text = panel.with_meeting(others, Meeting(today + pd.Timedelta(days=9), "2026-12-09", "u"))
    assert [(e["event"], e["days"]) for e in coming] == [("Shareholder meeting", 9), ("Earnings report", 30)] and "filed with SEC on Dec 09, 2026" in text
    assert Meeting(today, "2026-12-09", "u").event()["days"] == 0
    past, text = panel.with_meeting(others, Meeting(today - pd.Timedelta(days=1), "2025-12-09", "u"))
    assert past == others and "has not announced the next one yet" in text
    assert panel.with_meeting(others, None) == (others, "Shareholder meeting: No data.")


def test_tab(monkeypatch):
    today = pd.Timestamp.now().normalize()
    monkeypatch.setattr(events, "upcoming_events", lambda *_: [])
    monkeypatch.setattr(sec_edgar, "is_configured", lambda: True)
    monkeypatch.setattr(panel, "get_meeting", lambda ticker: Meeting(today + pd.Timedelta(days=5), "2026-12-09", "https://sec.test/m"))
    at = open_company("AAPL", "Reports and News", "Earnings and Dates")
    assert not at.exception and not at.warning
    assert [(m.value, m.delta) for m in at.metric if m.label == "Shareholder meeting"] == [(f"{today + pd.Timedelta(days=5):%b %d, %Y}", "in 5 days")]
    assert any("[Document](https://sec.test/m)" in c.value for c in at.caption)


def test_tab_without_sec():
    at = open_company("AAPL", "Reports and News", "Earnings and Dates")
    assert any("Shareholder meeting: No data." in c.value for c in at.caption) and not at.exception
