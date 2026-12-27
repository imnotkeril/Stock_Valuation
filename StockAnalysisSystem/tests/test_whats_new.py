"""What is new on Home and the calendar of reports (SPEC AC75.1, AC75.2), offline."""

from datetime import datetime

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src import navigation as nav
from StockAnalysisSystem.src.models import thesis
from StockAnalysisSystem.src.utils import holdings_13f, journal, sec_edgar, user_store, watchlist, whats_new
from StockAnalysisSystem.src.utils.whats_new import Line
from StockAnalysisSystem.tests.app_driver import MAIN
from StockAnalysisSystem.tests.offline import OfflineDataLoader
from StockAnalysisSystem.tests.test_journal_page import GROWTH, MARGIN, _add
from StockAnalysisSystem.tests.test_thesis import figures

TODAY = pd.Timestamp("2026-12-28")


def _state(**parts):
    return {"checked": "2026-12-20T09:00:00", "report": {"end": "2026-06-30", "form": "10-Q", "filed": "2026-07-30", "label": "Quarter to Jun 30, 2026"},
            "release": "2026-07-22", "flags": {"net_debt": "clear", "dilution": "watch", "inventory": "no data"},
            "documents": [["2026-08-01", "5.05", "Changed or waived the code of ethics", "watch"]],
            "value": {"fair": 100.0, "method": "1"}, "next_report": "2027-01-20",
            "targets": {"on": "2026-12-20T09:00:00", "median": 120.0, "statements": [["2026-12-18", "Citigroup", 0.1]]},
            "investors": {"read": {"Berkshire": "2026-06-30", "Baupost": "2026-06-30"}, "held": {"Berkshire": True}}, **parts}


def _compare(**changes):
    return [(line.kind, line.text) for line in whats_new.compare("AAPL", _state(), _state(**changes), TODAY)]


# ---------------------------------------------------------------------------
# Comparing
# ---------------------------------------------------------------------------
def test_the_first_look_and_an_equal_state_bring_no_news():
    assert whats_new.compare("AAPL", {}, _state(), TODAY) == [] and _compare() == []


def test_new_report_and_release():
    report = {"end": "2026-09-30", "form": "10-Q", "filed": "2026-10-30", "label": "Quarter to Sep 30, 2026"}
    assert _compare(report=report, release="2026-10-22") == [("report", "New report 10-Q: quarter to Sep 30, 2026, filed on Oct 30, 2026")]
    [(kind, text)] = _compare(release="2026-10-22")
    assert kind == "report" and "not filed yet" in text


def test_new_flags_only_when_both_states_are_known():
    found = _compare(flags={"net_debt": "serious", "dilution": "clear", "inventory": "serious"})
    assert found == [("serious flag", "Net debt / EBITDA: clear before, now serious")]
    assert [kind for kind, _ in _compare(flags={"net_debt": "watch"})] == ["flag"]


def test_new_documents():
    rows = _state()["documents"]
    found = _compare(documents=[["2026-12-22", "4.01", "Changed the auditor", "serious"], ["2026-10-01", "UPLOAD", "Letter", "watch"], *rows,
                                ["2026-01-05", "UPLOAD", "Old letter", "watch"]])
    assert found == [("serious document", "Changed the auditor, filed on Dec 22, 2026"), ("document", "Letter, filed on Oct 01, 2026")]


def test_value_counts_from_five_percent():
    assert _compare(value={"fair": 104.9, "method": "1"}) == []
    [(kind, text)] = _compare(value={"fair": 90.0, "method": "2"})
    assert kind == "value" and "from $100.00 to $90.00 (-10.0%), with a new method" in text


def test_small_steps_of_the_value_add_up():
    first = _state(value={"fair": 104.0, "method": "1"})
    kept = whats_new.merge(_state(), first, whats_new.compare("AAPL", _state(), first, TODAY))
    assert kept["value"]["fair"] == 100.0
    second = _state(value={"fair": 106.0, "method": "1"})
    told = whats_new.compare("AAPL", kept, second, TODAY)
    assert [line.kind for line in told] == ["value"] and whats_new.merge(kept, second, told)["value"]["fair"] == 106.0


def test_targets_moved_by_brokers():
    statements = [["2026-12-27", "UBS", 0.05], ["2026-12-26", "Barclays", -0.1], ["2026-12-26", "Stifel", None],
                  ["2026-11-01", "Late", 0.2], ["2026-12-18", "Citigroup", 0.1]]
    [(kind, text)] = _compare(targets={"on": "", "median": 125.0, "statements": statements})
    assert kind == "targets" and text == "Price target raised by 1 and cut by 1; the middle target is $125.00, before $120.00"


def test_investor_in_and_out():
    now = {"read": {"Berkshire": "2026-09-30", "Baupost": "2026-09-30", "New on the list": "2026-09-30"},
           "held": {"Baupost": True, "New on the list": True}}
    texts = [text for _, text in _compare(investors=now)]
    assert len(texts) == 2 and texts[0].startswith("Baupost reports shares") and texts[1].startswith("Berkshire no longer reports")
    assert _compare(investors={"read": {"Baupost": "2026-09-30"}, "held": {}}) == []  # Berkshire could not be read


def test_unread_parts_are_no_news_and_are_kept():
    gap = {**dict.fromkeys(_state()), "checked": "2026-12-28T09:00:00"}
    assert whats_new.compare("AAPL", _state(), gap, TODAY) == []
    assert whats_new.merge(_state(), gap, []) == {**_state(), "checked": "2026-12-28T09:00:00"}


def test_broken_condition_of_an_idea():
    idea = journal.get(_add())
    assert [line for line in whats_new.compare("AAPL", _state(), _state(), TODAY)] == []  # its first states are no news
    fallen = figures(until="2025-09-30", change=lambda concept, year, quarter, value: value * 0.5 if concept == "Revenues" and year == 2025
                     and quarter == 2 else value)
    old = _state(checked="2020-01-01T00:00:00")
    journal.update(idea.id, fallen)
    found = whats_new.compare("AAPL", old, _state(), TODAY)
    assert [line.kind for line in found][:1] == ["disproved"] and "prove you wrong" in found[0].text
    assert found[0].place == ("Journal", None)
    later = _state(checked=datetime.now().isoformat())
    assert whats_new.compare("AAPL", later, _state(), TODAY) == []  # told already


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------
def test_lines_are_ordered_and_marked_as_read():
    whats_new._save({"AAPL": _state()}, [Line("AAPL", "targets", "a", "2026-12-28"), Line("AAPL", "report", "b", "2026-12-20"),
                                         Line("AAPL", "report", "c", "2026-12-27"), Line("AAPL", "broken", "d", "2026-12-01"),
                                         Line("AAPL", "value", "old", "2026-01-01"), Line("KO", "broken", "not followed", "2026-12-28")])
    now = datetime(2026, 12, 28)
    assert [line.text for line in whats_new.lines(["AAPL"], now)] == ["d", "c", "b", "a"]
    whats_new.mark_read()
    assert whats_new.lines(["AAPL", "KO"], now) == [] and whats_new.checked(["AAPL"])["AAPL"] == datetime(2026, 12, 20, 9)


def test_every_kind_leads_to_a_place():
    for _, (section, tab) in whats_new.KINDS.values():
        assert section in nav.COMPANY_SECTIONS and (tab is None or section in nav.TAB_KEYS)


def test_a_damaged_file_is_ignored():
    user_store.save(whats_new.FILE, {"companies": [1], "lines": [{"symbol": "A"}, 3 and {"x": 1}]})
    assert whats_new.lines(["A"]) == [] and whats_new.due(["A"]) == ["A"]


def test_due_after_a_day():
    whats_new._save({"A": {"checked": "2026-12-27T10:00:00"}, "B": {"checked": "2026-12-28T08:00:00"}}, [])
    assert whats_new.due(["A", "B", "C"], datetime(2026, 12, 28, 11)) == ["A", "C"]


def test_followed_companies():
    watchlist.add("KO", "Coca-Cola")
    _add("AAPL")
    closed = journal.get(_add("XOM"))
    journal.close(closed.id, journal.OUTCOMES[0])
    assert whats_new.followed() == {"KO": "Coca-Cola", "AAPL": "AAPL Inc."}


def test_calendar_of_four_weeks():
    whats_new._save({"A": {"next_report": "2027-01-25"}, "B": {"next_report": "2026-12-28"}, "C": {"next_report": "2027-01-26"},
                     "D": {"next_report": "2026-12-01"}, "E": {"next_report": None}}, [])
    table, unknown = whats_new.calendar({s: s for s in "ABCDEF"}, TODAY)  # F was never checked
    assert table["symbol"].tolist() == ["B", "A"] and table["days"].tolist() == [0, 28] and unknown == ["D", "E"]


# ---------------------------------------------------------------------------
# Refresh
# ---------------------------------------------------------------------------
def test_refresh_stores_every_company_as_it_goes(monkeypatch):
    said = []
    outcome = whats_new.refresh({"AAPL": "Apple"}, ["AAPL", "NOPE"], OfflineDataLoader(), lambda share, text: said.append((share, text)))
    assert outcome.failed == ["NOPE"] and outcome.new == 0 and not outcome.stopped
    assert said[0][1] == "AAPL (1 of 2)" and all(0 <= share <= 1 for share, _ in said)
    assert whats_new.due(["AAPL", "NOPE"]) == ["NOPE"]
    assert user_store.load(whats_new.FILE)["companies"]["AAPL"]["value"]["fair"] > 0


def test_refresh_stops_when_a_provider_refuses(monkeypatch):
    calls = []
    monkeypatch.setattr(whats_new, "read_state", lambda symbol, *_: calls.append(symbol) or {"checked": "2026-12-28T00:00:00"})
    outcome = whats_new.refresh({}, list("ABCDEF"), OfflineDataLoader())
    assert calls == list("ABC") and "Yahoo" in outcome.stopped and outcome.failed == list("ABCDEF")
    monkeypatch.setattr(sec_edgar, "refused", lambda: True)
    assert "SEC" in whats_new.refresh({}, ["A"], OfflineDataLoader()).stopped and calls == list("ABC")


def test_investors_are_read_once_for_all(monkeypatch):
    monkeypatch.setattr(sec_edgar, "is_configured", lambda: True)
    monkeypatch.setattr(whats_new, "read_state", lambda symbol, *_: _state(investors=None))
    managers = [holdings_13f.default_managers()[0]]
    monkeypatch.setattr(holdings_13f, "load_managers", lambda: managers)
    calls = []
    monkeypatch.setattr(holdings_13f, "load_quarters", lambda *_: calls.append(1) or [{"quarters": {"2026-09-30": []}, "unread": []}])
    monkeypatch.setattr(holdings_13f, "company_positions", lambda *_: [])
    held = {"read": {managers[0].firm: "2026-06-30"}, "held": {managers[0].firm: True}}
    whats_new._save({"A": _state(investors=held), "B": _state(investors=held)}, [])
    outcome = whats_new.refresh({"A": "A", "B": "B"}, ["A", "B"], OfflineDataLoader())
    assert outcome.new == 2 and len(calls) == 1
    assert whats_new.refresh({"A": "A"}, ["A"], OfflineDataLoader()).new == 0


# ---------------------------------------------------------------------------
# Home
# ---------------------------------------------------------------------------
@pytest.fixture
def home():
    at = AppTest.from_file(MAIN, default_timeout=180)
    return at


def _clean(at):
    assert not at.exception and not at.error and not at.warning, [e.value for e in [*at.exception, *at.error, *at.warning]]


def test_home_reads_the_companies_on_opening(home):
    watchlist.add("AAPL", "Apple Inc.")
    home.run()
    _clean(home)
    texts = [e.value for e in [*home.markdown, *home.caption]]
    assert any(t == "Nothing new." for t in texts) and any("Last check" in t for t in texts)
    assert whats_new.due(["AAPL"]) == []


def test_a_line_opens_its_section(home):
    watchlist.add("AAPL", "Apple Inc.")
    today = datetime.now()
    whats_new._save({"AAPL": {"checked": today.isoformat(), "next_report": f"{today:%Y-%m-%d}"}},
                    [Line("AAPL", "value", "Our value went from $100 to $120", f"{today:%Y-%m-%d}")] * 1)
    _add(conditions=(GROWTH, MARGIN))
    home.run()
    _clean(home)
    assert any("1 " + thesis.WEAKENING in m.value for m in home.markdown)
    assert "AAPL" in home.dataframe[0].value["Company"].tolist()
    home.button(key="home_news_0").click().run()
    _clean(home)
    assert home.session_state[nav.NAV_KEY] == nav.COMPANY_ANALYSIS and home.session_state["ca_tabs_valuation"] == "History"


def test_mark_as_read_and_check_now(home, monkeypatch):
    watchlist.add("AAPL", "Apple Inc.")
    now = datetime.now()
    whats_new._save({"AAPL": {"checked": now.isoformat()}}, [Line("AAPL", "report", "New", f"{now:%Y-%m-%d}")])
    home.run()
    home.button(key="home_news_read").click().run()
    assert whats_new.lines(["AAPL"]) == [] and not any(b.key == "home_news_read" for b in home.button)
    asked = []
    monkeypatch.setattr(whats_new, "refresh", lambda names, symbols, *_, fresh, **__: asked.append((symbols, fresh)) or whats_new.Outcome(0, ["AAPL"]))
    home.button(key="home_news_check").click().run()
    _clean(home)
    assert asked == [(["AAPL"], True)] and any("Not reached: AAPL" in c.value for c in home.caption)


def test_a_failed_company_is_not_asked_again_on_every_click(home, monkeypatch):
    watchlist.add("NOPE", "No data")
    calls = []
    monkeypatch.setattr(whats_new, "refresh", lambda names, symbols, *_, **__: calls.append(symbols) or whats_new.Outcome(0, list(symbols)))
    home.run()
    home.run()
    assert calls == [["NOPE"]]
