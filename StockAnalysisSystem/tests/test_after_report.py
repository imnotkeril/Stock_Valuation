"""Page after each report and the event feed (SPEC AC59.1, AC59.2), offline."""

import pandas as pd
import pytest

from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.models import report_review as review
from StockAnalysisSystem.src.models.report_review import Line, Moment
from StockAnalysisSystem.src.models.trailing import Report
from StockAnalysisSystem.src.pages.company_analysis import after_report_panel as panel
from StockAnalysisSystem.src.pages.company_analysis import journal_panel, news
from StockAnalysisSystem.src.utils import events, guidance, history_store, journal, sec_edgar, sec_events
from StockAnalysisSystem.tests.app_driver import open_company
from StockAnalysisSystem.tests.test_journal_page import GROWTH, _clean, _texts
from StockAnalysisSystem.tests.test_red_flags import B
from StockAnalysisSystem.tests.test_thesis import figures

T = pd.Timestamp


def _reactions(*rows):
    """``(date, move)`` newest first."""
    return pd.DataFrame([{"date": T(day), "timing": "After close", "estimate": 1.0, "reported": 1.1, "surprise": 10.0, "move": move,
                          "sector_move": 0.0, "excess": move, "drift": move / 2} for day, move in rows], columns=events.COLUMNS)


def _release(day, exhibits=None):
    return {"filed": day, "url": f"https://sec.example/{day}", "exhibits": exhibits}


def _report(end="2025-09-30", filed="2025-10-30", form="10-Q"):
    return Report(T(end), filed, form, "https://sec.example/report")


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------
def test_release_and_earnings_date_of_a_report():
    releases = [_release("2026-01-28"), _release("2025-10-22"), _release("2025-10-02"), _release("2025-07-23")]
    dates = _reactions(("2026-01-28", 0.1), ("2025-10-22", 0.02), ("2025-07-23", 0.0))
    found = review.match(_report(), releases, dates)
    assert found.release["filed"] == "2025-10-22" and found.published == T("2025-10-22") and found.reaction["move"] == 0.02
    # without an earnings date the last release before the filing counts, without both the filing
    alone = review.match(_report(), releases, _reactions())
    assert (alone.release["filed"], alone.reaction, alone.published) == ("2025-10-22", None, T("2025-10-22"))
    assert review.match(_report(), [], _reactions()).published == T("2025-10-30")
    # neighbours are never taken: neither the release before nor the date after
    only = review.match(_report(), [releases[0], releases[3]], _reactions(("2026-01-28", 0.1), ("2025-07-23", 0.0)))
    assert only.release is None and only.reaction is None


def test_earnings_date_far_from_the_release_is_not_joined():
    found = review.match(_report(), [_release("2025-10-28")], _reactions(("2025-10-10", 0.1)))
    assert found.release["filed"] == "2025-10-28" and found.reaction is None


def test_annual_statements_without_a_filing_have_no_release():
    assert review.match(Report(T("2025-12-31"), "", "Annual statements"), [], _reactions()).published is None


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
def test_quarter_against_the_same_quarter():
    found = figures(until="2025-09-30")
    lines = {line.name: line for line in review.results(found, found.reports(1)[0])["quarter"]}
    assert lines["Revenue"].now == pytest.approx(10 * B * 1.1 ** 5) and lines["Revenue"].change == pytest.approx(0.10)
    assert lines["Operating margin"].now == pytest.approx(0.3) and lines["Operating margin"].change == pytest.approx(0)
    assert not review.results(found, found.reports(1)[0])["year"]


def test_last_quarter_is_the_year_less_nine_months():
    def change(concept, year, quarter, value):
        return value * 2 if (concept, year, quarter) == ("Revenues", 2025, 3) else value

    found = figures(until="2025-12-31", change=change)
    result = review.results(found, found.reports(1)[0])
    quarter, year = ({line.name: line for line in result[key]} for key in ("quarter", "year"))
    assert quarter["Revenue"].change == pytest.approx(1.2) and year["Revenue"].change == pytest.approx(0.375)
    assert quarter["Net margin"].change == pytest.approx(0.1 - 0.2)


def test_change_of_a_line():
    assert Line("Net income", 5, -1).change is None and Line("Net income", 5, None).change is None
    table = panel.results_table([Line("Net income", 5e9, -1e9), Line("Revenue", 5e9, None), Line("Net margin", 0.2, 0.25, True)])
    assert table["Change"].tolist() == ["from a loss", "No data", "-5.0 points"]


def test_operating_profit_is_left_out_for_financial_companies():
    found = figures(sector="Financials", industry="Banks - Diversified")
    assert [line.name for line in review.results(found, found.reports(1)[0])["quarter"]] == ["Revenue", "Net income", "Net margin"]


# ---------------------------------------------------------------------------
# Deviations
# ---------------------------------------------------------------------------
def test_the_unusual_change_comes_first():
    def change(concept, year, quarter, value):
        if concept == "GrossProfit" and (year, quarter) == (2025, 2):
            return value * 0.6
        return value * (1 + 0.01 * (quarter % 2)) if concept == "OperatingIncomeLoss" else value

    found = figures(until="2025-09-30", start=2018, change=change)
    result = review.deviations(found, found.reports(1)[0])
    assert result[0].metric.key == "gross_margin" and result[0].change < 0 and result[0].times > 5
    assert len(result) <= review.LARGEST and all(d.count >= review.MIN_CHANGES for d in result)
    assert result[0].show_change().endswith("points")


def test_a_short_history_has_no_norm():
    found = figures(until="2025-09-30", start=2025)
    assert review.deviations(found, found.reports(1)[0]) == []


def test_an_older_report_knows_nothing_of_the_later_ones():
    def change(concept, year, quarter, value):
        return value * 3 if concept == "GrossProfit" and (year, quarter) == (2025, 2) else value

    late, early = figures(until="2025-09-30", start=2018, change=change), figures(until="2025-06-30", start=2018)
    assert review.deviations(late, late.reports(2)[1]) == review.deviations(early, early.reports(1)[0])


# ---------------------------------------------------------------------------
# Promises
# ---------------------------------------------------------------------------
def test_promises_due_and_new(monkeypatch):
    quarter = {"value": guidance.Period(3, 2025)}
    monkeypatch.setattr(guidance, "reported_quarter", lambda exhibits: quarter["value"])
    monkeypatch.setattr(guidance, "outlook_quotes", lambda exhibits: ["We expect revenue of $11 billion."])
    rows = [{"filed": "2025-07-23", "period": "Q3 2025"}, {"filed": "2025-01-23", "period": "Year 2025"},
            {"filed": "2025-10-22", "period": "Q4 2025"}, {"filed": "2025-10-22", "period": "Q3 2025"}]
    release = _release("2025-10-22", [["text"]])
    found = review.promises(release, rows)
    assert found.due == rows[:1] and found.quotes and found.period == "Q3 2025"
    quarter["value"] = guidance.Period(4, 2025)  # the last quarter also ends the year
    assert review.promises(_release("2026-01-28", [["text"]]), rows).due == rows[1:3]
    quarter["value"] = None
    assert review.promises(release, rows).due == []


# ---------------------------------------------------------------------------
# Flags
# ---------------------------------------------------------------------------
def test_flags_that_came_and_went():
    def change(concept, year, quarter, value):
        return value * 0.2 if concept == "GrossProfit" and (year, quarter) == (2025, 1) else value

    found = figures(until="2026-06-30", change=change)
    by_end = {f"{r.end:%Y-%m}": r for r in found.reports(8)}
    came = review.flag_changes(found, by_end["2025-06"], by_end["2025-03"])
    assert [c.key for c, *_ in came.came] == ["gross_margin"] and not came.went
    went = review.flag_changes(found, by_end["2026-06"], by_end["2026-03"])
    assert [c.key for c, *_ in went.went] == ["gross_margin"] and not went.came
    assert "receivables" in [c.key for c in came.unknown]  # the company tags none
    assert review.flag_changes(found, by_end["2025-06"], None) is None


def test_documents_between_two_reports():
    table = pd.DataFrame({"filed": pd.to_datetime(["2025-11-05", "2025-10-01", "2025-09-01", "2025-07-30"]),
                          "weight": ["serious", "watch", "normal", "serious"]})
    table.attrs["since"] = "2024-01-01"
    earlier = _report("2025-06-30", "2025-07-30")
    assert review.filed_between(table, _report(), earlier)["weight"].tolist() == ["watch"]
    table.attrs["since"] = "2025-09-15"  # the list starts too late
    assert review.filed_between(table, _report(), earlier) is None
    assert review.filed_between(table, _report(), None) is None


# ---------------------------------------------------------------------------
# Value
# ---------------------------------------------------------------------------
def _history(*rows, **changes):
    """``(day, value)``; ``changes`` hold for the last row."""
    table = pd.DataFrame([{"price": 100.0, "fair_value": value, "model": "DCF", "risk_free_rate": 0.04, "method_version": "2.0"}
                          for _, value in rows], index=pd.to_datetime([day for day, _ in rows]))
    for column, value in changes.items():
        table.iloc[-1, table.columns.get_loc(column)] = value
    return table


def test_value_before_and_after_a_report():
    days = _history(("2025-07-01", 50.0), ("2025-10-20", 100.0), ("2025-10-23", 101.0), ("2025-10-30", 110.0), ("2025-12-01", 130.0))
    move = review.value_move(days, T("2025-10-22"), T("2025-07-23"), None)
    assert move.change == pytest.approx(0.10) and move.settled and move.reasons() == []
    early = review.value_move(days.iloc[:3], T("2025-10-22"), T("2025-07-23"), None)
    assert early.after["fair_value"] == 101.0 and not early.settled


def test_value_of_another_report_is_never_taken():
    days = _history(("2025-07-01", 50.0), ("2026-02-10", 130.0))
    move = review.value_move(days, T("2025-10-22"), T("2025-07-23"), T("2026-01-28"))
    assert move.before is None and move.after is None and move.change is None
    assert review.value_move(days.iloc[:0], T("2025-10-22"), None, None).change is None
    assert review.value_move(days, None, None, None).before is None


def test_other_reasons_of_a_move_are_named():
    days = _history(("2025-10-20", 100.0), ("2025-11-03", 110.0), risk_free_rate=0.045, method_version="2.1", model="FCFE")
    reasons = review.value_move(days, T("2025-10-22"), None, None).reasons()
    assert len(reasons) == 3 and "2.0 to 2.1" in reasons[0] and "up from 4.00% to 4.50%, which lowers" in reasons[2]


# ---------------------------------------------------------------------------
# Brokers and price
# ---------------------------------------------------------------------------
def test_brokers_within_two_weeks():
    history = pd.DataFrame({"date": pd.to_datetime(["2025-11-06", "2025-11-05", "2025-10-22", "2025-10-21"]), "firm": list("abcd")})
    assert review.broker_moves(history, T("2025-10-22"))["firm"].tolist() == ["b", "c"]
    assert review.broker_moves(history, None).empty


def test_usual_reaction_looks_only_back():
    dates = _reactions(("2026-01-28", 0.5), ("2025-10-22", 0.4), ("2025-07-23", -0.03), ("2025-04-23", 0.01), ("2025-01-29", 0.02),
                       ("2024-10-23", -0.04))
    usual = review.usual_reaction(dates, T("2025-10-22"))
    assert usual["reports"] == 4 and usual["move"] == pytest.approx(0.025) and usual["drift"] == pytest.approx(0.0125)
    assert review.usual_reaction(dates, T("2025-07-23")) is None


# ---------------------------------------------------------------------------
# Screen
# ---------------------------------------------------------------------------
@pytest.fixture
def reported(monkeypatch):
    """A company with SEC reports, releases and a list of filings."""
    monkeypatch.setattr(journal_panel, "load_figures", lambda *_: figures(until="2025-09-30", start=2018))
    monkeypatch.setattr(sec_edgar, "is_configured", lambda: True)
    monkeypatch.setattr(guidance, "list_releases", lambda *_: [_release("2025-10-22")])
    monkeypatch.setattr(guidance, "load_releases", lambda *_: [_release("2025-10-22", [["Third Quarter 2025 Results", "Thank you."]])])
    monkeypatch.setattr(guidance, "company_facts", lambda *_: {})
    table = pd.DataFrame([{"date": T(day), "filed": T(day), "form": "8-K", "code": code, "event": event, "weight": weight, "note": "",
                           "url": "https://sec.example/event"} for day, code, event, weight in
                          (("2025-10-05", "4.01", "Changed the auditor", "serious"), ("2025-10-04", "8.01", "Other news", "normal"))])
    table.attrs.update(since="2022-01-01", complete=True, foreign=False)
    monkeypatch.setattr(sec_events, "get_events", lambda *_, **__: table)


def test_every_part_is_shown(reported):
    journal.add("AAPL", "Apple Inc.", "Grows", [GROWTH], figures(until="2025-06-30", start=2018), 100.0, 120.0)
    at = open_company("AAPL", "Reports and News", "After the Report")
    _clean(at)
    texts = _texts(at)
    assert at.selectbox(key="ov_after_report_AAPL").options[0] == "Quarter to Sep 30, 2025"
    assert len(at.selectbox(key="ov_after_report_AAPL").options) == review.SHOWN
    titles = [t for t in texts if t.startswith("#####")]
    assert len(titles) == 9
    assert any("Changed the auditor" in t for t in texts) and any("No earlier range" in t for t in texts)
    assert any("stored no value" in t for t in texts) and any("Only the annual report" in t for t in texts)
    at.selectbox(key="ov_after_report_AAPL").select("Year to Dec 31, 2024").run()
    _clean(at)
    assert at.button(key="ov_after_read_risks") and any("no results release" in t for t in _texts(at))


def test_without_filings_every_part_says_why():
    at = open_company("MSFT", "Reports and News", "After the Report")
    _clean(at)
    texts = "\n".join(_texts(at))
    assert "annual statements of Yahoo Finance" in texts
    for reason in ("a norm needs the quarterly reports", "no results release", "the list of documents filed between", "stored no value"):
        assert reason in texts, reason


def test_page_after_a_report_leaves_store_and_value_alone(reported):
    open_company("AAPL", "Reports and News", "After the Report")
    assert journal.ideas() == [] and len(history_store.history("AAPL")) <= 1


def test_event_feed_filter(reported):
    at = open_company("AAPL", "Reports and News", "Events")
    at.button(key="ov_edgar_events_AAPL").click().run()
    _clean(at)
    feed = next(t for t in _texts(at) if "Changed the auditor" in t)
    assert "Other news" in feed and "red-badge[serious]" in feed
    at.session_state["ov_feed_weight"] = "Serious"
    at.run()
    assert not any("Other news" in t for t in _texts(at)) and any("1 events" in t or "1 event " in t for t in _texts(at))
    assert set(news.WEIGHTS["All"]) == {"serious", "watch", "normal"}


def test_a_newer_release_is_named(monkeypatch):
    said = []
    monkeypatch.setattr(panel.st, "caption", said.append)
    panel._note_newer(Moment(_report(), _release("2025-10-22")), [_release("2026-01-28"), _release("2025-10-22")])
    panel._note_newer(Moment(_report(), _release("2025-10-22")), [_release("2025-10-22")])
    assert len(said) == 1 and "Jan 28, 2026" in said[0]


def test_unknown_states_rank_as_calm():
    assert review._RANK[rf.NOT_APPLICABLE] == review._RANK[rf.CLEAR] < review._RANK[rf.WATCH] < review._RANK[rf.SERIOUS]
