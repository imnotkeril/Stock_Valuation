"""Forecasts of the company in its results releases (offline, SPEC AC57.1-57.2)."""

import pytest

from StockAnalysisSystem.src.pages.company_analysis.opinions import company_panel
from StockAnalysisSystem.src.utils import guidance as g
from StockAnalysisSystem.src.utils import sec_edgar
from StockAnalysisSystem.tests.app_driver import open_company

NOW = g.Period(2, 2026)
HEAD = ["Doe Corp Reports Second Quarter 2026 Results", "Second quarter 2026 revenue was $10.0 billion."]


def _release(*blocks, filed="2026-07-28"):
    return {"filed": filed, "url": "https://www.sec.gov/x", "exhibits": [[*HEAD, *blocks]]}


def _read(*blocks):
    return [(p.metric, p.period.label, p.low, p.high) for p in g.promises([[*HEAD, *blocks]])]


def _facts(revenue=(), eps=(), income=()):
    def rows(values):
        return [{"start": a, "end": b, "val": v, "filed": f, "form": "10-Q"} for a, b, v, f in values]
    return {"facts": {"us-gaap": {
        "Revenues": {"units": {"USD": rows(revenue)}},
        "EarningsPerShareDiluted": {"units": {"USD/shares": rows(eps)}},
        "NetIncomeLoss": {"units": {"USD": rows(income)}}}}}


YEAR = ("2025-01-01", "2025-12-31", 1e9, "2026-02-01")


# ---------------------------------------------------------------------------
# The release as text
# ---------------------------------------------------------------------------
def test_release_keeps_table_rows_together():
    text = ("<DOCUMENT>\n<TYPE>8-K\n<TEXT><p>Cover</p></TEXT></DOCUMENT><DOCUMENT>\n<TYPE>EX-99.1\n<TEXT><html><body><p>One <b>two</b></p>"
            "<table><tr><td>Revenue</td><td></td><td>$1 to $2</td></tr></table></body></html></TEXT></DOCUMENT>"
            "<DOCUMENT>\n<TYPE>EX-99.2\n<TEXT>begin 644 a.pdf\n<M5</TEXT></DOCUMENT>")
    assert g.parse_release(text) == [["One two", "Revenue | $1 to $2"]]


# ---------------------------------------------------------------------------
# Quotes
# ---------------------------------------------------------------------------
def test_quotes_are_about_the_future_and_have_figures():
    quotes = g.outlook_quotes([[
        "Doe Corp Raises Full Year Guidance", "Revenue increased 7% to $10 billion.", "We expect to do well.",
        "We expect revenue to grow 5% to 7% in 2027.",
        "Third Quarter 2026 Outlook", "Revenue | $11 billion to $12 billion", "Revenue: $11 billion - $12 billion", "Margin was 5%.",
        "These forward-looking statements are expected to change by 10%."]])
    assert quotes == ["We expect revenue to grow 5% to 7% in 2027.", "Q3 2026, Revenue: $11 billion to $12 billion"]


def test_no_forecast_gives_no_quote():
    assert g.outlook_quotes([["Revenue increased 7%.", "Dividend of $1.00 expected on May 1."]]) == []
    assert g.readable([["Short."]]) and not g.readable([["x" * 3000, "Short."]]) and not g.readable([])


# ---------------------------------------------------------------------------
# Ranges that count
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("blocks, expected", [
    (["We expect third quarter 2026 total revenue to be in the range of $11.0-11.5 billion."],
     ("Revenue", "Q3 2026", 11.0e9, 11.5e9)),
    (["For the third quarter of 2026, Doe expects revenue to be approximately $11 billion, plus or minus $300 million."],
     ("Revenue", "Q3 2026", 10.7e9, 11.3e9)),
    (["Outlook for the third quarter of 2026:", "Revenue is expected to be $10.0 billion, plus or minus 2%."],
     ("Revenue", "Q3 2026", 9.8e9, 10.2e9)),
    (["Guidance for the third quarter of 2026:", "Revenue ($B) | $11.0 - $12.0"], ("Revenue", "Q3 2026", 11e9, 12e9)),
    (["Guidance for the third quarter of 2026:", "Revenue | $11 billion \u00b1 $1 billion | $11 billion \u00b1 $1 billion"],
     ("Revenue", "Q3 2026", 10e9, 12e9)),
    (["Q3 2026 Guidance:", "Earnings per Share: GAAP: $1.07 to $1.09; Non-GAAP: $1.34 to $1.36"],
     ("Diluted EPS", "Q3 2026", 1.07, 1.09)),
    (["Full Year 2026 Outlook", "Total sales of $42.0 to $44.0 billion"], ("Revenue", "Year 2026", 42e9, 44e9)),
])
def test_clear_ranges(blocks, expected):
    (metric, period, low, high), = _read(*blocks)
    assert (metric, period) == expected[:2] and (low, high) == pytest.approx(expected[2:])


@pytest.mark.parametrize("blocks", [
    ["We expect third quarter 2026 revenue growth of 5% to 7%."],  # no dollars
    ["We expect third quarter 2026 organic revenue of $11.0 billion to $11.5 billion."],
    ["We expect third quarter 2026 subscription revenue of $11.0 billion to $11.5 billion."],  # a part of the company
    ["We expect third quarter 2026 adjusted earnings per share of $1.00 to $1.10."],
    ["Q3 2026 Guidance:", "Non-GAAP diluted EPS | $1.34 - $1.36"],
    ["We expect revenue of $11.0 billion to $11.5 billion."],  # no period
    ["We expect fourth quarter 2027 revenue of $11.0 billion to $11.5 billion."],  # not the next quarter
    ["We expect third quarter 2026 revenue of about $11 billion."],  # one value
    ["Full Year 2026 Outlook", "Revenue | $42 to $43 billion | $43 to $44 billion"],  # earlier and new
    ["We expect third quarter 2026 revenue of $11.0 to $11.5."],  # no unit
    ["Third quarter 2026 guidance: revenue of $11 billion to $12 billion.", "Q3 2026 outlook: revenue of $10 billion to $11 billion."],
    ["Fiscal 2026 Guidance", "For the 13 weeks ending September 30, comparable sales are forecasted to increase. If so, earnings per "
     "share are projected to be $1.60 to $1.67."],
])
def test_unclear_ranges_are_not_counted(blocks):
    assert _read(*blocks) == []


def test_period_comes_from_the_same_paragraph_before_the_heading():
    blocks = ["Fiscal 2026 Outlook",
              "For the third quarter of 2026, the Company expects net revenue of $2.40 billion to $2.43 billion. Diluted earnings per "
              "share are expected to be in the range of $1.63 to $1.68 for the quarter.",
              "For 2026, the Company expects net revenue of $11.35 billion to $11.50 billion. Diluted earnings per share are expected to "
              "be in the range of $12.10 to $12.30 for the year."]
    assert {(m, p): low for m, p, low, _ in _read(*blocks)} == {
        ("Revenue", "Q3 2026"): 2.40e9, ("Diluted EPS", "Q3 2026"): 1.63,
        ("Revenue", "Year 2026"): 11.35e9, ("Diluted EPS", "Year 2026"): 12.10}
    wrong = ["Fiscal 2026 Outlook", "Diluted earnings per share are expected to be in the range of $1.63 to $1.68 for the quarter."]
    assert _read(*wrong) == []


def test_reported_quarter_and_the_next():
    assert g.reported_quarter([["Fourth quarter and full year 2025 results", "Fourth quarter 2024 was weaker."]]) == g.Period(4, 2025)
    assert g.next_periods(g.Period(4, 2025)) == (g.Period(1, 2026), g.Period(0, 2026))
    assert g.next_periods(NOW) == (g.Period(3, 2026), g.Period(0, 2026))


# ---------------------------------------------------------------------------
# What came
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("actual, expected", [(10.94e9, "Below"), (10.96e9, "Inside"), (11.54e9, "Inside"), (11.56e9, "Above")])
def test_verdict_at_the_precision_of_the_range(actual, expected):
    assert g.verdict(g.Promise(g.REVENUE, g.Period(3, 2026), 11.0e9, 11.5e9, 1, ""), actual) == expected


def test_record_uses_the_reported_quarter():
    facts = _facts(revenue=[("2026-07-01", "2026-09-30", 11.7e9, "2026-10-28"), ("2025-07-01", "2025-09-30", 9e9, "2025-10-28")],
                   income=[YEAR])
    release = _release("We expect third quarter 2026 revenue to be in the range of $11.0-11.5 billion.")
    row, = g.track_record([release], facts)
    assert (row["period"], row["actual"], row["result"]) == ("Q3 2026", 11.7e9, "Above")
    row, = g.track_record([release], _facts(income=[YEAR]))
    assert row["actual"] is None and row["result"] is None


def test_fourth_quarter_is_the_year_less_nine_months():
    head = ["Third Quarter 2026 Results", "We expect fourth quarter 2026 revenue of $11.0 billion to $11.5 billion."]
    release = {"filed": "2026-10-28", "url": "u", "exhibits": [head]}
    facts = _facts(revenue=[("2026-01-01", "2026-12-31", 41e9, "2027-02-01"), ("2026-01-01", "2026-09-30", 29.8e9, "2026-10-28")],
                   income=[YEAR])
    row, = g.track_record([release], facts)
    assert row["actual"] == pytest.approx(11.2e9) and row["result"] == "Inside"


def test_part_of_the_company_and_a_late_year_do_not_count():
    old = _facts(revenue=[("2025-07-01", "2025-09-30", 90e9, "2025-10-28")], income=[YEAR])
    assert g.track_record([_release("We expect third quarter 2026 revenue of $11.0 billion to $11.5 billion.")], old) == []
    late = {"filed": "2026-10-28", "url": "u", "exhibits": [["Third Quarter 2026 Results",
                                                             "Full year 2026 revenue outlook of $41 billion to $42 billion."]]}
    assert g.promises(late["exhibits"]) and g.track_record([late], _facts(income=[YEAR])) == []


def test_calendar_must_confirm_the_quarter():
    assert g.quarter_end(_facts(income=[YEAR]), "2026-07-28", 2) is not None
    assert g.quarter_end(_facts(income=[YEAR]), "2026-07-28", 3) is None and g.quarter_end({}, "2026-07-28", 2) is None


# ---------------------------------------------------------------------------
# Screen
# ---------------------------------------------------------------------------
def test_amounts_keep_a_narrow_range_apart():
    row = {"metric": g.REVENUE, "high": 2.945e9}
    assert [company_panel._amount(row, v) for v in (2.941e9, 2.945e9, 3.1e9)] == ["$2.941B", "$2.945B", "$3.10B"]
    assert company_panel._amount({"metric": g.REVENUE, "high": 375e6}, 373e6) == "$373.0M"
    assert company_panel._amount({"metric": g.EPS, "high": 1.1}, 1.075) in ("$1.07", "$1.08")


def _open(monkeypatch, releases, facts):
    monkeypatch.setenv(sec_edgar.USER_AGENT_ENV, "Test test@example.com")
    monkeypatch.setattr(g, "load_releases", lambda ticker, count=9: releases)
    monkeypatch.setattr(g, "company_facts", lambda ticker: facts)
    at = open_company("AAPL", "Opinions", "Company Outlook")
    next(b for b in at.button if b.label == "Load from SEC EDGAR").click().run()
    assert not at.exception
    return at


def test_a_missing_result_says_why():
    row = {"filed": "2026-07-28", "url": "u", "low": 1.0, "high": 1.1, "actual": None, "result": None, "metric": g.EPS, "period": "Q4 2026"}
    table = company_panel.record_table([row, {**row, "period": "Q3 2026"}, {**row, "actual": 1.0}])
    assert table["Result"].tolist() == ["Not filed separately", "Not reported yet", "Unclear"]


def test_screen_shows_quotes_and_the_record(monkeypatch):
    facts = _facts(revenue=[("2026-07-01", "2026-09-30", 10.7e9, "2026-10-28")], income=[YEAR])
    at = _open(monkeypatch, [_release("We expect third quarter 2026 revenue to be in the range of $11.0-11.5 billion.")], facts)
    assert any("\\$11.0-11.5 billion" in m.value for m in at.markdown)
    assert {m.label: m.value for m in at.metric if "the range" in m.label} == {
        "Above the range": "0 of 1", "Inside the range": "0 of 1", "Below the range": "1 of 1"}
    table = next(d.value for d in at.dataframe if "Range" in d.value.columns)
    assert table[["Range", "Reported", "Result"]].iloc[0].tolist() == ["$11.00B to $11.50B", "$10.70B", "Below"]


@pytest.mark.parametrize("exhibits, words", [
    ([HEAD], company_panel.NO_FORECAST), (None, "could not be loaded"), ([["x" * 3000]], "slides or pictures")])
def test_screen_says_why_there_is_no_forecast(monkeypatch, exhibits, words):
    at = _open(monkeypatch, [{"filed": "2026-07-28", "url": "https://www.sec.gov/x", "exhibits": exhibits}], {})
    assert any(words in c.value for c in at.caption)


def test_screen_without_releases(monkeypatch):
    at = _open(monkeypatch, [], {})
    assert any("No results release" in c.value for c in at.caption)
