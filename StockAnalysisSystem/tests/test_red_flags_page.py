"""Risk section in five tabs, the table of red flags and the value trap note (offline, SPEC AC58.1, AC58.3)."""

import pandas as pd
import pytest

from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.pages.company_analysis import red_flags_panel as panel
from StockAnalysisSystem.src.utils import insider, sec_edgar
from StockAnalysisSystem.tests.app_driver import open_company, open_section, tab_labels

E24, E25 = pd.Timestamp("2024-12-31"), pd.Timestamp("2025-12-31")


def _flags(serious=("coverage", "auditor"), falls=0, kinds=frozenset()):
    """Two fiscal years; the checks in ``serious`` are serious in the last one, all others are clear."""
    cells = {}
    for check in rf.CHECKS:
        bad = rf.Cell(rf.SERIOUS, "1.2x", "Profit $2B / interest $1B, limit 2", "SEC, fiscal year to 2025-12-31", "https://www.sec.gov/x")
        good = rf.Cell(rf.CLEAR, "fine", "Nothing", "Yahoo Finance")
        last = bad if check.key in serious else good
        if check.only and not check.only & kinds:
            cells[check.key] = {e: rf.Cell(rf.NOT_APPLICABLE, detail="Has no meaning") for e in (E24, E25)}
        elif check.key in ("officers", "short", "insiders", "price"):
            cells[check.key] = {rf.NOW: last}
        elif check.key in ("auditor", "unreliable", "late", "letters"):
            cells[check.key] = {E24: rf.Cell(rf.NO_DATA, detail="Not covered"), E25: good, rf.NOW: last}
        else:
            cells[check.key] = {E24: good, E25: last}
    return rf.RedFlags([E24, E25], cells, kinds, falls)


def _check(key):
    return next(c for c in rf.CHECKS if c.key == key)


# ---------------------------------------------------------------------------
# Table and texts
# ---------------------------------------------------------------------------
def test_table_has_a_row_per_check_and_a_column_per_year():
    flags = _flags()
    checks, others = panel.shown_checks(flags, full=True)
    text, css = panel.grid(flags, checks)
    assert list(text.columns) == ["Check", "2024-12", "2025-12", "Now"] and len(text) == len(checks) == len(css)
    assert {c.key for c in others} == {"bank_costs", "interest_margin", "provisions", "bad_loans", "tier1"}
    rows = text.set_index("Check")
    assert rows.loc["Profit covers interest"].tolist() == ["fine", "!! 1.2x", ""]
    assert rows.loc["Change of the auditor"].tolist() == ["no data", "fine", "!! 1.2x"]
    assert css["2025-12"][[c.key for c in checks].index("coverage")] == panel.STYLES[rf.SERIOUS]


def test_without_sec_data_only_checks_of_the_statements_are_shown():
    checks, _ = panel.shown_checks(_flags(), full=False)
    assert checks and all(c.run for c in checks)
    assert "Now" not in panel.grid(_flags(), checks)[0].columns


def test_a_cell_opens_figure_limit_and_source():
    flags = _flags()
    text = panel.cell_text(flags, _check("coverage"), "2025-12")
    assert ":red-badge[Serious]" in text and "limit 2" in text and "Serious below 2 times" in text
    assert "([filing](https://www.sec.gov/x))" in text and "\\$2B" in text  # a dollar sign would start a formula
    assert "Rule:" in panel.cell_text(flags, _check("coverage"), "Check")
    assert "only full fiscal years" in panel.cell_text(flags, _check("coverage"), "Now")
    assert "only the state of today" in panel.cell_text(flags, _check("short"), "2024-12")
    assert ":gray-badge[No data]" in panel.cell_text(flags, _check("auditor"), "2024-12")


def test_two_fiscal_years_can_end_in_one_calendar_year():
    first, second = pd.Timestamp("2023-01-01"), pd.Timestamp("2023-12-31")
    flags = _flags()
    flags.ends = [first, second]
    flags.cells = {key: {first: rf.Cell(rf.CLEAR), second: rf.Cell(rf.CLEAR)} for key in flags.cells}
    assert panel.grid(flags, [_check("coverage")])[0].columns.is_unique


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def _texts(at):
    return " ".join(str(e.value) for e in [*at.markdown, *at.caption, *at.info])


@pytest.fixture
def filings(monkeypatch):
    """SEC data without a network; tests change the dictionary."""
    trades = pd.DataFrame(columns=insider.COLUMNS)
    trades.attrs.update(filings=2, unread=0)
    data = {"flags": _flags(), "calls": 0, "trades": trades, "known": {}}

    def load(ticker, financial_data, company_info, **known):
        data["calls"] += 1
        data["known"] = known
        return data["flags"]

    monkeypatch.setattr(sec_edgar, "is_configured", lambda: True)
    monkeypatch.setattr(sec_edgar, "get_cik", lambda ticker: "0000000009")
    monkeypatch.setattr(insider, "get_insider_transactions", lambda ticker, progress: data["trades"])
    monkeypatch.setattr(rf, "get_red_flags", load)
    return data


def test_risk_has_five_tabs_and_starts_with_the_statements(filings):
    at = open_company("AAPL", "Risk")
    assert not at.exception, [e.value for e in at.exception]
    assert len(tab_labels(at, "ca_tabs_risk")) == 5
    assert filings["calls"] == 0, "nothing is read from SEC before the user asks"
    table = next(f.value for f in at.dataframe if "Check" in f.value.columns)
    assert "Change of the auditor" not in table["Check"].tolist() and "Now" not in table.columns
    assert "Click a cell" in _texts(at) and not at.warning


def test_sec_data_adds_documents_and_is_read_once(filings):
    at = open_company("AAPL", "Risk")
    at.button(key="ov_edgar_flags_AAPL").click().run()
    assert not at.exception, [e.value for e in at.exception]
    tables = [f.value for f in at.dataframe if "Check" in f.value.columns]
    assert len(tables) == 1 and "Change of the auditor" in tables[0]["Check"].tolist()
    assert {m.label: m.value for m in at.metric}["Serious"] == "2"
    text = _texts(at)
    assert "**Serious today**" in text and "Not used for this kind of company: Costs / income" in text
    assert {"insiders", "price", "short", "shares"} <= set(filings["known"])
    open_section(at, "Risk", "Market Risk")
    open_section(at, "Risk", "Red Flags")
    assert filings["calls"] == 1


def test_an_incomplete_result_is_read_again(filings):
    filings["trades"].attrs.update(unread=1)
    at = open_company("AAPL", "Risk")
    at.button(key="ov_edgar_flags_AAPL").click().run()
    at.run()
    assert filings["calls"] == 2


def test_without_a_contact_address_the_statements_are_still_checked(monkeypatch):
    monkeypatch.setattr(sec_edgar, "is_configured", lambda: False)
    at = open_company("JPM", "Risk")
    assert not at.exception and any(sec_edgar.USER_AGENT_ENV in i.value for i in at.info)
    names = next(f.value for f in at.dataframe if "Check" in f.value.columns)["Check"].tolist()
    assert "Costs / income" in names and "Current ratio" not in names


@pytest.mark.parametrize("tab", [("Summary",), ("Models", "Sector Model")])
@pytest.mark.parametrize("serious, shown", [(("coverage", "goodwill"), True), (("coverage",), False)])
def test_trap_note_stands_next_to_the_value(monkeypatch, tab, serious, shown):
    """A price below the model value is forced; the note depends on the flags alone and gives no advice."""
    monkeypatch.setattr(rf, "assess", lambda *a, **k: _flags(serious))
    real = rf.value_trap
    monkeypatch.setattr(rf, "value_trap", lambda flags, fair, price: real(flags, 100, 50))
    at = open_company("AAPL", "Valuation", *tab)
    assert not at.exception, [e.value for e in at.exception]
    notes = [m.value for m in at.markdown if "Possible value trap" in m.value]
    assert bool(notes) is shown
    if shown:
        assert "2 serious flags" in notes[0] and "annual statements alone" in notes[0]
        assert not any(word in notes[0].lower() for word in ("avoid", "sell", "should"))


def test_no_trap_when_the_price_is_above_the_value(aapl):
    info = {"sector": "Technology", "industry": "Consumer Electronics"}
    assert panel.trap_note("AAPL", aapl["financial_data"], info, 100, 200) is None


def test_quarters_on_the_page_do_not_reach_the_checks(monkeypatch, aapl):
    quarterly = pd.DataFrame({"2025-12-31": [1.0], "2025-09-30": [1.0], "2025-06-30": [1.0]}, index=["Total Revenue"])
    quarterly.columns = pd.to_datetime(quarterly.columns)
    asked = []

    def load(self, ticker, kind, period):
        asked.append((kind, period))
        return aapl["financial_data"][next(name for name, k in panel.STATEMENTS.items() if k == kind)]

    monkeypatch.setattr(panel.DataLoader, "get_financial_statements", load)
    found = panel._annual("AAPL", {"income_statement": quarterly})
    assert set(asked) == {("income", "annual"), ("balance", "annual"), ("cash", "annual")} and set(found) == set(panel.STATEMENTS)
