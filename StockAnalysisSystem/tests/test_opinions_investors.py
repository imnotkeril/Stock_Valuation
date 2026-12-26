"""Investors and Insiders and Funds tabs of the Opinions section (offline, SPEC AC56.1-56.5)."""

from datetime import date

import pandas as pd
import pytest

from StockAnalysisSystem.src.pages.company_analysis.opinions import insiders_panel, investors_panel
from StockAnalysisSystem.src.utils import holdings_13f as h
from StockAnalysisSystem.src.utils import insider, sec_edgar, user_store
from StockAnalysisSystem.tests.app_driver import open_company, open_section

MANAGERS = [h.Manager("Jane Doe", "Doe Capital", [1], "Patient"), h.Manager("Max Roe", "Roe Partners", [2])]


def _position(**changes):
    values = {"investor": "Jane Doe", "firm": "Doe Capital", "note": "Patient", "ticker": "AAPL", "period": "2026-09-30",
              "filed": "2026-11-14", "status": h.FILES, "shares": 1000.0, "value": 200000.0, "weight": 0.25, "change": "Added",
              "change_shares": 100.0, "change_pct": 0.11, "quarters_held": 12, "held_at_least": True,
              "history": {"2026-09-30": 1000.0, "2026-06-30": 900.0}}
    return h.Position(**{**values, **changes})


def _loaded(status=h.FILES, unread=()):
    return {"status": status, "filed": {}, "quarters": {} if status == h.NOT_LOADED else {"2025-09-30": []}, "unread": list(unread)}


def _trades(unread=0):
    rows = [("2026-12-01", "P", False, 100, 50.0), ("2026-11-01", "S", False, -200, 40.0), ("2026-10-01", "S", True, -300, 30.0),
            ("2026-09-01", "A", False, 400, None)]
    table = pd.DataFrame([{
        "date": pd.Timestamp(day), "name": "Doe Jane", "role": "CFO", "code": code, "type": insider.CODES[code], "plan": plan,
        "shares": shares, "price": price, "value": shares * price if price else None, "holding_after": 5.0, "filed": day,
        "url": "https://www.sec.gov/x"} for day, code, plan, shares, price in rows], columns=insider.COLUMNS)
    table.attrs.update(filings=4 + unread, unread=unread)
    return table


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def test_positions_table():
    table = investors_panel.positions_table([_position(), _position(shares=0, value=None, weight=None, change="Sold out",
                                                                    change_pct=-1.0, quarters_held=0, held_at_least=False)])
    assert table["Quarters"].tolist() == ["12 or more", "0"] and table["Of the portfolio"][0] == 25
    assert pd.isna(table["Value"][1]) and not {"Class", "Options", "Status"} & set(table.columns)
    wide = investors_panel.positions_table([_position(puts=500.0), _position(ticker="AAPL-B", status=h.STOPPED)])
    assert {"Class", "Options", "Status"} <= set(wide.columns) and wide["Options"][0] == "puts on 500"


def test_owners_table_marks_old_statements():
    owners = pd.DataFrame({"holder": ["A", "B"], "percent": [0.07, None], "filed": ["2026-10-01", "2024-02-14"],
                           "kind": ["Passive (13G)"] * 2, "url": ["u"] * 2})
    table = investors_panel.owners_table(owners, date(2026, 12, 27))
    assert table["Age"].tolist() == ["Current", "Older than a year"] and pd.isna(table["Of the company"][1])


def test_list_is_checked():
    edited = pd.DataFrame([("Jane", "", "12 34", None), ("", "", "", ""), ("Max", "Roe", "abc", ""), ("", "", "5", "")],
                          columns=["Investor", "Firm", "CIK", "Note"])
    managers, problems = investors_panel.read_list(edited)
    assert managers == [h.Manager("Jane", "Jane", [12, 34], "")] and len(problems) == 2


def test_figures():
    prices = pd.DataFrame({"Close": [1.0, 2.0]}, index=pd.to_datetime(["2026-07-01", "2026-10-01"]))
    assert len(investors_panel.history_figure(_position(), prices).data) == 2
    assert len(investors_panel.history_figure(_position(), pd.DataFrame()).data) == 1
    figure = insiders_panel.trades_figure(prices, _trades())
    assert [t.name for t in figure.data] == ["Price", *insiders_panel.MARKS]
    assert len(insiders_panel.trades_figure(pd.DataFrame(), _trades().iloc[:0]).data) == 0


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
@pytest.fixture
def filings(monkeypatch, tmp_path):
    """SEC data without a network; tests change the dictionary."""
    data = {"positions": [_position(), _position(investor="Max Roe", firm="Roe Partners", change="Sold out", shares=0.0,
                                                 value=None, weight=None, change_pct=-1.0)],
            "loaded": [_loaded(), _loaded()], "trades": _trades(), "calls": 0,
            "owners": pd.DataFrame({"holder": ["Big Fund"], "percent": [0.07], "shares": [7.0], "filed": ["2024-02-14"],
                                    "event": [None], "kind": ["Passive (13G)"], "url": ["https://www.sec.gov/x"]})}

    def load(managers, progress):
        data["calls"] += 1
        progress(1, 1, "Doe Capital")
        return data["loaded"]

    def trades(ticker, progress):
        progress(1, 1, "")
        return data["trades"]

    monkeypatch.setattr(user_store, "USER_DIR", tmp_path)
    monkeypatch.setattr(sec_edgar, "is_configured", lambda: True)
    monkeypatch.setattr(sec_edgar, "get_cik", lambda ticker: "0000000009")
    monkeypatch.setattr(sec_edgar, "registrant_names", lambda cik: ["Apple Inc."])
    monkeypatch.setattr(h, "default_managers", lambda: list(MANAGERS))
    monkeypatch.setattr(h, "load_quarters", load)
    monkeypatch.setattr(h, "company_positions", lambda *args: data["positions"])
    monkeypatch.setattr(h, "large_holders", lambda ticker: data["owners"])
    monkeypatch.setattr(insider, "get_insider_transactions", trades)
    return data


def _open(tab):
    at = open_company("AAPL", "Opinions", tab)
    at.button(key=f"ov_edgar_{'investors' if tab == 'Investors' else 'insiders'}_AAPL").click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _texts(at):
    return " ".join(str(e.value) for e in [*at.markdown, *at.caption, *at.info, *at.subheader])


def test_investors_page(filings):
    at = _open("Investors")
    text = _texts(at)
    assert "up to 45 days" in text and "**1 of 2 investors**" in text and "Patient" in text
    frames = [f.value for f in at.dataframe]
    assert any("Last quarter" in f.columns for f in frames)
    assert any("Age" in f.columns and f["Age"].tolist() == ["Older than a year"] for f in frames)
    open_section(at, "Opinions", "Brokers")
    open_section(at, "Opinions", "Investors")
    assert filings["calls"] == 1, "reports are read once per session"


def test_investors_page_names_what_is_missing(filings):
    filings.update(positions=[], loaded=[_loaded(h.STOPPED), _loaded(h.NOT_LOADED, ["2026-09-30"])],
                   owners=filings["owners"].iloc[:0])
    at = _open("Investors")
    text = _texts(at)
    assert "No longer files: Jane Doe (Doe Capital, last report 2025-09-30)" in text
    assert "Not every report could be read (Roe Partners)" in text and "None of the 1 investors" in text and "No owner above 5%" in text
    at.run()
    assert filings["calls"] == 2, "incomplete reports are tried again"


def test_standard_list_comes_back(filings):
    h.save_managers(MANAGERS[:1])
    at = _open("Investors")
    at.button(key="op_investors_standard").click().run()
    assert not at.exception and h.load_managers() == MANAGERS


def test_insiders_page(filings, monkeypatch):
    monkeypatch.setattr(insider, "summarize", lambda table, _real=insider.summarize: _real(table, today=date(2026, 12, 27)))
    at = _open("Insiders and Funds")
    values = {m.label: m.value for m in at.metric}
    assert values["Purchases with own money, 12 months"] == "$5.00K" and values["Sales under a plan, 12 months"] == "$9.00K"
    assert values["Days to cover"] == "2.1" and values["Sold short, of the free float"] == "0.8%"
    table = next(f.value for f in at.dataframe if "Transaction" in f.value.columns)
    assert len(table) == 3
    at.radio(key="op_insiders_view").set_value(insiders_panel.VIEWS[1]).run()
    assert len(next(f.value for f in at.dataframe if "Transaction" in f.value.columns)) == 4


@pytest.mark.parametrize("unread, words", [(3, "3 of 3 reports could not be read"), (0, "No transactions of insiders")])
def test_no_trades_and_unread_reports_differ(filings, unread, words):
    filings["trades"] = _trades().iloc[:0]
    filings["trades"].attrs.update(filings=unread, unread=unread)
    text = _texts(_open("Insiders and Funds"))
    assert words in text and ("No transactions of insiders" in text) == (unread == 0)


def test_without_a_contact_address_the_rest_still_works(monkeypatch):
    monkeypatch.setattr(sec_edgar, "is_configured", lambda: False)
    at = open_company("AAPL", "Opinions", "Insiders and Funds")
    assert not at.exception and any(sec_edgar.USER_AGENT_ENV in i.value for i in at.info)
    assert any(m.label == "Days to cover" for m in at.metric)
