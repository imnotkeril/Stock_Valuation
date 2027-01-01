"""Known Investors page and the portfolios behind it (offline, SPEC AC77.1)."""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src import navigation as nav
from StockAnalysisSystem.src.pages import known_investors as page
from StockAnalysisSystem.src.pages.company_analysis.opinions import investors_panel
from StockAnalysisSystem.src.utils import cusip_map, sec_edgar
from StockAnalysisSystem.src.utils import holdings_13f as h
from StockAnalysisSystem.src.utils import portfolios_13f as pf
from StockAnalysisSystem.tests.app_driver import MAIN

NOW, BEFORE, EARLIER = "2026-09-30", "2026-06-30", "2026-03-31"
APPLE, GOOG_A, GOOG_C, BANK, OLD, NEW = "037833100", "02079K305", "02079K107", "060505104", "G1111A101", "922222109"
KNOWN = {APPLE: "AAPL", GOOG_A: "GOOGL", GOOG_C: "GOOG", BANK: "BAC"}


def _row(cusip, issuer, shares, price=10.0, kind="", title="COM"):
    return [cusip, issuer, title, kind, float(shares), float(shares * price)]


def _data(**quarters):
    names = {"now": NOW, "before": BEFORE, "earlier": EARLIER}
    found = {names[k]: rows for k, rows in quarters.items()}
    return {"status": h.FILES, "filed": {q: "2026-11-14" for q in found}, "quarters": dict(sorted(found.items(), reverse=True)), "unread": []}


JANE = _data(now=[_row(APPLE, "APPLE INC", 60), _row(GOOG_A, "ALPHABET INC", 20), _row(GOOG_C, "ALPHABET INC", 20), _row(APPLE, "APPLE INC", 5, kind="Put")],
             before=[_row(APPLE, "APPLE INC", 50), _row(BANK, "BANK OF AMER CORP", 50)])
MAX = _data(now=[_row(GOOG_C, "ALPHABET INC", 50), _row(BANK, "BANK OF AMER CORP", 50)],
            before=[_row(GOOG_C, "ALPHABET INC", 10), _row(BANK, "BANK OF AMER CORP", 80)])


@pytest.fixture(autouse=True)
def service(monkeypatch):
    monkeypatch.setattr(cusip_map, "tickers", lambda cusips: {c: KNOWN.get(c) for c in cusips})
    monkeypatch.setattr(cusip_map, "cached", lambda cusips: {})


# ---------------------------------------------------------------------------
# One portfolio
# ---------------------------------------------------------------------------
def test_weights_and_changes_of_a_quarter():
    table = pf.portfolio(JANE, NOW).set_index("cusip")
    assert table.loc[APPLE, ["weight", "weight_before", "change"]].tolist() == [0.6, 0.5, "Added"]
    assert table.at[APPLE, "change_pct"] == pytest.approx(0.2)
    assert table.at[GOOG_A, "change"] == "New" and table.at[BANK, "change"] == "Sold out" and table.at[BANK, "weight"] == 0
    assert table["weight"].sum() == pytest.approx(1)  # the put is in no weight


def test_without_the_quarter_before_changes_are_not_known():
    table = pf.portfolio(_data(now=JANE["quarters"][NOW], earlier=JANE["quarters"][BEFORE]), NOW)
    assert set(table["change"]) == {"No earlier report"} and table["before"].isna().all() and len(table) == 3


def test_split_is_not_a_purchase():
    data = _data(now=[_row(APPLE, "APPLE INC", 400, 25)], before=[_row(APPLE, "APPLE INC", 100, 100)])
    table = pf.portfolio(data, NOW)
    assert table.at[0, "change"] == "Added" and pf.maybe_split(table) == [APPLE]
    for day, word in (("2026-08-10", "Unchanged"), ("2026-11-10", "Added"), ("2026-05-10", "Added")):
        assert pf.portfolio(data, NOW, {APPLE: [[day, 4.0]]}).at[0, "change"] == word


def test_trade_at_a_steady_price_is_no_split():
    assert pf.maybe_split(pf.portfolio(_data(now=[_row(APPLE, "APPLE INC", 400, 95)], before=[_row(APPLE, "APPLE INC", 100, 100)]), NOW)) == []


def test_new_number_of_the_same_company_is_no_trade():
    data = _data(now=[_row(NEW, "APTIV PLC", 10)], before=[_row(OLD, "APTIV LTD", 10)])
    assert pf.portfolio(data, NOW)["change"].tolist() == ["Unchanged"]
    other = _data(now=[_row(NEW, "SEA LTD", 10)], before=[_row(OLD, "SEADRILL LTD", 10)])
    assert sorted(pf.portfolio(other, NOW)["change"]) == ["New", "Sold out"]


def test_share_classes_are_one_company_and_funds_are_not():
    found = pf.by_company(pf.portfolio(JANE, NOW))
    assert found.at["02079K", "weight"] == pytest.approx(0.4) and found.at["02079K", "change"] == "New"
    assert pf.group_key("464287200", "ISHARES TR", "CORE S&P500 ETF") != pf.group_key("464287655", "ISHARES TR", "RUSSELL 2000 ETF")


def test_moving_between_share_classes_is_no_trade():
    data = _data(now=[_row(GOOG_C, "ALPHABET INC", 10)], before=[_row(GOOG_A, "ALPHABET INC", 10)])
    assert pf.by_company(pf.portfolio(data, NOW)).at["02079K", "change"] == "Unchanged"


def test_quarters_and_other_lines():
    past = pf.by_quarter(JANE)
    assert past.index.tolist() == [BEFORE, NOW] and past.at[NOW, "value"] == 1000 and past.at[NOW, "companies"] == 2
    others = pf.other_lines(JANE, NOW)
    assert others["Kind"].tolist() == ["Puts on shares"] and pf.other_lines(JANE, BEFORE).empty


# ---------------------------------------------------------------------------
# Several investors
# ---------------------------------------------------------------------------
def test_what_several_hold_and_bought_together():
    table = pf.shared({"Jane": pf.portfolio(JANE, NOW), "Max": pf.portfolio(MAX, NOW)})
    google, bank = table.loc["02079K"], table.loc["060505"]
    assert table.index[0] == "02079K" and google["holders"] == ["Jane", "Max"] == google["bought"] and google["weight"] == pytest.approx(0.45)
    assert bank["holders"] == ["Max"] and bank["sold"] == ["Jane", "Max"] and bank["value"] == 500


@pytest.mark.parametrize("change, percent, way", [("New", None, 1), ("Sold out", -1.0, -1), ("Added", 0.02, 0), ("Added", 0.05, 1),
                                                  ("Reduced", -0.3, -1), ("No earlier report", None, 0), ("Unchanged", 0.0, 0)])
def test_small_changes_are_not_counted(change, percent, way):
    assert pf.direction(change, percent) == way


def test_two_portfolios():
    table, same = pf.against(pf.portfolio(JANE, NOW), pf.portfolio(MAX, NOW))
    assert same == pytest.approx(0.4) and table.index[0] == "02079K"
    assert table.loc["037833", ["weight_a", "weight_b"]].tolist() == [0.6, 0] and table.at["060505", "weight_a"] == 0


# ---------------------------------------------------------------------------
# What we know of the companies
# ---------------------------------------------------------------------------
CARDS = pd.DataFrame({"name": ["Apple Inc.", "Aptiv PLC"], "sector": ["Technology", "Consumer Discretionary"], "rating": [87.0, None], "price": [200.0, 50.0]},
                     index=["AAPL", "APTV"])


def test_rating_and_our_value_only_where_known():
    lines = pd.DataFrame({"cusip": [APPLE, NEW, "999999999"], "issuer": ["APPLE INC", "APTIV PLC", "SOME FOREIGN CO 7"], "weight": [0.5, 0.3, 0.2]})
    found = pf.tickers(lines, CARDS["name"].to_dict())
    assert found == {APPLE: "AAPL", NEW: "APTV"}  # the second by its name
    table = pf.describe(lines, found, CARDS, pd.DataFrame({"fair_value": [100.0]}, index=["AAPL"]))
    assert table["name"].tolist() == ["Apple Inc.", "Aptiv PLC", "Some Foreign Co 7"] and table["gap"][0] == pytest.approx(-0.5)
    assert table["rating"].isna().tolist() == [False, True, True] and table["gap"].isna().tolist() == [False, True, True]
    assert pf.sector_weights(table).to_dict() == {"Technology": 0.5, "Consumer Discretionary": 0.3, pf.UNKNOWN_SECTOR: 0.2}
    empty = pf.describe(lines, found, pd.DataFrame(), pd.DataFrame())
    assert empty["rating"].isna().all() and set(empty["sector"]) == {pf.UNKNOWN_SECTOR}


def test_second_share_class_takes_what_is_known_of_the_company():
    cards = pd.DataFrame({"name": ["Alphabet Inc."], "sector": ["Communication Services"], "rating": [88.0], "price": [100.0]}, index=["GOOGL"])
    lines = pd.DataFrame({"cusip": [GOOG_C], "issuer": ["ALPHABET INC"], "weight": [1.0]})
    table = pf.describe(lines, {GOOG_C: "GOOG"}, cards, pd.DataFrame({"fair_value": [50.0]}, index=["GOOGL"]))
    assert table.loc[0, ["ticker", "sector", "rating", "gap"]].tolist() == ["GOOG", "Communication Services", 88, -0.5]


def test_preferred_shares_are_not_taken_for_the_company_by_name():
    lines = pd.DataFrame({"cusip": [NEW], "issuer": ["APTIV PLC"], "title": ["PFD CONV"]})
    assert pf.tickers(lines, CARDS["name"].to_dict()) == {}


def test_service_that_refuses_is_asked_once(monkeypatch):
    calls = []
    monkeypatch.setattr(cusip_map, "tickers", lambda cusips: calls.append(len(cusips)) or {})
    lines = pd.DataFrame({"cusip": [f"{i:09d}" for i in range(25)], "issuer": ["X"] * 25})
    assert pf.tickers(lines, {}) == {} and calls == [10]


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
@pytest.fixture
def reports(monkeypatch):
    managers = [h.Manager("Jane Doe", "Doe Capital", [1]), h.Manager("Max Roe", "Roe Partners", [2]), h.Manager("Ann Poe", "Ann Poe", [3])]
    data = {"loaded": [JANE, MAX, {**_data(before=MAX["quarters"][BEFORE]), "status": h.STOPPED}]}
    monkeypatch.setattr(sec_edgar, "is_configured", lambda: True)
    monkeypatch.setattr(h, "default_managers", lambda: list(managers))
    monkeypatch.setattr(h, "load_quarters", lambda managers, progress: data["loaded"])
    return data


def _page():
    at = AppTest.from_file(MAIN, default_timeout=120).run()
    return at.sidebar.radio(key=nav.NAV_KEY).set_value(nav.KNOWN_INVESTORS).run()


def _open():
    at = _page()
    at.button(key="ki_read").click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _table(at, column):
    return next(d.value for d in at.dataframe if column in d.value.columns)


def test_page_shows_one_investor_by_quarter(reports):
    at = _open()
    table = _table(at, "Of the portfolio")
    assert table["Ticker"].tolist() == ["AAPL", "GOOGL", "GOOG", "BAC"] and table["Of the portfolio"].tolist() == [60, 20, 20, 0]
    assert [m.value for m in at.metric][1] == "2"
    at.segmented_control(key="ki_words").set_value("Sold out").run()
    assert _table(at, "Of the portfolio")["Ticker"].tolist() == ["BAC"]
    at.selectbox(key="ki_quarter_Jane Doe, Doe Capital").set_value(BEFORE).run()
    assert not at.exception and set(_table(at, "Of the portfolio")["In the quarter"]) == {"No earlier report"}
    assert any("changes are not known" in c.value for c in at.caption)


def test_page_shows_what_several_hold(reports):
    at = _open()
    at.segmented_control(key="ki_view").set_value(page.SEVERAL).run()
    assert not at.exception, [e.value for e in at.exception]
    assert _table(at, "Who")["Who"].tolist() == ["Jane Doe, Max Roe"]
    assert _table(at, "Who sold")["Company"].tolist() == ["Bank Of Amer Corp"] or _table(at, "Who sold")["Ticker"].tolist() == ["BAC"]
    assert any("No report for this quarter: Ann Poe" in c.value for c in at.caption)
    at.multiselect(key="ki_several").set_value(["Ann Poe"]).run()
    assert not at.exception and any("at least two" in i.value for i in at.info)


def test_page_compares_two(reports):
    at = _open()
    at.segmented_control(key="ki_view").set_value(page.TWO).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.metric[0].value == "40%"
    table = _table(at, "Jane Doe in the quarter")
    assert table["Jane Doe"].tolist() == [40] and table["Max Roe"].tolist() == [50]
    at.selectbox(key="ki_two_b").set_value("Ann Poe").run()
    assert not at.exception and any("No report for this quarter: Ann Poe" in i.value for i in at.info)


def test_reports_are_shared_with_the_company_page(reports):
    at = _open()
    assert at.session_state[f"{investors_panel.KEY}memo"]["loaded"] == reports["loaded"]


def test_page_without_an_address_for_sec_says_how(monkeypatch):
    monkeypatch.setattr(sec_edgar, "is_configured", lambda: False)
    at = _page()
    assert not at.exception and any(".env" in i.value for i in at.info) and not at.dataframe
