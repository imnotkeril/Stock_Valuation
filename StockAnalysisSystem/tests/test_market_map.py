"""Map, styles, screening by history and record of the Market Screener (SPEC AC68.1-AC68.3, AC65.2), offline."""

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src import navigation as nav
from StockAnalysisSystem.src.pages.screening import market_history, market_screener
from StockAnalysisSystem.src.pages.screening import market_views as mv
from StockAnalysisSystem.src.scoring import by_history as bh
from StockAnalysisSystem.src.scoring import market_flags, record, styles
from StockAnalysisSystem.src.universe import history
from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.tests.app_driver import MAIN
from StockAnalysisSystem.tests.test_styles import company, market

NONE = pd.DataFrame()


def cards():
    return pd.DataFrame({
        "name": ["Alpha", "Beta", "Gamma", "Delta"], "sector": ["Energy", "Energy", "Energy", "Utilities"], "price": [10.0, 20.0, 30.0, 40.0],
        "market_cap": [100e9, 50e9, 20e9, 10e9], "rating": [100.0, 50.0, np.nan, 0.0], "net_income_0": [10e9, 2.5e9, 2e9, -1e9],
        "return_3m": [0.3, 0.0, np.nan, -0.6]}, index=["A", "B", "C", "D"])


# ---------------------------------------------------------------------------
# Map
# ---------------------------------------------------------------------------
def test_colours_follow_the_choice():
    place, text = mv.position(cards(), mv.RATING, NONE, NONE)
    assert place["A"] == 1 and place["B"] == 0 and place["D"] == -1 and np.isnan(place["C"]) and text["A"] == "100 of 100"
    place, text = mv.position(cards(), mv.MULTIPLE, NONE, NONE)  # P/E 10, 20, 10, loss
    assert place["A"] == 0 and place["B"] == -1 and np.isnan(place["D"]) and text["B"] == "P/E 20.0, sector 10.0"
    place, _ = mv.position(cards(), mv.CHANGE, pd.DataFrame({"change_3m": [0.9, 0.15]}, index=["A", "C"]), NONE)
    assert place.to_dict() == {"A": 1.0, "B": 0.0, "C": 0.5, "D": -1.0}  # the snapshot first, the month ends where it has nothing


def test_companies_without_a_value_of_ours_stay_dark():
    values = pd.DataFrame({"fair_value": [20.0, 20.0, -5.0]}, index=["A", "B", "C"])
    place, text = mv.position(cards(), mv.VALUE, NONE, values)
    assert place["A"] == 1 and place["B"] == 0 and place[["C", "D"]].isna().all() and text["A"] == "0.5x our value ($20.00)"
    figure = mv.market_map(cards(), place, text)
    tiles = dict(zip(figure.data[0].ids, figure.data[0].marker.colors))
    assert tiles["C"] == tiles["D"] == mv.NONE and tiles["A"] == "#2f6fb5"
    assert dict(zip(figure.data[0].ids, figure.data[0]["values"]))["A"] == 100 and figure.data[0].parents[-1] == "Utilities"


# ---------------------------------------------------------------------------
# By history
# ---------------------------------------------------------------------------
def table(*rows):
    found = market(*rows)
    return found.assign(fiscal_year_end="2025-12-31", price_years=11.0)


def states(*rows, chosen):
    state, gaps = bh.screen(table(*rows), chosen)
    return [state.at[f"C{i}", "state"] for i in range(len(rows))], gaps


def test_every_year_has_to_meet_the_condition():
    five = [bh.Chosen("revenue_up", 5)]
    found, _ = states(company(), company(revenue_2=9_000.0), chosen=five)
    assert found == [bh.MET, bh.FAILED]
    assert states(company(revenue_9=9_000.0), chosen=five)[0] == [bh.MET]  # long ago
    assert states(company(revenue_9=9_000.0), chosen=[bh.Chosen("revenue_up", 10)])[0] == [bh.FAILED]


def test_a_gap_fails_and_is_named():
    found, gaps = states(company(revenue_3=np.nan), company(revenue_3=np.nan, revenue_0=1.0), chosen=[bh.Chosen("revenue_up", 5)])
    assert found == [bh.GAP, bh.FAILED]  # a year that failed decides
    assert gaps.at["C0", "missing"] == "Revenue grew: 2023, 2022" and "C1" not in gaps.index


def test_limits_and_several_conditions():
    chosen = [bh.Chosen("capital", 5, 0.15), bh.Chosen("free_cash", 3)]
    good, bad = company(), company(capex_1=9_999.0)
    assert states(good, bad, chosen=chosen)[0] == [bh.MET, bh.FAILED]
    assert states(good, chosen=[bh.Chosen("capital", 5, 0.90)])[0] == [bh.FAILED]
    assert bh.Chosen("capital", 5, 0.15).text == "Return on capital above 15%, 5 years in a row"


def test_dividend_record_needs_a_long_listing():
    ten = [bh.Chosen("no_cut", 10)]
    young = market(company(dividend_years=4.0)).assign(fiscal_year_end="2025-12-31", price_years=5.0)
    assert states(company(), company(dividend_years=6.0), chosen=ten)[0] == [bh.MET, bh.FAILED]
    assert bh.screen(young, ten)[0].at["C0", "state"] == bh.GAP
    assert bh.screen(young, [bh.Chosen("no_cut", 4)])[0].at["C0", "state"] == bh.MET


@pytest.mark.parametrize("key", list(bh.CONDITIONS))
def test_every_condition_runs_for_ten_years(key):
    years = bh.by_year(styles.Market(table(company())), bh.Chosen(key, bh.MAX_YEARS))
    assert years.shape[1] == 10 and years.loc["C0"].notna().sum() >= 9


# ---------------------------------------------------------------------------
# Flags
# ---------------------------------------------------------------------------
def test_flags_of_the_market_use_the_checks_of_the_company():
    found = market_flags.count_flags(table(company(), company(operating_income_0=10.0, debt_0=9_000.0, **{"shares_0": 130.0})))
    assert found.at["C0", "serious"] == 0 and found.at["C0", "known"] >= 10
    assert {"Profit covers interest", "Number of shares", "Net debt / EBITDA"} <= set(found.at["C1", "names"].split(", "))


def test_a_company_without_figures_has_no_flags_and_no_answers():
    empty = table(company(**{f"{c}_{n}": np.nan for c in market_flags.COLUMNS.values() for n in range(history.LAGS)}))
    assert market_flags.count_flags(empty).loc["C0", ["serious", "known"]].tolist() == [0, 0]


# ---------------------------------------------------------------------------
# Record
# ---------------------------------------------------------------------------
def test_record_takes_year_ends_of_the_rating_only():
    rows = [{"sample": "all", "as_of": day, "horizon": horizon, "score": score, "companies": 900, "average": 0.1, "q1": 0.05, "q5": 0.2}
            for day in ("2020-12-31", "2021-03-31") for horizon in ("3M", "12M") for score in ("rating", "value")]
    found = record.build(pd.DataFrame(rows))
    assert found.to_dict("records") == [{"sample": "all", "year": 2021, "companies": 900, "worst": 0.05, "average": 0.1, "best": 0.2}]


def test_the_shipped_record_is_told_as_it_is():
    table = record.load()
    assert set(table["sample"]) == set(record.SAMPLES) and len(table) >= 24
    found = record.summary(table[table["sample"] == "top 1000"])
    assert (found["years"], found["ahead"]) == (12, 5)
    assert "did not mean a higher return" in mv.verdict_text(found)
    assert "do not count on it" in mv.verdict_text({"best": 0.2, "worst": 0.1, "ahead": 9, "years": 12})


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
@pytest.fixture
def snapshot(monkeypatch):
    """Ten companies in the snapshot; their ten years are handed over without files."""
    data = table(*[company() for _ in range(5)])
    data = data.assign(name=[f"Company {s}" for s in data.index], cik=range(1, len(data) + 1), secondary_class=False, illiquid=False, in_sp500=True,
                       cap_rank=range(1, len(data) + 1), no_fundamentals=False, market_cap=data["market_cap"] * 1e6, change_3m=0.1)
    data.attrs["as_of"] = "2026-12-22"
    rows = data.drop(columns=["scheme"]).rename_axis("symbol").reset_index().to_dict("records")
    UniverseStore().save_snapshot("2026-12-22", rows)
    return data


def open_screener():
    at = AppTest.from_file(MAIN, default_timeout=120)
    at.run()
    at.sidebar.radio(key=nav.NAV_KEY).set_value(nav.MARKET_SCREENER).run()
    assert not [e.value for e in [*at.exception, *at.error, *at.warning]]
    return at


def test_tabs_before_the_history_is_loaded(snapshot):
    at = open_screener()
    assert {"Map", "Styles", "By history", "Did it work"} <= {t.label for t in at.tabs}
    assert sum("needs ten years of every company" in i.value for i in at.info) == 2
    assert record.SURVIVORS in [s.value for s in at.subheader]


def test_tabs_with_the_history(snapshot, monkeypatch):
    for module in (market_history, mv):
        monkeypatch.setattr(module, "market_table", lambda: snapshot)
    results = styles.evaluate(snapshot)
    for module in (mv, market_screener):
        monkeypatch.setattr(module, "market_styles", lambda: results)
    monkeypatch.setattr(market_screener, "market_red_flags", lambda: market_flags.count_flags(snapshot))
    monkeypatch.setattr(mv, "render_loader", lambda key: True)
    at = open_screener()
    def with_column(name):
        return next(d.value for d in at.dataframe if name in d.value.columns)

    companies, by_style, past = with_column("Serious flags"), with_column("Passed"), with_column("Last fiscal year")
    assert companies["Serious flags"].notna().all() and "Styles" in companies
    assert by_style["Passed"].str.match(r"\d of \d").all() and by_style.iloc[0].astype(str).str.contains("✓").any()
    assert set(past["Ticker"]) == set(snapshot.index)
    at.multiselect(key="ms_past").set_value(["capital"]).run()
    at.number_input(key="ms_past_limit_capital").set_value(99.0).run()
    assert any("No company meets all of this" in i.value for i in at.info) and not at.exception
    at.session_state["ms_style"] = "Dividends"
    at.run()
    assert not at.exception and any("**Dividends.**" in m.value for m in at.markdown)
