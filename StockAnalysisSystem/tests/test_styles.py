"""Ten years of market history and the style checks on top of it (SPEC AC65.1, AC65.2), offline."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from StockAnalysisSystem.src.industry import sector_metrics as sm
from StockAnalysisSystem.src.pages.company_analysis import passport
from StockAnalysisSystem.src.pages.company_analysis import style_panel as panel
from StockAnalysisSystem.src.pages.screening import market_history
from StockAnalysisSystem.src.scoring import styles as s
from StockAnalysisSystem.src.universe import history, sources
from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.src.utils import history_store
from StockAnalysisSystem.tests.app_driver import open_company

TODAY = date(2027, 1, 1)


def company(scheme="Industrials", **changes):
    """A company that passes nearly everything: revenue, profit and dividend grow 12 % a year, prices lag behind."""
    row = {"scheme": scheme, "sector": "Financials" if scheme in sm.FINANCIALS else scheme, "price": 50.0, "market_cap": 5_000.0,
           "dividend_rate": 1.5, "dividend_years": 10.0, "dividend_growth_5y": 0.08, "inflation_5y": 0.04, "high_3y": 80.0,
           "better_operating_income": 2.0, "better_net_income": 2.0, "fair_value": 120.0}
    for n in range(history.LAGS):
        size = 0.89 ** n
        row.update({f"revenue_{n}": 4_000 * size, f"operating_income_{n}": 800 * size * (1 - 0.002 * n), f"net_income_{n}": 600 * size,
                    f"income_tax_{n}": 150 * size, f"interest_expense_{n}": 20 * size, f"depreciation_{n}": 100 * size,
                    f"operating_cash_flow_{n}": 750 * size, f"capex_{n}": 150 * size, f"gross_profit_{n}": 2_000 * size,
                    f"dividends_paid_{n}": 150 * size, f"equity_{n}": 3_000 * size, f"debt_{n}": 500 * size, f"cash_{n}": 300 * size,
                    f"total_assets_{n}": 5_000 * size, f"current_debt_{n}": 50 * size, f"current_assets_{n}": 1_500 * size,
                    f"current_liabilities_{n}": 700 * size * (1 + 0.01 * n), f"diluted_shares_{n}": 100.0, f"shares_{n}": 100.0,
                    f"year_price_{n}": 90 * size, f"loans_{n}": 3_000 * size, f"allowance_{n}": 60 * size})
    row.update(changes)
    return row


def market(*rows, scheme="Industrials"):
    """The given companies among five plain ones of the same sector."""
    plain = company(scheme, market_cap=9_000.0, debt_0=2_000.0, equity_0=2_000.0, dividend_rate=0.5, allowance_0=30.0,
                    **{f"operating_income_{n}": 300 + 200 * (n % 2) for n in range(5)},
                    **{f"net_income_{n}": 200 + 150 * (n % 2) for n in range(5)})
    names = [f"C{i}" for i in range(len(rows))] + [f"P{i}" for i in range(5)]
    return pd.DataFrame([*rows, *[plain] * 5], index=names)


def verdicts(table, symbol="C0", own=None):
    return {v.style: v for v in s.evaluate(table).company(symbol, own)}


def states(verdict):
    return {line.check.key: line.state for line in verdict.lines}


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def test_every_check_of_a_good_company_passes():
    found = verdicts(market(company()), own={s.INSIDERS: 2.0})
    for name in ("Value", "Quality", "Growth", "Dividends"):
        assert set(states(found[name]).values()) == {s.PASSED}, (name, states(found[name]))
        assert found[name].fits
    turnaround = states(found["Turnaround"])
    assert turnaround.pop("fallen") == s.FAILED and set(turnaround.values()) == {s.PASSED}


@pytest.mark.parametrize("scheme", [sm.BANKS, sm.INSURERS, sm.OTHER_FINANCIALS, "Real Estate"])
def test_banks_and_real_estate_have_their_own_checks(scheme):
    found = verdicts(market(company(scheme), scheme=scheme), own={s.INSIDERS: 1.0})
    keys = {name: set(states(v)) for name, v in found.items()}
    assert not {"own_multiple", "cash_yield", "piotroski"} & (keys["Value"] if scheme != "Real Estate" else {"piotroski"} & keys["Value"])
    assert ("allowance" in keys["Quality"]) == (scheme == sm.BANKS)
    assert ("price_to_ffo" in keys["Value"]) == (scheme == "Real Estate") and ("price_to_book" in keys["Value"]) == (scheme != "Real Estate")
    for verdict in found.values():
        assert s.NO_DATA not in states(verdict).values(), (verdict.style, states(verdict))


def test_every_line_has_a_figure_and_a_limit():
    for verdict in verdicts(market(company())).values():
        for line in verdict.lines:
            assert line.text == s.NO_DATA if line.state == s.NO_DATA else "needed" in line.text, line
            assert line.check.how and line.check.name


def test_an_unknown_figure_is_open_and_never_zero():
    found = verdicts(market(company(**{f"capex_{n}": np.nan for n in range(history.LAGS)})))
    assert states(found["Quality"])["cash_years"] == s.NO_DATA and states(found["Value"])["cash_yield"] == s.NO_DATA
    assert states(found["Dividends"])["cash_cover"] == s.NO_DATA


def test_a_style_needs_seven_tenths_of_its_checks():
    bare = company(fair_value=np.nan, **{f"year_price_{n}": np.nan for n in range(history.LAGS)})
    table = market(bare)
    value = verdicts(table)["Value"]
    assert value.count(s.NO_DATA) == 2 and not value.enough and not value.fits  # 4 of 6
    assert panel.short_text(value) == "No data"
    again = verdicts(table, own={s.MODEL: 1.2})["Value"]  # today's value of ours closes the gap
    assert again.enough and panel.short_text(again) == "5 of 6, 1 no data"


def test_a_loss_fails_and_says_so():
    lines = {line.check.key: line for line in verdicts(market(company(net_income_0=-10.0)))["Value"].lines}
    assert lines["pe"].state == s.FAILED and lines["pe"].check.text(lines["pe"].value) == "a loss"
    growth = states(verdicts(market(company(net_income_0=-10.0)))["Growth"])
    assert growth["eps"] == growth["peg"] == s.FAILED
    assert states(verdicts(market(company(net_income_3=-10.0)))["Growth"])["eps"] == s.NO_DATA  # no rate from a loss


def test_a_company_without_debt():
    none = {f"{item}_{n}": np.nan for item in ("debt", "interest_expense", "current_debt") for n in range(history.LAGS)}
    found = verdicts(market(company(**none)))
    assert states(found["Quality"])["debt"] == states(found["Quality"])["interest"] == s.PASSED
    line = next(x for x in found["Quality"].lines if x.check.key == "interest")
    assert line.check.text(line.value) == "no debt"
    # interest without a debt line means that the debt has another name
    hidden = company(**{k: v for k, v in none.items() if not k.startswith("interest")})
    assert states(verdicts(market(hidden))["Quality"])["debt"] == s.NO_DATA


def test_years_are_decided_only_when_the_open_ones_do_not_matter():
    years = pd.DataFrame([[1, 1, 1, 1, np.nan], [1, 1, 1, np.nan, np.nan], [0, 0, np.nan, 1, 1], [1, 1, 1, 1, 0]])
    assert s._good_years(years, 4).tolist()[0] == 4 and np.isnan(s._good_years(years, 4)[1])
    assert s._good_years(years, 4)[2] == 2 and s._good_years(years, 4)[3] == 4


def test_no_dividend_is_not_a_failed_style():
    verdict = verdicts(market(company(dividend_rate=np.nan, dividend_years=0.0)))["Dividends"]
    assert not verdict.applies and not verdict.enough and panel.short_text(verdict) == "Pays no dividend"


def test_utilities_may_pay_more():
    rich = {"dividends_paid_0": 450.0}  # 75 % of profit
    assert states(verdicts(market(company("Utilities", **rich), scheme="Utilities"))["Dividends"])["payout"] == s.PASSED
    assert states(verdicts(market(company(**rich)))["Dividends"])["payout"] == s.FAILED


def test_a_fallen_business():
    found = verdicts(market(company(revenue_0=2_000.0, operating_income_0=100.0)), own={s.INSIDERS: 0.0})["Turnaround"]
    got = states(found)
    assert got["fallen"] == got["below_high"] == got["quarters"] == s.PASSED and got["insiders"] == s.FAILED


def test_the_middle_needs_five_companies():
    alone = s.evaluate(market(company()).iloc[:3]).company("C0")
    assert {x.check.key: x.state for x in alone[0].lines}["pe"] == s.NO_DATA


def test_summary_agrees_with_the_single_companies():
    table = pd.concat([market(company(), company(net_income_0=-5.0), company(capex_0=np.nan)),
                       market(company(sm.BANKS), scheme=sm.BANKS).add_prefix("B", axis=0), market(company("Real Estate"), scheme="Real Estate").add_prefix("R", axis=0)])
    found = s.evaluate(table)
    for symbol in table.index:
        for verdict in found.company(symbol):
            row = found.summary(verdict.style).loc[symbol]
            assert (row["passed"], row["known"], row["checks"]) == (verdict.count(s.PASSED), len(verdict.lines) - verdict.count(s.NO_DATA), len(verdict.lines))
            assert (row["enough"], row["fits"]) == (verdict.enough, verdict.fits), (symbol, verdict.style)


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
def test_shares_find_their_split_basis():
    ends = [pd.Timestamp(f"{y}-12-31") for y in (2025, 2024, 2023, 2022)]
    splits = [["2024-06-01", 10.0]]
    # 2024 and 2023 were repeated after the split, 2022 was not
    assert history.adjusted_shares([1_000, 1_020, 1_040, 106], ends, splits, 990) == [1_000, 1_020, 1_040, 1_060]
    assert history.adjusted_shares([1_000, np.nan, 104, 106], ends, splits, 990)[2:] == [1_040, 1_060]
    assert np.isnan(history.adjusted_shares([1_000, 1_020_000], ends, [], 990)[1])  # thousands instead of shares


def test_prices_become_a_dividend_record():
    close = [[f"{y}-{m:02d}", 100.0 + (y - 2016) * 10] for y in range(2016, 2027) for m in range(1, 13)]
    dividends = [[f"{y}-{m:02d}-01", 0.5 + 0.05 * (y - 2016)] for y in range(2016, 2027) for m in (2, 5, 8, 11)]
    row = history._of_prices({"close": close, "dividends": dividends, "splits": []}, TODAY)
    assert row["dividend_years"] == 10 and row["high_3y"] == 200 and row["dividend_growth_5y"] == pytest.approx((1.0 / 0.75) ** 0.2 - 1)
    dividends[20][1] = 0.1
    dividends[21:24] = [[d, 0.1] for d, _ in dividends[21:24]]
    assert history._of_prices({"close": close, "dividends": dividends, "splits": []}, TODAY)["dividend_years"] == 5
    young = history._of_prices({"close": close[-12:], "dividends": [], "splits": []}, TODAY)
    assert young["high_3y"] is None and not young["pays"] and young["dividend_years"] == 0


def test_quarters_against_the_year_before():
    rows = [(1, "2026-09-30", 12), (1, "2026-06-30", 11), (1, "2025-09-27", 10), (1, "2025-06-28", 10),  # both better
            (2, "2026-09-30", 9), (2, "2026-06-30", 11), (2, "2025-09-30", 10), (2, "2025-06-30", 10),  # one
            (3, "2026-09-30", 9), (3, "2025-09-30", 8),  # one pair only
            (4, "2025-12-31", 9), (4, "2025-09-30", 9), (4, "2024-12-31", 8), (4, "2024-09-30", 8)]  # stale
    facts = pd.DataFrame(rows, columns=["cik", "period_end", "value"]).assign(item="quarter_net_income")
    facts["period_end"] = pd.to_datetime(facts["period_end"])
    assert history._quarters(facts, "quarter_net_income", TODAY)["better"].to_dict() == {1: 2.0, 2: 1.0}


def test_only_what_the_snapshot_lacks_is_requested():
    specs = history.frame_specs(TODAY)
    there = {(x.concept, x.period) for x in sources.frame_specs(TODAY)}
    asked = [(x.concept, x.period) for x in specs]
    assert not there & set(asked) and len(asked) == len(set(asked))
    assert ("Revenues", "CY2017") in asked and ("SalesRevenueNet", "CY2017") in asked and ("OperatingIncomeLoss", "CY2026Q3") in asked


@pytest.fixture
def loaded():
    """Two companies, one of them with a split, written into the files the application reads."""
    row = {"name": "Alpha", "sector": "Industrials", "price": 50.0, "market_cap": 5_000.0, "secondary_class": False, "illiquid": False,
           "no_fundamentals": False, "fiscal_year_end": "2025-12-31", "dividend_rate": 1.0, "revenue_0": 9.0}
    UniverseStore().save_snapshot("2026-12-22", [{**row, "symbol": "AAPL", "cik": 1}, {**row, "symbol": "NONE", "cik": 2, "illiquid": True}])
    for store, years in ((UniverseStore(), range(2022, 2026)), (history.store(), range(2015, 2022))):
        for year in years:
            store.save_frame("Revenues", f"CY{year}", "revenue", 0, [(1, f"{year}-12-31", 100.0 * (year - 2000))])
            store.save_frame("Shares", f"CY{year}", "diluted_shares", 0, [(1, f"{year}-12-31", 100.0 if year >= 2018 else 25.0)])
    close = [[f"{y}-{m:02d}", 40.0] for y in range(2015, 2027) for m in range(1, 13)]
    history.store().save_price_stats("2027-01", {"AAPL": {"close": close, "dividends": [], "splits": [["2019-06-01", 4.0]]}})


def test_ten_years_come_from_both_files(loaded):
    table = history.table(UniverseStore().load_snapshot(), TODAY)
    assert list(table.index) == ["AAPL"]
    row = table.loc["AAPL"]
    assert row["revenue_0"] == 2_500 and row["revenue_10"] == 1_500 and row["shares_10"] == 100 and row["year_price_9"] == 40


def test_loading_stops_when_yahoo_refuses_and_continues_later(loaded, monkeypatch):
    rows = [{"name": f"S{i}", "sector": "Industrials", "price": 1.0, "market_cap": 1.0, "secondary_class": False, "illiquid": False,
             "no_fundamentals": False, "fiscal_year_end": "2025-12-31", "symbol": f"S{i}", "cik": i} for i in range(1, 9)]
    snapshot = pd.DataFrame(rows).set_index("symbol")
    asked = []

    def prices(batch, _):
        asked.append(list(batch))
        if len(asked) in (2, 3):
            return pd.DataFrame()
        return pd.concat({("Close", x): pd.Series([1.0], index=[pd.Timestamp("2026-12-01")]) for x in batch}, axis=1)
    monkeypatch.setattr(history, "frame_specs", lambda today: [])
    monkeypatch.setattr(history, "fetch_prices", prices)
    monkeypatch.setattr(sources, "PRICE_BATCH", 2)
    monkeypatch.setattr(history, "SECONDS_PER_BATCH", 0.0)
    assert history.refresh(snapshot, TODAY)["without_prices"] == 6 and len(asked) == 3
    history.refresh(snapshot, TODAY)
    assert asked[3:] == [["S3", "S4"], ["S5", "S6"], ["S7", "S8"]]


def test_latest_value_of_ours_has_an_age_limit():
    for day, fair in (("2026-09-10", 10.0), ("2026-12-10", 12.0)):
        history_store.record("AAA", {"current_price": 9.0, "value_per_share": fair}, day)
    history_store.record("OLD", {"current_price": 9.0, "value_per_share": 9.0}, "2026-01-10")
    assert history_store.latest_values(120, TODAY)["fair_value"].to_dict() == {"AAA": 12.0}


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
@pytest.fixture
def evaluated(monkeypatch):
    table = market(company("Technology"), scheme="Technology").rename(index={"C0": "AAPL"})
    table.attrs["as_of"] = "2026-12-22"
    monkeypatch.setattr(panel, "market_table", lambda: table)
    monkeypatch.setattr(panel, "market_styles", lambda: s.evaluate(table))


def test_panel_and_passport(evaluated):
    at = open_company("AAPL")
    assert not [*at.exception, *at.error, *at.warning]
    text = " ".join(m.value for m in at.markdown)
    assert "**Quality**: 7 of 7" in text and "**Dividends**: 6 of 6" in text
    block = passport.styles_block("ZZZZ", {}, {})
    assert "not in the market list" in block.lines[0] and not block.data


def test_styles_say_what_to_load(monkeypatch):
    found, problem = panel.company_styles("AAPL", {}, {})
    assert not found and "Load" in problem.title()


def test_checks_table(evaluated, monkeypatch):
    monkeypatch.setattr(panel, "base_valuation", lambda *_: {"value_per_share": 100.0, "current_price": 50.0})
    found, _ = panel.company_styles("AAPL", {}, {})
    table = panel.checks_table(found[0]).set_index("Check")
    row = table.loc["Our value above the price by more than the usual miss"]
    assert row["Figure"] == "100.0%" and row["Needed"] == "at least 53.0%" and "Passed" in row["Result"]
    turnaround = panel.checks_table(found[4]).set_index("Check")
    assert turnaround.at["Insiders bought with their own money", "Result"].endswith(s.NO_DATA)


def test_an_unsorted_balance_sheet_says_nothing_about_debt_due():
    """Property owners do not split their balance sheet: no line for debt due is a gap there, not zero."""
    silent = {f"current_debt_{n}": np.nan for n in range(history.LAGS)}
    sorted_out = s.Market(market(company(**silent))).due()["C0"]
    gap = s.Market(market(company(**silent, **{f"current_liabilities_{n}": np.nan for n in range(history.LAGS)}))).due()["C0"]
    assert sorted_out == 0 and np.isnan(gap)


def test_companies_without_dilution_use_their_plain_share_count(loaded):
    db = history.store()
    with db._connect() as connection:
        connection.execute("DELETE FROM facts WHERE item='diluted_shares'")
    with UniverseStore()._connect() as connection:
        connection.execute("DELETE FROM facts WHERE item='diluted_shares'")
    for year in range(2015, 2026):
        db.save_frame("Basic", f"CY{year}", "basic_shares", 0, [(1, f"{year}-12-31", 90.0)])
    table = history.table(UniverseStore().load_snapshot(), TODAY)
    assert table.at["AAPL", "shares_0"] == 90


def test_the_market_table_is_kept_on_disk_until_something_changes(loaded, monkeypatch):
    """Banks are in it, whose sector figures use the same column names as the ten years."""
    snapshot = UniverseStore().load_snapshot()
    snapshot["sector"] = "Financials"
    UniverseStore().save_snapshot("2026-12-22", snapshot.reset_index().to_dict("records"))
    monkeypatch.setattr(market_history.styles, "with_scheme", lambda table: table.assign(scheme=sm.BANKS))
    for store, item in ((history.store(), "goodwill"), (sm.store(), "goodwill")):
        store.save_frame("Goodwill", "CY2025Q4I", item, 0, [(1, "2025-12-31", 10.0)])
    read = market_history._history_table.__wrapped__
    first = read(1.0, 1.0, 1.0, "2027-01-01")
    assert first.attrs["as_of"] == read(1.0, 1.0, 1.0, "2027-01-02").attrs["as_of"] == "2026-12-22"
    assert list(first.index) == ["AAPL"] and first.at["AAPL", "scheme"] == sm.BANKS
    monkeypatch.setattr(market_history, "_build_table", lambda: pd.DataFrame({"new": [1]}, index=["AAPL"]))
    assert "scheme" in read(1.0, 1.0, 1.0, "2027-01-15") and "new" in read(1.0, 2.0, 1.0, "2027-01-15")
