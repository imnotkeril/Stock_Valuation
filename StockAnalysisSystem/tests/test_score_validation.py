"""Historical test of the scorecard: nothing filed or traded later may leak into a date (offline)."""

import math

import numpy as np
import pandas as pd
import pytest

from StockAnalysisSystem.src.scoring import validation as v

D = pd.Timestamp


def _fact(end, value, filed, start=None, form="10-K"):
    return {"end": end, "val": value, "filed": filed, "form": form, **({"start": start} if start else {})}


def _payload(**concepts):
    return {"facts": {"us-gaap": {name: {"units": {unit: facts}} for name, (unit, facts) in concepts.items()}}}


def _facts(rows):
    frame = pd.DataFrame(rows, columns=v.FACT_COLUMNS)
    return frame.assign(period_end=pd.to_datetime(frame["period_end"]), filed=pd.to_datetime(frame["filed"]))


def test_only_annual_values_are_extracted_with_their_filing_date():
    rows = v.extract_facts(7, _payload(
        NetIncomeLoss=("USD", [
            _fact("2020-12-31", 10, "2021-02-20", "2020-01-01"),
            _fact("2020-12-31", 3, "2021-02-20", "2020-10-01"),  # quarter
            _fact("2020-12-31", 10, "2022-02-20", "2020-01-01"),  # repeated unchanged
            _fact("2020-12-31", 12, "2023-02-20", "2020-01-01"),  # restated
            _fact("2020-12-31", 99, "2021-05-01", "2020-01-01", form="8-K")]),
        Assets=("USD", [_fact("2020-12-31", 500, "2021-02-20"), _fact("2020-12-31", 1, "2021-03-01", "2020-01-01")]),
        SalesRevenueNet=("USD", [_fact("2012-12-31", 80, "2013-02-20", "2012-01-01"), _fact("2012-12-31", 1, "2013-02-20")])))
    assert [(r[1], r[4], r[5]) for r in rows] == [("revenue", "2013-02-20", 80.0), ("net_income", "2021-02-20", 10.0),
                                                 ("net_income", "2023-02-20", 12.0), ("total_assets", "2021-02-20", 500.0)]


def test_a_value_is_known_only_after_its_filing_date():
    facts = _facts([(1, "net_income", 0, "2020-12-31", "2021-02-20", 10.0), (1, "net_income", 0, "2020-12-31", "2023-02-20", 12.0),
                    (1, "net_income", 1, "2020-12-31", "2023-03-20", 77.0)])
    known = lambda day: v.known_facts(facts, D(day))["value"].tolist()  # noqa: E731
    assert known("2021-02-20") == [] and known("2021-02-21") == [10.0]
    assert known("2023-02-20") == [10.0]  # the restatement is not used before it was filed
    assert known("2024-01-01") == [12.0]  # preferred concept, newest filing


def test_shares_are_restated_for_later_splits_only():
    splits = pd.DataFrame({"AAA": [4.0, 2.0]}, index=[D("2021-06-01"), D("2023-06-01")])
    facts = _facts([(1, "diluted_shares", 0, "2020-12-31", "2021-02-20", 100.0), (1, "diluted_shares", 0, "2021-12-31", "2022-02-20", 410.0),
                    (1, "diluted_shares", 0, "2023-12-31", "2024-02-20", 830.0), (1, "revenue", 0, "2020-12-31", "2021-02-20", 5.0),
                    (2, "diluted_shares", 0, "2020-12-31", "2021-02-20", 50.0)])
    assert v.shares_on_todays_basis(facts, splits, {1: "AAA", 2: "BBB"})["value"].tolist() == [800.0, 820.0, 830.0, 5.0, 50.0]


def _prices(days=600, symbols=("AAA", "BBB"), growth=0.001):
    index = pd.bdate_range("2020-01-01", periods=days)
    close = pd.DataFrame({s: 100 * (1 + growth * (i + 1)) ** np.arange(days) for i, s in enumerate(symbols)}, index=index)
    return v.Prices(close, close.copy(), pd.DataFrame(0.0, index=index, columns=close.columns))


def test_market_state_ignores_later_prices():
    prices, position = _prices(), 300
    prices.dividends.iloc[[10, 200, 301], 0] = [9.0, 0.5, 9.0]  # only the middle one is within the year before
    state = v.market_state(prices, position)
    assert state.loc["AAA", "price"] == prices.close["AAA"].iloc[300]
    assert state.loc["AAA", "dividend_rate"] == 0.5
    assert state.loc["AAA", "momentum_12_1"] == pytest.approx(1.001 ** 231 - 1)  # from row 48 to row 279
    prices.close.iloc[301:], prices.total_return.iloc[301:] = 1.0, 1.0
    pd.testing.assert_frame_equal(v.market_state(prices, position), state)


def test_forward_return_starts_on_the_next_trading_day():
    prices = _prices()
    day = prices.close.index[300]
    assert v.forward_returns(prices.total_return, day, 63)["AAA"] == pytest.approx(1.001 ** 63 - 1)
    jump = prices.total_return.copy()
    jump.iloc[301:] *= 2  # overnight jump after the test date cannot be earned
    assert v.forward_returns(jump, day, 63)["AAA"] == pytest.approx(1.001 ** 63 - 1)
    assert v.forward_returns(prices.total_return, prices.close.index[-63], 63).empty


def test_snapshot_uses_price_and_shares_of_the_date():
    prices = _prices()
    facts = _facts([(1, "net_income", 0, "2020-12-31", "2021-02-20", 10.0), (1, "diluted_shares", 0, "2020-12-31", "2021-02-20", 10e6),
                    (2, "net_income", 0, "2020-12-31", "2021-02-20", 10.0), (2, "diluted_shares", 0, "2020-12-31", "2021-02-20", 1e6)])
    companies = pd.DataFrame({"cik": [1, 2], "sector": "Energy"}, index=["AAA", "BBB"])
    day = prices.close.index[320]
    snapshot = v.snapshot_at(day, facts, prices, companies)
    assert list(snapshot.index) == ["AAA"]  # BBB is below $300m
    assert snapshot.loc["AAA", "market_cap"] == pytest.approx(prices.close["AAA"].iloc[320] * 10e6)
    assert v.snapshot_at(D("2021-02-19"), facts, prices, companies).empty


def test_share_counts_in_the_wrong_unit_are_left_out():
    prices = _prices()
    facts = _facts([(1, item, 0, "2020-12-31", "2021-02-20", 10e9) for item in ("net_income", "diluted_shares")])
    companies = pd.DataFrame({"cik": [1], "sector": "Energy", "shares_now": 10e6}, index=["AAA"])
    day = prices.close.index[320]
    assert v.snapshot_at(day, facts, prices, companies).empty
    assert len(v.snapshot_at(day, facts, prices, companies.assign(shares_now=2e9))) == 1


def test_extreme_returns_are_capped():
    returns = pd.Series([*np.linspace(-0.5, 0.5, 199), 200.0])
    capped = v.cap_returns(returns)
    assert capped.max() < 1 and capped.iloc[50:150].equals(returns.iloc[50:150])
    assert v.cap_returns(pd.Series(dtype=float)).empty


def test_rank_ic_and_quintiles():
    score, returns = pd.Series(np.arange(200.0)), pd.Series(np.arange(200.0) ** 3)
    assert v.rank_ic(score, returns) == pytest.approx(1) and v.rank_ic(-score, returns) == pytest.approx(-1)
    assert math.isnan(v.rank_ic(score.head(50), returns))
    groups = v.quintile_returns(score, score)
    assert groups.tolist() == [19.5, 59.5, 99.5, 139.5, 179.5]


def test_newey_west_t_stat_by_hand():
    values = pd.Series([1.0, 2.0, 3.0, 2.0])
    # mean 2, deviations -1 0 1 0: variance 0.5, lag-1 autocovariance 0
    assert v.mean_t_stat(values, 0) == pytest.approx(2 / math.sqrt(0.5 / 4))
    assert v.mean_t_stat(values, 1) == pytest.approx(2 / math.sqrt(0.5 / 4))
    # 1 1 3 3: deviations -1 -1 1 1, variance 1, lag-1 autocovariance 0.25, weight 0.5 -> 1.25
    assert v.mean_t_stat(pd.Series([1.0, 1.0, 3.0, 3.0]), 1) == pytest.approx(2 / math.sqrt(1.25 / 4))


def test_summary_averages_over_dates():
    base = {"horizon": "12M", "score": "rating", "companies": 200, "average": 0.1, "q2": 0, "q3": 0, "q4": 0}
    rows = pd.DataFrame([{**base, "as_of": f"202{i}-06-30", "ic": ic, "q1": 0.0, "q5": ic} for i, ic in enumerate([0.1, -0.1, 0.3])])
    summary = v.summarise(rows).iloc[0]
    assert summary["ic"] == pytest.approx(0.1) and summary["spread"] == pytest.approx(0.1)
    assert summary["ic_positive"] == pytest.approx(2 / 3) and summary["dates"] == 3
