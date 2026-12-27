"""What the market price implies (SPEC AC53.1-AC53.4)."""

import pandas as pd
import pytest

from StockAnalysisSystem.src.config import normalize_sector
from StockAnalysisSystem.src.models import implied
from StockAnalysisSystem.src.models.implied import Implied, average_growth, expectations, past_growth, solve
from StockAnalysisSystem.src.pages.company_analysis import expectations_panel as panel
from StockAnalysisSystem.src.valuation.sector_factor import ValuationFactory
from StockAnalysisSystem.src.valuation.sector_specific.common import run_revenue_dcf, series_by_period
from StockAnalysisSystem.src.valuation.sector_specific.real_estate import _outside_ffo, ffo_per_share_history
from StockAnalysisSystem.tests.app_driver import open_company

#: The method each kind of company is solved on, in the order of the module
SOLVED = ("excess_return", "regulated_asset_base", *implied.CASH_FLOW_METHODS)


def answers_for(company, factor=None):
    """
    Answers of a company at its own price, or at ``factor`` times the value of the solved method.

    Only the price to explain changes: a new price in the data would also move the weights of the discount rate.
    """
    factory, info = ValuationFactory(), company["company_info"]
    ticker, sector, data = company["ticker"], normalize_sector(info["sector"]), company["financial_data"]
    model = factory.get_valuation_model(sector, info.get("industry"))
    subsector = factory.get_default_subsector(ticker, sector, data, info)
    base = factory.get_company_valuation(ticker, sector=sector, subsector=subsector, financial_data=data)
    run = (factory, ticker, sector, subsector, data)
    if factor is not None:
        value = next(implied.method_value(base["valuation_methods"][key]) for key in SOLVED
                     if key in base["valuation_methods"])
        if value is None:
            return [], run
        base = {**base, "current_price": value * factor}
    return expectations(factory, model, ticker, sector, subsector, data, base), run


# --- search ---------------------------------------------------------------
def test_solution_nearest_to_the_start_is_taken_and_counted():
    found = solve(lambda x: (x - 0.1) ** 2 * 100 + 1, -0.1, 0.3, 0.2, 2.0)  # two crossings: 0.0 and 0.2
    assert found["needed"] == pytest.approx(0.2, abs=1e-3)
    assert found["count"] == 2 and found["reason"] is None


@pytest.mark.parametrize("value_of, reason", [
    (lambda x: 5 + x, "below"), (lambda x: 50 + x, "above"), (lambda x: 5.0 if x < 0.1 else 20.0, "jump"),
    (lambda x: None, "none")])
def test_a_price_out_of_reach_is_explained(value_of, reason):
    found = solve(value_of, 0.0, 0.3, 0.05, 10.0)
    assert found["needed"] is None and found["reason"] == reason


def test_missing_values_inside_the_range_do_not_stop_the_search():
    found = solve(lambda x: None if x < 0.1 else 100 * x, 0.0, 0.3, 0.05, 20.0)
    assert found["needed"] == pytest.approx(0.2, rel=0.005)


# --- models -----------------------------------------------------------------
def test_growth_at_the_solution_gives_the_price(aapl):
    (growth, margin), (factory, ticker, sector, subsector, data) = answers_for(aapl, 1.3)
    assert growth.kind == "growth" and growth.needed > growth.base
    result = factory.get_company_valuation(ticker, sector=sector, subsector=subsector, financial_data=data, methods=["dcf"],
                                           revenue_growth=growth.needed)
    assert result["valuation_methods"]["dcf"]["value_per_share"] == pytest.approx(growth.price, rel=0.005)
    assert growth.needed == pytest.approx(growth.needed_average[5])  # five years of high growth, then the fade
    assert growth.needed_average[5] > growth.needed_average[10] > growth.base_average[10]
    assert margin.kind == "margin" and margin.needed > margin.base


def test_growth_below_ours_when_the_price_is_lower(aapl):
    (growth, margin), _ = answers_for(aapl, 0.8)
    assert growth.needed < growth.base and margin.needed < margin.base


def test_margin_at_the_solution_gives_the_price(aapl):
    """Cash flows scaled to the needed margin give the price: checked with the projections of the model itself."""
    (_, margin), (factory, ticker, sector, subsector, data) = answers_for(aapl, 1.3)
    dcf = factory.get_company_valuation(ticker, sector=sector, subsector=subsector, financial_data=data,
                                        methods=["dcf"])["valuation_methods"]["dcf"]
    scale = margin.needed / margin.base
    claims = dcf["equity_value"] - dcf["enterprise_value"]
    business = scale * (dcf["present_value_fcf"] + dcf["present_value_terminal"])
    assert (business + claims) / dcf["shares_outstanding"] == pytest.approx(margin.price, rel=0.005)


def test_price_equal_to_the_model_needs_our_own_assumptions(any_synthetic_company):
    answers, _ = answers_for(any_synthetic_company, 1.0)
    if not answers:
        pytest.skip("the solved method gives no value for this company")
    for answer in answers:
        if answer.kind == "ffo" or answer.kind == "cap_rate":  # two methods with values of their own: not both equal the price
            assert (answer.needed is None) == bool(answer.problem)
        elif answer.low <= answer.base <= answer.high:
            assert answer.problem is None, answer
            assert answer.value == pytest.approx(answer.price, rel=0.005)
            assert answer.needed == pytest.approx(answer.base, abs=0.01) or answer.note


def test_price_out_of_reach_names_the_limit(aapl):
    (growth, margin), _ = answers_for(aapl, 40)
    assert growth.needed is None and "does not reach the price" in growth.problem and "60%" in growth.problem
    assert margin.needed is None and "does not reach the price" in margin.problem


def test_a_method_without_a_positive_value_does_not_name_zero_dollars():
    answer = Implied("growth", "Growth", "DCF", 0.1, 0.0, 10.0, -0.1, 0.6)
    implied._describe(answer, solve(lambda x: 0.0, -0.1, 0.6, 0.1, 10.0))
    assert "no positive value" in answer.problem and "$" not in answer.problem


def test_the_same_problem_is_said_once(aapl, monkeypatch):
    for name in ("_solved", "_margin"):
        monkeypatch.setattr(implied, name, lambda *args: Implied("x", "", "DCF", None, None, 10.0, 0, 1, problem="No value."))
    answers, _ = answers_for(aapl, 1.3)
    assert len(answers) == 1


def test_banks_get_a_return_on_equity(make_company):
    answers, (factory, ticker, sector, subsector, data) = answers_for(make_company("bank"), 1.1)
    assert [a.kind for a in answers] == ["roe"]
    result = factory.get_company_valuation(ticker, sector=sector, subsector=subsector, financial_data=data,
                                           methods=["excess_return"], sustainable_roe=answers[0].needed)
    assert result["valuation_methods"]["excess_return"]["value_per_share"] == pytest.approx(answers[0].price, rel=0.005)


def test_real_estate_is_solved_on_ffo_and_cap_rate(make_company):
    reit = make_company("reit")
    answers, (factory, ticker, sector, subsector, data) = answers_for(reit)
    assert [a.kind for a in answers] == ["ffo", "cap_rate"] and answers[0].unit == "multiple"
    for answer, method, name in ((answers[0], "ffo_multiple", "ffo_multiple"), (answers[1], "nav", "cap_rate")):
        if answer.needed is None:
            assert "does not reach" in answer.problem or "stays above" in answer.problem
            continue
        result = factory.get_company_valuation(ticker, sector=sector, subsector=subsector, financial_data=data, methods=[method],
                                               **{name: answer.needed})
        assert result["valuation_methods"][method]["value_per_share"] == pytest.approx(answer.price, rel=0.005)
    assert any(a.needed is not None for a in answers)


def test_out_of_range_multiple_is_not_written_as_a_percentage():
    answer = Implied("ffo", "Price per dollar of FFO", "P/FFO", 15.0, 50.0, 900.0, 5, 35, unit="multiple")
    implied._describe(answer, solve(lambda x: 3 * x, 5, 35, 15, 900.0))
    assert "between 5x and 35x" in answer.problem


def test_ffo_per_share_of_a_year(make_company):
    data = make_company("reit")["financial_data"]
    history = ffo_per_share_history(data)
    income, flows = data["income_statement"], data["cash_flow"]
    gains, impairments = _outside_ffo(income, flows, history.index[-1])
    expected = (series_by_period(income, "net_income_common").iloc[-1] + series_by_period(flows, "cash_flow_depreciation").iloc[-1]
                - (gains or 0) + abs(impairments or 0)) / series_by_period(income, "diluted_shares").iloc[-1]
    assert history.is_monotonic_increasing or len(history) > 1
    assert history.iloc[-1] == pytest.approx(expected)
    without = {**data, "income_statement": income.drop(index=[i for i in income.index if "Shares" in str(i)])}
    fallback, year_end = ffo_per_share_history(without), series_by_period(data["balance_sheet"], "shares_outstanding")
    assert len(fallback) == len(history) - 1  # the first year has no opening share count
    assert fallback.iloc[-1] * year_end.iloc[-2:].mean() == pytest.approx(
        history.iloc[-1] * series_by_period(income, "diluted_shares").iloc[-1])


# --- how long growth must last -------------------------------------------------
def run_dcf(rates, elapsed=0.4):
    dcf = run_revenue_dcf(1000.0, rates, [0.2] * len(rates), 0.08, 0.02, elapsed)
    return {**dcf, "equity_value": dcf["enterprise_value"] - 300, "value_per_share": (dcf["enterprise_value"] - 300) / 10,
            "discount_rate": 0.08}


@pytest.mark.parametrize("fade, elapsed", [([0.08, 0.06, 0.04, 0.02], 0.4), ([0.08, 0.05, 0.02], None), ([0.02], 0.9)])
@pytest.mark.parametrize("pace", [1, 5])
def test_more_years_equal_a_model_with_that_path(pace, fade, elapsed):
    """The shortcut gives the same value as the cash flow model run on the longer path."""
    ours, values = implied.longer_growth(run_dcf([0.10] * pace + fade, elapsed))
    assert ours == pace and len(values) == implied.MAX_YEARS - pace + 1
    for extra in (0, 1, 7, 25):
        assert values[extra] == pytest.approx(run_dcf([0.10] * (pace + extra) + fade, elapsed)["value_per_share"])


def test_no_years_without_a_positive_cash_flow_or_value():
    assert implied.longer_growth({}) is None
    result = run_dcf([0.1, 0.05, 0.02])
    assert implied.longer_growth({**result, "projections": [{**p, "fcf": -1.0} for p in result["projections"]]}) is None


def durations_for(company, factor, rates):
    _, (factory, ticker, sector, subsector, data) = answers_for(company)
    model = factory.get_valuation_model(sector, company["company_info"].get("industry"))
    base = factory.get_company_valuation(ticker, sector=sector, subsector=subsector, financial_data=data)
    key = next((k for k in implied.CASH_FLOW_METHODS if k in base["valuation_methods"]), None)
    value = implied.method_value(base["valuation_methods"][key]) if key else None
    return implied.durations(factory, model, ticker, sector, subsector, data,
                             {**base, "current_price": (value or 100.0) * factor}, rates)


def test_years_needed_reach_the_price_and_one_year_less_does_not(make_company):
    items = durations_for(make_company("industrial"), 1.5, {"Fast": 0.15, "Same": 0.15, "Too slow": 0.021, "Unknown": None, "Too fast": 3.0})
    assert [d.source for d in items] == ["Our model", "Fast"]
    for item in items:
        assert item.needed > item.ours
        assert item.values[item.needed - item.ours] >= item.price * 0.995 > item.values[item.needed - item.ours - 1]
    assert items[1].needed < items[0].needed


def test_years_when_the_price_is_low_or_out_of_reach(aapl, make_company):
    assert durations_for(aapl, 1.5, {}) == []  # our growth of the recorded Apple is not above the long-run rate
    company = make_company("industrial")
    assert (low := durations_for(company, 0.5, {})[0]).needed == low.ours
    assert "does not need more" in panel.duration_sentence(low)
    high = durations_for(company, 1000, {})[0]
    assert high.needed is None and "Even 40 years" in panel.duration_sentence(high)


@pytest.mark.parametrize("kind", ["bank", "reit", "utility"])
def test_no_years_for_companies_not_valued_on_growth(make_company, kind):
    assert durations_for(make_company(kind), 1.5, {"Fast": 0.15}) == []


def test_no_price_no_answer(aapl):
    factory = ValuationFactory()
    assert expectations(factory, factory.get_valuation_model("Technology"), "AAPL", "Technology", "hardware",
                        aapl["financial_data"], {"valuation_methods": {}}) == []


# --- company record ----------------------------------------------------------
def test_average_growth_goes_on_at_the_terminal_rate():
    assert average_growth([0.1, 0.1], 0.0, 2) == pytest.approx(0.1)
    assert average_growth([0.21], 0.0, 2) == pytest.approx(0.1)


def test_past_growth_takes_the_longer_source_only_where_needed():
    years = pd.to_datetime([f"{y}-12-31" for y in range(2015, 2026)])
    long = pd.Series([100 * 1.05 ** i for i in range(11)], index=years)
    short = pd.Series([100, 110, 121, 133.1], index=years[-4:])
    past = past_growth(short, long)
    assert past[3] == pytest.approx(0.10) and past[5] == pytest.approx(0.05) and past[10] == pytest.approx(0.05)
    assert past_growth(short, None) == {3: pytest.approx(0.10), 5: None, 10: None}


# --- words, chart, page ---------------------------------------------------------
def _answer(**changes):
    values = dict(kind="growth", label="Revenue growth in the first year", method="DCF", base=0.08, base_value=190.0,
                  price=250.0, low=-0.1, high=0.6, needed=0.15, value=250.0, base_average={5: 0.08, 10: 0.06},
                  needed_average={5: 0.15, 10: 0.11})
    return Implied(**{**values, **changes})


def test_sentence_names_the_share_and_its_sample():
    text = panel.growth_sentence(_answer(), 50e9)
    assert "**15.0%** in the first year" in text and "**11.0% a year**" in text
    assert "$25-100 billion" in text and "over 10 years (" in text and "periods of" in text


def test_sentence_without_a_base_rate_for_small_companies():
    assert "Of companies" not in panel.growth_sentence(_answer(), 5e8)


def test_ffo_sentence_counts_the_years():
    answer = Implied("ffo", "Price per dollar of FFO", "P/FFO", 22.0, 100.0, 121.0, 5, 35, needed=26.6, unit="multiple")
    text = panel.ffo_sentence(answer, 0.10)
    assert "**21% higher**" in text and "about 2 years" in text and "22.0x" in text
    assert "did not grow (-3.0% a year)" in panel.ffo_sentence(answer, -0.03)
    assert "already supports" in panel.ffo_sentence(Implied("ffo", "", "", 22.0, 130.0, 121.0, 5, 35, unit="multiple"), 0.1)
    assert "**26.6x**" in panel.simple_sentence(answer)


def test_duration_table_says_when_the_years_are_not_enough():
    items = [implied.Duration("Our model", 0.05, 100.0, 1, [50.0, 51.0]), implied.Duration("Analysts", 0.1, 100.0, 1, [101.0], 1),
             implied.Duration("X", 0.12, 100.0, 5, [50.0] * 9, 12)]
    table = panel.duration_table(items, 50e9)
    assert table["Years the price needs"].tolist() == ["More than 40", "1 or fewer", "12"]
    assert table.iloc[0, 3] != "No data" and panel.duration_table(items, 5e8).iloc[0, 3] == "No data"
    assert len(panel.duration_figure(items).data) == 3


def test_rows_have_shares_only_for_horizons_with_base_rates():
    rows = panel.growth_rows(_answer(), 50e9, {3: 0.04, 5: None, 10: 0.03}, {"0y": {"growth": 0.07}})
    labels = {r["label"]: r for r in rows}
    assert "Last 5 years" not in labels and labels["Last 3 years"]["share"] > 0.3
    assert labels["Analysts, this fiscal year"]["share"] is None
    fig = panel.ladder_figure(rows, "t", "x")
    assert {t.name for t in fig.data} == {panel.PRICE, panel.OURS, panel.PAST, panel.ANALYSTS}


@pytest.mark.parametrize("ticker, words", [("AAPL", "Growth"), ("JPM", "Long-run return on equity"),
                                           ("AAPL", "How long growth must last"), ("PLD", "Cap rate"),
                                           ("PLD", "Price per dollar of FFO"), ("NEE", "Growth of the regulated assets")])
def test_page_shows_the_question_of_the_sector(ticker, words):
    at = open_company(ticker, "Valuation", "Expectations")
    assert not at.exception
    assert any(words in m.value for m in at.markdown)
    assert "The price needs" in [m.label for m in at.metric]


def test_answers_do_not_touch_the_valuation(aapl):
    factory, data = ValuationFactory(), aapl["financial_data"]
    before = factory.get_company_valuation("AAPL", sector="Technology", financial_data=data)["value_per_share"]
    answers_for(aapl, 1.2)
    assert factory.get_company_valuation("AAPL", sector="Technology", financial_data=data)["value_per_share"] == before
    assert implied.TOLERANCE == 0.005
