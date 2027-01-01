"""Beneish, Piotroski, Taffler, accruals and productivity (offline, SPEC AC27.5-27.6)."""

import pandas as pd
import pytest

from StockAnalysisSystem.src.models import earnings_quality as eq
from StockAnalysisSystem.src.models.bankruptcy_models import BankruptcyAnalyzer
from StockAnalysisSystem.tests.app_driver import open_company

YEARS = [pd.Timestamp("2025-12-31"), pd.Timestamp("2024-12-31")]


def _frame(rows: dict) -> pd.DataFrame:
    return pd.DataFrame(rows, index=YEARS, dtype=float).T


@pytest.fixture
def steady():
    """Two identical years: every Beneish index is 1."""
    return {
        "income_statement": _frame({"Total Revenue": [1000, 1000], "Gross Profit": [400, 400],
                                    "Net Income": [80, 80], "Pretax Income": [100, 100],
                                    "Selling General And Administration": [200, 200],
                                    "Reconciled Depreciation": [50, 50], "Diluted Average Shares": [10, 10]}),
        "balance_sheet": _frame({"Total Assets": [800, 800], "Current Assets": [300, 300], "Net PPE": [350, 350],
                                 "Accounts Receivable": [100, 100], "Current Liabilities": [200, 200],
                                 "Long Term Debt": [100, 100], "Inventory": [60, 60],
                                 "Total Liabilities Net Minority Interest": [400, 400]}),
        "cash_flow": _frame({"Operating Cash Flow": [120, 120]}),
    }


def test_beneish_of_a_steady_company(steady):
    found = eq.beneish_m_score(steady)
    weights = 0.920 + 0.528 + 0.404 + 0.892 + 0.115 - 0.172 - 0.327
    assert found["score"] == pytest.approx(-4.84 + weights + 4.679 * (80 - 120) / 800)
    assert found["flagged"] is False and not found["missing"] and not found["assumed"]


def test_beneish_indices_point_the_right_way(steady):
    income, balance = steady["income_statement"], steady["balance_sheet"]
    income.loc["Gross Profit", YEARS[0]] = 300  # margin 40 % -> 30 %
    balance.loc["Accounts Receivable", YEARS[0]] = 200
    income.loc["Reconciled Depreciation", YEARS[0]] = 25
    parts = eq.beneish_m_score(steady)["components"]
    assert parts["GMI"] == pytest.approx(4 / 3) and parts["DSRI"] == pytest.approx(2) and parts["DEPI"] > 1
    steady["cash_flow"].loc["Operating Cash Flow", YEARS[0]] = -300
    assert eq.beneish_m_score(steady)["flagged"] is True


def test_beneish_gaps(steady):
    steady["income_statement"] = steady["income_statement"].drop("Selling General And Administration")
    found = eq.beneish_m_score(steady)
    assert found["assumed"] == ["SGAI"] and found["score"] is not None
    steady["balance_sheet"] = steady["balance_sheet"].drop("Accounts Receivable")
    found = eq.beneish_m_score(steady)
    assert found["score"] is None and found["missing"] == ["DSRI"] and found["flagged"] is None
    assert eq.beneish_m_score({})["score"] is None


def test_piotroski_counts_checks(steady):
    found = eq.piotroski_f_score(steady)
    passed = {c["name"] for c in found["checks"] if c["passed"]}
    assert found["score"] == 5 and passed == {
        "Net income is positive", "Operating cash flow is positive", "Cash flow exceeds net income",
        "Debt relative to assets did not rise", "No new shares were issued"}
    steady["income_statement"].loc["Diluted Average Shares", YEARS[0]] = 11
    steady["income_statement"].loc["Gross Profit", YEARS[0]] = 450
    names = {c["name"]: c["passed"] for c in eq.piotroski_f_score(steady)["checks"]}
    assert names["No new shares were issued"] is False and names["Gross margin improved"] is True


def test_piotroski_uses_year_end_shares_and_reports_gaps(steady):
    steady["income_statement"] = steady["income_statement"].drop("Diluted Average Shares")
    found = eq.piotroski_f_score(steady)
    assert found["score"] is None and (found["passed"], found["known"]) == (4, 8)
    steady["balance_sheet"].loc["Ordinary Shares Number"] = [9.0, 10.0]
    assert eq.piotroski_f_score(steady)["score"] == 5


def test_taffler_by_hand(steady):
    found = BankruptcyAnalyzer().calculate_taffler_score(steady, "Industrials")
    interval = (300 - 60 - 200) / ((1000 - 100 - 50) / 365)
    assert found["score"] == pytest.approx(3.20 + 12.18 * 0.5 + 2.5 * 0.75 - 10.68 * 0.25 + 0.029 * interval)
    assert found["assessment"] == "safe"
    assert BankruptcyAnalyzer().calculate_taffler_score(steady, "Financials")["applicable"] is False


def test_taffler_does_not_enter_the_overall_assessment(steady):
    assert set(BankruptcyAnalyzer().get_comprehensive_risk_assessment(steady, "Industrials")["models"]) == {
        "altman_z_score", "springate", "zmijewski"}


def test_accruals_and_productivity(steady):
    assert eq.accruals_ratio(steady) == pytest.approx(-0.05)
    found = eq.productivity(steady, 50)
    assert found["revenue_per_employee"] == 20 and found["asset_turnover"] == pytest.approx(1.25)
    assert eq.productivity(steady, None)["revenue_per_employee"] is None
    assert eq.turnover_history(steady)["Revenue / fixed assets"].iloc[-1] == pytest.approx(1000 / 350)
    assert eq.turnover_history({}) == {}


def test_real_company(aapl):
    data = aapl["financial_data"]
    assert -4 < eq.beneish_m_score(data)["score"] < -1.78
    assert eq.piotroski_f_score(data)["score"] is not None


@pytest.mark.parametrize("ticker, shown", [("AAPL", True), ("JPM", False)])
def test_risk_tab(ticker, shown):
    at = open_company(ticker, "Risk", "Financial Health")
    assert any(m.label == "Beneish M-score" for m in at.metric) is shown
    assert any(m.label == "Revenue per employee" for m in at.metric)
