"""Dividends, buybacks and their tab (offline, SPEC AC27.3)."""

import pandas as pd
import pytest

from StockAnalysisSystem.src.models import shareholder_returns as sr
from StockAnalysisSystem.tests.app_driver import open_company

TODAY = pd.Timestamp("2026-12-22")


def _quarterly(rates: dict) -> list:
    return [[f"{year}-{month:02d}-10", rate] for year, rate in rates.items() for month in (2, 5, 8, 11)]


def _history(rates: dict) -> dict:
    return sr.dividend_history(sr.payments_frame(_quarterly(rates)), TODAY)


def test_streak_growth_and_yearly_sums():
    found = _history({2021: 0.20, 2022: 0.20, 2023: 0.22, 2024: 0.24, 2025: 0.26, 2026: 0.28})
    assert found["raise_streak"] == 3 and found["no_cut_streak"] == 4  # 2026 is not complete yet
    assert found["growth"][1] == pytest.approx(0.26 / 0.24 - 1)
    assert found["growth"][3] == pytest.approx((0.26 / 0.20) ** (1 / 3) - 1)
    assert found["years"].at[2025, "regular"] == pytest.approx(1.04) and not found["years"].at[2026, "complete"]
    assert found["ttm"] == pytest.approx(1.12) and found["last_cut"] is None


def test_cut_and_suspension_end_the_streak():
    assert _history({2022: 0.5, 2023: 0.3, 2024: 0.3, 2025: 0.3})["last_cut"] == 2023
    gap = _history({2021: 0.5, 2023: 0.5, 2024: 0.6, 2025: 0.7})
    assert gap["last_cut"] == 2022 and gap["raise_streak"] == 2 and gap["no_cut_streak"] == 2
    stopped = _history({2022: 0.5, 2023: 0.5})
    assert not stopped["pays"] and stopped["last_cut"] == 2024 and stopped["raise_streak"] == 0


def test_moved_ex_date_is_not_a_raise_or_cut():
    rows = _quarterly({2022: 0.5, 2023: 0.5, 2024: 0.5, 2025: 0.5})
    rows[8][0] = "2023-12-30"  # five payments in 2023, three in 2024
    found = sr.dividend_history(sr.payments_frame(rows), TODAY)
    assert found["last_cut"] is None and found["raise_streak"] == 0 and found["no_cut_streak"] == 3


def test_special_dividend_is_separate():
    rows = [*_quarterly({2023: 0.5, 2024: 0.5, 2025: 0.5}), ["2024-12-20", 8.0]]
    found = sr.dividend_history(sr.payments_frame(rows), TODAY)
    assert found["years"].at[2024, "special"] == 8.0 and found["years"].at[2024, "regular"] == 2.0
    assert found["last_cut"] is None


def test_large_raise_is_not_special():
    rows = [["2025-06-10", 0.01], ["2025-09-11", 0.01], ["2025-12-04", 0.01], ["2026-03-11", 0.01],
            ["2026-06-04", 0.25], ["2026-09-10", 0.25], ["2026-12-02", 0.25]]
    assert not sr.payments_frame(rows)["special"].any() and not sr.payments_frame(rows[:5])["special"].any()
    late = sr.payments_frame([*_quarterly({2025: 1.3, 2026: 1.4}), ["2026-12-05", 30.0]])["special"]
    assert late.iloc[-1] and late.sum() == 1


def test_no_dividends():
    for empty in (None, [], [["bad", 1], ["2024-01-01", None], ["2024-01-01", 0]]):
        found = sr.dividend_history(sr.payments_frame(empty), TODAY)
        assert not found["pays"] and found["years"].empty and found["ttm"] == 0


def test_payout_ratios():
    years = pd.to_datetime(["2024-12-31", "2025-12-31"])
    table = sr.payout_table(pd.Series([100.0, -10.0], years), pd.Series([80.0, 50.0], years),
                            pd.Series([-40.0, -60.0], years), pd.Series([-60.0], years[:1]), pd.Series(dtype=float))
    assert table["payout_earnings"].iloc[0] == pytest.approx(0.4) and pd.isna(table["payout_earnings"].iloc[1])
    assert table["payout_fcf"].tolist() == pytest.approx([0.5, 1.2])
    assert table["total_payout_fcf"].iloc[0] == pytest.approx(1.25) and table["buybacks"].iloc[1] == 0
    texts = " ".join(t for _, t in sr.findings(_history({2025: 1}), table, {}))
    assert "with a loss" in texts and "120% of free cash flow" in texts


def test_eps_effect_is_exact():
    years = pd.to_datetime(["2022-12-31", "2025-12-31"])
    found = sr.eps_effect(pd.Series([100.0, 110.0], years), pd.Series([10.0, 8.0], years))
    assert found["eps_growth"] == pytest.approx((110 / 8) / (100 / 10) - 1)
    assert (1 + found["profit_growth"]) * (1 + found["share_effect"]) == pytest.approx(1 + found["eps_growth"])
    assert sr.eps_effect(pd.Series([-1.0, 5.0], years), pd.Series([10.0, 8.0], years)) == {}
    assert sr.eps_effect(pd.Series([1.0, 5.0], years), pd.Series([10.0, 100.0], years)) == {}  # split


@pytest.mark.parametrize("ticker, cash_flow_shown", [("AAPL", True), ("JPM", False)])
def test_tab(ticker, cash_flow_shown):
    at = open_company(ticker, "Management")
    assert any(s.value == "Payout and buybacks" for s in at.subheader)
    assert any(m.label == "Years of increases in a row" for m in at.metric)
    assert any("no meaning for banks" in c.value for c in at.caption) != cash_flow_shown


def test_projection_fades_past_growth_and_checks_the_payout():
    rising = _history({year: 0.20 * 1.08 ** (year - 2015) for year in range(2015, 2027)})
    found = sr.project_dividends(rising, payout_ratio=0.9)
    table = found["table"]
    assert found["start_growth"] == pytest.approx(0.08)
    assert (table["flat"] == found["base"]).all()
    growth = (table["growth"] / table["growth"].shift(1).fillna(found["base"]) - 1).tolist()
    assert growth[0] == pytest.approx(0.08) and growth[-1] == pytest.approx(sr.LONG_RUN_GROWTH)
    assert growth == sorted(growth, reverse=True)
    assert table["payout"].iloc[-1] == pytest.approx(0.9 * table["growth"].iloc[-1] / found["base"])
    assert "payout" not in sr.project_dividends(rising, float("nan"))["table"]


def test_projection_limits():
    fast = _history({year: 0.10 * 1.4 ** (year - 2020) for year in range(2020, 2027)})
    assert sr.project_dividends(fast)["start_growth"] == sr.MAX_START_GROWTH
    cut = sr.project_dividends(_history({2020: 0.5, 2021: 0.5, 2022: 0.5, 2023: 0.3, 2024: 0.4, 2025: 0.5, 2026: 0.6}))
    assert cut["recent_cut"] and "growth" not in cut["table"]
    young = sr.project_dividends(_history({2025: 0.5, 2026: 0.6}))
    assert not young["recent_cut"] and "growth" not in young["table"]
    assert sr.project_dividends(_history({2022: 0.5, 2023: 0.5})) == {}
