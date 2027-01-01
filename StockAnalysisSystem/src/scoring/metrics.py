"""
Factor metrics computed from universe snapshot rows (all companies at once).

A missing input gives a missing metric, never zero. Ratios with a meaningless denominator
(negative equity, no revenue) are missing too.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

DEFAULT_TAX_RATE = 0.21

#: key -> (label, kind, higher is better, explanation). Kinds: percent (fraction), multiple, ratio, score.
METRIC_INFO: Dict[str, tuple] = {
    "roe": ("ROE", "percent", True, "Net income / average equity"),
    "roa": ("ROA", "percent", True, "Net income / average assets"),
    "roic": ("ROIC", "percent", True, "Operating income after 21 % tax / (debt + equity - cash)"),
    "gross_profitability": ("Gross profit / assets", "percent", True, "Gross profit / average assets"),
    "operating_margin": ("Operating margin", "percent", True, "Operating income / revenue"),
    "net_margin": ("Net margin", "percent", True, "Net income / revenue"),
    "earnings_yield": ("Earnings yield", "percent", True, "Net income / market cap"),
    "ffo_yield": ("FFO yield (approx.)", "percent", True, "(Net income + depreciation) / market cap"),
    "fcf_yield": ("FCF yield", "percent", True, "(Operating cash flow - capex) / market cap"),
    "book_to_price": ("Book / price", "ratio", True, "Equity / market cap"),
    "ebit_ev": ("EBIT / EV", "percent", True, "Operating income / enterprise value"),
    "sales_ev": ("Sales / EV", "ratio", True, "Revenue / enterprise value"),
    "revenue_growth_3y": ("Revenue growth 3Y", "percent", True, "Annual growth over three years"),
    "profit_growth_3y": ("Profit growth 3Y / assets", "percent", True,
                         "Change of net income over three years / average assets (works for losses too)"),
    "margin_change_3y": ("Net margin change 3Y", "percent", True, "Net margin now minus three years ago"),
    "forward_eps_growth": ("Expected EPS growth", "percent", True, "Analysts' next-year EPS / trailing EPS - 1"),
    "debt_to_assets": ("Debt / assets", "percent", False, "Interest-bearing debt / total assets"),
    "interest_coverage": ("Interest coverage", "multiple", True, "Operating income / interest expense"),
    "current_ratio": ("Current ratio", "ratio", True, "Current assets / current liabilities"),
    "equity_to_assets": ("Equity / assets", "percent", True, "Equity / total assets"),
    "volatility_1y": ("Volatility 1Y", "percent", False, "Annualised standard deviation of daily returns"),
    "roa_volatility": ("Earnings variability", "percent", False,
                       "Standard deviation of net income / assets over three to four years"),
    "dividend_yield": ("Dividend yield", "percent", True, "Annual dividend / price (0 when none is paid)"),
    "net_buyback_yield": ("Net buyback yield", "percent", True, "(Buybacks - shares issued) / market cap"),
    "share_change_1y": ("Share count change 1Y", "percent", False, "Change of diluted shares"),
    "accruals": ("Accruals", "percent", False, "(Net income - operating cash flow) / average assets"),
    "cash_return": ("Cash return on assets", "percent", True, "Operating cash flow / average assets"),
    "piotroski": ("Piotroski F-score", "score", True, "Nine yes/no checks of improving fundamentals (0-9)"),
    "momentum_12_1": ("Momentum 12-1", "percent", True, "Return over 12 months without the last month"),
    "price_to_200d": ("Price vs 200-day average", "percent", True, "Price / 200-day average - 1"),
    "from_high_52w": ("Distance from 52-week high", "percent", True, "Price / 52-week high - 1"),
}


def _positive(series: pd.Series) -> pd.Series:
    return series.where(series > 0)


def _average(now: pd.Series, before: pd.Series) -> pd.Series:
    """Average of two year-ends, or the latest one when the earlier is missing."""
    return now.add(before.fillna(now)) / 2


def _piotroski(get, roa: pd.Series, roa_before: pd.Series) -> pd.Series:
    """F-score, only when all nine checks can be computed."""
    def leverage(lag: int) -> pd.Series:
        return get(f"debt_{lag}") / _positive(get(f"total_assets_{lag}"))

    def liquidity(lag: int) -> pd.Series:
        return get(f"current_assets_{lag}") / _positive(get(f"current_liabilities_{lag}"))

    def gross_margin(lag: int) -> pd.Series:
        return get(f"gross_profit_{lag}") / _positive(get(f"revenue_{lag}"))

    def turnover(lag: int) -> pd.Series:
        return get(f"revenue_{lag}") / _positive(get(f"total_assets_{lag}"))

    cash = get("operating_cash_flow_0")
    pairs = [
        (get("net_income_0"), 0.0), (cash, 0.0), (roa, roa_before), (cash, get("net_income_0")),
        (-leverage(0), -leverage(1)), (liquidity(0), liquidity(1)),
        (-get("diluted_shares_0"), -get("diluted_shares_1") * 1.001),  # 0.1 % tolerance for rounding
        (gross_margin(0), gross_margin(1)), (turnover(0), turnover(1)),
    ]
    total = pd.Series(0.0, index=roa.index)
    for number, (left, right) in enumerate(pairs):
        right = right if isinstance(right, pd.Series) else pd.Series(right, index=left.index)
        # leverage and share count pass when they did not get worse
        passed = left >= right if number in (4, 6) else left > right
        total += passed.astype(float).where(left.notna() & right.notna())
    return total


def _numbers(data: pd.DataFrame, column: str) -> pd.Series:
    if column not in data.columns:
        return pd.Series(np.nan, index=data.index, dtype=float)
    return pd.to_numeric(data[column], errors="coerce").astype(float)


def with_debt_and_gross_profit(snapshot: pd.DataFrame, lags: int = 4) -> pd.DataFrame:
    """A copy with ``debt_<lag>`` added and ``gross_profit_<lag>`` filled from revenue and its cost."""
    data, added = snapshot.copy(), {}

    def get(column: str) -> pd.Series:
        return _numbers(data, column)

    for lag in range(lags):
        parts = get(f"long_term_debt_{lag}").fillna(get(f"long_term_debt_total_{lag}"))
        short = get(f"current_debt_{lag}").fillna(get(f"short_term_borrowings_{lag}"))
        added[f"debt_{lag}"] = parts.add(short, fill_value=0)  # missing only when both are missing
        reported = get(f"gross_profit_{lag}")
        added[f"gross_profit_{lag}"] = reported.fillna(get(f"revenue_{lag}") - get(f"cost_of_revenue_{lag}"))
    return pd.concat([data.drop(columns=[c for c in added if c in data.columns]), pd.DataFrame(added, index=data.index)], axis=1)


def compute_metrics(snapshot: pd.DataFrame) -> pd.DataFrame:
    """Factor metrics (columns of :data:`METRIC_INFO`) for every row of a universe snapshot."""
    data = with_debt_and_gross_profit(snapshot)

    def get(column: str) -> pd.Series:
        return _numbers(data, column)

    income, revenue, operating = get("net_income_0"), _positive(get("revenue_0")), get("operating_income_0")
    cash_flow, cap, price = get("operating_cash_flow_0"), _positive(get("market_cap")), _positive(get("price"))
    assets = _positive(_average(get("total_assets_0"), get("total_assets_1")))
    equity = _positive(get("equity_0"))
    average_equity = _positive(_average(get("equity_0"), get("equity_1"))).where(equity.notna())
    debt = get("debt_0")
    liquid = get("cash_0") + get("short_term_investments_0").fillna(0)
    ev = _positive(cap + debt.fillna(0) - liquid.fillna(0))
    roa = income / assets
    roa_by_year = pd.concat([get(f"net_income_{k}") / _positive(get(f"total_assets_{k}")) for k in range(4)], axis=1)

    out = pd.DataFrame(index=data.index)
    out["roe"] = income / average_equity
    out["roa"] = roa
    invested = _positive(debt.fillna(0) + get("equity_0") - liquid.fillna(0))
    out["roic"] = operating * (1 - DEFAULT_TAX_RATE) / invested
    out["gross_profitability"] = get("gross_profit_0") / assets
    out["operating_margin"] = operating / revenue
    out["net_margin"] = income / revenue
    out["earnings_yield"] = income / cap
    out["ffo_yield"] = (income + get("depreciation_0")) / cap
    out["fcf_yield"] = (cash_flow - get("capex_0")) / cap
    out["book_to_price"] = equity / cap
    out["ebit_ev"] = operating / ev
    out["sales_ev"] = revenue / ev
    out["revenue_growth_3y"] = (revenue / _positive(get("revenue_3"))) ** (1 / 3) - 1
    out["profit_growth_3y"] = (income - get("net_income_3")) / assets
    out["margin_change_3y"] = out["net_margin"] - get("net_income_3") / _positive(get("revenue_3"))
    out["forward_eps_growth"] = get("eps_forward") / _positive(get("eps_ttm")) - 1
    out["debt_to_assets"] = debt / _positive(get("total_assets_0"))
    out["interest_coverage"] = operating / _positive(get("interest_expense_0"))
    out["current_ratio"] = get("current_assets_0") / _positive(get("current_liabilities_0"))
    out["equity_to_assets"] = get("equity_0") / _positive(get("total_assets_0"))
    out["volatility_1y"] = get("volatility_1y")
    out["roa_volatility"] = roa_by_year.std(axis=1).where(roa_by_year.notna().sum(axis=1) >= 3)
    # Yahoo leaves the dividend empty when none is paid
    out["dividend_yield"] = (get("dividend_rate").fillna(0) / price)
    # Cash flow statements omit lines without activity: absent buybacks or issuance count as zero
    # as long as the company filed a cash flow statement
    net_buyback = get("buybacks_0").fillna(0) - get("stock_issued_0").fillna(0)
    out["net_buyback_yield"] = (net_buyback / cap).where(cash_flow.notna())
    change = get("diluted_shares_0") / _positive(get("diluted_shares_1")) - 1
    out["share_change_1y"] = change.where(change.between(-0.45, 0.9))  # larger moves are splits or mergers
    out["accruals"] = (income - cash_flow) / assets
    out["cash_return"] = cash_flow / assets
    out["piotroski"] = _piotroski(get, get("net_income_0") / _positive(get("total_assets_0")),
                                  get("net_income_1") / _positive(get("total_assets_1")))
    out["momentum_12_1"] = get("momentum_12_1")
    out["price_to_200d"] = price / _positive(get("ma_200")) - 1
    out["from_high_52w"] = price / _positive(get("high_52w")) - 1
    return out[list(METRIC_INFO)].replace([np.inf, -np.inf], np.nan)
