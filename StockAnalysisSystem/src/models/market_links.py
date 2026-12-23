"""
How a share moves with the economy and with its peers (SPEC F41, F42).

* **Macro sensitivity**: one regression of weekly returns on the market and four macro factors
  together, so each effect is what remains after the market move and the other factors. Standard
  errors allow for uneven and serially correlated noise (Newey-West, 4 lags).
* **Correlation**: weekly returns over the weeks every pair of companies has in common.

Both describe the past. Nothing here feeds a fair value, a rating or the Buy/Sell badge.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Mapping, NamedTuple, Optional

import numpy as np
import pandas as pd

LOOKBACK_YEARS = 5
#: Fewer weeks than this give no stable answer
MIN_WEEKS = 104
MIN_CORRELATION_WEEKS = 26
HAC_LAGS = 4
Z_95 = 1.96
MARKET = "market"


class Factor(NamedTuple):
    label: str
    shock: float  # size of the example move, in the unit of the weekly change
    shock_label: str
    relative: bool  # True: change in percent of the level; False: difference in percentage points


#: FRED series -> factor. Real yield plus expected inflation is the 10-year Treasury yield split in two.
FACTORS: Dict[str, Factor] = {
    "DFII10": Factor("Real interest rate (10-year)", 0.5, "+0.5 pp", False),
    "T10YIE": Factor("Expected inflation (10-year)", 0.5, "+0.5 pp", False),
    "DCOILWTICO": Factor("Oil price (WTI)", 0.10, "+10 %", True),
    "DTWEXBGS": Factor("US dollar (broad index)", 0.05, "+5 %", True),
}


def load_factors(loader) -> Dict[str, pd.Series]:
    """Daily levels of the factors that FRED returned; a missing one is left out."""
    def fetch(code: str) -> pd.Series:
        frame = loader.get_fred_series(code, lookback_days=365 * LOOKBACK_YEARS + 30)
        return frame[code].dropna() if frame is not None and code in frame else pd.Series(dtype=float)

    with ThreadPoolExecutor(len(FACTORS)) as pool:
        loaded = dict(zip(FACTORS, pool.map(fetch, FACTORS)))
    return {code: series for code, series in loaded.items() if not series.empty}


def weekly_changes(levels: Mapping[str, pd.Series], relative: Mapping[str, bool]) -> pd.DataFrame:
    """
    Friday-to-Friday changes of daily levels, only for weeks that every series covers to the end.

    ``relative[name]`` False gives differences, otherwise fractions. A change across a missing week is dropped.
    """
    clean = {name: series.dropna().sort_index() for name, series in levels.items()}
    if not clean or any(series.empty for series in clean.values()):
        return pd.DataFrame()
    last_common = min(series.index[-1] for series in clean.values())
    columns = {}
    for name, series in clean.items():
        weekly = series.resample("W-FRI").last()
        if relative.get(name, True):
            weekly = weekly.where(weekly > 0)
            columns[name] = weekly / weekly.shift(1) - 1
        else:
            columns[name] = weekly.diff()
    frame = pd.DataFrame(columns).dropna()
    return frame[frame.index <= last_common]


def macro_sensitivity(close: pd.Series, market: pd.Series, factors: Mapping[str, pd.Series]) -> Optional[Dict]:
    """
    Regression of the share's weekly returns on the market and the macro factors.

    Returns ``effects`` (per factor: ``coefficient``, ``effect`` of the example shock with ``low`` / ``high``
    as the 95 % interval, ``clear`` when the interval excludes zero), ``beta``, ``weeks``, ``start``, ``end``,
    ``r2`` and ``r2_market`` (market alone). None when there is too little common history.
    """
    import statsmodels.api as sm

    codes = [code for code in FACTORS if code in factors]
    if not codes or market.empty or close.empty:
        return None
    levels = {"share": close, MARKET: market, **{code: factors[code] for code in codes}}
    data = weekly_changes(levels, {code: FACTORS[code].relative for code in codes})
    if len(data) < MIN_WEEKS:
        return None
    exog = sm.add_constant(data[[MARKET] + codes], has_constant="add")
    if np.linalg.matrix_rank(exog.to_numpy()) < exog.shape[1]:
        return None
    fit = sm.OLS(data["share"], exog).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    alone = sm.OLS(data["share"], sm.add_constant(data[[MARKET]], has_constant="add")).fit()
    rows = {}
    for code in codes:
        shock, value, error = FACTORS[code].shock, float(fit.params[code]), float(fit.bse[code])
        low, high = (value - Z_95 * error) * shock, (value + Z_95 * error) * shock
        rows[code] = {"coefficient": value, "effect": value * shock, "low": low, "high": high,
                      "clear": bool(low > 0 or high < 0)}
    return {"effects": pd.DataFrame.from_dict(rows, orient="index"), "beta": float(fit.params[MARKET]),
            "weeks": len(data), "start": data.index[0], "end": data.index[-1],
            "r2": float(fit.rsquared), "r2_market": float(alone.rsquared)}


def return_correlations(closes: Mapping[str, pd.Series]) -> pd.DataFrame:
    """Correlation of weekly returns; a pair with fewer than ``MIN_CORRELATION_WEEKS`` common weeks is missing."""
    usable = {name: series for name, series in closes.items() if series is not None and len(series.dropna()) > 1}
    if len(usable) < 2:
        return pd.DataFrame()
    returns = pd.DataFrame({name: weekly_changes({name: series}, {})[name] for name, series in usable.items()})
    return returns.corr(min_periods=MIN_CORRELATION_WEEKS)


def correlation_summary(matrix: pd.DataFrame, primary: str) -> Optional[Dict]:
    """Average correlation of ``primary`` with the others, and the closest and the most independent company."""
    if primary not in matrix:
        return None
    others = matrix[primary].drop(primary).dropna()
    if others.empty:
        return None
    return {"average": float(others.mean()), "closest": (others.idxmax(), float(others.max())),
            "most_independent": (others.idxmin(), float(others.min()))}
