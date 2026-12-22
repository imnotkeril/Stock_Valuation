"""
Macro context: yield curve, recession probability, growth/inflation regime (SPEC F29).

Context only. Nothing here feeds a fair value, a rating or the Buy/Sell badge.

* Recession probability: the New York Fed probit (Estrella and Mishkin 1996), 12 months ahead,
  from the monthly average of the 10-year minus 3-month Treasury spread.
* Regime: direction of growth and of inflation over six months, the four phases of the
  "Investment Clock" (Merrill Lynch, 2004). The clock uses the output gap; the monthly proxy
  here is the yearly change of industrial production.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd
from scipy.stats import norm

from StockAnalysisSystem.src.industry.universe import SECTOR_ETFS

SERIES = {"T10Y2Y": "10-year minus 2-year Treasury yield", "T10Y3M": "10-year minus 3-month Treasury yield",
          "INDPRO": "Industrial production", "CPIAUCSL": "Consumer prices (CPI)"}
LOOKBACK_DAYS = 365 * 6

#: Coefficients printed by the New York Fed in "Probability of US Recession Predicted by Treasury Spread"
PROBIT_ALPHA, PROBIT_BETA = -0.5333, -0.6330

#: Months over which the direction of growth and inflation is measured
DIRECTION_MONTHS = 6
#: A smaller change (percentage points) than this gives no clear direction
CLEAR_CHANGE = 0.25

SLOWDOWN, RECOVERY, OVERHEAT, STAGFLATION = "Slowdown", "Recovery", "Overheat", "Stagflation"

#: phase -> (sectors that led, sectors that lagged) in US data of 1973-2004: the statistically
#: significant pairs in the appendix of Greetham and Hartnett, "The Investment Clock" (2004)
SECTOR_TILTS: Dict[str, Tuple[List[str], List[str]]] = {
    SLOWDOWN: (["Consumer Staples", "Financials", "Consumer Discretionary"],
               ["Industrials", "Energy", "Technology", "Communication Services"]),
    RECOVERY: (["Consumer Discretionary", "Communication Services"],
               ["Consumer Staples", "Healthcare", "Utilities"]),
    OVERHEAT: (["Industrials", "Technology", "Energy", "Healthcare", "Consumer Staples"],
               ["Consumer Discretionary", "Financials"]),
    STAGFLATION: (["Energy", "Healthcare", "Utilities", "Consumer Staples"],
                  ["Consumer Discretionary", "Technology"]),
}


@dataclass(frozen=True)
class Regime:
    phase: str
    growth: float  # yearly change, %
    growth_change: float  # percentage points over DIRECTION_MONTHS
    inflation: float
    inflation_change: float
    as_of: str
    clear: bool


def load_series(loader) -> Dict[str, pd.Series]:
    """The FRED series that are available; a missing one is left out."""
    def fetch(code: str) -> pd.Series:
        frame = loader.get_fred_series(code, lookback_days=LOOKBACK_DAYS)
        return frame[code].dropna() if frame is not None and code in frame else pd.Series(dtype=float)

    with ThreadPoolExecutor(len(SERIES)) as pool:
        loaded = dict(zip(SERIES, pool.map(fetch, SERIES)))
    return {code: series for code, series in loaded.items() if not series.empty}


def recession_probability(spread: float) -> float:
    """Probability of a US recession 12 months ahead from the 10-year minus 3-month spread (pp)."""
    return float(norm.cdf(PROBIT_ALPHA + PROBIT_BETA * spread))


def recession_history(spread: pd.Series, today: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """``spread`` (monthly average) and ``probability`` per complete month; the index is the month
    of the spread, the probability is for the same month a year later."""
    today = pd.Timestamp(today) if today is not None else pd.Timestamp.now()
    monthly = spread.groupby(spread.index.to_period("M")).mean()
    monthly = monthly[monthly.index < today.to_period("M")]
    return pd.DataFrame({"spread": monthly, "probability": monthly.map(recession_probability)})


def yearly_change(index: pd.Series) -> pd.Series:
    """Year-over-year change (%) of the 3-month average; a single missing month is interpolated."""
    monthly = index.groupby(index.index.to_period("M")).last()
    monthly = monthly.reindex(pd.period_range(monthly.index[0], monthly.index[-1], freq="M")).interpolate(limit=1)
    return (monthly.rolling(3).mean().pct_change(12, fill_method=None) * 100).dropna()


def _phase(growth_change: float, inflation_change: float) -> str:
    if growth_change > 0:
        return OVERHEAT if inflation_change > 0 else RECOVERY
    return STAGFLATION if inflation_change > 0 else SLOWDOWN


def regime_path(production: pd.Series, prices: pd.Series) -> pd.DataFrame:
    """Growth, inflation, their change over six months and the phase, per month."""
    path = pd.DataFrame({"growth": yearly_change(production), "inflation": yearly_change(prices)}).dropna()
    path["growth_change"] = path["growth"].diff(DIRECTION_MONTHS)
    path["inflation_change"] = path["inflation"].diff(DIRECTION_MONTHS)
    path = path.dropna()
    path["phase"] = [_phase(g, i) for g, i in zip(path["growth_change"], path["inflation_change"])]
    return path


def current_regime(path: pd.DataFrame) -> Optional[Regime]:
    if path.empty:
        return None
    row = path.iloc[-1]
    clear = min(abs(row["growth_change"]), abs(row["inflation_change"])) >= CLEAR_CHANGE
    return Regime(row["phase"], row["growth"], row["growth_change"], row["inflation"], row["inflation_change"],
                  path.index[-1].strftime("%B %Y"), bool(clear))


def tilt_table() -> pd.DataFrame:
    """Sector x phase: ``Led``, ``Lagged`` or empty."""
    return pd.DataFrame({phase: {s: "Led" if s in led else "Lagged" if s in lagged else "" for s in SECTOR_ETFS}
                         for phase, (led, lagged) in SECTOR_TILTS.items()})
