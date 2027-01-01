"""
Historical test of the scorecard with the data known on each date (SPEC F32).

* Fundamentals: SEC company facts. A value counts from the day after its filing date; a restatement
  replaces it only after the restated report was filed.
* Market cap on a date: split-adjusted close x diluted shares of the latest annual report, both on
  today's split basis.
* Returns include dividends and start at the close of the next trading day.

Known limits: only companies listed today are covered (survivorship bias), sectors are today's, and
expected EPS growth is missing because no free history of estimates exists.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from StockAnalysisSystem.src.scoring.scorecard import BLOCKS, PROFILES, build_scorecard
from StockAnalysisSystem.src.universe.build import fundamentals_table
from StockAnalysisSystem.src.universe.sources import DURATION_CONCEPTS, INSTANT_CONCEPTS, MIN_MARKET_CAP, SHARE_ITEMS

FACT_COLUMNS = ["cik", "item", "priority", "period_end", "filed", "value"]
ANNUAL_FORMS = {"10-K", "10-K/A", "10-KT", "20-F", "20-F/A", "40-F", "40-F/A"}
#: Tried after the current tags: revenue before the 2018 standard; basic shares where no diluted count is filed
FALLBACK_CONCEPTS: Dict[str, Sequence[str]] = {
    "revenue": ("SalesRevenueNet", "SalesRevenueGoodsNet"), "cost_of_revenue": ("CostOfGoodsSold",),
    "diluted_shares": ("WeightedAverageNumberOfShareOutstandingBasicAndDiluted",
                       "WeightedAverageNumberOfSharesOutstandingBasic"),
}
#: Horizon label -> trading days
HORIZONS: Dict[str, int] = {"3M": 63, "6M": 126, "12M": 252}
YEAR = 252
QUINTILES = 5
MIN_COMPANIES = 100
#: A computed market cap this far from Yahoo's means the share count has another unit or covers one class only
UNIT_CHECK = (1 / 3, 3.0)
#: More shares than this multiple of today's count is a unit error of that filing (usually 1000 times too many),
#: not a buyback. The opposite case stays: many companies really had far fewer shares.
MAX_SHARES_RATIO = 10.0
#: Returns outside these percentiles of a date are capped: a few extreme ones (among them price series broken by a
#: reorganisation) would decide the group averages. Rank correlations are not affected.
RETURN_LIMITS = (0.01, 0.99)


# ---------------------------------------------------------------------------
# Fundamentals as filed
# ---------------------------------------------------------------------------
def extract_facts(cik: int, payload: Mapping[str, Any], durations: Optional[Mapping[str, Sequence[str]]] = None,
                  instants: Optional[Mapping[str, Sequence[str]]] = None) -> List[Tuple[int, str, int, str, str, float]]:
    """
    Annual values of the scorecard items with their filing date; repeated unchanged values are dropped.

    Other items can be given as ``{item: concepts in the order of preference}``.
    """
    own = durations is not None or instants is not None
    durations, instants = (durations or {}, instants or {}) if own else (DURATION_CONCEPTS, INSTANT_CONCEPTS)
    fallback = {} if own else FALLBACK_CONCEPTS
    gaap = payload.get("facts", {}).get("us-gaap", {})
    rows = []
    for concepts, instant in ((durations, False), (instants, True)):
        for item, names in concepts.items():
            unit = "shares" if item in SHARE_ITEMS else "USD"
            for priority, name in enumerate([*names, *fallback.get(item, ())]):
                known: Dict[str, float] = {}
                for fact in sorted(gaap.get(name, {}).get("units", {}).get(unit, []), key=lambda f: f["filed"]):
                    if fact.get("form") not in ANNUAL_FORMS or fact.get("val") is None:
                        continue
                    if instant == ("start" in fact):  # a few filers tag a balance as a period or the reverse
                        continue
                    if not instant:
                        days = (date.fromisoformat(fact["end"]) - date.fromisoformat(fact["start"])).days
                        if not 340 <= days <= 385:
                            continue
                    if known.get(fact["end"]) != fact["val"]:
                        known[fact["end"]] = fact["val"]
                        rows.append((cik, item, priority, fact["end"], fact["filed"], float(fact["val"])))
    return rows


def known_facts(facts: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Values known before ``as_of``: preferred concept, latest filing of each period."""
    known = facts[facts["filed"] < as_of].sort_values(["priority", "filed"], ascending=[True, False], kind="stable")
    return known.drop_duplicates(["cik", "item", "period_end"])[["cik", "item", "period_end", "value"]]


def split_factor(splits: pd.Series, after: pd.Series) -> pd.Series:
    """Product of the split ratios later than each date of ``after`` (1.0 without splits)."""
    splits = splits[splits > 0].sort_index()
    if splits.empty:
        return pd.Series(1.0, index=after.index)
    remaining = np.append(splits.to_numpy()[::-1].cumprod()[::-1], 1.0)
    return pd.Series(remaining[splits.index.searchsorted(after, side="right")], index=after.index)


def shares_on_todays_basis(facts: pd.DataFrame, splits: pd.DataFrame, symbols: Mapping[int, str]) -> pd.DataFrame:
    """Copy of ``facts`` whose share counts are restated for the splits after their filing."""
    facts = facts.copy()
    shares = facts[facts["item"].isin(SHARE_ITEMS)]
    for cik, rows in shares.groupby("cik"):
        symbol = symbols.get(cik)
        if symbol in splits.columns:
            facts.loc[rows.index, "value"] = rows["value"] * split_factor(splits[symbol].dropna(), rows["filed"])
    return facts


# ---------------------------------------------------------------------------
# Market data as of a date
# ---------------------------------------------------------------------------
@dataclass
class Prices:
    """Daily tables, one column per symbol: split-adjusted close, total-return close, dividends."""
    close: pd.DataFrame
    total_return: pd.DataFrame
    dividends: pd.DataFrame


def market_state(prices: Prices, position: int) -> pd.DataFrame:
    """Price, one-year statistics and trailing dividends per symbol at row ``position`` (needs 252 rows before)."""
    window = slice(position - YEAR, position + 1)
    close, adjusted = prices.close.iloc[window], prices.total_return.iloc[window]
    complete = close.notna().sum() >= 0.95 * len(close)
    state = pd.DataFrame({
        "price": close.iloc[-1],
        "high_52w": close.max(),
        "ma_200": close.iloc[-200:].mean(),
        "dividend_rate": prices.dividends.iloc[position - YEAR + 1:position + 1].sum(),
        "volatility_1y": adjusted.pct_change(fill_method=None).std() * math.sqrt(YEAR),
        "momentum_12_1": adjusted.iloc[-22] / adjusted.iloc[0] - 1,
    })
    return state[complete & state["price"].notna()]


def snapshot_at(as_of: pd.Timestamp, facts: pd.DataFrame, prices: Prices, companies: pd.DataFrame) -> pd.DataFrame:
    """
    Snapshot as the scorecard expects it, from data known on ``as_of``.

    ``companies`` is indexed by symbol with ``cik``, ``sector`` and optionally ``shares_now`` (to find unit
    errors only); ``facts`` is on today's split basis.
    """
    state = market_state(prices, prices.close.index.searchsorted(as_of, side="right") - 1)
    table = fundamentals_table(known_facts(facts, as_of), as_of.date())
    rows = companies.join(state, how="inner").merge(table, how="left", left_on="cik", right_index=True)
    if "diluted_shares_0" not in rows:  # nothing was filed yet
        return rows.iloc[0:0]
    if "shares_now" in rows:
        rows = rows[~(rows["diluted_shares_0"] > MAX_SHARES_RATIO * rows["shares_now"])].copy()
    rows["market_cap"] = rows["price"] * rows["diluted_shares_0"]
    rows["secondary_class"] = False
    return rows[rows["market_cap"] >= MIN_MARKET_CAP]


def forward_returns(total_return: pd.DataFrame, as_of: pd.Timestamp, days: int) -> pd.Series:
    """Total return over ``days`` trading days from the close after ``as_of``; empty when not over yet."""
    start = total_return.index.searchsorted(as_of, side="right")
    if start + days >= len(total_return):
        return pd.Series(dtype=float)
    return total_return.iloc[start + days] / total_return.iloc[start] - 1


def cap_returns(returns: pd.Series) -> pd.Series:
    """Limit extreme returns to the percentiles in :data:`RETURN_LIMITS`."""
    return returns.clip(*returns.quantile(list(RETURN_LIMITS))) if returns.notna().any() else returns


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def score_columns() -> List[str]:
    return ["rating", *BLOCKS, *(f"profile_{name}" for name in PROFILES)]


def rank_ic(score: pd.Series, returns: pd.Series) -> float:
    """Spearman correlation of score and later return; NaN with too few companies."""
    both = pd.concat([score, returns], axis=1).dropna()
    return float(both.iloc[:, 0].rank().corr(both.iloc[:, 1].rank())) if len(both) >= MIN_COMPANIES else math.nan


def quintile_returns(score: pd.Series, returns: pd.Series) -> pd.Series:
    """Average return of five equal groups by score (1 = lowest score)."""
    both = pd.concat([score, returns], axis=1).dropna()
    if len(both) < MIN_COMPANIES:
        return pd.Series(dtype=float)
    groups = np.ceil(both.iloc[:, 0].rank(method="first") / len(both) * QUINTILES).astype(int)
    return both.iloc[:, 1].groupby(groups).mean()


def mean_t_stat(values: pd.Series, lags: int) -> float:
    """t-statistic of the mean with Newey-West errors: overlapping return windows are not independent."""
    x = values.dropna().to_numpy(dtype=float)
    n = len(x)
    if n < 3:
        return math.nan
    e = x - x.mean()
    variance = e @ e / n
    for lag in range(1, min(lags, n - 1) + 1):
        variance += 2 * (1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / n
    return float(x.mean() / math.sqrt(variance / n)) if variance > 0 else math.nan


def evaluate_date(snapshot: pd.DataFrame, returns: Mapping[str, pd.Series], label: str,
                  weights: Mapping[str, float] | None = None) -> List[Dict[str, Any]]:
    """One row per score and horizon: rank IC, quintile returns and the average return of rated companies."""
    card = build_scorecard(snapshot, weights)
    rows = []
    for horizon, change in returns.items():
        if change.empty:
            continue
        for column in score_columns():
            score = card[column].where(card["rating"].notna())
            groups = quintile_returns(score, change)
            rows.append({"as_of": label, "horizon": horizon, "score": column, "ic": rank_ic(score, change),
                         "companies": int((score.notna() & change.reindex(score.index).notna()).sum()),
                         "average": float(change.reindex(card.index[card["rating"].notna()]).mean()),
                         **{f"q{q}": groups.get(q, math.nan) for q in range(1, QUINTILES + 1)}})
    return rows


def summarise(results: pd.DataFrame, step_days: int = 63) -> pd.DataFrame:
    """Averages over all dates by score and horizon. ``step_days`` = trading days between test dates."""
    out = []
    for (score, horizon), rows in results.sort_values("as_of").groupby(["score", "horizon"], sort=False):
        lags = max(math.ceil(HORIZONS[horizon] / step_days) - 1, 0)
        spread = rows["q5"] - rows["q1"]
        out.append({"score": score, "horizon": horizon, "dates": int(rows["ic"].notna().sum()),
                    "companies": rows["companies"].mean(), "ic": rows["ic"].mean(),
                    "ic_t": mean_t_stat(rows["ic"], lags), "ic_positive": (rows["ic"].dropna() > 0).mean(),
                    **{f"q{q}": rows[f"q{q}"].mean() for q in range(1, QUINTILES + 1)},
                    "spread": spread.mean(), "spread_t": mean_t_stat(spread, lags)})
    return pd.DataFrame(out)
