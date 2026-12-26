"""Groups of similar companies and the closest companies to one of them (SPEC F48). Context only."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

MIN_COMPANIES = 20
MIN_GROUP_SIZE = 8  # average companies per group that a split must leave
MAX_GROUPS = 5
MAX_MISSING = 1
STABLE = 0.7
RESAMPLES = 10
#: A group median this far from the middle rank (0.5) is worth a word in the description
NOTABLE = 0.12
FINANCIAL_SECTORS = ("Financials", "Real Estate")

#: Characteristic -> (words for a high value, words for a low value)
WORDS: Dict[str, tuple] = {
    "market_cap": ("large", "small"),
    "operating_margin": ("high margin", "low margin or losses"),
    "net_margin": ("high margin", "low margin or losses"),
    "revenue_growth_3y": ("fast growth", "slow growth"),
    "earnings_yield": ("cheap on earnings", "expensive on earnings or losses"),
    "debt_to_assets": ("high debt", "low debt"),
    "equity_to_assets": ("high equity", "low equity"),
    "volatility_1y": ("volatile share", "steady share"),
    "dividend_yield": ("high dividend", "low or no dividend"),
}


def characteristics(sector: str) -> List[str]:
    """The seven characteristics compared in a sector; banks and property have their own margin and debt measures."""
    financial = sector in FINANCIAL_SECTORS
    return ["market_cap", "net_margin" if financial else "operating_margin", "revenue_growth_3y", "earnings_yield",
            "equity_to_assets" if financial else "debt_to_assets", "volatility_1y", "dividend_yield"]


def characteristic_ranks(cards: pd.DataFrame, sector: str) -> pd.DataFrame:
    """
    Rank (0 to 1, 1 = highest value) of each characteristic inside the sector.

    Companies lacking more than one characteristic are left out. A single gap stays missing.
    """
    values = cards.loc[cards["sector"] == sector, characteristics(sector)].apply(pd.to_numeric, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan)
    values = values[values.isna().sum(axis=1) <= MAX_MISSING].sort_index()
    return values.rank(pct=True)


def _labels(points: np.ndarray, count: int) -> np.ndarray:
    from sklearn.cluster import KMeans

    return KMeans(count, n_init=10, random_state=0).fit_predict(points)


def _stability(points: np.ndarray, labels: np.ndarray, count: int) -> float:
    """How well the groups repeat when a fifth of the companies is left out (1 = the same, 0 = chance)."""
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.default_rng(0)
    scores = []
    for _ in range(RESAMPLES):
        kept = rng.choice(len(points), int(len(points) * 0.8), replace=False)
        scores.append(adjusted_rand_score(labels[kept], _labels(points[kept], count)))
    return float(np.mean(scores))


def describe(ranks: pd.Series) -> str:
    """Up to three words for the characteristics furthest from the sector's middle."""
    distance = (ranks - 0.5).dropna()
    distance = distance[distance.abs() >= NOTABLE]
    strongest = distance.reindex(distance.abs().sort_values(ascending=False, kind="stable").index)[:3]
    if strongest.empty:
        return "Close to the sector average"
    return ", ".join(WORDS[key][0 if value > 0 else 1] for key, value in strongest.items()).capitalize()


def group_companies(cards: pd.DataFrame, sector: str) -> Dict[str, Any]:
    """
    Groups of companies with similar numbers inside one sector.

    ``groups`` is a Series ticker -> group number (1 = largest companies), empty when the sector has too few
    companies. ``ranks`` and ``medians`` have one row per group, ``descriptions`` the words for it.
    ``stable`` is False when even two groups do not repeat on a part of the companies.
    """
    ranks = characteristic_ranks(cards, sector)
    result: Dict[str, Any] = {"groups": pd.Series(dtype=int), "left_out": int((cards["sector"] == sector).sum()) - len(ranks)}
    if len(ranks) < MIN_COMPANIES:
        return result
    points = ranks.fillna(0.5).to_numpy()
    found = {}
    for count in range(min(MAX_GROUPS, len(points) // MIN_GROUP_SIZE), 1, -1):
        labels = _labels(points, count)
        found[count] = (_stability(points, labels, count), labels)
        if found[count][0] >= STABLE:
            break
    stability, labels = max(found.values(), key=lambda item: item[0])
    raw = pd.Series(labels, index=ranks.index)
    order = ranks["market_cap"].groupby(raw).median().sort_values(ascending=False, kind="stable").index
    groups = raw.map({label: number for number, label in enumerate(order, start=1)}).rename("group")
    columns = characteristics(sector)
    group_ranks = ranks.groupby(groups).median()
    result.update(groups=groups, ranks=group_ranks, stability=stability, stable=stability >= STABLE,
                  medians=cards.loc[ranks.index, columns].apply(pd.to_numeric, errors="coerce").groupby(groups).median(),
                  descriptions=group_ranks.apply(describe, axis=1))
    return result


def closest_companies(cards: pd.DataFrame, ticker: str, count: int = 10) -> pd.Series:
    """
    Companies of the same sector closest to ``ticker``: average difference in rank places out of 100.

    Only characteristics known for both companies are compared. Empty when ``ticker`` lacks data.
    """
    ranks = characteristic_ranks(cards, str(cards.at[ticker, "sector"]))
    if ticker not in ranks.index:
        return pd.Series(dtype=float)
    distance = (ranks.drop(ticker) - ranks.loc[ticker]).abs().mean(axis=1) * 100
    return distance.sort_values(kind="stable").head(count)
