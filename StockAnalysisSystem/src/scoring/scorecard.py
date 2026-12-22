"""
Scorecard: metric percentiles -> block scores -> rating and profile scores (0-100, higher is better).

The rating compares companies with each other. It is not a price target, does not feed fair value and
is not investment advice. Default weights are a judgement, not a fitted result (SPEC AC24.5).
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

from StockAnalysisSystem.src.scoring.metrics import METRIC_INFO, compute_metrics

SCHEMA_VERSION = "1.0"
MIN_SECTOR_SIZE = 20
MIN_BLOCKS = 4
#: Share of applicable metrics a company needs to be rated (new listings and mergers lack history)
MIN_COVERAGE = 0.7

BLOCK_LABELS: Dict[str, str] = {
    "quality": "Quality", "value": "Value", "growth": "Growth", "safety": "Safety",
    "shareholder_yield": "Shareholder yield", "earnings_quality": "Earnings quality", "momentum": "Momentum",
}
BLOCKS: Dict[str, List[str]] = {
    "quality": ["roe", "roa", "roic", "gross_profitability", "operating_margin"],
    "value": ["earnings_yield", "fcf_yield", "book_to_price", "ebit_ev", "sales_ev"],
    "growth": ["revenue_growth_3y", "profit_growth_3y", "margin_change_3y", "forward_eps_growth"],
    "safety": ["debt_to_assets", "interest_coverage", "current_ratio", "volatility_1y", "roa_volatility"],
    "shareholder_yield": ["dividend_yield", "net_buyback_yield", "share_change_1y"],
    "earnings_quality": ["accruals", "cash_return", "piotroski"],
    "momentum": ["momentum_12_1", "price_to_200d", "from_high_52w"],
}
#: Metric sets that replace the general ones where those have no meaning. An empty list = block not applicable.
SECTOR_BLOCKS: Dict[str, Dict[str, List[str]]] = {
    "Financials": {
        "quality": ["roe", "roa", "net_margin"], "value": ["earnings_yield", "book_to_price"],
        "safety": ["equity_to_assets", "volatility_1y", "roa_volatility"], "earnings_quality": [],
    },
    # Property depreciation hides REIT earnings; REITs also have no current ratio
    "Real Estate": {
        "quality": ["roe", "roa", "operating_margin"], "value": ["ffo_yield", "book_to_price", "ebit_ev"],
        "safety": ["debt_to_assets", "interest_coverage", "volatility_1y", "roa_volatility"],
        "earnings_quality": ["cash_return"],
    },
}
DEFAULT_WEIGHTS: Dict[str, float] = {
    "quality": 0.25, "value": 0.20, "growth": 0.10, "safety": 0.20, "shareholder_yield": 0.10,
    "earnings_quality": 0.10, "momentum": 0.05,
}
#: Profile -> (description, block weights)
PROFILES: Dict[str, tuple] = {
    "Long-term quality": ("Profitable, stable companies with sound accounts.",
                          {"quality": 0.40, "safety": 0.25, "earnings_quality": 0.15, "growth": 0.15, "value": 0.05}),
    "Value": ("Cheap against earnings, cash flow and assets, with a check on quality.",
              {"value": 0.60, "quality": 0.15, "safety": 0.15, "earnings_quality": 0.10}),
    "Income": ("Dividend payers (yield of 2 % or more) with sound finances.",
               {"shareholder_yield": 0.45, "safety": 0.25, "quality": 0.15, "earnings_quality": 0.15}),
    "Defensive": ("Low debt, low volatility, steady earnings.",
                  {"safety": 0.60, "quality": 0.20, "earnings_quality": 0.10, "shareholder_yield": 0.10}),
    "Short-term": ("Price trend first, with expected growth. The least stable list.",
                   {"momentum": 0.65, "growth": 0.20, "earnings_quality": 0.15}),
}

#: Profile -> metric floors a company must reach to be listed at all
PROFILE_MINIMUMS: Dict[str, Dict[str, float]] = {"Income": {"dividend_yield": 0.02}}


def block_metrics(sector: Optional[str]) -> Dict[str, List[str]]:
    """Metrics of every block that apply to ``sector``."""
    return {**BLOCKS, **SECTOR_BLOCKS.get(str(sector), {})}


def percentile(values: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """Mid-rank percentile (0-100, ties share a rank), oriented so that 100 is best."""
    count = values.notna().sum()
    ranks = values.rank(ascending=higher_is_better, method="average")
    return (ranks - 0.5) / count * 100 if count else ranks


def metric_percentiles(metrics: pd.DataFrame, sectors: pd.Series) -> pd.DataFrame:
    """Percentile of each metric within the sector; market-wide where the sector has too few values."""
    out = {}
    for metric in metrics.columns:
        better = METRIC_INFO[metric][2]
        within = metrics[metric].groupby(sectors).transform(percentile, higher_is_better=better)
        sizes = metrics[metric].groupby(sectors).transform("count")
        out[metric] = within.where(sizes >= MIN_SECTOR_SIZE, percentile(metrics[metric], better))
    return pd.DataFrame(out, index=metrics.index)


def _weighted(blocks: pd.DataFrame, weights: Mapping[str, float]) -> pd.Series:
    """Weighted average over the available blocks; missing when they carry under 60 % of the weight."""
    weight = pd.Series(weights, dtype=float)
    available = blocks[weight.index].notna().mul(weight, axis=1).sum(axis=1)
    score = blocks[weight.index].mul(weight, axis=1).sum(axis=1) / available.replace(0, np.nan)
    return score.where(available >= 0.6 * weight.sum())


def build_scorecard(snapshot: pd.DataFrame, weights: Optional[Mapping[str, float]] = None) -> pd.DataFrame:
    """
    Snapshot columns plus metrics, ``pct_<metric>``, block scores, ``rating``, ``sector_rating``,
    ``profile_<name>`` and ``coverage`` for every primary share class.

    Block scores, rating and profiles are re-ranked over the market so that 90 means "better than 90 %".
    """
    if snapshot.empty:
        return pd.DataFrame()
    data = snapshot[~snapshot["secondary_class"].fillna(False).astype(bool)]
    metrics = compute_metrics(data)
    ranks = metric_percentiles(metrics, data["sector"])

    blocks = pd.DataFrame(np.nan, index=data.index, columns=list(BLOCKS), dtype=float)
    coverage = pd.Series(np.nan, index=data.index, dtype=float)
    for sector, members in data.groupby("sector").groups.items():
        layout = block_metrics(sector)
        used = [m for names in layout.values() for m in names]
        coverage[members] = metrics.loc[members, used].notna().mean(axis=1)
        for block, names in layout.items():
            if names:
                part = ranks.loc[members, names]
                blocks.loc[members, block] = part.mean(axis=1).where(part.notna().sum(axis=1) * 2 >= len(names))
    # Without annual statements only momentum and yield remain: that is not a company rating
    blocks = blocks.apply(percentile)

    rated = (blocks.notna().sum(axis=1) >= MIN_BLOCKS) & (blocks["quality"].notna() | blocks["safety"].notna())
    rated &= coverage >= MIN_COVERAGE
    composite = _weighted(blocks, weights or DEFAULT_WEIGHTS).where(rated)
    scores = blocks.copy()
    scores["rating"] = percentile(composite)
    scores["sector_rating"] = composite.groupby(data["sector"]).transform(percentile)
    for name, (_, profile_weights) in PROFILES.items():
        eligible = rated.copy()
        for metric, floor in PROFILE_MINIMUMS.get(name, {}).items():
            eligible &= metrics[metric] >= floor
        scores[f"profile_{name}"] = percentile(_weighted(blocks, profile_weights).where(eligible))
    scores["coverage"] = coverage
    kept = data.drop(columns=[c for c in metrics.columns if c in data.columns])
    result = pd.concat([kept, metrics, ranks.add_prefix("pct_"), scores], axis=1)
    result.attrs["as_of"] = snapshot.attrs.get("as_of")
    return result
