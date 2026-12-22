"""Sector medians and the comparison of two scorecards (SPEC AC25.2, AC26.2)."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from StockAnalysisSystem.src.scoring.metrics import METRIC_INFO
from StockAnalysisSystem.src.scoring.scorecard import BLOCK_LABELS, BLOCKS

MIN_SECTOR_COMPANIES = 5


def sector_medians(cards: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
    """Median of each metric by sector; missing when fewer than five companies report it."""
    grouped = cards.groupby("sector")[metrics]
    return grouped.median().where(grouped.count() >= MIN_SECTOR_COMPANIES)


def sector_standing(medians: pd.DataFrame) -> pd.DataFrame:
    """Rank of the sector medians scaled to -1 (weakest sector) ... +1 (strongest), oriented by metric."""
    out = {}
    for metric in medians.columns:
        ranks = medians[metric].rank(ascending=METRIC_INFO[metric][2])
        count = ranks.notna().sum()
        out[metric] = (ranks - 1) / (count - 1) * 2 - 1 if count > 1 else ranks * 0
    return pd.DataFrame(out, index=medians.index)


def compare_scorecards(old: pd.DataFrame, new: pd.DataFrame) -> Dict[str, Any]:
    """
    What changed between two scorecards.

    ``companies`` has one row per company present in both: old and new rating, the change and the
    block that moved most. ``added`` and ``removed`` list symbols that entered or left the universe;
    ``newly_rated`` and ``no_longer_rated`` those that gained or lost a rating.
    """
    common = new.index.intersection(old.index)
    before, after = old.loc[common], new.loc[common]
    blocks = after[list(BLOCKS)] - before[list(BLOCKS)]
    known = blocks.abs().max(axis=1) > 0
    driver = pd.Series(None, index=common, dtype=object)
    names = blocks[known].abs().idxmax(axis=1)
    driver[known] = [f"{BLOCK_LABELS[b]} {blocks.at[s, b]:+.0f}" for s, b in names.items()]
    companies = pd.DataFrame({
        "name": after["name"], "sector": after["sector"], "market_cap": after["market_cap"],
        "rating_before": before["rating"], "rating_after": after["rating"],
        "rating_change": after["rating"] - before["rating"],
        "price_change": pd.to_numeric(after["price"]) / pd.to_numeric(before["price"]) - 1,
        "new_report": after["fiscal_year_end"].notna() & (after["fiscal_year_end"] != before["fiscal_year_end"]),
        "main_driver": driver,
    })
    was, now = before["rating"].notna(), after["rating"].notna()
    return {
        "from": old.attrs.get("as_of"), "to": new.attrs.get("as_of"), "companies": companies,
        "added": sorted(new.index.difference(old.index)), "removed": sorted(old.index.difference(new.index)),
        "newly_rated": sorted(common[now & ~was]), "no_longer_rated": sorted(common[was & ~now]),
    }


def changes_csv(changes: Dict[str, Any]) -> bytes:
    """Comparison as CSV: one row per company with a status column."""
    companies = changes["companies"]
    table = companies.assign(status="in both")
    table.loc[changes["newly_rated"], "status"] = "newly rated"
    table.loc[changes["no_longer_rated"], "status"] = "no longer rated"
    extra = pd.DataFrame({"status": ["added"] * len(changes["added"]) + ["removed"] * len(changes["removed"])},
                         index=changes["added"] + changes["removed"])
    table = pd.concat([table, extra]).rename_axis("ticker").reset_index()
    table.insert(0, "to", changes["to"])
    table.insert(0, "from", changes["from"])
    return table.to_csv(index=False, float_format="%.4f").encode("utf-8")
