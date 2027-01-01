"""
Did the rating work: return of the next year for the best and the worst fifth, by year (SPEC AC68.3).

``data/reference/rating_record.csv`` ships with the application. ``tools/validate_scores.py`` writes it from the historical test:
the rating of 31 December with the reports known on that day, and the total return of the following 252 trading days. Only
companies that are still listed today are in the test (rule R6).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from StockAnalysisSystem.src.config import DATA_DIR

FILE = DATA_DIR / "reference" / "rating_record.csv"
SAMPLES = {"top 1000": "1,000 largest companies", "all": "All rated companies"}
SURVIVORS = "Only companies still listed today."
COLUMNS = ["sample", "year", "companies", "worst", "average", "best"]


def build(results: pd.DataFrame) -> pd.DataFrame:
    """One row per sample and calendar year out of the rows of the historical test."""
    rows = results[(results["score"] == "rating") & (results["horizon"] == "12M") & results["sample"].isin(SAMPLES)
                   & results["as_of"].astype(str).str.endswith("12-31")]
    table = pd.DataFrame({"sample": rows["sample"], "year": rows["as_of"].astype(str).str[:4].astype(int) + 1, "companies": rows["companies"],
                          "worst": rows["q1"], "average": rows["average"], "best": rows["q5"]})
    return table.sort_values(["sample", "year"]).round(4).reset_index(drop=True)[COLUMNS]


@lru_cache(maxsize=2)
def _read(path: str, modified: float) -> pd.DataFrame:
    return pd.read_csv(path)


def load(path: Path = FILE) -> pd.DataFrame:
    """The record; empty when the file is missing."""
    return _read(str(path), path.stat().st_mtime).copy() if path.exists() else pd.DataFrame(columns=COLUMNS)


def summary(rows: pd.DataFrame) -> Dict[str, Any]:
    """Averages over the years of one sample and in how many of them the best fifth was ahead."""
    ahead = rows["best"] > rows["worst"]
    return {"years": len(rows), "ahead": int(ahead.sum()), "best": float(rows["best"].mean()), "worst": float(rows["worst"].mean()),
            "average": float(rows["average"].mean())}
