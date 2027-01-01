"""
Builds data/reference/base_rates.csv: how often companies of a size grew at a given rate (SPEC AC53.3).

Reads the SEC company facts that tools/validate_scores.py downloads once. The rules are in src/models/base_rates.py.
    .venv\\Scripts\\python.exe StockAnalysisSystem\\tools\\build_base_rates.py
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from StockAnalysisSystem.src.config import DATA_DIR  # noqa: E402
from StockAnalysisSystem.src.models import base_rates  # noqa: E402

FACTS = DATA_DIR / "universe" / "validation"


def first_filed_revenue(facts: pd.DataFrame) -> pd.DataFrame:
    """One revenue per company and fiscal year end: the preferred concept, as first filed."""
    revenue = facts[facts["item"] == "revenue"].copy()
    revenue["period_end"] = pd.to_datetime(revenue["period_end"])
    return (revenue.sort_values(["cik", "period_end", "priority", "filed"]).drop_duplicates(["cik", "period_end"])
            [["cik", "period_end", "value"]])


def main() -> int:
    files = sorted(FACTS.glob("facts_*.parquet"))
    if not files:
        print("No SEC facts found. Run tools/validate_scores.py first: it downloads them.")
        return 1
    revenue = first_filed_revenue(pd.concat([pd.read_parquet(p) for p in files], ignore_index=True))
    observations = base_rates.growth_observations(revenue)
    table = base_rates.build_table(observations)
    base_rates.FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(base_rates.FILE, "w", encoding="utf-8", newline="\n") as file:
        file.write(f"# Revenue growth of US-listed companies, built {date.today():%Y-%m-%d} by tools/build_base_rates.py "
                   f"from SEC filings (public domain); fiscal years {revenue['period_end'].min():%Y} to "
                   f"{revenue['period_end'].max():%Y}; {observations['cik'].nunique()} companies\n")
        table.to_csv(file, index=False, lineterminator="\n")
    shown = table[table["growth"].isin([0.05, 0.10, 0.15, 0.20])]
    print(shown.pivot(index=["years", "size_from", "observations", "companies"], columns="growth",
                      values="share").to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
