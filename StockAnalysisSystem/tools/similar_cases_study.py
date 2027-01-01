"""
Test on history whether similar situations say anything about the future (SPEC AC64.2, docs/review/SIMILAR_CASES.md).

    python StockAnalysisSystem/tools/similar_cases_study.py --counts  # how many cases there are; no outcome is looked at
    python StockAnalysisSystem/tools/similar_cases_study.py           # the test
    python StockAnalysisSystem/tools/similar_cases_study.py --rebuild # the test on cases built anew, after validate_scores.py got new data

Uses the data that validate_scores.py stored in data/universe/validation; downloads nothing. The rules are in models/similar_cases.py.
The cases it stores are what the section Similar Situations of a company shows.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from StockAnalysisSystem.src.models import similar_cases as sc
from StockAnalysisSystem.src.scoring import validation as v
from StockAnalysisSystem.src.universe.build import fundamentals_table
from StockAnalysisSystem.src.universe.fact_checks import fees
from StockAnalysisSystem.src.universe.sources import MIN_MARKET_CAP
from StockAnalysisSystem.tools.validate_scores import load_companies, load_data

FIRST_YEAR = 2012  # prices start here


def day_rows(day: pd.Timestamp, facts: pd.DataFrame, close: pd.DataFrame, companies: pd.DataFrame) -> pd.DataFrame:
    """Reports and price known on ``day``; like ``validation.snapshot_at`` without the year of prices before it."""
    price = close.iloc[close.index.searchsorted(day, side="right") - 1].rename("price")
    rows = companies.join(price, how="inner").merge(fundamentals_table(v.known_facts(facts, day), day.date()), left_on="cik", right_index=True)
    rows = rows[~(rows["diluted_shares_0"] > v.MAX_SHARES_RATIO * rows["shares_now"])].copy()
    rows["market_cap"] = rows["price"] * rows["diluted_shares_0"]
    return rows[rows["market_cap"] >= MIN_MARKET_CAP]


def write_cases() -> pd.DataFrame:
    """Cases of all years; kept in a file for the application and because they take half a minute."""
    companies = load_companies()
    facts, prices = load_data(companies)
    facts = facts[~fees(facts)]  # banks tag only their fees as revenue from contracts
    today = v.snapshot_at(prices.close.index[-1], facts, prices, companies.drop(columns="market_cap"))
    ratio = today["market_cap"] / companies["market_cap"].reindex(today.index)
    usable = ratio.index[ratio.between(*v.UNIT_CHECK)]
    companies = companies.loc[usable, ["cik", "sector"]].assign(shares_now=companies["market_cap"] / today["price"])
    last = prices.close.index[-1].year
    snapshots = {day: day_rows(day, facts, prices.close, companies) for year in range(FIRST_YEAR, last + 1)
                 if (day := pd.Timestamp(year, 6, 30)) <= prices.close.index[-1]}
    cases = sc.build_cases(snapshots, prices.total_return)
    cases.to_parquet(sc.cases_file())
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--counts", action="store_true", help="count the cases and look at no outcome")
    parser.add_argument("--rebuild", action="store_true", help="build the cases again")
    args = parser.parse_args()
    pd.set_option("display.width", 200, "display.max_rows", 200)
    cases = sc.load_cases()
    if args.rebuild or cases.empty:
        cases = write_cases()
    print(cases.groupby("as_of")[["symbol", *sc.FEATURES]].count().to_string())
    for outcome in sc.OUTCOMES:
        answers = sc.ask(cases, outcome)
        print(f"\n== {outcome}")
        if args.counts:
            answered = (answers["cases"] > 0).groupby([answers["sector"], answers["as_of"].dt.year])
            print(answered.mean().unstack().round(2).to_string(), "\nall", round((answers["cases"] > 0).mean(), 2), "of", len(answers))
            continue
        years = sc.by_year(answers)
        print(years.round(4).to_string(index=False))
        print(sc.verdict(years))
        print(sc.by_sector(answers).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
