"""
Test the scorecard on history (docs/METHODOLOGY.md, section on the scorecard).

    python StockAnalysisSystem/tools/validate_scores.py            # download what is missing, then test
    python StockAnalysisSystem/tools/validate_scores.py --offline  # test on the stored data only

Needs a universe snapshot (refresh_universe.py). Downloads several GB from SEC in small answers (about
15 minutes) and keeps an extract in data/universe/validation. Safe to interrupt.
"""

import argparse
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import requests

from StockAnalysisSystem.src.config import DATA_DIR
from StockAnalysisSystem.src.scoring import record
from StockAnalysisSystem.src.scoring import validation as v
from StockAnalysisSystem.src.scoring.scorecard import BLOCKS
from StockAnalysisSystem.src.universe.fact_checks import fees
from StockAnalysisSystem.src.universe.sources import PREDECESSOR_CIKS
from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.src.utils import sec_edgar

FOLDER = DATA_DIR / "universe" / "validation"
PRICE_START = "2012-01-01"
FIRST_TEST = "2013-06-30"  # SEC data starts in 2009-2011 and the metrics need four fiscal years
BENCHMARK = "SPY"
THREADS = 5  # about 7 requests per second; SEC allows 10
FACT_CHUNK = 250
PRICE_BATCH = 200


def load_companies() -> pd.DataFrame:
    snapshot = UniverseStore().load_snapshot()
    if snapshot.empty:
        raise SystemExit("No universe snapshot: run refresh_universe.py first.")
    rows = snapshot[~snapshot["secondary_class"].astype(bool) & snapshot["cik"].notna()]
    rows = rows[["cik", "sector", "market_cap"]].copy()
    rows["cik"] = rows["cik"].astype(int).replace(PREDECESSOR_CIKS)
    return rows


def _company_facts(cik: int) -> list:
    for attempt in range(3):
        try:
            return v.extract_facts(cik, sec_edgar._fetch_json(sec_edgar.FACTS_URL.format(cik=f"{cik:010d}")))
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                return []
            time.sleep(5 * (attempt + 1))
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"SEC company facts for CIK {cik} failed three times")


def download_facts(ciks: list) -> None:
    for start in range(0, len(ciks), FACT_CHUNK):
        path = FOLDER / f"facts_{start:05d}.parquet"
        if not path.exists():
            with ThreadPoolExecutor(THREADS) as pool:
                rows = [row for part in pool.map(_company_facts, ciks[start:start + FACT_CHUNK]) for row in part]
            pd.DataFrame(rows, columns=v.FACT_COLUMNS).to_parquet(path)
        print(f"SEC company facts: {min(start + FACT_CHUNK, len(ciks))}/{len(ciks)}", flush=True)


def download_prices(symbols: list) -> None:
    import yfinance as yf
    for start in range(0, len(symbols), PRICE_BATCH):
        path = FOLDER / f"prices_{start:05d}.parquet"
        if not path.exists():
            data = yf.download(symbols[start:start + PRICE_BATCH], start=PRICE_START, interval="1d", actions=True,
                               auto_adjust=False, progress=False, threads=True, group_by="column")
            data = data[["Close", "Adj Close", "Dividends", "Stock Splits"]].dropna(axis=1, how="all")
            if data["Close"].shape[1] < 0.9 * len(symbols[start:start + PRICE_BATCH]):
                raise SystemExit("Yahoo returned too few price series; run the command again later.")
            data.astype("float64").to_parquet(path)
        print(f"Prices: {min(start + PRICE_BATCH, len(symbols))}/{len(symbols)}", flush=True)


def load_data(companies: pd.DataFrame) -> tuple:
    facts = pd.concat([pd.read_parquet(p) for p in sorted(FOLDER.glob("facts_*.parquet"))], ignore_index=True)
    for column in ("period_end", "filed"):
        facts[column] = pd.to_datetime(facts[column])
    raw = pd.concat([pd.read_parquet(p) for p in sorted(FOLDER.glob("prices_*.parquet"))], axis=1).sort_index()
    raw = raw[raw["Close"][BENCHMARK].notna()]
    close, adjusted = raw["Close"], raw["Adj Close"]
    prices = v.Prices(close.where(close > 0), adjusted.where(adjusted > 0), raw["Dividends"].fillna(0))
    facts = v.shares_on_todays_basis(facts, raw["Stock Splits"], dict(zip(companies["cik"], companies.index)))
    return facts, prices


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--offline", action="store_true", help="use the stored data only")
    args = parser.parse_args()
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    companies = load_companies()
    FOLDER.mkdir(parents=True, exist_ok=True)
    if not args.offline:
        if not sec_edgar.is_configured():
            raise SystemExit(f"Set {sec_edgar.USER_AGENT_ENV} in .env first.")
        download_facts(sorted(companies["cik"].unique().tolist()))
        download_prices([BENCHMARK, *companies.index])

    facts, prices = load_data(companies)
    facts = facts[~fees(facts)]  # banks tag only their fees as revenue from contracts
    today = v.snapshot_at(prices.close.index[-1], facts, prices, companies.drop(columns="market_cap"))
    ratio = today["market_cap"] / companies["market_cap"].reindex(today.index)
    usable = ratio.index[ratio.between(*v.UNIT_CHECK)]
    print(f"companies {len(companies)}, with price and shares {len(today)}, share count plausible {len(usable)}")
    companies = companies.loc[usable]
    companies = companies[["cik", "sector"]].assign(shares_now=companies["market_cap"] / today["price"])

    results, market = [], []
    equal = dict.fromkeys(BLOCKS, 1 / len(BLOCKS))
    for as_of in pd.date_range(FIRST_TEST, prices.close.index[-1], freq="QE"):
        snapshot = v.snapshot_at(as_of, facts, prices, companies)
        returns = {}
        for name, days in v.HORIZONS.items():
            change = v.forward_returns(prices.total_return, as_of, days)
            returns[name] = v.cap_returns(change.reindex(snapshot.index)) if len(change) else change
            if len(change):
                market.append({"horizon": name, "benchmark": change[BENCHMARK], "all": returns[name].mean()})
        label = as_of.date().isoformat()
        large = snapshot.nlargest(1000, "market_cap")
        for sample, rows, weights in (("all", snapshot, None), ("top 1000", large, None), ("equal weights", snapshot, equal)):
            results += [{"sample": sample, **row} for row in v.evaluate_date(rows, returns, label, weights)]
        print(f"{label}: {len(snapshot)} companies", flush=True)
    results, market = pd.DataFrame(results), pd.DataFrame(market)
    results.to_csv(FOLDER / "results.csv", index=False)
    market.to_csv(FOLDER / "market.csv", index=False)
    record.build(results).to_csv(record.FILE, index=False)

    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 30)
    results = results[(results["sample"] != "equal weights") | (results["score"] == "rating")]
    for sample, rows in results.groupby("sample", sort=False):
        print(f"\n== {sample}\n{v.summarise(rows).round(3).to_string(index=False)}")
    for name, rows in (("before 2020", results[results["as_of"] < "2020"]), ("2020 and later", results[results["as_of"] >= "2020"])):
        rows = rows[(rows["sample"] == "all") & (rows["horizon"] == "12M")]
        print(f"\n== all, {name}\n{v.summarise(rows).round(3).to_string(index=False)}")
    print(f"\n== average forward return: companies listed today against {BENCHMARK}")
    print(market.groupby("horizon", sort=False)[["all", "benchmark"]].mean().round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
