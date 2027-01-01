"""
Who was in the same situation before and how it ended (SPEC F64), with the test whether that says anything about the future.

The rules below were fixed and committed before the first look at a result.

**A case** is a company on 30 June of a year, described only by what was filed and traded by that day:

* ``size``: place of the market value in the sector on that day, 0 to 1;
* ``growth``: yearly growth of revenue over three years;
* ``margin_gap``: margin minus the median of the three fiscal years before;
* ``multiple_gap``: logarithm of the price multiple over its median on the 30 June of up to five years before (two at least);
* ``debt``: borrowings / assets.

Operating margin and price to sales; for financial companies and real estate net margin, and equity / assets for ``debt``; price to book
for financial companies.

**Similar** are cases of other companies of the same sector that ended by the day of the question. Each characteristic is turned into its place
among those cases; the distance is the average difference of places, four characteristics at least. The closest 50 within 0.20,
cases of one company at least three years apart, so that their outcomes do not overlap; with fewer than 30 there is no answer.

**Outcomes**, each minus the median of the sector over the same time: yearly total return over 3 and 5 years, yearly growth of revenue over 3.

**The test** asks every 30 June on which both the cases and the answer are known. The forecast is the middle outcome of the similar cases.
It has power when, over 3 years, all of this holds (:func:`verdict`): average rank correlation of forecast and outcome of at least 0.05 with
t of at least 2 (Newey-West, two lags); positive in six of seven of the years; the quarters of the similar cases describe the
outcome better than the quarters of all cases of the sector, by at least 1% on average and in five of seven of the years. Revenue is
judged by the same conditions on its own. Five years of outcome leave too few dates, so they are shown and not judged. Nothing is tuned afterwards.

Only companies still listed today are covered (rule R6): those that failed or were bought are missing among the cases and the answers.

**Result** (2027-01-02, docs/review/SIMILAR_CASES.md): no power for the return, so the page shows the cases as examples and not as a
forecast. ``tools/similar_cases_study.py`` writes the cases to ``data/universe/validation``; they stay on this computer, because they come
from prices of Yahoo Finance.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from StockAnalysisSystem.src.scoring.metrics import with_debt_and_gross_profit
from StockAnalysisSystem.src.scoring.similar import FINANCIAL_SECTORS
from StockAnalysisSystem.src.scoring.validation import mean_t_stat
from StockAnalysisSystem.src.universe.sources import MIN_MARKET_CAP
from StockAnalysisSystem.src.universe.store import UniverseStore

FEATURES = ("size", "growth", "margin_gap", "multiple_gap", "debt")
BOOK_SECTORS = ("Financials",)
MIN_CASES, MAX_CASES, MAX_DISTANCE, MIN_KNOWN = 30, 50, 0.20, 4
NORM_YEARS, MIN_NORM_YEARS = 5, 2
#: Years between two cases of one company
APART = 3
#: Outcome -> years until it is known
OUTCOMES: Dict[str, int] = {"return_3y": 3, "return_5y": 5, "revenue_3y": 3}
QUARTERS = (0.25, 0.5, 0.75)
#: What the test asks for
MIN_IC, MIN_T, MIN_SKILL, POSITIVE_SHARE, BETTER_SHARE, LAGS = 0.05, 2.0, 0.01, 6 / 7, 5 / 7, 2
#: The fiscal year three years later must end within this many days of the day expected
TOLERANCE_DAYS = 45


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------
def _ratio(top: pd.Series, bottom: pd.Series) -> pd.Series:
    return (top / bottom.where(bottom > 0)).replace([np.inf, -np.inf], np.nan)


def describe(snapshot: pd.DataFrame) -> pd.DataFrame:
    """Characteristics that need one day only, the price multiple and revenue. Rows like those of ``validation.snapshot_at``."""
    data = with_debt_and_gross_profit(snapshot)

    def get(column: str) -> pd.Series:
        return pd.to_numeric(data[column], errors="coerce").astype(float) if column in data else pd.Series(np.nan, index=data.index)

    financial, book = data["sector"].isin(FINANCIAL_SECTORS), data["sector"].isin(BOOK_SECTORS)
    margins = [_ratio(get(f"net_income_{k}").where(financial, get(f"operating_income_{k}")), get(f"revenue_{k}")) for k in range(4)]
    before = pd.concat(margins[1:], axis=1)
    assets, cap = get("total_assets_0"), get("market_cap")
    return pd.DataFrame({
        "sector": data["sector"], "size": cap.groupby(data["sector"]).rank(pct=True),
        "growth": _ratio(get("revenue_0").where(get("revenue_0") > 0), get("revenue_3")) ** (1 / 3) - 1,
        "margin_gap": margins[0] - before.median(axis=1).where(before.notna().sum(axis=1) >= MIN_NORM_YEARS),
        "debt": _ratio(get("equity_0").where(financial, get("debt_0")), assets),
        "multiple": _ratio(cap, get("equity_0").where(book, get("revenue_0"))),
        "revenue": get("revenue_0"), "fiscal_year_end": pd.to_datetime(data["fiscal_year_end"]),
    })


def total_returns(total_return: pd.DataFrame, as_of: pd.Timestamp, years: int) -> pd.Series:
    """Yearly total return from the first close after ``as_of`` to the last one within ``years``; empty when that time is not over."""
    end_day = as_of + pd.DateOffset(years=years)
    start, end = total_return.index.searchsorted(as_of, side="right"), total_return.index.searchsorted(end_day, side="right") - 1
    if total_return.index[-1] < end_day or end <= start:
        return pd.Series(dtype=float)
    return (total_return.iloc[end] / total_return.iloc[start]) ** (1 / years) - 1


def against_sector(values: pd.Series, sectors: pd.Series) -> pd.Series:
    return values - values.groupby(sectors).transform("median")


def build_cases(snapshots: Mapping[pd.Timestamp, pd.DataFrame], total_return: pd.DataFrame) -> pd.DataFrame:
    """One row per company and day: :data:`FEATURES`, ``sector`` and :data:`OUTCOMES` (missing until they are known)."""
    days = {day: describe(rows) for day, rows in sorted(snapshots.items())}
    out = []
    for day, now in days.items():
        earlier = [days[d]["multiple"].reindex(now.index) for n in range(1, NORM_YEARS + 1) if (d := day - pd.DateOffset(years=n)) in days]
        norm = pd.concat(earlier, axis=1) if earlier else pd.DataFrame(index=now.index)
        usual = norm.median(axis=1).where(norm.notna().sum(axis=1) >= MIN_NORM_YEARS)
        rows = now.assign(multiple_gap=np.log(_ratio(now["multiple"], usual)))
        for name, years in OUTCOMES.items():
            if name.startswith("return"):
                found = total_returns(total_return, day, years).reindex(rows.index)
            else:
                later = days.get(day + pd.DateOffset(years=years))
                found = pd.Series(np.nan, index=rows.index)
                if later is not None:
                    later = later.reindex(rows.index)
                    gap = (later["fiscal_year_end"] - rows["fiscal_year_end"]).dt.days - years * 365.25
                    found = (_ratio(later["revenue"], rows["revenue"]) ** (1 / years) - 1).where(gap.abs() <= TOLERANCE_DAYS)
            rows[name] = against_sector(found, rows["sector"])
        out.append(rows.assign(as_of=day))
    table = pd.concat(out).rename_axis("symbol").reset_index()
    return table[["as_of", "symbol", "sector", *FEATURES, "multiple", *OUTCOMES]]


# ---------------------------------------------------------------------------
# Similar cases
# ---------------------------------------------------------------------------
def _places(values: np.ndarray, among: np.ndarray) -> np.ndarray:
    """Share of ``among`` below each value, ties counted half; missing stays missing."""
    known = np.sort(among[~np.isnan(among)])
    if not len(known):
        return np.full(len(values), np.nan)
    place = (np.searchsorted(known, values, "left") + np.searchsorted(known, values, "right")) / 2 / len(known)
    return np.where(np.isnan(values), np.nan, place)


def known_cases(cases: pd.DataFrame, sector: str, day: pd.Timestamp, outcome: str) -> pd.DataFrame:
    """Cases of the sector whose ``outcome`` was over by ``day``."""
    over = cases["as_of"] <= day - pd.DateOffset(years=OUTCOMES[outcome])
    return cases[over & (cases["sector"] == sector) & cases[outcome].notna()]


def similar(pool: pd.DataFrame, targets: pd.DataFrame) -> List[pd.DataFrame]:
    """For every row of ``targets`` its similar cases out of ``pool`` with their ``distance``, closest first; empty when too few."""
    if pool.empty or targets.empty:
        return [pool.iloc[:0].assign(distance=[])] * len(targets)
    here = np.column_stack([_places(pool[f].to_numpy(float), pool[f].to_numpy(float)) for f in FEATURES])
    there = np.column_stack([_places(targets[f].to_numpy(float), pool[f].to_numpy(float)) for f in FEATURES])
    symbols, years, out = pool["symbol"].to_numpy(), pool["as_of"].dt.year.to_numpy(), []
    for symbol, place in zip(targets["symbol"], there):
        gaps = np.abs(here - place)
        known = (~np.isnan(gaps)).sum(axis=1)
        distance = np.where(known >= MIN_KNOWN, np.nansum(gaps, axis=1) / np.maximum(known, 1), np.inf)
        distance[symbols == symbol] = np.inf
        order = np.argsort(distance, kind="stable")
        chosen: List[int] = []
        taken: Dict[str, List[int]] = {}
        for i in order[distance[order] <= MAX_DISTANCE]:
            if all(abs(years[i] - other) >= APART for other in taken.get(symbols[i], ())):
                taken.setdefault(symbols[i], []).append(years[i])
                chosen.append(i)
                if len(chosen) == MAX_CASES:
                    break
        chosen = chosen if len(chosen) >= MIN_CASES else []
        out.append(pool.iloc[chosen].assign(distance=distance[chosen]))
    return out


# ---------------------------------------------------------------------------
# A company today
# ---------------------------------------------------------------------------
def cases_file() -> Path:
    return UniverseStore().path.parent / "validation" / "similar_cases.parquet"


@lru_cache(maxsize=1)
def _read(path: str, modified: float) -> pd.DataFrame:
    return pd.read_parquet(path)


def load_cases(path: Optional[Path] = None) -> pd.DataFrame:
    """The stored cases; empty when the study was never run on this computer."""
    path = path or cases_file()
    return _read(str(path), path.stat().st_mtime) if path.exists() else pd.DataFrame()


def today(snapshot: pd.DataFrame, cases: pd.DataFrame, symbol: str, day: pd.Timestamp) -> pd.DataFrame:
    """
    One row like those of ``cases`` for ``symbol`` out of the universe of ``day``; empty when the company is not in it.

    The usual multiple is the median on the 30 June of the five years that ended a year before ``day`` or earlier, as in the cases.
    """
    rows = snapshot[~snapshot["secondary_class"].astype(bool) & snapshot["fiscal_year_end"].notna()
                    & (pd.to_numeric(snapshot["market_cap"]) >= MIN_MARKET_CAP)]
    if symbol not in rows.index:
        return pd.DataFrame()
    row = describe(rows).loc[[symbol]]
    past = cases[(cases["symbol"] == symbol) & (cases["as_of"] <= day - pd.DateOffset(years=1)) & (cases["as_of"] > day - pd.DateOffset(years=NORM_YEARS + 1))]
    usual = past["multiple"].median() if past["multiple"].notna().sum() >= MIN_NORM_YEARS else math.nan
    row["multiple_gap"] = np.log(_ratio(row["multiple"], pd.Series(usual, index=row.index, dtype=float)))
    return row.assign(as_of=day).rename_axis("symbol").reset_index()[["as_of", "symbol", "sector", *FEATURES, "multiple"]]


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------
def ask(cases: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """Every question whose answer is known: outcome, quarters of the similar cases (``q25`` ...) and of the whole sector (``s25`` ...)."""
    rows: List[Dict[str, Any]] = []
    answered = cases[cases[outcome].notna()]
    for (day, sector), targets in answered.groupby(["as_of", "sector"]):
        pool = known_cases(cases, sector, day, outcome)
        if pool.empty:
            continue
        whole = pool[outcome].quantile(list(QUARTERS)).to_numpy()
        for (_, target), found in zip(targets.iterrows(), similar(pool, targets)):
            near = found[outcome].quantile(list(QUARTERS)).to_numpy() if len(found) else [math.nan] * 3
            rows.append({"as_of": day, "sector": sector, "symbol": target["symbol"], "outcome": target[outcome], "cases": len(found),
                         **{f"q{q * 100:.0f}": v for q, v in zip(QUARTERS, near)}, **{f"s{q * 100:.0f}": v for q, v in zip(QUARTERS, whole)}})
    return pd.DataFrame(rows, columns=["as_of", "sector", "symbol", "outcome", "cases", "q25", "q50", "q75", "s25", "s50", "s75"])


def _quarter_loss(rows: pd.DataFrame, prefix: str) -> float:
    """Average miss of three quarters, weighted so that the true quarters give the smallest one (pinball loss)."""
    losses = []
    for q in QUARTERS:
        miss = rows["outcome"] - rows[f"{prefix}{q * 100:.0f}"]
        losses.append(np.maximum(q * miss, (q - 1) * miss).mean())
    return float(np.mean(losses))


def by_year(answers: pd.DataFrame) -> pd.DataFrame:
    """One row per day of the question: companies, share with an answer, rank correlation, best minus worst fifth, gain of the quarters."""
    out = []
    for day, rows in answers.groupby("as_of"):
        known = rows[rows["cases"] > 0]
        if len(known) < 2 * MIN_CASES:
            continue
        groups = np.ceil(known["q50"].rank(method="first") / len(known) * 5)
        middle = known["outcome"].groupby(groups).median()
        out.append({"as_of": day, "companies": len(known), "answered": len(known) / len(rows),
                    "ic": float(known["q50"].rank().corr(known["outcome"].rank())), "spread": float(middle[5] - middle[1]),
                    "skill": 1 - _quarter_loss(known, "q") / _quarter_loss(known, "s"),
                    "inside": float(known["outcome"].between(known["q25"], known["q75"]).mean())})
    return pd.DataFrame(out, columns=["as_of", "companies", "answered", "ic", "spread", "skill", "inside"])


def verdict(years: pd.DataFrame) -> Dict[str, Any]:
    """The conditions in the head of this file, one by one, and ``power`` when all hold."""
    n = len(years)
    ic, t, skill = (float(years["ic"].mean()), mean_t_stat(years["ic"], LAGS), float(years["skill"].mean())) if n else (math.nan,) * 3
    checks = {"ic": ic >= MIN_IC, "t": t >= MIN_T, "positive": n > 0 and (years["ic"] > 0).sum() >= math.ceil(POSITIVE_SHARE * n - 1e-9),
              "skill": skill >= MIN_SKILL, "better": n > 0 and (years["skill"] > 0).sum() >= math.ceil(BETTER_SHARE * n - 1e-9)}
    return {"years": n, "ic": ic, "t": t, "skill": skill, "checks": {k: bool(v) for k, v in checks.items()}, "power": bool(all(checks.values()))}


def by_sector(answers: pd.DataFrame, sectors: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Average rank correlation of each sector over the years, for information."""
    out = []
    for sector, rows in answers[answers["cases"] > 0].groupby("sector"):
        if sectors is None or sector in sectors:
            ics = [g["q50"].rank().corr(g["outcome"].rank()) for _, g in rows.groupby("as_of") if len(g) >= 20]
            out.append({"sector": sector, "questions": len(rows), "years": len(ics), "ic": float(np.mean(ics)) if ics else math.nan})
    return pd.DataFrame(out, columns=["sector", "questions", "years", "ic"])
