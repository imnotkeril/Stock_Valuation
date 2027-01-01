"""
Ten years of every company of the universe: annual reports (SEC frames) and monthly prices with dividends and splits (Yahoo).

Style checks and the screening by history need it (SPEC F65, F68). It lives in its own file, so the snapshot stays as it is:
the years the snapshot already has are read from there, only the older ones are downloaded.

Only companies still listed today are covered (rule R6).
"""

from __future__ import annotations

import logging
import time
from datetime import date
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from StockAnalysisSystem.src.models.shareholder_returns import SHARE_RATIO_LIMITS, dividend_history, payments_frame
from StockAnalysisSystem.src.scoring.metrics import with_debt_and_gross_profit
from StockAnalysisSystem.src.universe import build, sources
from StockAnalysisSystem.src.universe.store import UniverseStore

logger = logging.getLogger(__name__)

#: Fiscal years before the newest one
YEARS = 10
LAGS = YEARS + 1
#: Calendar years to ask for: until spring the newest annual report is that of the year before last
FRAME_YEARS = LAGS + 2
_BALANCE_EXTRA = {
    "goodwill": ("Goodwill",), "intangibles": ("IntangibleAssetsNetExcludingGoodwill", "FiniteLivedIntangibleAssetsNet"),
    "preferred": ("PreferredStockValue",),
}
_YEAR_EXTRA = {
    "net_common": ("NetIncomeLossAvailableToCommonStockholdersBasic",),
    "property_gains": ("GainLossOnSaleOfProperties", "GainsLossesOnSalesOfInvestmentRealEstate", "GainLossOnSaleOfPropertyPlantEquipment"),
}
#: Companies without dilution report this number only (Exxon)
_PLAIN_SHARES = ("WeightedAverageNumberOfSharesOutstandingBasic", "WeightedAverageNumberOfShareOutstandingBasicAndDiluted")
#: Not needed beyond the years of the snapshot
_SKIPPED = ("buybacks", "stock_issued", "current_assets", "current_liabilities", "total_assets")
#: Names that companies used before the revenue standard of 2018, tried after the current ones
_BEFORE_2019 = {"revenue": ("SalesRevenueNet", "SalesRevenueGoodsNet"), "cost_of_revenue": ("CostOfGoodsSold",)}
QUARTER_ITEMS = {"quarter_operating_income": ("OperatingIncomeLoss",), "quarter_net_income": ("NetIncomeLoss", "ProfitLoss")}
#: Quarters needed for two comparisons with the year before; the newest one may not be filed yet
QUARTERS = 7
#: The last quarter may be this old; the fourth one is filed only inside the annual report
MAX_QUARTER_AGE_DAYS = 290
#: Share of the frames that may be missing before the history counts as not loaded
MAX_MISSING = 0.1
#: Yahoo refuses after some 2,500 requests in two minutes
SECONDS_PER_BATCH = 12.0
DIVIDEND_YEARS = YEARS
#: A share count further from that of the next year than this is a unit error of the filing
MAX_SHARE_JUMP = 10.0


def store() -> UniverseStore:
    """A file next to the snapshot."""
    return UniverseStore(UniverseStore().path.with_name("history.db"))


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def frame_specs(today: date) -> List[sources.FrameSpec]:
    """Frames outside the universe snapshot: older years, a few more items, and the last quarters."""
    there = {(s.concept, s.period) for s in sources.frame_specs(today)}
    specs = [s for s in sources.frame_specs(today, FRAME_YEARS, FRAME_YEARS) if s.item not in _SKIPPED and (s.concept, s.period) not in there]
    for year in range(today.year - FRAME_YEARS + 1, today.year + 1):
        names = {**_YEAR_EXTRA, **(_BEFORE_2019 if year < 2019 else {})}
        for item, concepts in names.items():
            after = len(sources.DURATION_CONCEPTS.get(item, ()))
            specs += [sources.FrameSpec(item, c, after + n, f"CY{year}", "USD", date(year, 12, 31)) for n, c in enumerate(concepts)]
        specs += [sources.FrameSpec("basic_shares", c, n, f"CY{year}", "shares", date(year, 12, 31)) for n, c in enumerate(_PLAIN_SHARES)]
        for quarter in range(1, 5):
            end = sources._quarter_end(year, quarter)
            if end <= today:
                specs += [sources.FrameSpec(item, c, n, f"CY{year}Q{quarter}I", "USD", end)
                          for item, concepts in _BALANCE_EXTRA.items() for n, c in enumerate(concepts)]
    ends = [end for year in (today.year, today.year - 1, today.year - 2) for quarter in range(4, 0, -1)
            if (end := sources._quarter_end(year, quarter)) <= today][:QUARTERS]
    specs += [sources.FrameSpec(item, c, n, f"CY{end.year}Q{(end.month - 1) // 3 + 1}", "USD", end)
              for end in ends for item, concepts in QUARTER_ITEMS.items() for n, c in enumerate(concepts)]
    return specs


def members(snapshot: pd.DataFrame) -> pd.DataFrame:
    """Companies with annual figures, one share class each, traded often enough. ``snapshot`` is indexed by symbol."""
    if "cik" not in snapshot:  # a snapshot built without SEC
        return snapshot.iloc[:0]
    left_out = [snapshot[flag].fillna(False).astype(bool) for flag in ("secondary_class", "illiquid", "no_fundamentals")]
    return snapshot[~(left_out[0] | left_out[1] | left_out[2]) & snapshot["cik"].notna()]


def _month(today: date) -> str:
    return f"{today:%Y-%m}"


def price_months(db: Optional[UniverseStore] = None) -> List[str]:
    """Months in which prices were loaded, newest first."""
    db = db or store()
    if not db.path.exists():
        return []
    with db._connect() as connection:
        return [r[0] for r in connection.execute("SELECT DISTINCT as_of FROM price_stats ORDER BY as_of DESC")]


def status(snapshot: pd.DataFrame, today: Optional[date] = None) -> Dict[str, Any]:
    """What is loaded: requests to SEC and price histories still to do, and whether there is enough to work with."""
    today, db = today or date.today(), store()
    specs, symbols = frame_specs(today), list(members(snapshot).index)
    due = len(build.due_frames(db, specs, today)) if db.path.exists() else len(specs)
    never = sum(db.frame_age_days(s.concept, s.period) is None for s in specs) if db.path.exists() else len(specs)
    months = price_months(db)
    have = db.price_stat_symbols(months[0]) if months else set()
    return {"frames": len(specs), "frames_due": due, "prices": len(symbols),
            "prices_due": len(set(symbols) - (have if months and months[0] == _month(today) else set())),
            "month": months[0] if months else None, "ready": never <= MAX_MISSING * len(specs)}


def parse_prices(data: pd.DataFrame, symbol: str) -> Dict[str, Any]:
    """Month-end closes, dividends and splits of one symbol from a Yahoo download; empty without prices."""
    if ("Close", symbol) not in data.columns:
        return {}
    close = data["Close", symbol].dropna()
    if close.empty:
        return {}

    def events(name: str) -> List[List[Any]]:
        if (name, symbol) not in data.columns:
            return []
        found = data[name, symbol].dropna()
        return [[f"{day:%Y-%m-%d}", round(float(v), 6)] for day, v in found[found > 0].items()]

    return {"close": [[f"{day:%Y-%m}", round(float(v), 4)] for day, v in close.items()],
            "dividends": events("Dividends"), "splits": events("Stock Splits")}


def fetch_prices(symbols: Sequence[str], today: date) -> pd.DataFrame:
    """Monthly prices with dividends and splits, both on today's split basis (network only)."""
    import yfinance as yf
    data = yf.download(list(symbols), start=f"{today.year - YEARS - 1}-01-01", interval="1mo", auto_adjust=False, actions=True,
                       progress=False, threads=True, group_by="column")
    return data if data is not None else pd.DataFrame()


def refresh(snapshot: pd.DataFrame, today: Optional[date] = None, progress: build.Progress = build._silent) -> Dict[str, int]:
    """Download what is missing; a stopped or refused run continues where it ended."""
    today, db = today or date.today(), store()
    found = build.refresh_frames(db, today, progress, frame_specs(today))
    month, symbols = _month(today), list(members(snapshot).index)
    done = db.price_stat_symbols(month)
    todo = [s for s in symbols if s not in done]
    without, empty = 0, 0
    for start in range(0, len(todo), sources.PRICE_BATCH):
        batch, began = todo[start:start + sources.PRICE_BATCH], time.monotonic()
        try:
            data = fetch_prices(batch, today)
        except Exception as exc:  # noqa: BLE001 - one failed batch must not stop the rest
            logger.warning("Monthly prices failed: %s", exc)
            data = pd.DataFrame()
        # the dividend record takes most of the time of a table, so it is counted once, as of the day of the prices
        rows = {s: {**row, "figures": _of_prices(row, today)} for s in batch if (row := parse_prices(data, s))}
        db.save_price_stats(month, rows)
        without += len(batch) - len(rows)
        progress("Monthly prices", min(start + len(batch), len(todo)), len(todo))
        empty = 0 if rows else empty + 1
        if empty == 2:  # Yahoo refuses; asking on would only prolong it
            without += len(todo) - start - len(batch)
            break
        if start + len(batch) < len(todo):
            time.sleep(max(0.0, SECONDS_PER_BATCH - (time.monotonic() - began)))
    if len(todo) - without + len(done) >= 0.9 * len(symbols):  # older months only take space now
        with db._connect() as connection:
            connection.execute("DELETE FROM price_stats WHERE as_of<>?", (month,))
    return {**found, "without_prices": without}


# ---------------------------------------------------------------------------
# One row per company
# ---------------------------------------------------------------------------
def adjusted_shares(reported: Sequence[float], ends: Sequence[pd.Timestamp], splits: Sequence[Sequence[Any]], now: float) -> List[float]:
    """
    Share counts on today's split basis, newest year first.

    A frame holds the value of the last report that showed the year, and two later reports repeat it on their own basis. So a
    split after the year may be in the number already. The basis that fits the next year best is taken.
    """
    found, following = [], now
    days = [(pd.Timestamp(day), float(ratio)) for day, ratio in splits if ratio > 0]
    for value, end in zip(reported, ends):
        if not value > 0:
            found.append(np.nan)
            continue
        later = [ratio for day, ratio in days if day > end]
        options = [value * float(np.prod(later[n:])) for n in range(len(later) + 1)]
        best = min(options, key=lambda o: abs(np.log(o / following))) if following > 0 else options[0]
        if following > 0 and not 1 / MAX_SHARE_JUMP <= best / following <= MAX_SHARE_JUMP:
            found.append(np.nan)
            continue
        found.append(best)
        following = best
    return found


def _of_prices(payload: Mapping[str, Any], today: date) -> Dict[str, Any]:
    """Highest close of three years, change of three months, and the dividend record."""
    close = pd.Series(dict(payload["close"]), dtype=float)
    close.index = pd.PeriodIndex(close.index, freq="M")
    last = pd.Period(today, "M")
    recent = close[close.index > last - 36]
    row: Dict[str, Any] = {"high_3y": float(recent.max()) if len(recent) >= 24 else None,
                           "change_3m": float(close.iloc[-1] / close.iloc[-4] - 1) if len(close) > 3 else None}
    paid = dividend_history(payments_frame(payload["dividends"]), pd.Timestamp(today))
    first = close.index[0]
    row.update(pays=paid["pays"], dividend_growth_5y=paid["growth"].get(5), dividend_growth_10y=paid["growth"].get(DIVIDEND_YEARS),
               dividend_years=float(min(paid["no_cut_streak"], DIVIDEND_YEARS)) if paid["pays"] else 0.0,
               price_years=(last - first).n / 12)
    return row


def _quarters(facts: pd.DataFrame, item: str, today: date) -> pd.DataFrame:
    """``cik`` -> how many of the last two quarters beat the same quarter a year before, and the end of the last one."""
    data = facts[facts["item"] == item][["cik", "period_end", "value"]].sort_values("period_end")
    if data.empty:
        return pd.DataFrame(columns=["better", "quarter_end"])
    before = data.assign(period_end=data["period_end"] + pd.DateOffset(years=1)).rename(columns={"value": "before"})
    pairs = pd.merge_asof(data, before.sort_values("period_end"), on="period_end", by="cik", direction="nearest",
                          tolerance=pd.Timedelta(days=20)).dropna(subset=["before"])
    last = pairs.sort_values("period_end").groupby("cik").tail(2)
    found = last.assign(better=(last["value"] > last["before"]).astype(float)).groupby("cik").agg(
        better=("better", "sum"), count=("better", "size"), quarter_end=("period_end", "max"))
    fresh = (pd.Timestamp(today) - found["quarter_end"]).dt.days <= MAX_QUARTER_AGE_DAYS
    return found.loc[fresh & (found["count"] == 2), ["better", "quarter_end"]]


def _facts(ciks: pd.Series) -> pd.DataFrame:
    """Figures of both files; those of the snapshot first. Years before a new registration come from the former registrant."""
    found = pd.concat([UniverseStore().load_facts(), store().load_facts()], ignore_index=True)
    earlier = {old: new for new, old in sources.PREDECESSOR_CIKS.items()}
    found["cik"] = found["cik"].replace(earlier)
    return found[found["cik"].isin(set(ciks))].drop_duplicates(["cik", "item", "period_end"])


def table(snapshot: pd.DataFrame, today: Optional[date] = None) -> pd.DataFrame:
    """
    The companies of ``snapshot`` with ``<item>_<years back>`` for ten years and the figures of :func:`_of_prices`.

    Also: ``shares_<n>`` on today's split basis, ``year_price_<n>`` at the end of the fiscal year, ``better_operating_income`` and
    ``better_net_income`` of the last two quarters. Empty before the history was loaded.
    """
    companies, today = members(snapshot), today or date.today()
    if companies.empty or not store().path.exists():
        return pd.DataFrame()
    ciks = companies["cik"].astype(int)
    facts = _facts(ciks)
    anchors = pd.to_datetime(pd.Series(companies["fiscal_year_end"].to_numpy(), index=ciks.to_numpy())).dropna()
    years = build.by_years_back(facts[~facts["item"].isin(QUARTER_ITEMS)], anchors, YEARS)
    quarters = {f"better_{item.removeprefix('quarter_')}": _quarters(facts, item, today) for item in QUARTER_ITEMS}
    for name, found in quarters.items():
        years[name] = found["better"].reindex(years.index)
    years["quarter_end"] = quarters["better_net_income"]["quarter_end"].reindex(years.index)
    years = years.reindex(ciks.to_numpy()).set_axis(companies.index)
    base = companies.drop(columns=[c for c in companies.columns if c in years.columns])
    result = with_debt_and_gross_profit(pd.concat([base, years], axis=1), LAGS)

    months = price_months()
    payloads = store().load_price_stats(months[0]) if months else {}
    ends = pd.to_datetime(result["fiscal_year_end"])
    now = pd.to_numeric(result["market_cap"]) / pd.to_numeric(result["price"])
    empty = dict.fromkeys(result.index, np.nan)
    counts = {c: result[c].to_dict() if c in result else empty for item in ("diluted_shares", "basic_shares") for c in (f"{item}_{n}" for n in range(LAGS))}
    rows: Dict[str, Dict[str, Any]] = {}
    for symbol in result.index.intersection(list(payloads)):
        payload, newest = payloads[symbol], ends[symbol]
        row = dict(payload.get("figures") or _of_prices(payload, today))
        if pd.notna(newest):
            days = [newest - pd.DateOffset(years=n) for n in range(LAGS)]
            item = "diluted_shares" if pd.notna(counts["diluted_shares_0"][symbol]) else "basic_shares"  # never both in one series
            reported = [counts[f"{item}_{n}"][symbol] for n in range(LAGS)]
            close = dict(payload["close"])
            for n, count in enumerate(adjusted_shares(reported, days, payload["splits"], now[symbol])):
                row[f"shares_{n}"], row[f"year_price_{n}"] = count, close.get(f"{days[n]:%Y-%m}")
        rows[symbol] = row
    extra = pd.DataFrame.from_dict(rows, orient="index").reindex(result.index)
    result = pd.concat([result, extra], axis=1).copy()
    result.attrs.update(snapshot.attrs, prices_month=months[0] if months else None)
    return result


def same_basis(now: pd.Series, before: pd.Series) -> pd.Series:
    """True where a share count moved as far as buybacks and issues go; larger moves are splits, mergers or unit errors."""
    return (now / before.where(before > 0)).between(*SHARE_RATIO_LIMITS)


def lag_columns(data: pd.DataFrame, item: str, count: int = LAGS) -> Tuple[str, ...]:
    return tuple(f"{item}_{n}" for n in range(count) if f"{item}_{n}" in data.columns)
