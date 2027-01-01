"""Companies of one industry with their filed figures (SPEC F66): the list from Yahoo, the amounts from the universe store."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pandas as pd

from StockAnalysisSystem.src import config
from StockAnalysisSystem.src.models.crisis_resilience import by_fiscal_year
from StockAnalysisSystem.src.universe import sources
from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.src.utils import sec_edgar

logger = logging.getLogger(__name__)

LIST_DAYS = 30
ITEMS = ("revenue", "cost_of_revenue", "gross_profit", "capex")
RESEARCH = "ResearchAndDevelopmentExpense"


@dataclass(frozen=True)
class Industry:
    """``facts`` has the columns of the universe store; ``why`` says what is missing when it is empty."""

    name: str
    own: Optional[int] = None
    listed: int = 0
    facts: Optional[pd.DataFrame] = None
    why: str = ""


def _screen(industry: str, offset: int) -> Dict[str, Any]:
    """One page of the Yahoo screener (network only; patched in tests)."""
    import yfinance as yf
    from yfinance import EquityQuery as Query
    query = Query("and", [Query("eq", ["region", "us"]), Query("eq", ["industry", industry.replace(" - ", "\u2014")]),
                          Query("is-in", ["exchange", *sources.US_EXCHANGES])])
    return yf.screen(query, size=sources.PAGE_SIZE, offset=offset, sortField="intradaymarketcap", sortAsc=False)


def symbols(industry: str) -> List[str]:
    """Tickers of the industry on US exchanges today; kept for :data:`LIST_DAYS` days, an older list when Yahoo does not answer."""
    path = config.CACHE_DIR / "industries" / (re.sub(r"\W+", "_", industry.lower()) + ".json")
    kept: List[str] = []
    try:
        kept = json.loads(path.read_text(encoding="utf-8"))
        if config.OFFLINE_MODE or time.time() - path.stat().st_mtime < LIST_DAYS * 86400:
            return kept
    except (OSError, ValueError):
        pass
    if config.OFFLINE_MODE:
        return kept
    found: List[str] = []
    try:
        for page in range(sources.MAX_PAGES):
            result = _screen(industry, page * sources.PAGE_SIZE) or {}
            quotes = result.get("quotes") or []
            found += [str(q["symbol"]).upper() for q in quotes if q.get("quoteType") == "EQUITY" and q.get("symbol")]
            if not quotes or (page + 1) * sources.PAGE_SIZE >= int(result.get("total") or 0):
                break
    except Exception as exc:  # noqa: BLE001 - network, or an industry the screener does not know
        logger.info("No list of the industry %s: %s", industry, exc)
        return kept
    if found:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(found), encoding="utf-8")
    return found or kept


def _research(year: int) -> pd.DataFrame:
    """Research and development of all companies for one calendar year, in the columns of the store."""
    url = sources.FRAMES_URL.format(concept=RESEARCH, unit="USD", period=f"CY{year}")
    data = sec_edgar._cached_json(f"frame_{RESEARCH}_{year}", url)
    rows = data.get("data") or [] if isinstance(data, dict) else []
    frame = pd.DataFrame([(r["cik"], "research", pd.Timestamp(r["end"]), float(r["val"])) for r in rows if r.get("val") is not None],
                         columns=["cik", "item", "period_end", "value"])
    return frame.assign(cik=frame["cik"].replace({old: new for new, old in sources.PREDECESSOR_CIKS.items()}))


def with_research(industry: Industry) -> pd.DataFrame:
    """Facts of the industry with the item ``research`` for the last two years of the company; two requests to SEC a day at most."""
    facts = industry.facts
    last = int(by_fiscal_year(facts[(facts["cik"] == industry.own) & (facts["item"] == "revenue")].set_index("period_end")["value"].sort_index()).index[-1])
    found = pd.concat([_research(last), _research(last - 1)], ignore_index=True)
    return pd.concat([facts, found[found["cik"].isin(facts["cik"].unique())]], ignore_index=True)


def load(ticker: str, name: Optional[str]) -> Industry:
    """Figures of every company of the industry that files with SEC."""
    if not name:
        return Industry("", why="the industry of this company is not known")
    store = UniverseStore()
    if not store.path.exists():
        return Industry(name, why="it needs the company universe. Open Market Screener and download it once")
    tickers = symbols(name)
    if not tickers:
        return Industry(name, why="Yahoo Finance gave no list of the companies of this industry")
    ciks = sources.fetch_cik_map()
    own = ciks.get(ticker.strip().upper().replace(".", "-"))
    if own is None:
        return Industry(name, listed=len(tickers), why="this company does not file with SEC")
    members = {ciks[t] for t in tickers if t in ciks} | {own}
    earlier = {old: new for new, old in sources.PREDECESSOR_CIKS.items() if new in members}
    facts = store.facts_of([*members, *earlier], ITEMS)
    facts["cik"] = facts["cik"].replace(earlier)
    facts = facts.drop_duplicates(["cik", "item", "period_end"])
    if facts.empty or own not in set(facts["cik"]):
        return Industry(name, own, len(tickers), why="the company universe has no annual figures of this company")
    return Industry(name, own, len(tickers), facts)
