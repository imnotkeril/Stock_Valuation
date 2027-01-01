"""
Bulk data sources of the wide universe (ADR-009).

Each function makes a few requests that cover many companies. They raise on provider errors:
the refresh (``build.py``) decides what can be skipped.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd
import requests

from StockAnalysisSystem.src.utils import sec_edgar

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Listed companies and quotes (Yahoo screener)
# ---------------------------------------------------------------------------
#: Canonical sector -> Yahoo sector name
YAHOO_SECTORS: Dict[str, str] = {
    "Technology": "Technology", "Healthcare": "Healthcare", "Financials": "Financial Services",
    "Consumer Discretionary": "Consumer Cyclical", "Consumer Staples": "Consumer Defensive", "Energy": "Energy",
    "Industrials": "Industrials", "Materials": "Basic Materials", "Real Estate": "Real Estate",
    "Communication Services": "Communication Services", "Utilities": "Utilities",
}
US_EXCHANGES = ("NMS", "NYQ", "NGM", "NCM", "ASE")
MIN_MARKET_CAP = 300e6
MIN_PRICE = 1.0
PAGE_SIZE = 250
MAX_PAGES = 20

#: Snapshot field -> Yahoo quote field
_QUOTE_FIELDS = {
    "price": "regularMarketPrice", "market_cap": "marketCap", "shares": "sharesOutstanding",
    "avg_volume": "averageDailyVolume3Month", "eps_ttm": "epsTrailingTwelveMonths", "eps_forward": "epsForward",
    "pe": "trailingPE", "forward_pe": "forwardPE", "dividend_rate": "dividendRate",
    "high_52w": "fiftyTwoWeekHigh", "low_52w": "fiftyTwoWeekLow", "ma_200": "twoHundredDayAverage",
    "ma_50": "fiftyDayAverage",
}


def _screen(sector: str, offset: int) -> Dict[str, Any]:
    """One page of the Yahoo screener (network only; patched in tests)."""
    import yfinance as yf
    from yfinance import EquityQuery as Query
    query = Query("and", [
        Query("eq", ["region", "us"]), Query("eq", ["sector", sector]),
        Query("is-in", ["exchange", *US_EXCHANGES]),
        Query("gte", ["intradaymarketcap", MIN_MARKET_CAP]), Query("gte", ["intradayprice", MIN_PRICE]),
    ])
    return yf.screen(query, size=PAGE_SIZE, offset=offset, sortField="intradaymarketcap", sortAsc=False)


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def parse_quote(quote: Dict[str, Any], sector: str) -> Optional[Dict[str, Any]]:
    """Snapshot fields of one Yahoo quote; None for anything that is not a priced common equity."""
    if quote.get("quoteType") != "EQUITY" or not quote.get("symbol"):
        return None
    row: Dict[str, Any] = {field: _number(quote.get(source)) for field, source in _QUOTE_FIELDS.items()}
    if not row["price"] or not row["market_cap"]:
        return None
    row.update(symbol=str(quote["symbol"]).upper(), sector=sector,
               name=quote.get("longName") or quote.get("shortName") or quote["symbol"],
               exchange=quote.get("fullExchangeName"), financial_currency=quote.get("financialCurrency"),
               analyst_rating=quote.get("averageAnalystRating"))
    return row


def fetch_quotes(sector: str) -> List[Dict[str, Any]]:
    """All companies of one canonical sector above the size and price floor, largest first."""
    rows: Dict[str, Dict[str, Any]] = {}
    for page in range(MAX_PAGES):
        result = _screen(YAHOO_SECTORS[sector], page * PAGE_SIZE) or {}
        quotes = result.get("quotes") or []
        for quote in quotes:
            row = parse_quote(quote, sector)
            if row:
                rows[row["symbol"]] = row
        if not quotes or (page + 1) * PAGE_SIZE >= int(result.get("total") or 0):
            break
    return list(rows.values())


# ---------------------------------------------------------------------------
# Fundamentals (SEC XBRL frames)
# ---------------------------------------------------------------------------
FRAMES_URL = "https://data.sec.gov/api/xbrl/frames/us-gaap/{concept}/{unit}/{period}.json"
CONCEPT_URL = "https://data.sec.gov/api/xbrl/companyconcept/CIK{cik}/us-gaap/{concept}.json"
ANNUAL_FORMS = frozenset({"10-K", "10-K/A", "10-KT", "10-KT/A", "20-F", "20-F/A", "40-F", "40-F/A"})

#: Line item -> US-GAAP concepts, preferred first. Values for a full fiscal year.
DURATION_CONCEPTS: Dict[str, Sequence[str]] = {
    "revenue": ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "RevenuesNetOfInterestExpense"),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "operating_income": ("OperatingIncomeLoss",),
    "gross_profit": ("GrossProfit",),
    "cost_of_revenue": ("CostOfRevenue", "CostOfGoodsAndServicesSold"),
    "interest_expense": ("InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt",
                         "InterestAndDebtExpense", "InterestPaidNet"),  # cash interest paid as the last resort
    "income_tax": ("IncomeTaxExpenseBenefit",),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "capex": ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"),
    "depreciation": ("DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet",
                     "DepreciationAndAmortization"),
    "dividends_paid": ("PaymentsOfDividendsCommonStock", "PaymentsOfDividends"),
    "buybacks": ("PaymentsForRepurchaseOfCommonStock",),
    "stock_issued": ("ProceedsFromIssuanceOfCommonStock",),
    "diluted_shares": ("WeightedAverageNumberOfDilutedSharesOutstanding",),
}
#: Balance sheet items (value at a date).
INSTANT_CONCEPTS: Dict[str, Sequence[str]] = {
    "total_assets": ("Assets",),
    "current_assets": ("AssetsCurrent",),
    "current_liabilities": ("LiabilitiesCurrent",),
    "equity": ("StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
    "cash": ("CashAndCashEquivalentsAtCarryingValue",
             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"),
    "short_term_investments": ("ShortTermInvestments", "MarketableSecuritiesCurrent",
                               "AvailableForSaleSecuritiesDebtSecuritiesCurrent"),
    "long_term_debt": ("LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations", "LongTermNotesPayable"),
    "long_term_debt_total": ("LongTermDebt",),
    "current_debt": ("DebtCurrent", "LongTermDebtCurrent"),
    "short_term_borrowings": ("ShortTermBorrowings",),
}
SHARE_ITEMS = {"diluted_shares"}

PREDECESSOR_CIKS = sec_edgar.PREDECESSOR_CIKS


@dataclass(frozen=True)
class FrameSpec:
    """One SEC frame: a concept for one period over all filers."""
    item: str
    concept: str
    priority: int
    period: str
    unit: str
    period_end: date


def _quarter_end(year: int, quarter: int) -> date:
    first_of_next = date(year + quarter // 4, quarter % 4 * 3 + 1, 1)
    return first_of_next - timedelta(days=1)


def frame_specs(today: date, duration_years: int = 5, instant_years: int = 4) -> List[FrameSpec]:
    """
    Frames needed for up to ``duration_years`` fiscal years.

    Balance sheets need every quarter: fiscal years end in any month and SEC files the year-end balance
    under the calendar quarter it falls into.
    """
    specs = []
    for item, concepts in DURATION_CONCEPTS.items():
        unit = "shares" if item in SHARE_ITEMS else "USD"
        for priority, concept in enumerate(concepts):
            for year in range(today.year - duration_years + 1, today.year + 1):
                specs.append(FrameSpec(item, concept, priority, f"CY{year}", unit, date(year, 12, 31)))
    for item, concepts in INSTANT_CONCEPTS.items():
        for priority, concept in enumerate(concepts):
            for year in range(today.year - instant_years + 1, today.year + 1):
                for quarter in range(1, 5):
                    end = _quarter_end(year, quarter)
                    if end <= today:
                        specs.append(FrameSpec(item, concept, priority, f"CY{year}Q{quarter}I", "USD", end))
    return specs


def fetch_frame(spec: FrameSpec) -> List[Tuple[int, str, float]]:
    """``(cik, period_end, value)`` of every filer; empty when SEC has no such frame (HTTP 404)."""
    url = FRAMES_URL.format(concept=spec.concept, unit=spec.unit, period=spec.period)
    try:
        payload = sec_edgar._fetch_json(url)
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            return []
        raise
    return [(row["cik"], row["end"], row["val"]) for row in payload.get("data") or [] if row.get("val") is not None]


def fetch_annual(cik: int, concept: str) -> List[Tuple[int, str, float]]:
    """``(cik, period_end, value)`` of every fiscal year of one company, from its annual reports only; the last filed figure counts."""
    try:
        payload = sec_edgar._fetch_json(CONCEPT_URL.format(cik=f"{cik:010d}", concept=concept))
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            return []
        raise
    found: Dict[str, float] = {}
    for fact in sorted(payload.get("units", {}).get("USD", []), key=lambda f: f["filed"]):
        if fact.get("form") in ANNUAL_FORMS and fact.get("val") is not None and "start" in fact:
            if 340 <= (date.fromisoformat(fact["end"]) - date.fromisoformat(fact["start"])).days <= 385:
                found[fact["end"]] = float(fact["val"])
    return [(cik, end, value) for end, value in found.items()]


def fetch_cik_map() -> Dict[str, int]:
    """Ticker -> CIK of all SEC-registered tickers (empty when EDGAR is unavailable)."""
    data = sec_edgar._cached_json("company_tickers", sec_edgar.TICKERS_URL)
    if not isinstance(data, dict):
        return {}
    return {str(row["ticker"]).upper(): int(row["cik_str"]) for row in data.values() if isinstance(row, dict)}


# ---------------------------------------------------------------------------
# Index membership (Wikipedia, CC BY-SA)
# ---------------------------------------------------------------------------
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
SP500_PAGE = "List of S&P 500 companies"
_SYMBOL_TEMPLATE = re.compile(r"\{\{\s*\w*symbol\s*\|\s*([A-Z][A-Z.\-]*)", re.IGNORECASE)


def parse_sp500(wikitext: str) -> Set[str]:
    """Symbols of the first (constituents) table in Yahoo spelling (``BRK.B`` -> ``BRK-B``)."""
    table = wikitext[wikitext.find("{|"):]
    end = table.find("\n|}")
    return {s.upper().replace(".", "-") for s in _SYMBOL_TEMPLATE.findall(table[:end] if end > 0 else table)}


def fetch_sp500() -> Set[str]:
    """Current S&P 500 members; raises ValueError when the page no longer looks like the full list."""
    response = requests.get(WIKIPEDIA_API, timeout=20, headers={"User-Agent": "StockAnalysisSystem/1.0"},
                            params={"action": "parse", "page": SP500_PAGE, "prop": "wikitext", "format": "json"})
    response.raise_for_status()
    symbols = parse_sp500(response.json()["parse"]["wikitext"]["*"])
    if not 480 <= len(symbols) <= 520:
        raise ValueError(f"Unexpected S&P 500 list size: {len(symbols)}")
    return symbols


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------
PRICE_BATCH = 200


def fetch_closes(symbols: Sequence[str]) -> pd.DataFrame:
    """Adjusted daily closes of the last 13 months, one column per symbol (network only)."""
    import yfinance as yf
    start = (date.today() - timedelta(days=400)).isoformat()
    data = yf.download(list(symbols), start=start, interval="1d", auto_adjust=True, progress=False,
                       threads=True, group_by="column")
    return data["Close"] if data is not None and not data.empty else pd.DataFrame()


def price_statistics(close: pd.Series) -> Dict[str, Optional[float]]:
    """Volatility, drawdown and momentum (fractions); empty when under 6 months of prices exist."""
    close = close.dropna()
    if len(close) < 126:
        return {}
    year = close.iloc[-252:]
    returns = year.pct_change().dropna()

    def change(start: int, end: int = 1) -> Optional[float]:
        return float(close.iloc[-end] / close.iloc[-start] - 1) if len(close) >= start else None

    return {
        "volatility_1y": float(returns.std() * math.sqrt(252)),
        "max_drawdown_1y": float((year / year.cummax() - 1).min()),
        "return_1m": change(22), "return_3m": change(64), "return_6m": change(127), "return_1y": change(253),
        "momentum_12_1": change(253, 22),  # skips the last month, which tends to reverse
    }
