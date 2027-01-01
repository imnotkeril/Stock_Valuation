"""
SEC EDGAR client (free, no API key).

* :func:`get_cik` - ticker -> 10-digit CIK (``company_tickers.json``)
* :func:`get_recent_filings` - latest 10-K / 10-Q / 8-K ... with links (``submissions`` API)
* :func:`get_annual_history` - 10+ years of annual line items from XBRL company facts,
  longer than the 4-5 years Yahoo Finance returns

SEC requires automated clients to send a User-Agent with the requester's own contact
address and rejects anonymous ones (HTTP 403). Set ``SEC_EDGAR_USER_AGENT`` (e.g.
``"Your Name you@yourdomain.com"``) in ``.env``; without it the feature is disabled and
the UI explains what to add. Responses are cached as JSON in ``CACHE_DIR/sec`` for a day;
in offline mode only the cache is read. All public functions return empty results
instead of raising when EDGAR is unavailable.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import pandas as pd
import requests

from StockAnalysisSystem.src import config
from StockAnalysisSystem.src.utils.parallel import RateLimiter

logger = logging.getLogger(__name__)

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
OLDER_FILINGS_URL = "https://data.sec.gov/submissions/{name}"
MAX_OLDER_PAGES = 12
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{accession}/{document}"
#: One text file with every document of a filing
SUBMISSION_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{folder}/{accession}.txt"
CACHE_TTL_SECONDS = 24 * 3600
TIMEOUT_SECONDS = 20
#: SEC allows ten requests a second from one address
_LIMITER = RateLimiter(0.15)
#: After a refusal nothing is asked for this long: every further request would prolong the block
BLOCK_SECONDS = 600
_REFUSAL: Dict[str, Any] = {"until": 0.0, "response": None}
#: Two concepts report the same thing when most of their common years differ by no more than this
CONCEPT_TOLERANCE = 0.02

#: Line item -> US-GAAP concepts tried in order (companies report revenue under different tags)
ANNUAL_CONCEPTS: Dict[str, Sequence[str]] = {
    "Revenue": ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                "RevenuesNetOfInterestExpense", "RegulatedAndUnregulatedOperatingRevenue",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet"),
    "Operating income": ("OperatingIncomeLoss",),
    "Net income": ("NetIncomeLoss", "ProfitLoss"),
    "Diluted EPS": ("EarningsPerShareDiluted",),
    "Total assets": ("Assets",),
    "Total liabilities": ("Liabilities",),
    "Shareholders' equity": ("StockholdersEquity",
                             "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
    "Operating cash flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "Capital expenditure": ("PaymentsToAcquirePropertyPlantAndEquipment",),
    "Dividends paid": ("PaymentsOfDividends", "PaymentsOfDividendsCommonStock"),
}
#: Claim on the company -> groups of balance concepts. Each group is added up and the largest total counts: some
#: companies tag only the current part under one group and the whole claim under another.
CLAIM_CONCEPTS: Dict[str, Sequence[Sequence[str]]] = {
    "Pension and retiree benefit deficit": (
        ("PensionAndOtherPostretirementDefinedBenefitPlansLiabilitiesNoncurrent",
         "PensionAndOtherPostretirementDefinedBenefitPlansCurrentLiabilities"),
        ("PensionAndOtherPostretirementAndPostemploymentBenefitPlansLiabilitiesNoncurrent",
         "PensionAndOtherPostretirementAndPostemploymentBenefitPlansLiabilitiesCurrent"),
        ("DefinedBenefitPensionPlanLiabilitiesNoncurrent", "DefinedBenefitPensionPlanLiabilitiesCurrent",
         "OtherPostretirementDefinedBenefitPlanLiabilitiesNoncurrent",
         "OtherPostretirementDefinedBenefitPlanLiabilitiesCurrent"),
    ),
    "Site clean-up and dismantling": (
        ("AssetRetirementObligation",),
        ("AssetRetirementObligationsNoncurrent", "AssetRetirementObligationCurrent"),
    ),
    "Legal claims, booked": (
        ("LossContingencyAccrualAtCarryingValue",),
        ("EstimatedLitigationLiability",),
        ("LitigationReserve",),
        ("LitigationReserveNoncurrent", "LitigationReserveCurrent"),
        ("EstimatedLitigationLiabilityNoncurrent", "EstimatedLitigationLiabilityCurrent"),
    ),
    "Legal claims, possible but not booked": (
        ("LossContingencyRangeOfPossibleLossPortionNotAccrued",),
        ("LossContingencyEstimateOfPossibleLoss",),
    ),
    "Disputed taxes": (("UnrecognizedTaxBenefits",),),
}
ANNUAL_FORMS = {"10-K", "10-K/A", "20-F", "20-F/A", "40-F"}

#: New registrant CIK -> CIK that holds the filing history (holding company reorganisations, checked on EDGAR
#: 2026-12-22). Used only while the new registrant has no annual report of its own.
PREDECESSOR_CIKS: Dict[int, int] = {
    2115436: 34088,  # ExxonMobil Holdings Corp <- Exxon Mobil Corp
    2134688: 96021,  # Sysco Holdings Corp <- Sysco Corp
}


USER_AGENT_ENV = "SEC_EDGAR_USER_AGENT"


def _user_agent() -> str:
    return os.environ.get(USER_AGENT_ENV, "").strip()


def is_configured() -> bool:
    """True when a contact User-Agent is set (required by SEC for network access)."""
    return bool(_user_agent())


def _cache_path(name: str) -> Path:
    return Path(config.CACHE_DIR) / "sec" / f"{name}.json"


def refused() -> bool:
    """Whether SEC refused requests a short while ago, so that nothing is asked for now."""
    return time.monotonic() < _REFUSAL["until"]


def get(url: str, timeout: float = TIMEOUT_SECONDS) -> requests.Response:
    """HTTP GET with the shared pause between requests; stops asking for a while once SEC answers 403 or 429."""
    if refused():
        raise requests.HTTPError("SEC refused earlier requests, waiting", response=_REFUSAL["response"])
    _LIMITER.wait()
    response = requests.get(url, headers={"User-Agent": _user_agent(), "Accept-Encoding": "gzip, deflate"},
                            timeout=timeout)
    if response.status_code in (403, 429):
        _REFUSAL.update(until=time.monotonic() + BLOCK_SECONDS, response=response)
        logger.warning("SEC refuses requests (%s): pausing for %s minutes", response.status_code, BLOCK_SECONDS // 60)
    response.raise_for_status()
    return response


def _fetch_json(url: str) -> Any:
    """HTTP GET -> JSON (network only; patched in tests)."""
    return get(url).json()


def _cached_json(name: str, url: str) -> Optional[Any]:
    """Fresh cache -> network -> stale cache -> None."""
    path = _cache_path(name)
    cached = None
    if path.exists():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            if config.OFFLINE_MODE or time.time() - path.stat().st_mtime < CACHE_TTL_SECONDS:
                return cached
        except (OSError, ValueError):
            cached = None
    if config.OFFLINE_MODE or not is_configured():
        return cached
    try:
        data = _fetch_json(url)
    except Exception as exc:  # noqa: BLE001 - network, HTTP 403/404, bad JSON
        logger.info("SEC EDGAR request failed for %s: %s", url, exc)
        return cached
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        logger.warning("Could not cache SEC EDGAR response %s", name)
    return data


def _fetch_text(url: str) -> str:
    """HTTP GET -> text (network only; patched in tests)."""
    return get(url).content.decode("utf-8", errors="replace")


def parsed_submission(cik: str, accession: str, kind: str, parser: Callable[[str], Any]) -> Optional[Any]:
    """
    ``parser(full text of a filing)``, kept for good: a filing never changes. ``kind`` names the parser in the cache
    file; change it when the parser changes. None when the filing cannot be loaded or read.
    """
    return parsed_document(f"{kind}_{accession}", SUBMISSION_URL.format(
        cik_int=int(cik), folder=accession.replace("-", ""), accession=accession), parser)


def parsed_document(name: str, url: str, parser: Callable[[str], Any]) -> Optional[Any]:
    """``parser(text of a page of a filing)``, kept for good in the cache file ``name``; None when it cannot be read."""
    path = _cache_path(name)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    if config.OFFLINE_MODE or not is_configured():
        return None
    try:
        parsed = parser(_fetch_text(url))
    except Exception as exc:  # noqa: BLE001 - network, HTTP errors, a damaged document
        logger.info("SEC document %s could not be read: %s", name, exc)
        return None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(parsed), encoding="utf-8")
    except OSError:
        logger.warning("Could not cache SEC document %s", name)
    return parsed


def list_filings(cik: str, forms: Sequence[str], since: str = "", max_pages: int = 4) -> List[Dict[str, str]]:
    """
    Filings of a registrant whose form is in ``forms``, newest first: form, filed, report_date, accession,
    file_number, items (of an 8-K).

    Older pages of the list are read until ``since`` (ISO date) is reached, at most ``max_pages``.
    """
    data = _cached_json(f"submissions_{cik}", SUBMISSIONS_URL.format(cik=cik))
    filings = data.get("filings", {}) if isinstance(data, dict) else {}
    pages = [filings.get("recent") or {}]
    for page in (filings.get("files") or [])[:max_pages]:
        if not since or str(page.get("filingTo") or "") < since:
            break
        name = str(page.get("name") or "")
        older = _cached_json(name.removesuffix(".json"), OLDER_FILINGS_URL.format(name=name)) if name else None
        pages.append(older if isinstance(older, dict) else {})
    columns = ("form", "filingDate", "reportDate", "accessionNumber", "fileNumber", "items")
    rows = [dict(zip(("form", "filed", "report_date", "accession", "file_number", "items"), values))
            for page in pages if page.get("form") for values in zip(*(page.get(c) or [""] * len(page["form"]) for c in columns))]
    wanted = set(forms)
    return sorted((r for r in rows if r["form"] in wanted and r["filed"] >= since), key=lambda r: r["filed"], reverse=True)


def registrant_names(cik: str) -> List[str]:
    """Name of a registrant and its former names."""
    data = _cached_json(f"submissions_{cik}", SUBMISSIONS_URL.format(cik=cik)) if cik else None
    if not isinstance(data, dict):
        return []
    former = [str(row.get("name") or "") for row in data.get("formerNames") or [] if isinstance(row, dict)]
    return [name for name in [str(data.get("name") or ""), *former] if name]


def get_cik(ticker: str) -> Optional[str]:
    """10-digit, zero-padded CIK of a ticker, or None (unknown ticker or EDGAR unavailable)."""
    data = _cached_json("company_tickers", TICKERS_URL)
    if not isinstance(data, dict):
        return None
    wanted = ticker.strip().upper().replace(".", "-")
    for row in data.values():
        if isinstance(row, dict) and str(row.get("ticker", "")).upper() == wanted:
            return f"{int(row['cik_str']):010d}"
    return None


def get_recent_filings(ticker: str, forms: Optional[Sequence[str]] = ("10-K", "10-Q", "8-K", "20-F", "DEF 14A"),
                       limit: int = 15) -> pd.DataFrame:
    """Most recent filings (newest first): form, filed, report_date, description, url."""
    columns = ["form", "filed", "report_date", "description", "url"]
    cik = get_cik(ticker)
    return _registrant_filings(cik, forms).head(limit)[columns].reset_index(drop=True) if cik \
        else pd.DataFrame(columns=columns)


def get_annual_reports(ticker: str, limit: int = 2) -> pd.DataFrame:
    """
    Latest 10-K filings, newest first.

    Unlike :func:`get_recent_filings` it follows the predecessor registrant (Exxon Mobil) and the older pages of
    the filing list (banks file so much that last year's 10-K is not on the first page).
    """
    cik = get_cik(ticker)
    if not cik:
        return _registrant_filings("", ("10-K",))
    found = _registrant_filings(cik, ("10-K",), wanted=limit)
    if len(found) < limit and int(cik) in PREDECESSOR_CIKS:
        older = _registrant_filings(f"{PREDECESSOR_CIKS[int(cik)]:010d}", ("10-K",), wanted=limit - len(found))
        found = older if found.empty else pd.concat([found, older], ignore_index=True)
    return found.head(limit).reset_index(drop=True)


def _registrant_filings(cik: str, forms: Optional[Sequence[str]], wanted: int = 0) -> pd.DataFrame:
    """Filings of one registrant, newest first; older pages are read until ``wanted`` filings are found."""
    data = _cached_json(f"submissions_{cik}", SUBMISSIONS_URL.format(cik=cik)) if cik else None
    filings = (data or {}).get("filings", {}) if isinstance(data, dict) else {}
    frame = _filing_frame(filings.get("recent") or {}, cik, forms)
    for page in (filings.get("files") or [])[:MAX_OLDER_PAGES]:
        if len(frame) >= wanted:
            break
        name = str(page.get("name") or "")
        older = _cached_json(name.removesuffix(".json"), OLDER_FILINGS_URL.format(name=name)) if name else None
        if isinstance(older, dict):
            more = _filing_frame(older, cik, forms)
            frame = more if frame.empty else frame if more.empty else pd.concat([frame, more], ignore_index=True)
    return frame.sort_values("filed", ascending=False).reset_index(drop=True)


def _filing_frame(recent: Dict[str, Any], cik: str, forms: Optional[Sequence[str]]) -> pd.DataFrame:
    if not recent.get("form"):
        return pd.DataFrame(columns=["form", "filed", "report_date", "description", "url"])
    frame = pd.DataFrame({
        "form": recent.get("form", []),
        "filed": recent.get("filingDate", []),
        "report_date": recent.get("reportDate", []),
        "description": recent.get("primaryDocDescription", []),
        "accession": recent.get("accessionNumber", []),
        "document": recent.get("primaryDocument", []),
    })
    if forms:
        frame = frame[frame["form"].isin(set(forms))]
    cik_int = int(cik)
    frame["url"] = [ARCHIVE_URL.format(cik_int=cik_int, accession=a.replace("-", ""), document=d)
                    for a, d in zip(frame["accession"], frame["document"])]
    frame["description"] = frame["description"].replace("", None).fillna(frame["form"])
    return frame[["form", "filed", "report_date", "description", "url"]]


def _concept_series(facts: Dict[str, Any], concepts: Sequence[str]) -> List[pd.Series]:
    """Annual values by fiscal year end for each concept with data; duplicates keep the latest filing."""
    gaap = facts.get("facts", {}).get("us-gaap", {})
    found = []
    for concept in concepts:
        units = gaap.get(concept, {}).get("units", {})
        entries = units.get("USD") or units.get("USD/shares") or []
        rows = [e for e in entries if e.get("form") in ANNUAL_FORMS and e.get("fp") == "FY" and e.get("end")]
        # Flows (income/cash flow) have a start date: keep full-year periods only
        rows = [e for e in rows if "start" not in e
                or 330 <= (pd.Timestamp(e["end"]) - pd.Timestamp(e["start"])).days <= 400]
        if not rows:
            continue
        frame = pd.DataFrame(rows).sort_values("filed")
        series = frame.drop_duplicates("end", keep="last").set_index("end")["val"].astype(float)
        series.index = pd.to_datetime(series.index)
        found.append(series.sort_index())
    return found


def _annual_series(facts: Dict[str, Any], concepts: Sequence[str]) -> pd.Series:
    """
    Annual values of one line item, joined over concepts because companies change them (revenue in 2018).

    The concept that reaches the latest year leads; the first of the list when several do. Years it lacks come from the
    others, unless their figures differ from it in the years both report: then the definitions are not the same.
    """
    found = _concept_series(facts, concepts)
    if not found:
        return pd.Series(dtype=float)
    lead = max(found, key=lambda series: series.index[-1])
    for series in found:
        both = lead.index.intersection(series.index)
        if series is not lead and (both.empty or _agree(lead[both], series[both])):
            lead = lead.combine_first(series)
    return lead.sort_index()


def _agree(a: pd.Series, b: pd.Series) -> bool:
    return bool(((a - b).abs() <= CONCEPT_TOLERANCE * a.abs()).mean() > 0.5)


def expire(ticker: str) -> None:
    """Ask SEC again for the list of filings and the figures of a company; the stored copies stay for the case that it fails."""
    cik = get_cik(ticker)
    for name in (f"submissions_{cik}", f"facts_{cik}") if cik else ():
        path = _cache_path(name)
        if path.exists():
            os.utime(path, (0, 0))


def get_company_facts(cik: str) -> Dict[str, Any]:
    """All tagged figures of one registrant as SEC publishes them; empty when there are none."""
    facts = _cached_json(f"facts_{cik}", FACTS_URL.format(cik=cik))
    return facts if isinstance(facts, dict) else {}


def get_facts(ticker: str) -> List[Dict[str, Any]]:
    """Tagged figures of a company and of the registrant before it, those that there are."""
    cik = get_cik(ticker)
    predecessor = PREDECESSOR_CIKS.get(int(cik)) if cik else None
    ciks = ([cik] if cik else []) + ([f"{predecessor:010d}"] if predecessor else [])
    return [facts for facts in map(get_company_facts, ciks) if facts]


def _annual_rows(cik: str) -> Dict[str, pd.Series]:
    """Line item -> annual values of one registrant; items without data are left out."""
    facts = get_company_facts(cik)
    rows = {item: _annual_series(facts, concepts) for item, concepts in ANNUAL_CONCEPTS.items()}
    return {item: series for item, series in rows.items() if not series.empty}


def get_annual_history(ticker: str, years: int = 10) -> pd.DataFrame:
    """Annual line items (rows) by fiscal year end (columns, oldest first) for the last ``years`` years."""
    cik = get_cik(ticker)
    rows = _annual_rows(cik) if cik else {}
    if not rows and cik and int(cik) in PREDECESSOR_CIKS:
        rows = _annual_rows(f"{PREDECESSOR_CIKS[int(cik)]:010d}")
    if not rows:
        return pd.DataFrame()
    table = pd.DataFrame(rows).T
    # Balance items are also tagged on other days (equity at a quarter end): only flows cover a full fiscal year
    flows = table.reindex([item for item in ("Revenue", "Net income", "Operating cash flow") if item in table.index])
    if not flows.empty:
        table = table.loc[:, flows.notna().any()]
    table = table[sorted(table.columns)[-years:]]
    if "Operating cash flow" in table.index and "Capital expenditure" in table.index:
        table.loc["Free cash flow"] = table.loc["Operating cash flow"] - table.loc["Capital expenditure"]
    return table


def get_concept_history(ticker: str) -> Dict[str, List[pd.Series]]:
    """
    Line item -> one annual series per reporting concept, all years.

    Companies change concepts over time (revenue in 2018); keeping them apart lets the caller compare
    years within one definition.
    """
    cik = get_cik(ticker)
    if not cik:
        return {}
    ciks = [cik] + ([f"{PREDECESSOR_CIKS[int(cik)]:010d}"] if int(cik) in PREDECESSOR_CIKS else [])
    for number in ciks:
        facts = _cached_json(f"facts_{number}", FACTS_URL.format(cik=number))
        if not isinstance(facts, dict):
            continue
        history = {item: _concept_series(facts, concepts) for item, concepts in ANNUAL_CONCEPTS.items()}
        history = {item: series for item, series in history.items() if series}
        if history:
            return history
    return {}


def get_claims(ticker: str) -> Dict[str, Any]:
    """
    Claims that are not financial debt, from the last annual report.

    ``as_of`` is the balance sheet date, ``claims`` maps a name of :data:`CLAIM_CONCEPTS` to dollars. Only figures
    of that date count; a claim that is absent was not found, which does not mean that it is zero. Empty dict
    without data.
    """
    cik = get_cik(ticker)
    if not cik:
        return {}
    for number in [cik] + ([f"{PREDECESSOR_CIKS[int(cik)]:010d}"] if int(cik) in PREDECESSOR_CIKS else []):
        facts = _cached_json(f"facts_{number}", FACTS_URL.format(cik=number))
        assets = _annual_series(facts, ("Assets",)) if isinstance(facts, dict) else pd.Series(dtype=float)
        if assets.empty:
            continue
        as_of, claims = assets.index[-1], {}
        for name, groups in CLAIM_CONCEPTS.items():
            amount = max(sum(float(series[as_of]) for series in _concept_series(facts, group) if as_of in series.index)
                         for group in groups)
            if amount > 0:
                claims[name] = amount
        return {"as_of": as_of, "claims": claims}
    return {}


def cagr(series: pd.Series) -> Optional[float]:
    """Compound annual growth rate between the first and last positive values of a yearly series."""
    values = series.dropna()
    values = values[values > 0]
    if len(values) < 2:
        return None
    years = (values.index[-1] - values.index[0]).days / 365.25 if isinstance(values.index, pd.DatetimeIndex) \
        else len(values) - 1
    if years <= 0:
        return None
    return float((values.iloc[-1] / values.iloc[0]) ** (1 / years) - 1)


def history_summary(table: pd.DataFrame) -> List[Dict[str, Any]]:
    """CAGR per line item and the years between its first and last positive figure (for display)."""
    out = []
    for item in table.index:
        known = table.loc[item].dropna()
        known = known[known > 0]
        years = round((known.index[-1] - known.index[0]).days / 365.25) if len(known) else 0
        out.append({"item": item, "years": years, "cagr": cagr(table.loc[item])})
    return out
