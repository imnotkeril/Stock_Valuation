"""
Known investors and large holders of a company from SEC filings (SPEC F56).

* :func:`company_positions` - what a list of managers (``data/reference/known_investors.csv``, editable) holds of one
  company by their quarterly 13F reports: shares, value, weight, change to the last quarter, quarters held
* :func:`large_holders` - owners above 5 % by schedules 13D (wants influence) and 13G (passive)

A 13F lists long positions at the end of a quarter and may come 45 days later. Options are kept apart from shares and out
of the weights. Shares are shown on today's basis: a split after the report date is applied.
"""

from __future__ import annotations

import csv
import html
import logging
import re
import statistics
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from StockAnalysisSystem.src.config import DATA_DIR
from StockAnalysisSystem.src.utils import cusip_map, sec_edgar, user_store
from StockAnalysisSystem.src.utils.parallel import RateLimiter, parallel_map

logger = logging.getLogger(__name__)

FILE = DATA_DIR / "reference" / "known_investors.csv"
USER_FILE = "investors"
FORMS_13F = ("13F-HR", "13F-HR/A", "13F-NT")
FORMS_5_PERCENT = ("SC 13D", "SC 13D/A", "SC 13G", "SC 13G/A", "SCHEDULE 13D", "SCHEDULE 13D/A", "SCHEDULE 13G",
                   "SCHEDULE 13G/A")
#: Quarters that are read; a position held in all of them is held "at least" that long
QUARTERS = 12
#: Days a manager has to file after the quarter ends
DEADLINE_DAYS = 45
#: From this filing date on values are in dollars, before in thousands
DOLLARS_SINCE = "2023-01-03"
#: Statements about large holdings older than this are not looked at
HOLDER_YEARS = 3
#: Classes that are no ordinary shares; matters only for lines found by name
NOT_COMMON = re.compile(r"\b(PFD|PREF|WTS?|WARRANTS?|NOTES?|DEBT|BOND|UNITS?|RIGHTS?|RTS?|CONV)\b", re.I)

FILES, REPORTS_ELSEWHERE, STOPPED, NOT_LOADED = "Files", "Reports through another manager", "No longer files", "Not loaded"


@dataclass
class Manager:
    """One line of the list; several CIKs when the firm changed the entity that files, newest first."""
    investor: str
    firm: str
    ciks: List[int]
    note: str = ""


@dataclass
class Position:
    """Shares of one class held by one manager, on today's split basis."""
    investor: str
    firm: str
    note: str
    ticker: str
    period: str
    filed: str
    status: str
    shares: float
    value: Optional[float]
    weight: Optional[float]
    change: str
    change_shares: Optional[float]
    change_pct: Optional[float]
    quarters_held: int
    held_at_least: bool
    calls: float = 0.0
    puts: float = 0.0
    by_name: bool = False
    history: Dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# List of managers
# ---------------------------------------------------------------------------
def default_managers() -> List[Manager]:
    with open(FILE, encoding="utf-8", newline="") as handle:
        return [Manager(r["investor"], r["firm"], [int(c) for c in r["ciks"].split()], r["note"])
                for r in csv.DictReader(handle)]


def load_managers() -> List[Manager]:
    """The user's list when there is one, else the shipped one."""
    rows = user_store.load(USER_FILE).get("managers")
    try:
        own = [Manager(str(r["investor"]), str(r["firm"]), [int(c) for c in r["ciks"]], str(r.get("note") or ""))
               for r in rows or []]
    except (KeyError, TypeError, ValueError):
        logger.warning("The saved list of investors is damaged; the shipped one is used")
        own = []
    return own or default_managers()


def save_managers(managers: Sequence[Manager]) -> None:
    """Keep the user's list; an empty list brings the shipped one back."""
    user_store.save(USER_FILE, {"managers": [asdict(m) for m in managers]})


# ---------------------------------------------------------------------------
# One 13F report
# ---------------------------------------------------------------------------
def parse_13f(text: str) -> Dict[str, Any]:
    """
    Cover and table of a report: ``amendment`` ("", "RESTATEMENT", "NEW HOLDINGS") and ``rows`` of
    ``[cusip, issuer, class, kind, shares, value as filed]`` added up per security; kind "", "Call", "Put" or "PRN" (bonds).
    """
    amendment = re.search(r"<(?:\w+:)?amendmentType>\s*([^<]+?)\s*<", text)
    table = re.search(r"<(?:\w+:)?informationTable\b.*?</(?:\w+:)?informationTable>", text, re.S)
    rows: Dict[Tuple[str, str], List[Any]] = {}
    if table:
        plain = re.sub(r"<(/?)\w+:", r"<\1", table.group(0))
        plain = re.sub(r"<informationTable\b[^>]*>", "<informationTable>", plain, count=1)
        for node in ET.fromstring(plain).iter("infoTable"):
            cusip, issuer, title, option, unit, shares, value = ((node.findtext(path) or "").strip() for path in (
                "cusip", "nameOfIssuer", "titleOfClass", "putCall", "shrsOrPrnAmt/sshPrnamtType", "shrsOrPrnAmt/sshPrnamt",
                "value"))
            cusip, kind = cusip.upper().zfill(9), option.capitalize() or ("PRN" if unit.upper() == "PRN" else "")
            row = rows.setdefault((cusip, kind), [cusip, issuer, title, kind, 0.0, 0.0])
            row[4] += _number(shares)
            row[5] += _number(value)
    return {"amendment": amendment.group(1).upper() if amendment else "", "rows": list(rows.values())}


def _number(text: str) -> float:
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return 0.0


def value_unit(rows: Sequence[Sequence[Any]], filed: str) -> int:
    """
    1 when values are dollars, 1000 when they are thousands. The rule changed on 2023-01-03; some managers kept the old
    unit for a while, which shows in a typical price per share far below a dollar.
    """
    if filed < DOLLARS_SINCE:
        return 1000
    prices = [row[5] / row[4] for row in rows if row[3] == "" and row[4] > 0 and row[5] > 0]
    return 1000 if prices and statistics.median(prices) < 0.5 else 1


def _merge(reports: Sequence[Dict[str, Any]]) -> List[List[Any]]:
    """
    Rows of one quarter in dollars from the reports of a manager. Each filing entity: the original, then its amendments,
    oldest first. Two entities of one manager in the same quarter may both list a security, so the larger figure counts.
    """
    total: Dict[Tuple[str, str], List[Any]] = {}
    for cik in {r["cik"]: None for r in reports}:
        rows: Dict[Tuple[str, str], List[Any]] = {}
        for report in (r for r in reports if r["cik"] == cik):
            unit = value_unit(report["rows"], report["filed"])
            new = {(row[0], row[3]): [*row[:5], row[5] * unit] for row in report["rows"]}
            if report["amendment"] != "NEW HOLDINGS" or _repeats(rows, new):
                rows = {}
            for key, row in new.items():
                if key in rows:
                    row = [*row[:4], row[4] + rows[key][4], row[5] + rows[key][5]]
                rows[key] = row
        for key, row in rows.items():
            if key not in total or row[4] > total[key][4]:
                total[key] = row
    return list(total.values())


def _repeats(before: Mapping[Tuple[str, str], List[Any]], new: Mapping[Tuple[str, str], List[Any]]) -> bool:
    """True when "new holdings" are in fact the whole list again (Akre, first quarter of 2024)."""
    same = sum(1 for key, row in before.items() if key in new and new[key][4] == row[4])
    return bool(before) and same >= len(before) / 2


# ---------------------------------------------------------------------------
# All reports of a manager
# ---------------------------------------------------------------------------
def last_due_quarter(today: Optional[date] = None) -> str:
    """End of the newest quarter whose 13F deadline has passed."""
    limit = (today or date.today()) - timedelta(days=DEADLINE_DAYS)
    return f"{(pd.Timestamp(limit) + pd.Timedelta(days=1) - pd.offsets.QuarterEnd(1)):%Y-%m-%d}"


def _reports(manager: Manager) -> List[Dict[str, Any]]:
    """Filing list of the last QUARTERS quarters over all CIKs: form, filed, report_date, accession, cik."""
    since = (pd.Timestamp(last_due_quarter()) - pd.offsets.QuarterEnd(QUARTERS)).strftime("%Y-%m-%d")
    found = []
    for cik in manager.ciks:
        found += [{**row, "cik": cik} for row in sec_edgar.list_filings(f"{cik:010d}", FORMS_13F, since)
                  if row["report_date"] > since]
    if not found:  # stopped long ago: the newest report still tells when
        for cik in manager.ciks:
            found += [{**row, "cik": cik} for row in sec_edgar.list_filings(f"{cik:010d}", FORMS_13F)[:1]]
    return found


def load_quarters(managers: Sequence[Manager], progress: Optional[Callable[[int, int, str], None]] = None
                  ) -> List[Dict[str, Any]]:
    """
    ``{status, filed: {quarter: date}, quarters: {quarter: rows}, unread: [quarter]}`` for every manager. The first run
    reads some 250 filings (about a minute), later ones only what is new. A quarter with a filing that could not be read
    is left out and named in ``unread``: half a report would look like a sale.
    """
    lists = parallel_map(_reports, managers, label=lambda m: m.firm)
    jobs = [(i, row) for i, rows in enumerate(lists) for row in rows or [] if row["form"] != "13F-NT"]
    parsed = parallel_map(lambda job: sec_edgar.parsed_submission(str(job[1]["cik"]), job[1]["accession"], "13f", parse_13f),
                          jobs, workers=8, progress_callback=progress, label=lambda job: managers[job[0]].firm,
                          limiter=RateLimiter(0))  # sec_edgar spaces the requests itself
    found = []
    for i, _ in enumerate(managers):
        by_quarter: Dict[str, List[Dict[str, Any]]] = {}
        unread = sorted({row["report_date"] for (owner, row), report in zip(jobs, parsed) if owner == i and not report})
        for (owner, row), report in zip(jobs, parsed):
            if owner == i and report and row["report_date"] not in unread:
                by_quarter.setdefault(row["report_date"], []).append(
                    {**report, "filed": row["filed"], "form": row["form"], "cik": row["cik"]})
        quarters, filed = {}, {}
        for quarter in sorted(by_quarter, reverse=True):
            reports = sorted(by_quarter[quarter], key=lambda r: (r["filed"], r["form"].endswith("/A")))
            quarters[quarter], filed[quarter] = _merge(reports), reports[-1]["filed"]
        found.append({"status": _status(lists[i] or [], quarters), "filed": filed, "quarters": quarters, "unread": unread})
    return found


def _status(listed: Sequence[Mapping[str, Any]], quarters: Mapping[str, Any], today: Optional[date] = None) -> str:
    """Whether the manager still files: two quarters without a report mean that it stopped."""
    if not listed:
        return NOT_LOADED
    due = pd.Timestamp(last_due_quarter(today))
    newest = max(row["report_date"] for row in listed)
    if pd.Timestamp(newest) <= due - pd.offsets.QuarterEnd(2):
        return STOPPED
    held = max(quarters, default="")
    if held < newest and all(row["form"] == "13F-NT" for row in listed if row["report_date"] == newest):
        return REPORTS_ELSEWHERE
    return FILES if quarters else NOT_LOADED


# ---------------------------------------------------------------------------
# One company
# ---------------------------------------------------------------------------
def split_factor(splits: Sequence[Sequence[Any]], day: str) -> float:
    """Today's shares per share of ``day``."""
    factor = 1.0
    for when, ratio in splits or []:
        if str(when) > day and ratio and ratio > 0:
            factor *= float(ratio)
    return factor


def company_lines(quarters: Sequence[Mapping[str, Any]], ticker: str, names: Sequence[str]) -> Dict[str, Tuple[str, bool]]:
    """
    CUSIP -> (ticker, found by name) of the company's share classes in the given reports.

    The service confirms every line whose issuer name could be the company. A line that it does not know counts when the
    name fits strictly, the class looks like ordinary shares and its price per share is close to that of the confirmed
    lines: after a reorganisation the old CUSIP is gone, but a preferred share of the company is not the company's stock.
    """
    candidates: Dict[str, Tuple[str, str]] = {}
    for manager in quarters:
        for rows in manager["quarters"].values():
            for cusip, issuer, title, kind, *_ in rows:
                if cusip not in candidates and kind != "PRN" and cusip_map.could_be(issuer, names):
                    candidates[cusip] = (issuer, title)
    known = cusip_map.tickers(candidates)
    own = cusip_map.ticker_form(ticker)
    issuers = {cusip[:6] for cusip, found in known.items() if found == own}
    lines = {}
    for cusip, (issuer, title) in candidates.items():
        found = known.get(cusip)
        if found == own or (found and cusip[:6] in issuers and not NOT_COMMON.search(title)):
            lines[cusip] = (found, False)
        elif not found and cusip_map.same_name(issuer, names) and not NOT_COMMON.search(title) \
                and _priced_alike(quarters, cusip, {c for c, t in known.items() if t == own}):
            lines[cusip] = (own, True)
    return lines


def _priced_alike(quarters: Sequence[Mapping[str, Any]], cusip: str, confirmed: set) -> bool:
    """Whether a security costs about as much as the confirmed ones in every quarter that has both."""
    prices: Dict[str, Tuple[List[float], List[float]]] = {}
    for manager in quarters:
        for quarter, rows in manager["quarters"].items():
            for row in rows:
                if row[3] == "" and row[4] > 0 and (row[0] == cusip or row[0] in confirmed):
                    prices.setdefault(quarter, ([], []))[row[0] == cusip].append(row[5] / row[4])
    return all(abs(statistics.median(own) / statistics.median(sure) - 1) < 0.1 for sure, own in prices.values()
               if sure and own and statistics.median(sure) > 0)


def company_positions(ticker: str, names: Sequence[str], managers: Sequence[Manager], loaded: Sequence[Mapping[str, Any]],
                      splits: Sequence[Sequence[Any]] = ()) -> List[Position]:
    """Positions of the managers in the company, largest weight first; sold out ones of the last quarter at the end."""
    lines = company_lines(loaded, ticker, names)
    found = []
    for manager, data in zip(managers, loaded):
        for own in sorted({t for t, _ in lines.values()}):
            cusips = {c for c, (t, _) in lines.items() if t == own}
            position = _position(manager, data, own, cusips, splits if own == cusip_map.ticker_form(ticker) else ())
            if position:
                position.by_name = all(lines[c][1] for c in cusips)
                found.append(position)
    return sorted(found, key=lambda p: (p.status != FILES, p.shares == 0 and not (p.calls or p.puts), -(p.weight or 0.0)))


def _position(manager: Manager, data: Mapping[str, Any], ticker: str, cusips: set, splits: Sequence[Sequence[Any]]
              ) -> Optional[Position]:
    quarters: List[str] = []  # newest first, up to the first gap: across it neither a change nor a holding time is known
    for quarter in data["quarters"]:
        if quarters and pd.Timestamp(quarter) != pd.Timestamp(quarters[-1]) - pd.offsets.QuarterEnd(1):
            break
        quarters.append(quarter)
    if not quarters:
        return None

    def total(quarter: str, kind: str, column: int) -> float:
        return sum(row[column] for row in data["quarters"][quarter] if row[0] in cusips and row[3] == kind)

    history = {q: total(q, "", 4) * split_factor(splits, q) for q in quarters}
    last, before = quarters[0], quarters[1] if len(quarters) > 1 else None
    shares, previous = history[last], history[before] if before else None
    calls, puts = (total(last, kind, 4) * split_factor(splits, last) for kind in ("Call", "Put"))
    if not (shares or previous or calls or puts):
        return None
    portfolio = sum(row[5] for row in data["quarters"][last] if row[3] in ("", "PRN"))
    value = total(last, "", 5)
    held = next((i for i, q in enumerate(quarters) if history[q] <= 0), len(quarters))
    return Position(
        manager.investor, manager.firm, manager.note, ticker, last, data["filed"][last], data["status"], shares, value or None,
        value / portfolio if portfolio and value else None, *change_since(shares, previous), held,
        bool(held) and held == len(quarters), calls, puts, history=history)


def change_since(shares: float, previous: Optional[float]) -> Tuple[str, Optional[float], Optional[float]]:
    """Word, shares and share of the change to the quarter before."""
    if previous is None:
        return "No earlier report", None, None
    if not shares and not previous:
        return "Options only", None, None
    if not previous:
        return "New", shares, None
    if not shares:
        return "Sold out", -previous, -1.0
    change = shares / previous - 1
    if abs(change) < 0.001:
        return "Unchanged", 0.0, 0.0
    return "Added" if change > 0 else "Reduced", shares - previous, change


# ---------------------------------------------------------------------------
# Owners above 5 %
# ---------------------------------------------------------------------------
def parse_schedule(text: str) -> Dict[str, Any]:
    """
    ``holder``, ``filer`` of the header, ``percent`` (share, None when it cannot be read), ``shares``, ``event`` date and
    ``issuer`` (the text around "Name of issuer") of a 13D or 13G. The person with the largest share stands for a group.
    """
    header = re.search(r"FILED BY:.*?COMPANY CONFORMED NAME:\s*([^\r\n]+)", text, re.S)
    filer = html.unescape(header.group(1).strip()) if header else ""
    persons = []
    issuer = re.search(r"<(?:\w+:)?issuerName>\s*([^<]+?)\s*<", text)
    for block in re.findall(r"<(?:\w+:)?(?:coverPageHeaderReportingPersonDetails|reportingPersonInfo)>.*?"
                            r"</(?:\w+:)?(?:coverPageHeaderReportingPersonDetails|reportingPersonInfo)>", text, re.S):
        persons.append((_percent(_tag(block, "classPercent", "percentOfClass")), _tag(block, "reportingPersonName"),
                        _number(_tag(block, "reportingPersonBeneficiallyOwnedAggregateNumberOfShares",
                                     "aggregateAmountOwned"))))
    if persons:
        percent, name, shares = max(persons, key=lambda p: (p[0] is not None, p[0] or 0.0))
        event = re.search(r"<(?:\w+:)?(?:eventDateRequiresFilingThisStatement|dateOfEvent)>\s*([^<]+?)\s*<", text)
        when = pd.to_datetime(event.group(1), errors="coerce") if event else pd.NaT
        return {"holder": html.unescape(name) or filer, "filer": filer, "percent": percent, "shares": shares or None,
                "event": None if pd.isna(when) else f"{when:%Y-%m-%d}", "issuer": issuer.group(1) if issuer else ""}
    plain = re.sub(r"\s+", " ", re.sub(r"<[^>]+>|&nbsp;|&#160;", " ", text))
    values = [_percent(v) for v in re.findall(
        r"(?i)percent of class represented by amount in row\s*\(?(?:9|11|13)\)?[^0-9%]{0,60}?(\d{1,3}(?:\.\d+)?)\s*%", plain)]
    if not values:  # some state it only under Item 4 (b)
        values = [_percent(v) for v in re.findall(r"(?i)\(b\)\s*percent of class\W{0,10}(\d{1,3}(?:\.\d+)?)\s*%", plain)]
    # the name stands after the words in one form and before them in another
    named = re.findall(r"(?i)(.{0,120}name of issuer.{0,80})", plain)[:3]
    return {"holder": filer, "filer": filer, "percent": max((v for v in values if v is not None), default=None), "shares": None,
            "event": None,
            "issuer": " ".join(named)}


def _tag(block: str, *tags: str) -> str:
    """Text of the first of ``tags`` in a piece of XML, whatever its prefix."""
    hit = re.search(rf"<(?:\w+:)?(?:{'|'.join(tags)})>\s*([^<]*?)\s*<", block)
    return hit.group(1) if hit else ""


def _about(issuer: str, names: Sequence[str]) -> bool:
    """False when a filing names another company: some are filed under the wrong one (Imperial Oil under Exxon)."""
    words = cusip_map.name_words(issuer)
    return not issuer.strip() or not names or any(
        cusip_map._same_word(a, b) for name in names for a in words for b in cusip_map.name_words(name)[:2])


def _percent(text: str) -> Optional[float]:
    """"7.48" or "7.48%" -> 0.0748."""
    hit = re.fullmatch(r"\s*(\d{1,3}(?:\.\d+)?|\.\d+)\s*%?\s*", str(text or ""))
    return float(hit.group(1)) / 100 if hit and float(hit.group(1)) <= 100 else None


def large_holders(ticker: str, today: Optional[date] = None) -> pd.DataFrame:
    """
    The newest statement of every owner in the last three years: ``holder, percent, shares, filed, kind, url``, largest
    first. Owners whose newest statement is below 5 % are left out; an unreadable percentage stays as missing.
    ``attrs["unread"]`` counts filings that could not be loaded.
    """
    columns = ["holder", "percent", "shares", "filed", "event", "kind", "url"]
    cik = sec_edgar.get_cik(ticker)
    if not cik:
        return pd.DataFrame(columns=columns)
    since = f"{pd.Timestamp(today or date.today()) - pd.DateOffset(years=HOLDER_YEARS):%Y-%m-%d}"
    ciks = [cik] + ([f"{sec_edgar.PREDECESSOR_CIKS[int(cik)]:010d}"] if int(cik) in sec_edgar.PREDECESSOR_CIKS else [])
    # a file number that begins with 005 marks filings about the company; the others it made itself about somebody else
    filings = [{**row, "cik": c} for c in ciks for row in sec_edgar.list_filings(c, FORMS_5_PERCENT, since, max_pages=12)
               if row["file_number"].startswith("005-")]
    parsed = parallel_map(lambda f: sec_edgar.parsed_submission(f["cik"], f["accession"], "5pct5", parse_schedule), filings,
                          label=lambda f: f["accession"], limiter=RateLimiter(0))
    names = [name for c in ciks for name in sec_edgar.registrant_names(c)]
    newest: Dict[str, Dict[str, Any]] = {}
    for filing, found in sorted(zip(filings, parsed), key=lambda pair: pair[0]["filed"], reverse=True):
        if not found or not found["holder"] or not _about(found["issuer"], names):
            continue
        key = " ".join(cusip_map.name_words(found["filer"] or found["holder"]))  # the same filer names another person
        newest.setdefault(key, {
            **found, "filed": filing["filed"], "kind": "Active (13D)" if "13D" in filing["form"] else "Passive (13G)",
            "url": f"https://www.sec.gov/Archives/edgar/data/{int(filing['cik'])}/{filing['accession'].replace('-', '')}/"
                   f"{filing['accession']}-index.htm"})
    frame = pd.DataFrame(newest.values(), columns=columns)
    unread = sum(found is None for found in parsed)
    if frame.empty:
        frame.attrs["unread"] = unread
        return frame
    frame["percent"] = pd.to_numeric(frame["percent"], errors="coerce")
    frame = frame[frame["percent"].isna() | (frame["percent"] >= 0.05)]
    frame = frame[~(frame["shares"].notna() & frame.duplicated(["percent", "shares"]))]  # one stake under a new name
    frame = frame.sort_values("percent", ascending=False, na_position="last").reset_index(drop=True)
    frame.attrs["unread"] = unread
    return frame
