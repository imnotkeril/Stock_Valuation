"""
Who signed the reports of a company: the chief executive and the chief financial officer (SPEC AC58.1).

Every 10-K and 10-Q carries one certificate per officer (exhibit 31), "I, NAME, certify that ...". A different name than
in the report before means that the officer changed, interim ones included. This is exact, while item 5.02 of form 8-K
also covers directors, pay and other managers.
"""

from __future__ import annotations

import html
import re
from datetime import date
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin

import pandas as pd

from StockAnalysisSystem.src.utils import sec_edgar
from StockAnalysisSystem.src.utils.parallel import RateLimiter, parallel_map

FORMS = ("10-K", "10-Q")
YEARS = 3
CACHE_KIND = "officers_v1"
_ROW = re.compile(r"<tr[^>]*>.*?</tr>", re.S | re.I)
_CERTIFIES = re.compile(r"\bI\s*,\s*(.{3,80}?)\s*,?\s*(?:hereby\s+)?certify\b", re.I)
_SUFFIX = re.compile(r"[\s,]+(?:jr|sr|ii|iii|iv|cpa|cfa|ph\.?\s?d|m\.?d|esq)\.?$", re.I)
_ROLES = (("CEO", re.compile(r"chief executive|principal executive|\bCEO\b", re.I)),
          ("CFO", re.compile(r"chief financial|principal financial|\bCFO\b", re.I)))


def certificate_links(index_page: str) -> List[str]:
    """Links to the exhibits 31 on the index page of a filing."""
    links = []
    for row in _ROW.findall(index_page):
        if re.search(r">\s*EX-31", row, re.I) and (found := re.search(r'href="([^"]+)"', row)):
            links.append(found.group(1).replace("/ix?doc=", ""))
    return links


def parse_certificate(document: str) -> Optional[Dict[str, str]]:
    """``{role, name}`` of one certificate; None when either cannot be read."""
    text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", document))).strip()
    name = _CERTIFIES.search(text)
    # the role stands under the signature; the text above can name both ("the registrant's other certifying officer")
    roles = [role for role, pattern in _ROLES if pattern.search(text[-400:])] or \
            [role for role, pattern in _ROLES if pattern.search(text[:name.start()] if name else "")]
    return {"role": roles[0], "name": name.group(1).strip()} if name and roles else None


def _key(name: str) -> str:
    """Last name without titles: "Timothy D. Cook" and "Tim Cook" are one person."""
    while (shorter := _SUFFIX.sub("", name)) != name:
        name = shorter
    return re.sub(r"[^a-z]", "", name.split()[-1].lower()) if name.split() else ""


def changes(reports: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    ``{role, before, after, filed, url}`` for each change between consecutive reports, oldest first.

    ``reports`` have ``filed``, ``url`` and ``officers`` (list of role and name). A report without a readable
    certificate for a role is passed over. Somebody must leave and somebody must come: a second signature alone (two
    chiefs, or a parent and a subsidiary reporting together) is no change.
    """
    found, last = [], {}
    for report in sorted(reports, key=lambda r: r["filed"]):
        for role, _ in _ROLES:
            names = {_key(o["name"]): o["name"] for o in report["officers"] or [] if o["role"] == role}
            if not names:
                continue
            if role in last and set(last[role]) - set(names) and set(names) - set(last[role]):
                found.append({"role": role, "before": ", ".join(last[role].values()), "after": ", ".join(names.values()),
                              "filed": report["filed"], "url": report["url"]})
            last[role] = names
    return found


def _read(filing: Dict[str, str]) -> Optional[List[Dict[str, str]]]:
    """Officers who certified one filing, kept for good."""
    folder = f"https://www.sec.gov/Archives/edgar/data/{int(filing['cik'])}/{filing['accession'].replace('-', '')}/"

    def parser(page: str) -> List[Dict[str, str]]:
        read = [parse_certificate(sec_edgar._fetch_text(urljoin(folder, link))) for link in certificate_links(page)]
        return [officer for officer in read if officer]

    return sec_edgar.parsed_document(f"{CACHE_KIND}_{filing['accession']}", f"{folder}{filing['accession']}-index.htm", parser)


def get_officer_changes(ticker: str, years: int = YEARS, today: Optional[date] = None) -> Optional[Dict[str, Any]]:
    """``{changes, since, reports}`` of the last ``years`` years; None without readable reports."""
    cik = sec_edgar.get_cik(ticker) if ticker else None
    if not cik:
        return None
    since = f"{pd.Timestamp(today or date.today()) - pd.DateOffset(years=years):%Y-%m-%d}"
    predecessor = sec_edgar.PREDECESSOR_CIKS.get(int(cik))
    ciks = [cik] + ([f"{predecessor:010d}"] if predecessor else [])
    filings = [{**row, "cik": c} for c in ciks for row in sec_edgar.list_filings(c, FORMS, since, max_pages=40)]
    read = parallel_map(_read, filings, workers=6, label=lambda f: f["filed"], limiter=RateLimiter(0))
    reports = [{"filed": f["filed"], "officers": officers, "url": (
        f"https://www.sec.gov/Archives/edgar/data/{int(f['cik'])}/{f['accession'].replace('-', '')}/{f['accession']}-index.htm")}
        for f, officers in zip(filings, read) if officers]
    # half of the reports unread would hide changes
    if len(reports) < 2 or len(reports) * 2 < len(filings):
        return None
    return {"changes": changes(reports), "since": min(r["filed"] for r in reports), "reports": len(reports)}
