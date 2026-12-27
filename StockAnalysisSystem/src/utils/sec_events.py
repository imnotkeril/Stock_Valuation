"""
What a company had to tell SEC, in plain words (SPEC AC58.2).

:func:`get_events` lists the current reports (form 8-K) by item, late filings (NT), corrected reports (10-K/A) and the
letters between SEC staff and the company. Only the list of filings is read, not the documents, so an event says that
something was reported and where to read it, not how bad it is:

* item 3.01 is also filed for a voluntary move to another exchange, item 2.04 also for bonds redeemed early by choice;
* a corrected annual report often only adds a missing part; figures that must not be relied on are item 4.02;
* foreign companies report events on form 6-K, which has no items: their list says so instead of looking quiet;
* SEC publishes its letters weeks after a review ends, so recent ones can be missing.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from StockAnalysisSystem.src.utils import sec_edgar

YEARS = 10
#: Pages of about 2,000 filings: enough for ten years of most companies and about five of the largest banks
MAX_PAGES = 40
COLUMNS = ["date", "filed", "form", "code", "event", "weight", "note", "url"]
SERIOUS, WATCH, NORMAL = "serious", "watch", "normal"

#: Item of form 8-K: (plain name, weight). Item 9.01 only lists attachments and is left out.
ITEMS: Dict[str, Tuple[str, str]] = {
    "1.01": ("Signed an important contract", NORMAL),
    "1.02": ("Ended an important contract", NORMAL),
    "1.03": ("Bankruptcy or receivership", SERIOUS),
    "1.04": ("Mine safety order", WATCH),
    "1.05": ("Important cyber attack", WATCH),
    "2.01": ("Completed the purchase or sale of a business", NORMAL),
    "2.02": ("Published results", NORMAL),
    "2.03": ("Took on important debt", NORMAL),
    "2.04": ("Debt falls due earlier", WATCH),
    "2.05": ("Costs of closing or restructuring a business", WATCH),
    "2.06": ("Important write-down", WATCH),
    "3.01": ("Notice about the stock exchange listing", WATCH),
    "3.02": ("Sold shares outside a public offering", NORMAL),
    "3.03": ("Changed the rights of shareholders", NORMAL),
    "4.01": ("Changed the auditor", SERIOUS),
    "4.02": ("Earlier financial statements can no longer be relied on", SERIOUS),
    "5.01": ("Change of control", WATCH),
    "5.02": ("Change of directors or managers, or of their pay", NORMAL),
    "5.03": ("Changed the charter or the fiscal year", NORMAL),
    "5.04": ("Pause in trading for employee plans", NORMAL),
    "5.05": ("Changed or waived the code of ethics", WATCH),
    "5.06": ("No longer a shell company", NORMAL),
    "5.07": ("Results of a shareholder vote", NORMAL),
    "5.08": ("Date for shareholder nominations", NORMAL),
    "7.01": ("Published information for investors", NORMAL),
    "8.01": ("Other news", NORMAL),
}
ITEM_NOTES = {
    "2.04": "Also filed when a company redeems bonds early by its own choice.",
    "3.01": "Also filed for a voluntary move to another exchange.",
}
ATTACHMENTS = "9.01"
#: Reports of foreign companies
FOREIGN_FORMS = ("20-F", "40-F", "6-K")
FORMS_8K = ("8-K", "8-K/A", "8-K12B", "8-K12B/A", "8-K12G3", "8-K12G3/A")

_CORRECTED = "It often only adds a missing part. Figures that can no longer be relied on are reported as item 4.02."
_LETTER = "SEC publishes letters only after a review ends."
#: Other forms: (plain name, weight, note)
FORMS: Dict[str, Tuple[str, str, str]] = {
    "NT 10-K": ("Annual report is late", SERIOUS, ""),
    "NT 20-F": ("Annual report is late", SERIOUS, ""),
    "NT 10-Q": ("Quarterly report is late", WATCH, ""),
    "10-K/A": ("Corrected or completed annual report", WATCH, _CORRECTED),
    "20-F/A": ("Corrected or completed annual report", WATCH, _CORRECTED),
    "10-Q/A": ("Corrected or completed quarterly report", WATCH, _CORRECTED),
    "UPLOAD": ("Letter from SEC staff to the company", WATCH, _LETTER),
    "CORRESP": ("Letter from the company to SEC staff", WATCH, _LETTER),
}


def events_of(filing: Dict[str, str], cik: str) -> List[Dict[str, Any]]:
    """Events of one row of the filing list: one per item of an 8-K, one for any other form."""
    accession, form = filing["accession"], filing["form"]
    base = {"date": filing["filed"], "filed": filing["filed"], "form": form, "code": "", "note": "",
            "url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{accession}-index.htm"}
    if form not in FORMS_8K:
        name, weight, note = FORMS[form]
        return [{**base, "event": name, "weight": weight, "note": note}]
    base["date"] = filing["report_date"] or filing["filed"]
    amended = " (added to an earlier report)" if form.endswith("/A") else ""
    out = []
    for code in dict.fromkeys(c.strip() for c in filing["items"].split(",") if c.strip()):
        if code == ATTACHMENTS:
            continue
        name, weight = ITEMS.get(code, (f"Other report, item {code}", NORMAL))
        out.append({**base, "code": code, "event": name + amended, "weight": weight, "note": ITEM_NOTES.get(code, "")})
    return out


def _listed_since(cik: str, since: str) -> Optional[str]:
    """
    The date from which the filing list was really read; None when there is no list at all.

    Banks file thousands of notes a month, so ``MAX_PAGES`` can end before ``since``, and a page can fail to load.
    Call it after ``sec_edgar.list_filings``, which loads the pages.
    """
    data = sec_edgar._cached_json(f"submissions_{cik}", sec_edgar.SUBMISSIONS_URL.format(cik=cik))
    filings = data.get("filings") if isinstance(data, dict) else None
    if not filings:
        return None
    for number, page in enumerate(filings.get("files") or []):
        last = str(page.get("filingTo") or "")
        if last < since:
            break
        name = str(page.get("name") or "").removesuffix(".json")
        if number >= MAX_PAGES or not sec_edgar._cache_path(name).exists():
            return last
    return since


def get_events(ticker: str, years: int = YEARS, today: Optional[date] = None) -> pd.DataFrame:
    """
    Events of the last ``years`` years, newest first: ``date`` (of the event), ``filed``, ``form``, ``code``, ``event``,
    ``weight`` (serious, watch, normal), ``note``, ``url``.

    ``attrs["since"]`` is the date from which the list is complete, None when SEC could not be read: then an empty
    table means "No data", not "nothing happened". ``attrs["complete"]`` tells whether it covers all ``years``,
    ``attrs["foreign"]`` that the company files no 8-K, so items such as a change of the auditor cannot appear.
    """
    wanted = f"{pd.Timestamp(today or date.today()) - pd.DateOffset(years=years):%Y-%m-%d}"
    cik = sec_edgar.get_cik(ticker) if ticker else None
    rows: List[Dict[str, Any]] = []
    starts: List[Optional[str]] = []
    predecessor = sec_edgar.PREDECESSOR_CIKS.get(int(cik)) if cik else None
    for registrant in ([cik] if cik else []) + ([f"{predecessor:010d}"] if predecessor else []):
        for filing in sec_edgar.list_filings(registrant, (*FORMS_8K, *FORMS), wanted, max_pages=MAX_PAGES):
            rows += events_of(filing, registrant)
        starts.append(_listed_since(registrant, wanted))
    since = max(starts) if starts and None not in starts else None
    table = pd.DataFrame(rows, columns=COLUMNS)
    if since:
        table = table[table["filed"] >= since]
    for column in ("date", "filed"):
        table[column] = pd.to_datetime(table[column])
    table = table.sort_values(["filed", "date"], ascending=False, kind="stable").reset_index(drop=True)
    foreign = bool(since) and not table["form"].isin(FORMS_8K).any() and bool(
        sec_edgar.list_filings(cik, FOREIGN_FORMS, wanted, max_pages=MAX_PAGES))
    table.attrs.update(since=since, complete=since == wanted, foreign=foreign)
    return table
