"""
Date of the shareholder meeting from the proxy statement (form DEF 14A).

The list of filings has a date for this form, but some companies put the end of their fiscal year there. So a date counts only
when the document itself says that the meeting is held on it; the notice SEC prescribes has this very sentence.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from StockAnalysisSystem.src.utils import proxy_pay, sec_edgar
from StockAnalysisSystem.src.utils.guidance import text_blocks
from StockAnalysisSystem.src.utils.report_facts import _accession

CACHE_KIND = "meeting2"
#: A meeting follows its document within weeks; a later date belongs to the meeting of the next year
MOST_DAYS = 150
_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
_HELD = re.compile(rf"\bbe(?:ing)? held\b[^.;]{{0,160}}?\b({_MONTHS})\s+(\d{{1,2}}),?\s+(20\d\d)\b", re.I)


@dataclass(frozen=True)
class Meeting:
    date: pd.Timestamp
    filed: str
    url: str

    def event(self, today: Optional[pd.Timestamp] = None) -> Optional[Dict[str, Any]]:
        """A row for the list of :func:`events.upcoming_events`; None once the day is over."""
        days = (self.date - pd.Timestamp(today or pd.Timestamp.now()).normalize()).days
        return {"event": "Shareholder meeting", "date": self.date, "days": days} if days >= 0 else None


def parse_meeting(page: str) -> List[str]:
    """Every date (ISO) for which the document says "to be held" or "will be held", in its order; shares are only "held"."""
    page = re.sub(r"<ix:header\b.*?</ix:header>", "", page, flags=re.S | re.I)
    found = (pd.to_datetime(f"{month} {day} {year}", format="%B %d %Y", errors="coerce")
             for month, day, year in _HELD.findall(" ".join(text_blocks(page))))
    return [f"{day:%Y-%m-%d}" for day in found if pd.notna(day)]


def choose(held: Sequence[str], filed: str, listed: str = "") -> Optional[pd.Timestamp]:
    """The day named most often after the filing; ``listed`` is the one of the list of filings and wins when the text names it too."""
    start = pd.Timestamp(filed)
    named = Counter(day for day in held if 0 <= (pd.Timestamp(day) - start).days <= MOST_DAYS)
    if listed in named:
        return pd.Timestamp(listed)
    best = named.most_common(2)
    return pd.Timestamp(best[0][0]) if best and (len(best) == 1 or best[0][1] > best[1][1]) else None


def get_meeting(ticker: str) -> Optional[Meeting]:
    """The meeting of the newest proxy statement that names its day, which can be over; None when none can be read."""
    for row in proxy_pay.statements(ticker):
        held = sec_edgar.parsed_document(f"{CACHE_KIND}_{_accession(row['url'])}", row["url"], parse_meeting)
        day = choose(held or [], str(row["filed"]), str(row.get("report_date") or ""))
        if day is not None:
            return Meeting(day, str(row["filed"]), row["url"])
    return None
