"""
Comment for an idea of the journal after a report (SPEC AC76.1): what changed, and which reasons the company gives for it.

What changed is counted from the stored checks of the conditions, without a model. The model only looks for the reasons in the
report, and every sentence goes through the checks of :mod:`.harness`. The state of a condition never depends on it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from StockAnalysisSystem.src.ai import harness
from StockAnalysisSystem.src.ai.documents import Document, Passage
from StockAnalysisSystem.src.ai.harness import Answer, Progress, Topic
from StockAnalysisSystem.src.ai.providers import Provider

FORMS = ("10-K", "10-KT", "10-Q")
MAX_TOPICS = 5
#: Management's discussion: item 2 of a 10-Q, item 7 of a 10-K. Some companies, such as JPMorgan, do not mark it
_DISCUSSION = re.compile(r"Item (?:2|7, Management's Discussion)(?::|$)")
ENOUGH = 8000  # characters of it

_WHY = " against the same period a year before, and which reasons does the company give for it?"
REVENUE = Topic("Revenue", "How did revenue change" + _WHY,
                ("net sales increased due to", "revenue decreased primarily due to", "revenue growth driven by volume and pricing"))
PROFIT = Topic("Profit and margins", "How did operating expenses, operating income and net income change" + _WHY,
               ("operating income increased primarily due to", "operating expenses increased driven by", "net income decreased due to", "earnings increased compared to last year driven by",
                "effective tax rate compared to prior year"))
GROSS = Topic("Gross margin", "How did the gross margin or the cost of sales change" + _WHY,
              ("gross margin percentage increased due to", "cost of sales increased primarily due to", "product mix and cost savings"))
RESEARCH = Topic("Research", "How did spending on research and development change" + _WHY,
                 ("research and development expense increased driven by", "headcount-related expenses infrastructure"))
DEBT = Topic("Debt and liquidity", "What does the company say about new and repaid debt, interest expense and its liquidity in this period?",
             ("issued notes repaid debt during the period", "interest expense increased due to", "liquidity and capital resources cash and credit facility"))
CASH = Topic("Cash", "How did cash from operations and capital spending change" + _WHY,
             ("cash provided by operating activities increased due to", "capital expenditures increased", "changes in working capital"))
OWNERS = Topic("Dividends and buybacks", "How much did the company pay in dividends and buybacks in this period, and what does it plan?",
               ("repurchased shares of common stock during the period", "share repurchase program remaining authorization", "dividends declared per share"))
BANK_COSTS = Topic("Costs", "How did noninterest expense change" + _WHY,
                   ("noninterest expense increased driven by compensation", "efficiency overhead ratio", "technology and legal expense"))
INTEREST = Topic("Net interest income", "How did net interest income and its margin change" + _WHY,
                 ("net interest income increased driven by", "net interest margin yield lower rates deposit", "average loans and deposits"))
PROVISIONS = Topic("Bad loans", "How did the provision for credit losses change" + _WHY,
                   ("provision for credit losses net charge-offs", "allowance for credit losses increased reflecting", "nonperforming loans"))
PROPERTY = Topic("Income from property", "How did rental revenue, FFO and net income change" + _WHY,
                 ("rental revenue increased due to acquisitions", "funds from operations per share", "occupancy same store rent"))

_KEYS = {REVENUE: ("revenue_growth", "revenue_growth_3y"),
         PROFIT: ("profit_growth", "eps_growth", "operating_margin", "net_margin", "roic", "roe", "roa"),
         GROSS: ("gross_margin",), RESEARCH: ("rd_share",),
         DEBT: ("net_debt_ebitda", "interest_coverage", "debt_equity", "current_ratio", "equity_to_assets"),
         CASH: ("fcf_margin", "cash_conversion"), OWNERS: ("share_change", "dividend_growth", "payout_ratio", "returned"),
         BANK_COSTS: ("cost_income",), INTEREST: ("interest_margin",), PROVISIONS: ("provisions",), PROPERTY: ("ffo_growth", "ffo_payout")}
#: Price conditions have no topic: a report does not explain the price
TOPIC_OF: Dict[str, Topic] = {key: topic for topic, keys in _KEYS.items() for key in keys}


@dataclass(frozen=True)
class Change:
    """A condition after the newest report and after the one before; ``before`` is empty while there is only one check."""

    condition: str
    now: str
    state: str
    before: str = ""
    state_before: str = ""

    @property
    def text(self) -> str:
        was = f"{self.before} ({self.state_before}), now " if self.before else ""
        return f"{self.condition}: {was}{self.now} ({self.state})"


@dataclass(frozen=True)
class Subject:
    """The report the comment is about and what it did to the conditions."""

    form: str
    period: str
    url: str
    changes: Tuple[Change, ...]
    topics: Tuple[Topic, ...]

    @property
    def title(self) -> str:
        return f"{'quarterly' if self.form == '10-Q' else 'annual'} report for {self.period}"


def subject(table: pd.DataFrame) -> Optional[Subject]:
    """From :func:`journal.states`; None when no condition was checked against a report filed with SEC."""
    held = table[table["ended"].isna()]
    filed = held[held["form"].isin(FORMS) & (held["url"] != "")]
    if filed.empty:
        return None
    last = filed.sort_values("period", kind="stable").iloc[-1]
    changes, topics = [], []
    for _, rows in held.groupby("condition", sort=False):
        rows = rows.sort_values("period", kind="stable").drop_duplicates("period", keep="last")
        now, older = rows.iloc[-1], rows.iloc[:-1]
        before: Mapping[str, Any] = older.iloc[-1] if len(older) else {}
        changes.append(Change(now["text"], now["figure"], now["state"], before.get("figure", ""), before.get("state", "")))
        topics.append(TOPIC_OF.get(now["metric"]))
    return Subject(last["form"], last["period"], last["url"], tuple(changes), tuple(dict.fromkeys(t for t in topics if t))[:MAX_TOPICS])


def prose(document: Document) -> Document:
    """
    The report without its tables. Reasons stand in sentences, and a table of a quarterly report has the same year over three
    and over nine months, which code cannot tell apart. When management's discussion can be found, only that part is taken.
    """
    passages = [Passage(p.place, tuple(line for line in p.lines if " | " not in line)) for p in document.passages]
    passages = [p for p in passages if p.lines]
    explained = [p for p in passages if _DISCUSSION.match(p.place)]
    return replace(document, passages=tuple(explained if sum(len(p.text) for p in explained) >= ENOUGH else passages))


def write_comment(provider: Provider, document: Document, topics: Sequence[Topic], progress: Progress = lambda _: None) -> List[Tuple[str, Answer]]:
    """Topic and answer for every topic of the idea."""
    return harness.answer_topics(harness.Run(provider), prose(document), topics, progress)
