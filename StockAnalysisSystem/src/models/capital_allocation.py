"""
Where the money of a company came from and where it went, by fiscal year (SPEC F61). Context only.

The amounts are those of the cash flow statement in the annual reports filed with SEC, the newest filing of each year. The
named parts never cover a whole statement, so each of its two lower sections closes with its own rest: the parts always
add up to the change of cash the company reports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.scoring.validation import split_factor

ANNUAL_FORMS = ("10-K", "10-K/A", "10-KT", "10-KT/A")
YEARS = 10
#: A year whose average price leaves the range of prices by more than this mixes units, share classes or years
PRICE_ROOM = 0.15

Names = Tuple[str, ...]


@dataclass(frozen=True)
class Part:
    """
    One line: every group of names adds its first name that the company used for the year, every group of ``less`` takes one
    away (borrowed and repaid within a year).
    """

    key: str
    name: str
    sign: int
    groups: Tuple[Names, ...]
    less: Tuple[Names, ...] = ()


TOTALS: Dict[str, Names] = {
    "operating": ("NetCashProvidedByUsedInOperatingActivities",),
    "investing": ("NetCashProvidedByUsedInInvestingActivities",),
    "financing": ("NetCashProvidedByUsedInFinancingActivities",),
    "change": ("CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecreaseIncludingExchangeRateEffect",
               "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecreaseExcludingExchangeRateEffect",
               "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecreaseIncludingExchangeRateEffect"
               "DisposalGroupIncludingDiscontinuedOperations",
               "CashAndCashEquivalentsPeriodIncreaseDecrease", "CashAndCashEquivalentsPeriodIncreaseDecreaseExcludingExchangeRateEffect"),
}
#: Used when a company splits its totals into continuing and sold business
CONTINUING: Dict[str, Names] = {key: (names[0] + "ContinuingOperations",) for key, names in TOTALS.items() if key != "change"}

INVESTING = (
    Part("capex", "Plants and equipment", -1, ((
        *rf.CONCEPTS["capital_expenditure"], "PaymentsToAcquireOtherPropertyPlantAndEquipment", "PaymentsToAcquireOtherProductiveAssets"),)),
    Part("acquisitions", "Companies bought", -1, ((
        "PaymentsToAcquireBusinessesNetOfCashAcquired", "PaymentsToAcquireBusinessesAndInterestInAffiliates",
        "PaymentsToAcquireBusinessesGross"),)),
    Part("sales", "Businesses sold", 1, ((
        "ProceedsFromDivestitureOfBusinessesNetOfCashDivested", "ProceedsFromDivestitureOfBusinesses",
        "ProceedsFromDivestitureOfBusinessesAndInterestsInAffiliates"),)),
)
FINANCING = (
    Part("new_debt", "New debt", 1, (
        ("ProceedsFromIssuanceOfDebt", "ProceedsFromDebtNetOfIssuanceCosts", "ProceedsFromIssuanceOfLongTermDebt",
         "ProceedsFromIssuanceOfLongTermDebtAndCapitalSecuritiesNet", "ProceedsFromIssuanceOfSeniorLongTermDebt",
         "ProceedsFromIssuanceOfUnsecuredDebt", "ProceedsFromIssuanceOfOtherLongTermDebt", "ProceedsFromIssuanceOfMediumTermNotes",
         "ProceedsFromDebtMaturingInMoreThanThreeMonths"),)),
    Part("repaid_debt", "Debt repaid", -1, (
        ("RepaymentsOfDebt", "RepaymentsOfDebtAndCapitalLeaseObligations", "RepaymentsOfLongTermDebt",
         "RepaymentsOfLongTermDebtAndCapitalSecurities", "RepaymentsOfSeniorDebt", "RepaymentsOfUnsecuredDebt",
         "RepaymentsOfOtherLongTermDebt", "RepaymentsOfMediumTermNotes", "RepaymentsOfDebtMaturingInMoreThanThreeMonths"),)),
    Part("short_debt", "Short-term debt, net", 1, (
        ("ProceedsFromRepaymentsOfCommercialPaper", "ProceedsFromRepaymentsOfShortTermDebtMaturingInThreeMonthsOrLess",
         "ProceedsFromRepaymentsOfShortTermDebt", "ProceedsFromShortTermDebt", "ProceedsFromIssuanceOfCommercialPaper",
         "ProceedsFromRepaymentsOfLinesOfCredit", "ProceedsFromLinesOfCredit"),),
         (("RepaymentsOfShortTermDebt", "RepaymentsOfCommercialPaper", "RepaymentsOfLinesOfCredit"),)),
    Part("issued", "Shares sold", 1, (
        ("ProceedsFromIssuanceOfCommonStock", "ProceedsFromIssuanceOrSaleOfEquity",
         "ProceedsFromIssuanceOfSharesUnderIncentiveAndShareBasedCompensationPlansIncludingStockOptions",
         "ProceedsFromStockOptionsExercised", "ProceedsFromStockPlans"),
        ("ProceedsFromIssuanceInitialPublicOffering",), ("ProceedsFromSaleOfTreasuryStock",),
        ("ProceedsFromIssuanceOfConvertiblePreferredStock", "ProceedsFromIssuanceOfPreferredStockAndPreferenceStock"))),
    Part("buybacks", "Buybacks", -1, (("PaymentsForRepurchaseOfCommonStock",),)),
    Part("dividends", "Dividends", -1, (("PaymentsOfDividendsCommonStock", "PaymentsOfDividends", "PaymentsOfOrdinaryDividends"),)),
    Part("staff_tax", "Taxes on staff shares", -1, (("PaymentsRelatedToTaxWithholdingForShareBasedCompensation",),)),
)
REPURCHASED: Names = ("StockRepurchasedDuringPeriodShares", "StockRepurchasedAndRetiredDuringPeriodShares", "TreasuryStockSharesAcquired")
STAFF_STOCK: Names = ("ShareBasedCompensation", "AllocatedShareBasedCompensationExpense")
IMPAIRMENT: Names = ("GoodwillImpairmentLoss", "GoodwillAndIntangibleAssetImpairment")
OUTSTANDING: Names = ("CommonStockSharesOutstanding",)

NAMES: Dict[str, str] = {
    "operating": "Cash from the business", **{p.key: p.name for p in INVESTING}, "other_investing": "Securities and other investments, net",
    **{p.key: p.name for p in FINANCING}, "other_financing": "Other financing, net", "other": "Exchange rates and other"}
#: These add up to ``change``
FLOW_KEYS = tuple(NAMES)


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
class AnnualFacts:
    """Figures of the annual reports by concept and day; the newest filing counts, with the day it was filed."""

    def __init__(self, companies: Sequence[Mapping[str, Any]]):
        self._facts: List[Mapping[str, Any]] = [c.get("facts", {}).get("us-gaap", {}) for c in companies]
        self._read: Dict[Tuple[str, bool], Dict[pd.Timestamp, Tuple[str, float]]] = {}

    def series(self, concept: str, point: bool = False) -> Dict[pd.Timestamp, Tuple[str, float]]:
        """``{end: (filed, value)}`` of fiscal years, or of days when ``point``."""
        if (concept, point) not in self._read:
            found: Dict[pd.Timestamp, Tuple[str, float]] = {}
            for tagged in self._facts:
                units = tagged.get(concept, {}).get("units", {})
                for row in units.get("USD") or units.get("shares") or units.get("USD/shares") or []:
                    if row.get("form") not in ANNUAL_FORMS or not row.get("end") or bool(row.get("start")) == point:
                        continue
                    end = pd.Timestamp(row["end"])
                    if not point and not rf._full_year_apart(end, pd.Timestamp(row["start"])):
                        continue
                    found[end] = max(found.get(end, ("", 0.0)), (str(row.get("filed") or ""), float(row["val"])))
            self._read[(concept, point)] = found
        return self._read[(concept, point)]

    def value(self, names: Names, end: pd.Timestamp, point: bool = False) -> Optional[float]:
        found = self.dated(names, end, point)
        return None if found is None else found[1]

    def dated(self, names: Names, end: pd.Timestamp, point: bool = False) -> Optional[Tuple[str, float]]:
        """The first of ``names`` the company used for the year, with the day of its filing."""
        return next((found for name in names if (found := self.series(name, point).get(end)) is not None), None)

    def ends(self) -> List[pd.Timestamp]:
        """Fiscal years with cash from the business, oldest first."""
        names = (*TOTALS["operating"], *CONTINUING["operating"])
        return sorted({end for name in names for end in self.series(name)})


# ---------------------------------------------------------------------------
# Sources and uses
# ---------------------------------------------------------------------------
def _part(facts: AnnualFacts, part: Part, end: pd.Timestamp) -> Optional[float]:
    found = [v for names in part.groups if (v := facts.value(names, end)) is not None]
    found += [-v for names in part.less if (v := facts.value(names, end)) is not None]
    return part.sign * sum(found) if found else None


def _rest(total: Optional[float], parts: Sequence[Optional[float]]) -> Optional[float]:
    return None if total is None else total - sum(p for p in parts if p is not None)


def _flows(facts: AnnualFacts, end: pd.Timestamp) -> Optional[Dict[str, Optional[float]]]:
    """Parts of one year with their signs: money in is positive. None when the statement has no totals to check against."""
    total = {key: facts.value(names, end) for key, names in TOTALS.items()}
    total.update({key: facts.value(names, end) for key, names in CONTINUING.items() if total[key] is None})
    if None in total.values():
        return None
    row: Dict[str, Optional[float]] = {"operating": total["operating"]}
    for parts, section, rest in ((INVESTING, "investing", "other_investing"), (FINANCING, "financing", "other_financing")):
        row.update({p.key: _part(facts, p, end) for p in parts})
        row[rest] = _rest(total[section], [row[p.key] for p in parts])
    row["other"] = total["change"] - total["operating"] - total["investing"] - total["financing"]
    row["change"] = total["change"]
    return row


def flows_by_year(facts: AnnualFacts, count: int = YEARS) -> pd.DataFrame:
    """
    One row per fiscal year, oldest first. ``FLOW_KEYS`` add up to ``change``; a part without a name in the report is NaN and
    stands inside the rest of its section. Years without all totals are left out.
    """
    rows = {end: row for end in facts.ends()[-count:] if (row := _flows(facts, end))}
    return pd.DataFrame.from_dict(rows, orient="index", columns=[*FLOW_KEYS, "change"], dtype=float)


def totals(flows: pd.DataFrame) -> pd.Series:
    """Sum of every part over the years; a part that no year names is left out."""
    return flows[list(FLOW_KEYS)].sum(min_count=1).dropna()


# ---------------------------------------------------------------------------
# Buybacks and dilution
# ---------------------------------------------------------------------------
BUYBACK_COLUMNS = ["paid", "shares", "average", "market", "problem", "start_shares", "end_shares", "issued", "staff_stock"]


def per_share_today(facts: AnnualFacts, names: Names, end: pd.Timestamp, splits: pd.Series) -> Optional[float]:
    """A figure per share of a fiscal year after the splits since its filing."""
    found = facts.dated(names, end)
    return None if found is None else found[1] / float(split_factor(splits, pd.Series([pd.Timestamp(found[0])])).iloc[0])


def _on_todays_basis(found: Optional[Tuple[str, float]], splits: pd.Series) -> Optional[float]:
    """A count of shares after the splits since its filing."""
    if found is None or found[1] <= 0:
        return None
    return found[1] * float(split_factor(splits, pd.Series([pd.Timestamp(found[0])])).iloc[0])


def _year_prices(close: pd.Series, end: pd.Timestamp) -> pd.Series:
    """Prices of the fiscal year; empty when they do not cover it."""
    year = close.loc[end - pd.Timedelta(days=364):end].dropna()
    return year if len(year) >= 200 else year.iloc[:0]


def buybacks_by_year(facts: AnnualFacts, ends: Sequence[pd.Timestamp], close: pd.Series, splits: pd.Series) -> pd.DataFrame:
    """
    Average price paid = cash for buybacks / shares bought, only when a report has both for the year. ``close`` and the
    result are on today's split basis. ``issued``: shares that came in new = end - start + bought.
    """
    rows = {}
    for end in ends:
        paid = facts.value(("PaymentsForRepurchaseOfCommonStock",), end)
        shares = _on_todays_basis(facts.dated(REPURCHASED, end), splits)
        prices, problem, average = _year_prices(close, end), None, None
        market = float(prices.mean()) if len(prices) else None
        if not paid:
            problem = "no buybacks in the cash flow statement"
        elif shares is None:
            problem = "the number of shares bought is not tagged"
        else:
            average = paid / shares
            if market is None:
                problem = None
            elif not prices.min() * (1 - PRICE_ROOM) <= average <= prices.max() * (1 + PRICE_ROOM):
                average, problem = None, "cash and shares do not belong together: their ratio is far outside the prices of the year"
        before = next((e for e in facts.series(OUTSTANDING[0], point=True) if rf._full_year_apart(end, e)), None)
        start_shares = _on_todays_basis(facts.dated(OUTSTANDING, before, point=True), splits) if before is not None else None
        end_shares = _on_todays_basis(facts.dated(OUTSTANDING, end, point=True), splits)
        known = None not in (start_shares, end_shares, shares) and (average is not None)
        rows[end] = {"paid": paid, "shares": shares, "average": average, "market": market, "problem": problem,
                     "start_shares": start_shares, "end_shares": end_shares,
                     "issued": end_shares - start_shares + shares if known else None, "staff_stock": facts.value(STAFF_STOCK, end)}
    table = pd.DataFrame.from_dict(rows, orient="index", columns=BUYBACK_COLUMNS)
    numbers = [c for c in BUYBACK_COLUMNS if c != "problem"]
    return table.astype({c: float for c in numbers})


@dataclass(frozen=True)
class BuybackSummary:
    """All years with a price together."""

    years: int
    paid: float
    shares: float
    average: float
    market: Optional[float]   # what the same shares would have cost at the average price of each year


def summarize_buybacks(table: pd.DataFrame) -> Optional[BuybackSummary]:
    known = table.dropna(subset=["average"])
    if known.empty:
        return None
    paid, shares, at_market = known["paid"].sum(), known["shares"].sum(), (known["market"] * known["shares"]).sum(min_count=len(known))
    return BuybackSummary(len(known), float(paid), float(shares), float(paid / shares), None if pd.isna(at_market) else float(at_market / shares))


# ---------------------------------------------------------------------------
# Acquisitions
# ---------------------------------------------------------------------------
def goodwill_by_year(facts: AnnualFacts, ends: Sequence[pd.Timestamp]) -> pd.DataFrame:
    """Money for acquisitions, goodwill, its share of all assets and what was written off; unknown is NaN."""
    bought = next(p for p in INVESTING if p.key == "acquisitions")
    rows = {}
    for end in ends:
        goodwill, assets = facts.value(("Goodwill",), end, point=True), facts.value(("Assets",), end, point=True)
        spent = _part(facts, bought, end)
        rows[end] = {"acquisitions": -spent if spent is not None else None, "goodwill": goodwill,
                     "share": goodwill / assets if goodwill is not None and assets else None, "impairment": facts.value(IMPAIRMENT, end)}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["acquisitions", "goodwill", "share", "impairment"], dtype=float)
