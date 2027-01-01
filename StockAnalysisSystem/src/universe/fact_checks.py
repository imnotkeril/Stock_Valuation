"""
Two errors that the SEC tables of one figure for all companies (frames) carry, taken out before anything is counted.

* **Net income in another unit.** A frame keeps what was filed last, and after the annual report that is often the proxy statement, which
  repeats the net income without its zeros (Arista 3,511 instead of 3,511,400,000) or with three too many. Such a figure is less than a
  thousandth of revenue (without revenue: a ten thousandth of the assets) or several times larger than both. It is not used; the annual
  report of the company decides (``sources.fetch_annual``, stored with :data:`CONFIRMED`), since a profit near zero can be true.
* **Fees instead of revenue.** Some banks tag only their fees as revenue, not the interest. Without a figure for all revenue the fees are no
  stand-in, so revenue is missing and not wrong.
"""

from __future__ import annotations

from typing import List, Tuple

import pandas as pd

#: Priority of a figure read from the annual report itself, ahead of every frame
CONFIRMED = -1
TINY = 1e-3
TINY_TO_ASSETS = 1e-4
HUGE = 5
#: Revenue from contracts with customers, as placed in ``sources.DURATION_CONCEPTS``
CONTRACTS = (1, 2)
#: Contract revenue below this share of the assets, at a company that does not split its balance sheet into current and not
FEES_TO_ASSETS = 0.03
#: The same for a figure tagged as all revenue: no lender lives on so little
TOTAL_TO_ASSETS = 0.01
#: Contract revenue below this share of all revenue of the same year is a part of it, also in years that name nothing else
PART_OF_REVENUE = 0.9
#: Items that :func:`clean` has to see
NEEDED = ("revenue", "net_income", "total_assets", "current_assets")
_YEAR = ["cik", "period_end"]


def _doubtful(facts: pd.DataFrame) -> pd.Series:
    """Marks the net incomes of frames that do not fit the revenue or the assets of the same year."""
    def beside(item: str) -> pd.Series:
        largest = facts[facts["item"] == item].groupby(_YEAR)["value"].max().rename("beside")
        return facts[_YEAR].merge(largest, left_on=_YEAR, right_index=True, how="left")["beside"].set_axis(facts.index)

    revenue, assets, size = beside("revenue"), beside("total_assets"), facts["value"].abs()
    small = size < (TINY * revenue).fillna(TINY_TO_ASSETS * assets)
    large = assets.notna() & (size > HUGE * pd.concat([revenue, assets], axis=1).max(axis=1))
    return (facts["item"] == "net_income") & (facts["priority"] > CONFIRMED) & (size > 0) & (small | large)


def to_confirm(facts: pd.DataFrame) -> List[Tuple[int, str]]:
    """``(cik, period_end)`` of doubtful net incomes for which the annual report was not read yet."""
    known = set(map(tuple, facts.loc[(facts["item"] == "net_income") & (facts["priority"] == CONFIRMED), _YEAR].to_numpy()))
    return sorted(set(map(tuple, facts.loc[_doubtful(facts), _YEAR].to_numpy())) - known)


def fees(facts: pd.DataFrame) -> pd.Series:
    """Marks revenue that is only a part of the revenue of the company."""
    revenue = facts[facts["item"] == "revenue"].sort_values([*_YEAR, "priority"])
    revenue = revenue[~revenue["cik"].isin(facts.loc[facts["item"] == "current_assets", "cik"])]  # lenders and property owners
    contracts = (facts["item"] == "revenue") & facts["priority"].isin(CONTRACTS)
    total = revenue[revenue["priority"] == 0].set_index(_YEAR)["value"].rename("total")
    both = revenue[revenue["priority"].isin(CONTRACTS)].merge(total, left_on=_YEAR, right_index=True)
    part = set(both.loc[(both["total"] > 0) & (both["value"] < PART_OF_REVENUE * both["total"]), "cik"])

    newest = revenue.drop_duplicates(_YEAR).drop_duplicates("cik", keep="last")
    assets = facts[facts["item"] == "total_assets"].drop_duplicates(_YEAR).set_index(_YEAR)["value"].rename("assets")
    lenders = newest.merge(assets, left_on=_YEAR, right_index=True)
    share = lenders["value"] / lenders["assets"]
    fees_only = set(lenders.loc[lenders["priority"].isin(CONTRACTS) & (share < FEES_TO_ASSETS), "cik"])
    nothing_else = set(lenders.loc[(lenders["priority"] == 0) & (share < TOTAL_TO_ASSETS), "cik"])
    return (contracts & facts["cik"].isin(part | fees_only)) | ((facts["item"] == "revenue") & facts["cik"].isin(nothing_else))


def clean(facts: pd.DataFrame) -> pd.DataFrame:
    """
    ``facts`` (``cik, item, priority, period_end, value``) without the errors above and with one figure per company, item and day.

    Needs the items of :data:`NEEDED`; where they are missing nothing is taken out.
    """
    if facts.empty:
        return facts
    facts = facts[~(_doubtful(facts) | fees(facts))]
    return facts.sort_values(["cik", "item", "period_end", "priority"], kind="stable").drop_duplicates(["cik", "item", "period_end"])
