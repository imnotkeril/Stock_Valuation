"""
Whole portfolios of known investors from form 13F (SPEC F77): one manager by quarter, what several of them hold, and two
side by side. Works on what :func:`holdings_13f.load_quarters` returns; the security numbers get a ticker only for the
lines that are shown, because the free service answers ten at a time.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from StockAnalysisSystem.src.utils import cusip_map
from StockAnalysisSystem.src.utils.holdings_13f import NOT_COMMON, change_since, split_factor

#: A change below this is often only money that came into a fund or left it
REAL_CHANGE = 0.05
COLUMNS = ["cusip", "issuer", "title", "group", "shares", "value", "weight", "before", "value_before", "weight_before", "change", "change_pct"]
#: Lines of funds: the first six digits stand for the whole family and not for one company
FUND = re.compile(r"\b(ETFS?|FDS?|FUNDS?|ISHARES|SPDR|INDEX|VANGUARD|INVESCO|PROSHARES|VANECK)\b", re.I)
UNKNOWN_SECTOR = "Not in our list"

Splits = Mapping[str, Sequence[Sequence[Any]]]


def quarter_before(quarter: str) -> str:
    return f"{pd.Timestamp(quarter) - pd.offsets.QuarterEnd(1):%Y-%m-%d}"


def group_key(cusip: str, issuer: str, title: str) -> str:
    """One key for all share classes of a company; every fund on its own."""
    return cusip if FUND.search(f"{issuer} {title}") else cusip[:6]


def _shares(rows: Sequence[Sequence[Any]]) -> Dict[str, Sequence[Any]]:
    return {row[0]: row for row in rows if row[3] == "" and row[4] > 0}


def _total(rows: Sequence[Sequence[Any]]) -> float:
    return sum(row[5] for row in rows if row[3] in ("", "PRN"))


def portfolio(data: Mapping[str, Any], quarter: str, splits: Optional[Splits] = None) -> pd.DataFrame:
    """
    Shares of one manager at the end of ``quarter`` against the quarter before, largest weight first, sold out ones at the
    end. ``splits`` by security number: shares of the quarter before are put on the basis of this one.
    """
    rows, previous = data["quarters"][quarter], data["quarters"].get(quarter_before(quarter))
    now, old = _shares(rows), _shares(previous or [])
    renamed = _renamed(now, old)
    total, total_before = _total(rows), _total(previous or [])
    lines = []
    for cusip in [*now, *(c for c in old if c not in now and c not in renamed.values())]:
        row, was = now.get(cusip), old.get(cusip) or old.get(renamed.get(cusip, ""))
        found = (splits or {}).get(cusip) or ()
        factor = split_factor(found, quarter_before(quarter)) / split_factor(found, quarter)
        shares, before = row[4] if row else 0.0, None if previous is None else (was[4] * factor if was else 0.0)
        word, _, share = change_since(shares, before)
        issuer, title = (row or was)[1:3]
        lines.append([cusip, issuer, title, group_key(cusip, issuer, title), shares, row[5] if row else 0.0,
                      row[5] / total if row and total else 0.0, before, was[5] if was else 0.0,
                      was[5] / total_before if was and total_before else 0.0, word, share])
    table = pd.DataFrame(lines, columns=COLUMNS)
    for column in ("before", "change_pct"):
        table[column] = pd.to_numeric(table[column], errors="coerce").astype(float)
    return table.sort_values(["weight", "weight_before"], ascending=False).reset_index(drop=True)


def _spelled(name: str) -> str:
    """Telling letters of a name; stricter than an abbreviation, which takes Sea for Seadrill."""
    return "".join(cusip_map.name_words(name))


def _renamed(now: Mapping[str, Sequence[Any]], old: Mapping[str, Sequence[Any]]) -> Dict[str, str]:
    """New number -> old number of a company that got another one: same name, one in each quarter only."""
    gone = {c: row for c, row in old.items() if c not in now}
    found: Dict[str, str] = {}
    for cusip, row in now.items():
        if cusip in old or FUND.search(f"{row[1]} {row[2]}"):
            continue
        same = [c for c, was in gone.items() if c[:6] != cusip[:6] and c not in found.values() and _spelled(was[1]) == _spelled(row[1])]
        if len(same) == 1:
            found[cusip] = same[0]
    return found


def maybe_split(table: pd.DataFrame) -> List[str]:
    """Lines whose shares rose while the price per share fell, or the other way round, as a stock split does."""
    both = table[(table["shares"] > 0) & (table["before"] > 0) & (table["value"] > 0) & (table["value_before"] > 0)]
    shares = both["shares"] / both["before"]
    price = both["value"] / both["shares"] / (both["value_before"] / both["before"])
    return both.loc[(shares.ge(1.3) & price.le(0.7)) | (shares.le(0.77) & price.ge(1.4)), "cusip"].tolist()


def by_company(table: pd.DataFrame) -> pd.DataFrame:
    """Share classes of a company added up, at the prices of the quarter; indexed by the company's key."""
    if table.empty:
        return pd.DataFrame(columns=["cusip", "issuer", "value", "weight", "weight_before", "change", "change_pct"])
    known = table["before"].notna().all()
    price = (table["value"] / table["shares"]).where(table["shares"] > 0, table["value_before"] / table["before"])
    lines = table.assign(was=table["before"] * price).sort_values(["value", "value_before"], ascending=False).groupby("group", sort=False)
    found = lines.agg(cusip=("cusip", "first"), issuer=("issuer", "first"), value=("value", "sum"), weight=("weight", "sum"),
                      weight_before=("weight_before", "sum"), was=("was", "sum"))
    changes = [change_since(value, was if known else None) for value, was in zip(found["value"], found["was"])]
    found["change"], found["change_pct"] = [c[0] for c in changes], pd.to_numeric(pd.Series([c[2] for c in changes], index=found.index)).astype(float)
    return found.drop(columns="was")


def direction(change: str, percent: float) -> int:
    """1 for a new or clearly larger stake, -1 for a sold or clearly smaller one, else 0."""
    if change in ("New", "Sold out"):
        return 1 if change == "New" else -1
    return 0 if pd.isna(percent) or abs(percent) < REAL_CHANGE else int(np.sign(percent))


def shared(portfolios: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Every company that at least one of the investors holds or sold in the quarter: ``holders``, ``bought`` and ``sold``
    (lists of investors), ``value`` of all and the mean ``weight`` among the holders. Most holders first.
    """
    found: Dict[str, Dict[str, Any]] = {}
    for investor, table in portfolios.items():
        for key, line in by_company(table).iterrows():
            entry = found.setdefault(str(key), {"cusip": line["cusip"], "issuer": line["issuer"], "holders": [], "bought": [], "sold": [],
                                                "value": 0.0, "largest": -1.0, "weights": []})
            if line["value"] > entry["largest"]:
                entry.update(cusip=line["cusip"], issuer=line["issuer"], largest=line["value"])
            if line["value"] > 0:
                entry["holders"].append(investor)
                entry["weights"].append(line["weight"])
                entry["value"] += line["value"]
            moved = direction(line["change"], line["change_pct"])
            if moved:
                entry["bought" if moved > 0 else "sold"].append(investor)
    table = pd.DataFrame(found.values(), index=list(found), columns=["cusip", "issuer", "holders", "bought", "sold", "value", "weights"])
    table["weight"] = [float(np.mean(w)) if w else 0.0 for w in table.pop("weights")]
    return table.assign(count=table["holders"].map(len)).sort_values(["count", "value"], ascending=False)


def against(first: pd.DataFrame, second: pd.DataFrame) -> Tuple[pd.DataFrame, float]:
    """Companies of two portfolios with both weights and changes, and the part of the portfolios that is the same."""
    sides = [by_company(t) for t in (first, second)]
    sides = [side[side["value"] > 0] for side in sides]
    both = sides[0].join(sides[1], how="outer", lsuffix="_a", rsuffix="_b")
    table = pd.DataFrame({
        "cusip": both["cusip_a"].fillna(both["cusip_b"]), "issuer": both["issuer_a"].fillna(both["issuer_b"]),
        "weight_a": both["weight_a"].astype(float).fillna(0.0), "weight_b": both["weight_b"].astype(float).fillna(0.0),
        "change_a": both["change_a"], "change_b": both["change_b"]})
    same = table[["weight_a", "weight_b"]].min(axis=1)
    return table.assign(same=same).sort_values(["same", "weight_a", "weight_b"], ascending=False), float(same.sum())


def by_quarter(data: Mapping[str, Any]) -> pd.DataFrame:
    """Value of the shares, number of companies and weight of the ten largest at the end of each quarter."""
    lines = {}
    for quarter, rows in data["quarters"].items():
        held = pd.Series({(c, row[1], row[2]): row[5] for c, row in _shares(rows).items()}, dtype=float)
        companies = held.groupby([group_key(*key) for key in held.index]).sum() if len(held) else held
        total = _total(rows)
        lines[quarter] = {"value": total, "companies": len(companies), "ten_largest": companies.nlargest(10).sum() / total if total else None}
    return pd.DataFrame.from_dict(lines, orient="index").sort_index()


def other_lines(data: Mapping[str, Any], quarter: str) -> pd.DataFrame:
    """Options and bonds of the report; they are not in the portfolio of shares."""
    names = {"Call": "Calls on shares", "Put": "Puts on shares", "PRN": "Bonds"}
    return pd.DataFrame([{"Company": tidy(row[1]), "Kind": names[row[3]], "Shares or face value": row[4], "Value of the shares or bonds": row[5]}
                         for row in sorted(data["quarters"][quarter], key=lambda r: -r[5]) if row[3] in names])


# ---------------------------------------------------------------------------
# Tickers and what we know of the companies
# ---------------------------------------------------------------------------
def tidy(issuer: str) -> str:
    """``AMERICAN EXPRESS CO`` -> ``American Express Co``."""
    return " ".join(word if any(ch.isdigit() for ch in word) else word.capitalize() for word in issuer.split())


def tickers(lines: pd.DataFrame, names: Mapping[str, str], progress: Optional[Callable[[float], None]] = None) -> Dict[str, str]:
    """
    Security number -> ticker of ``lines`` (``cusip``, ``issuer``, perhaps ``title``). What the service does not know is
    found by its name in ``names`` (ticker -> company) when exactly one company has it.
    """
    wanted, found = list(dict.fromkeys(lines["cusip"])), {}
    known = cusip_map.cached(wanted)
    missing = [c for c in wanted if c not in known]
    for start in range(0, len(missing), cusip_map.BATCH):
        if progress:
            progress(start / len(missing))
        part = cusip_map.tickers(missing[start:start + cusip_map.BATCH])
        if not part:
            break  # the service refuses for now
        known.update(part)
    spelled = _by_name(names)
    for line in lines.to_dict("records"):
        ticker = known.get(line["cusip"])
        if not ticker and not NOT_COMMON.search(str(line.get("title") or "")):
            ticker = spelled.get(_spelled(line["issuer"]))
        if ticker:
            found[line["cusip"]] = ticker
    return found


def _by_name(names: Mapping[str, str]) -> Dict[str, str]:
    """Telling letters of a name -> ticker, for names that only one company has."""
    spelled: Dict[str, List[str]] = {}
    for ticker, name in names.items():
        spelled.setdefault(_spelled(str(name)), []).append(ticker)
    return {name: found[0] for name, found in spelled.items() if len(found) == 1}


def describe(lines: pd.DataFrame, found: Mapping[str, str], cards: pd.DataFrame, values: pd.DataFrame) -> pd.DataFrame:
    """
    Ticker, name, sector, rating and our value against today's price for ``lines``; missing where we do not know it. The list
    of companies has one share class of each, so another class (GOOG) takes what is known of the company by its name.
    """
    ticker, names = lines["cusip"].map(found), _by_name(cards["name"].to_dict()) if len(cards) else {}
    company = [t if t in cards.index else names.get(_spelled(issuer)) if t == t and t else None for t, issuer in zip(ticker, lines["issuer"])]
    known = cards.reindex(company) if len(cards) else pd.DataFrame(index=company, columns=["name", "sector", "rating", "price"])
    fair = pd.to_numeric(values["fair_value"]).reindex(company).astype(float).to_numpy() if len(values) else np.full(len(lines), np.nan)
    price = pd.to_numeric(known["price"]).astype(float).to_numpy()
    return lines.assign(
        ticker=ticker, name=known["name"].where(known["name"].notna(), None).to_numpy(), sector=known["sector"].fillna(UNKNOWN_SECTOR).to_numpy(),
        rating=pd.to_numeric(known["rating"]).astype(float).to_numpy(), gap=np.where((fair > 0) & (price > 0), fair / np.where(price > 0, price, 1) - 1, np.nan)
    ).assign(name=lambda t: t["name"].fillna(t["issuer"].map(tidy)))


def sector_weights(described: pd.DataFrame, column: str = "weight") -> pd.Series:
    """Weight of each sector, largest first."""
    found = described.groupby("sector")[column].sum()
    return found[found > 0].sort_values(ascending=False)
