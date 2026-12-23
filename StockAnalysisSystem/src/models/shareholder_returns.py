"""
Dividends and buybacks: history, streak, payout and the effect of the share count on EPS (SPEC AC27.3).

Payments come split-adjusted from Yahoo Finance. The dividend *rate* of a year is its last regular payment,
not the yearly sum: an ex-date that moves across New Year would otherwise look like a raise or a cut.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

#: A payment above this multiple of the typical one around it counts as special
SPECIAL_MULTIPLE = 2.0
#: Relative tolerance for rounding in split-adjusted payments
TOLERANCE = 0.001
#: Share-count ratios outside this range come from splits or mergers, not from buybacks
SHARE_RATIO_LIMITS = (0.55, 1.9)
#: Projection: years ahead, cap on the starting growth, and the long-run growth it fades to
PROJECTION_YEARS = 5
MAX_START_GROWTH = 0.15
LONG_RUN_GROWTH = 0.025
#: A cut or suspension within this many years rules out projecting raises
RECENT_CUT_YEARS = 5


def payments_frame(dividends: Optional[Sequence[Sequence[Any]]]) -> pd.DataFrame:
    """``[[date, amount], ...]`` as a frame (``amount``, ``special``) in date order; bad rows are dropped."""
    frame = pd.DataFrame(list(dividends or []), columns=["date", "amount"])
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["amount"] = pd.to_numeric(frame["amount"], errors="coerce")
    frame = frame.dropna()
    frame = frame[frame["amount"] > 0].sort_values("date").set_index("date")
    special = []
    gaps = frame.index.to_series().diff().dt.days
    for i, (day, amount) in enumerate(frame["amount"].items()):
        near = frame["amount"][(frame.index >= day - pd.Timedelta(days=400))
                               & (frame.index <= day + pd.Timedelta(days=400))]
        # A raise stays: the next payment is as high. The latest payment has no next one, so it is special
        # when it came off schedule.
        if i + 1 < len(frame):
            single = frame["amount"].iloc[i + 1] < amount / SPECIAL_MULTIPLE
        else:
            single = pd.notna(gaps.iloc[i]) and gaps.iloc[i] < 0.6 * gaps.iloc[-9:-1].median()
        special.append(bool(len(near) >= 4 and amount > SPECIAL_MULTIPLE * near.median() and single))
    frame["special"] = pd.Series(special, index=frame.index, dtype=bool)
    return frame


def dividend_history(payments: pd.DataFrame, today: Optional[pd.Timestamp] = None) -> Dict[str, Any]:
    """
    Yearly dividends and the streaks behind them.

    ``years``: per calendar year ``regular``, ``special``, ``rate`` (last regular payment) and ``complete``.
    ``raise_streak``: consecutive complete years with a higher rate than the year before; ``no_cut_streak``:
    years without a lower one or a gap. ``growth``: annual growth of the rate over 1, 3, 5 and 10 years.
    ``last_cut``: latest year whose rate fell or whose payments stopped.
    """
    today = pd.Timestamp(today or pd.Timestamp.now()).normalize()
    if payments.empty:
        return {"pays": False, "years": pd.DataFrame(), "raise_streak": 0, "no_cut_streak": 0, "growth": {},
                "last_cut": None, "ttm": 0.0, "ttm_special": 0.0}
    year = payments.index.year
    regular = payments["amount"].where(~payments["special"])
    span = range(int(year.min()), today.year + 1)
    years = pd.DataFrame({
        "regular": regular.groupby(year).sum(),
        "special": payments["amount"].where(payments["special"]).groupby(year).sum(),
        "rate": regular.groupby(year).last(),
    }).reindex(span)
    years[["regular", "special"]] = years[["regular", "special"]].fillna(0.0)
    years["complete"] = [y < today.year for y in span]

    rate = years.loc[years["complete"], "rate"]
    change = rate / rate.shift(1) - 1
    raise_streak = no_cut_streak = 0
    for y in reversed(rate.index[1:]):
        if pd.isna(change[y]) or change[y] <= TOLERANCE:
            break
        raise_streak += 1
    for y in reversed(rate.index[1:]):
        if pd.isna(change[y]) or change[y] < -TOLERANCE:
            break
        no_cut_streak += 1
    stopped = rate.isna() & rate.shift(1).notna()
    cuts = change.index[(change < -TOLERANCE) | stopped]
    growth = {n: float((rate.iloc[-1] / rate.iloc[-1 - n]) ** (1 / n) - 1) for n in (1, 3, 5, 10)
              if len(rate) > n and pd.notna(rate.iloc[-1]) and pd.notna(rate.iloc[-1 - n])}
    recent = payments[payments.index > today - pd.Timedelta(days=365)]
    return {
        "pays": bool(len(recent)), "years": years, "raise_streak": raise_streak, "no_cut_streak": no_cut_streak,
        "growth": growth, "last_cut": int(cuts[-1]) if len(cuts) else None,
        "ttm": float(recent.loc[~recent["special"], "amount"].sum()),
        "ttm_special": float(recent.loc[recent["special"], "amount"].sum()),
    }


def _recent_cut(history: Dict[str, Any]) -> bool:
    return bool(history["last_cut"] and history["years"].index.max() - history["last_cut"] <= RECENT_CUT_YEARS)


def project_dividends(history: Dict[str, Any], payout_ratio: Optional[float] = None) -> Dict[str, Any]:
    """
    Regular dividend per share for the next five 12-month periods: two simple paths, not a prediction.

    ``flat`` keeps the dividend of the last 12 months. ``growth`` starts from the median past growth (3, 5 and
    10 years; between 0 and 15 %) and fades evenly to 2.5 %; it is missing after a recent cut or without three
    years of growth history. ``payout`` is the payout ratio on the growth path if earnings stay flat.
    Empty when no regular dividend was paid in the last 12 months.
    """
    base = history["ttm"]
    if not history["pays"] or base <= 0:
        return {}
    steps = range(1, PROJECTION_YEARS + 1)
    table = pd.DataFrame({"flat": base}, index=pd.Index(steps, name="year"), dtype=float)
    rates = [value for years, value in history["growth"].items() if years >= 3]
    start = None
    if rates and not _recent_cut(history):
        start = min(max(float(pd.Series(rates).median()), 0.0), MAX_START_GROWTH)
        level, path = base, []
        for step in steps:
            level *= 1 + start + (LONG_RUN_GROWTH - start) * (step - 1) / (PROJECTION_YEARS - 1)
            path.append(level)
        table["growth"] = path
        if payout_ratio is not None and pd.notna(payout_ratio) and payout_ratio > 0:
            table["payout"] = payout_ratio * table["growth"] / base
    return {"base": base, "start_growth": start, "recent_cut": _recent_cut(history), "table": table}


def _paid(series: pd.Series) -> pd.Series:
    """Cash outflow as a positive number."""
    return series.abs()


def payout_table(net_income: pd.Series, free_cash_flow: pd.Series, dividends_paid: pd.Series,
                 repurchases: pd.Series, stock_compensation: pd.Series) -> pd.DataFrame:
    """
    Per statement period: cash returned and payout ratios (fractions).

    A company that filed a cash flow statement without a dividend or buyback line paid none. Ratios to zero or
    negative earnings or cash flow are missing: they have no meaning.
    """
    table = pd.DataFrame({"net_income": net_income, "free_cash_flow": free_cash_flow})
    if table.empty:
        return table
    for name, series in (("dividends", dividends_paid), ("buybacks", repurchases)):
        table[name] = _paid(series).reindex(table.index).fillna(0.0) if not series.empty else 0.0
    table["stock_compensation"] = stock_compensation.reindex(table.index) if not stock_compensation.empty else None
    earnings, cash = table["net_income"], table["free_cash_flow"]
    table["payout_earnings"] = table["dividends"] / earnings.where(earnings > 0)
    table["payout_fcf"] = table["dividends"] / cash.where(cash > 0)
    table["total_payout_fcf"] = (table["dividends"] + table["buybacks"]) / cash.where(cash > 0)
    return table


def eps_effect(net_income: pd.Series, diluted_shares: pd.Series) -> Dict[str, Any]:
    """
    Split of EPS growth between the first and last period into profit growth and share-count change.

    ``(1 + eps_growth) = (1 + profit_growth) * (1 + share_effect)``. Empty when a period has a loss or the
    share count moved like in a split or merger.
    """
    both = pd.concat([net_income.rename("income"), diluted_shares.rename("shares")], axis=1).dropna()
    if len(both) < 2:
        return {}
    first, last = both.iloc[0], both.iloc[-1]
    if first["income"] <= 0 or last["income"] <= 0 or first["shares"] <= 0:
        return {}
    ratio = last["shares"] / first["shares"]
    if not SHARE_RATIO_LIMITS[0] <= ratio <= SHARE_RATIO_LIMITS[1]:
        return {}
    profit = last["income"] / first["income"]
    return {"from": both.index[0], "to": both.index[-1], "share_change": float(ratio - 1),
            "profit_growth": float(profit - 1), "share_effect": float(1 / ratio - 1),
            "eps_growth": float(profit / ratio - 1)}


def findings(history: Dict[str, Any], payout: pd.DataFrame, effect: Dict[str, Any],
             use_cash_flow: bool = True) -> List[Tuple[str, str]]:
    """Plain statements for the screen: ``(kind, text)`` with kind ``good``, ``watch`` or ``info``."""
    notes: List[Tuple[str, str]] = []
    if not payout.empty:
        last = payout.iloc[-1]
        if last["dividends"] > 0:
            if pd.isna(last["payout_earnings"]):
                notes.append(("watch", "The dividend was paid in a period with a loss."))
            elif last["payout_earnings"] > 1:
                notes.append(("watch", f"Dividends were {last['payout_earnings']:.0%} of net income."))
            if use_cash_flow and pd.notna(last["free_cash_flow"]):
                if last["free_cash_flow"] <= 0:
                    notes.append(("watch", "Free cash flow was negative: the dividend was paid from other sources."))
                elif last["payout_fcf"] > 1:
                    notes.append(("watch", f"Dividends were {last['payout_fcf']:.0%} of free cash flow."))
                elif last["payout_fcf"] <= 0.6:
                    notes.append(("good", f"Free cash flow covers the dividend {1 / last['payout_fcf']:.1f} times."))
    if history["raise_streak"] >= 10:
        notes.append(("good", f"The dividend rose {history['raise_streak']} years in a row."))
    if _recent_cut(history):
        notes.append(("watch", f"The dividend was cut or suspended in {history['last_cut']}."))
    spent = float(payout["buybacks"].sum()) if not payout.empty else 0.0
    if effect and spent > 0:
        if effect["share_change"] >= 0:
            notes.append(("watch", "Buybacks did not reduce the share count: new shares offset them."))
        elif effect["profit_growth"] <= 0 < effect["eps_growth"]:
            notes.append(("info", "EPS grew only because the share count fell; net income did not grow."))
    return notes
