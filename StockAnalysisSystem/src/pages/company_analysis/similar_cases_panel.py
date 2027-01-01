"""
Similar Situations tab of the Valuation section: who was in the same situation before and how it ended (SPEC F64).

Examples, not a forecast: the test on history found no power for the later return (``models/similar_cases.py``). Nothing here feeds
the fair value, the rating or the label.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import COLORS, VIZ_SETTINGS
from StockAnalysisSystem.src.models import similar_cases as sc
from StockAnalysisSystem.src.pages.company_analysis.charts import show_chart, style_figure
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import fmt_pct
from StockAnalysisSystem.src.pages.company_analysis.rating_panel import find_rating
from StockAnalysisSystem.src.universe.store import UniverseStore

KEY = "val_similar_"
NONE = "No data"
EXAMPLES = 10
LABEL = "Examples, not a forecast"
TESTED = (f"**{LABEL}.** We tested this on eight past years (June 2016 to June 2023). What became of similar cases did **not** tell how the share did over the "
          "next three years: the spread of the whole sector was the better guide in six of the eight years. Read the cases for ideas and questions. "
          "They are not part of our value, rating or label.")
SURVIVORS = "Only companies still listed today: those that failed or were bought are missing, so the cases look better than the past was."
OUTCOME_NAMES = {"return_3y": "Share, 3 years", "return_5y": "Share, 5 years", "revenue_3y": "Revenue, 3 years"}


def _signed(value: float) -> str:
    return fmt_pct(value, signed=True)


def _points(value: float) -> str:
    return f"{value * 100:+.1f} points"


#: Characteristic -> (name, what it says, text of a value)
def _features(sector: str) -> Dict[str, Tuple[str, Callable[[float], str]]]:
    financial = sector in sc.FINANCIAL_SECTORS
    return {
        "size": ("Size: larger than this share of the sector", lambda v: fmt_pct(v, 0)),
        "growth": ("Revenue growth a year, 3 years", _signed),
        "margin_gap": (f"{'Net' if financial else 'Operating'} margin against its usual", _points),
        "multiple_gap": (f"{'Price to book' if sector in sc.BOOK_SECTORS else 'Price to sales'} against its usual", lambda v: _signed(np.exp(v) - 1)),
        "debt": ("Equity / assets" if financial else "Debt / assets", fmt_pct),
    }


def situation_table(target: pd.Series, cases: pd.DataFrame, name: str) -> pd.DataFrame:
    """The company today next to the middle half of the similar cases."""
    rows = []
    for key, (label, text) in _features(target["sector"]).items():
        low, high = cases[key].quantile([0.25, 0.75])
        rows.append({"Characteristic": label, f"{name} today": NONE if pd.isna(target[key]) else text(target[key]),
                     "Middle half of the cases": NONE if pd.isna(low) else f"{text(low)} to {text(high)}"})
    return pd.DataFrame(rows)


def outcome_table(cases: pd.DataFrame) -> pd.DataFrame:
    """Quarters of every outcome, yearly and against the sector; an outcome known for fewer than 30 cases stays without figures."""
    rows = []
    for key, label in OUTCOME_NAMES.items():
        known = cases[key].dropna()
        row = {"Outcome": label, "Cases": len(known), "Weakest quarter below": NONE, "Middle case": NONE, "Strongest quarter above": NONE,
               "Ahead of the sector": NONE}
        if len(known) >= sc.MIN_CASES:
            low, middle, high = known.quantile(list(sc.QUARTERS))
            row.update({"Weakest quarter below": _signed(low), "Middle case": _signed(middle), "Strongest quarter above": _signed(high),
                        "Ahead of the sector": f"{(known > 0).sum()} of {len(known)}"})
        rows.append(row)
    return pd.DataFrame(rows)


def case_table(cases: pd.DataFrame, names: pd.Series) -> pd.DataFrame:
    """One line per case, the most similar first."""
    return pd.DataFrame({
        "Company": [str(names.get(s, s)) for s in cases["symbol"]], "Ticker": cases["symbol"].to_numpy(),
        "Situation of": [f"June {d.year}" for d in cases["as_of"]],
        **{label: [NONE if pd.isna(v) else _signed(v) for v in cases[key]] for key, label in OUTCOME_NAMES.items()}})


def outcome_figure(cases: pd.DataFrame, names: pd.Series) -> Optional[go.Figure]:
    """Every case as a dot, a row per outcome with at least 30 of them, and a line at the middle case."""
    fig, rows = go.Figure(), [k for k in OUTCOME_NAMES if cases[k].notna().sum() >= sc.MIN_CASES]
    if not rows:
        return None
    for place, key in enumerate(rows):
        known = cases[cases[key].notna()].sort_values(key)
        spread = (np.arange(len(known)) % 5 - 2) * 0.09  # neighbours on different heights, so that dots do not cover each other
        fig.add_trace(go.Scatter(
            x=known[key], y=place + spread, mode="markers", customdata=[f"{names.get(s, s)}, June {d.year}" for s, d in zip(known["symbol"], known["as_of"])],
            marker={"size": 10, "color": COLORS["info"], "line": {"width": 2, "color": VIZ_SETTINGS["background"]}},
            hovertemplate="%{customdata}<br>%{x:+.1%} a year<extra></extra>"))
        middle = float(known[key].median())
        fig.add_shape(type="line", x0=middle, x1=middle, y0=place - 0.32, y1=place + 0.32, line={"color": VIZ_SETTINGS["text_color"], "width": 2})
        fig.add_annotation(x=middle, y=place - 0.32, yshift=10, text=f"middle {_signed(middle)}", showarrow=False, font={"size": 12})
    style_figure(fig, height=110 * len(rows) + 90, showlegend=False, hovermode="closest")
    fig.add_vline(x=0, line={"color": "#8a8a8a", "width": 1, "dash": "dot"})
    fig.update_xaxes(tickformat="+.0%", title_text="A year, against the middle company of the sector", zeroline=False)
    fig.update_yaxes(tickvals=list(range(len(rows))), ticktext=[OUTCOME_NAMES[k] for k in rows], range=[len(rows) - 0.45, -0.55], showgrid=False, zeroline=False)
    return fig


def find(ticker: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, str]:
    """The company today (one row), its similar cases, names by symbol, and why there are no cases (empty when there are)."""
    nothing = pd.DataFrame()
    _, symbol, problem = find_rating(ticker)
    if symbol is None:
        return nothing, nothing, pd.Series(dtype=str), problem
    store = UniverseStore()
    snapshot, cases, day = store.load_snapshot(), sc.load_cases(), pd.Timestamp(store.snapshot_dates()[-1])
    if cases.empty:
        return nothing, nothing, pd.Series(dtype=str), ("The cases of past years are not on this computer. They are built by tools/validate_scores.py and then "
                                                        "tools/similar_cases_study.py.")
    target = sc.today(snapshot, cases, symbol, day)
    if target.empty:
        return nothing, nothing, snapshot["name"], f"{ticker} has no annual report in the company universe."
    missing = [name for key, (name, _) in _features(target["sector"].iloc[0]).items() if pd.isna(target[key].iloc[0])]
    if len(sc.FEATURES) - len(missing) < sc.MIN_KNOWN:
        return target, nothing, snapshot["name"], f"At least {sc.MIN_KNOWN} of {len(sc.FEATURES)} characteristics are needed. Missing: {'; '.join(missing)}."
    found = sc.similar(sc.known_cases(cases, target["sector"].iloc[0], day, "return_3y"), target)[0]
    return target, found, snapshot["name"], "" if len(found) else f"Few similar situations: fewer than {sc.MIN_CASES} close cases in the sector, so nothing is drawn."


def render_similar_cases(ticker: str) -> None:
    st.subheader("Similar situations")
    st.info(TESTED, icon=":material/info:")
    target, cases, names, problem = find(ticker)
    if problem:
        st.caption(f"{NONE}. {problem}")
        return
    company = target.iloc[0]
    st.markdown(f"The {len(cases)} closest cases among companies of the sector {company['sector']} on a 30 June, at least three years ago.")
    st.dataframe(situation_table(company, cases, ticker), hide_index=True, width="stretch", key=f"{KEY}situation")
    st.markdown("##### What became of them")
    st.caption("A year, against the middle company of the sector over the same time. Shares with dividends.")
    figure = outcome_figure(cases, names)
    if figure:
        show_chart(figure, key=f"{KEY}chart")
    st.dataframe(outcome_table(cases), hide_index=True, width="stretch", key=f"{KEY}outcomes")
    st.markdown(f"##### The {EXAMPLES} most similar")
    table = case_table(cases, names)
    st.dataframe(table.head(EXAMPLES), hide_index=True, width="stretch", key=f"{KEY}examples")
    with st.expander(f"All {len(cases)} cases"):
        st.dataframe(table, hide_index=True, width="stretch", key=f"{KEY}all")
    st.caption(" ".join(_notes(company)))


def _notes(company: pd.Series) -> List[str]:
    return [f"{company['symbol']} with the figures of {company['as_of']:%b %d, %Y}.",
            "Usual margin: median of the three fiscal years before. Usual price: median on the 30 June of up to five earlier years.",
            f"Cases differ by at most {sc.MAX_DISTANCE:.0%} of the places in the sector on average; cases of one company lie at least {sc.APART} years apart.",
            f"{OUTCOME_NAMES['return_5y']}: only cases that are five years old. Fewer than {sc.MIN_CASES} known outcomes: {NONE}.", SURVIVORS,
            "Annual reports from SEC by filing date, prices from Yahoo Finance. For research and education only, not investment advice."]
