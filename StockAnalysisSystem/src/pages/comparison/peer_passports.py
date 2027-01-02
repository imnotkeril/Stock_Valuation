"""
Passports side by side: up to six companies in columns, the best and the worst of a row marked (SPEC F69).

Every figure comes out of ``passport.collect``, so it equals the one on the page of the company. Marks compare the shown
companies with each other only; they say nothing about the market.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import VIZ_SETTINGS
from StockAnalysisSystem.src.industry import sector_metrics as sm
from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.models import returns_on_capital as roc
from StockAnalysisSystem.src.models.trailing import load_figures
from StockAnalysisSystem.src.pages.company_analysis import passport
from StockAnalysisSystem.src.pages.company_analysis.charts import show_chart, style_figure
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import fmt_pct, fmt_price, fmt_ratio
from StockAnalysisSystem.src.pages.company_analysis.rating_panel import find_rating
from StockAnalysisSystem.src.pages.company_analysis.sector_metrics_panel import company_table
from StockAnalysisSystem.src.pages.comparison import sector_guide
from StockAnalysisSystem.src.scoring.scorecard import BLOCK_LABELS
from StockAnalysisSystem.src.scoring.similar import closest_companies
from StockAnalysisSystem.src.scoring.styles import STYLES
from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.src.utils.data_loader import DataLoader
from StockAnalysisSystem.src.utils.financial_data import build_financial_data, to_float

logger = logging.getLogger(__name__)

KEY = "peer_pass_"
MAX_COMPANIES = 6
#: Highest over lowest point from which the history gets a scale of equal percentages
WIDE_SCALE = 5
NONE = "No data"
#: Seconds for which collected passports are kept in the session
KEEP = 900
BEST, WORST = "background-color: rgba(47, 111, 181, 0.45)", "background-color: rgba(168, 72, 92, 0.45)"
LINES = ("#4c9be8", "#f2a541", "#5fc9a0", "#d96c8a", "#b39ddb", "#c9c9c9")
#: All tables get the same columns, so that a company stays in its place down the page
CSS = f"""<style>
.st-key-{KEY}tables table {{table-layout: fixed; width: 100%}}
.st-key-{KEY}tables th:first-child {{width: 15rem; text-align: left}}
.st-key-{KEY}tables td, .st-key-{KEY}tables th {{white-space: normal; overflow-wrap: break-word; vertical-align: top}}
</style>"""


@dataclass
class Row:
    """A line of the comparison: the texts, and the figures when a higher (True) or a lower (False) one is better."""

    name: str
    texts: List[str]
    figures: Optional[List[Optional[float]]] = None
    higher: bool = True


def best_and_worst(row: Row) -> Tuple[List[int], List[int]]:
    """Places of the best and of the worst company; none with fewer than two figures or when all are equal."""
    known = [f for f in row.figures or [] if f is not None and not pd.isna(f)]
    if len(known) < 2 or max(known) == min(known):
        return [], []
    best, worst = (max(known), min(known)) if row.higher else (min(known), max(known))
    return [i for i, f in enumerate(row.figures) if f == best], [i for i, f in enumerate(row.figures) if f == worst]


def styled(rows: Sequence[Row], companies: Sequence[str]) -> Any:
    """The rows as a table with the marks as colours."""
    table = pd.DataFrame([row.texts for row in rows], index=[row.name for row in rows], columns=list(companies))
    marks = pd.DataFrame("", index=table.index, columns=table.columns)
    for i, row in enumerate(rows):
        best, worst = best_and_worst(row)
        for places, mark in ((best, BEST), (worst, WORST)):
            for place in places:
                marks.iloc[i, place] = mark
    return table.style.apply(lambda _: marks, axis=None)


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------
def _row(blocks: Sequence[Dict[str, Any]], name: str, get: Callable[[Dict[str, Any]], Any], show: Callable[[Any], str],
         higher: Optional[bool] = None) -> Row:
    """``get`` takes the blocks of one company; a value that is missing is written as such."""
    values = [get(b) for b in blocks]
    known = [v is not None and not (isinstance(v, float) and pd.isna(v)) for v in values]
    return Row(name, [show(v) if k else NONE for v, k in zip(values, known)],
               None if higher is None else [float(v) if k else None for v, k in zip(values, known)], bool(higher))


def _gap(value: Optional[float], price: Optional[float]) -> Optional[float]:
    return value / price - 1 if value is not None and price else None


def _signed(value: float) -> str:
    return fmt_pct(value, signed=True)


def _count(value: float) -> str:
    return f"{value:.0f}"


def value_rows(blocks: Sequence[Dict[str, Any]]) -> List[Row]:
    def value(b: Dict[str, Any]) -> Dict[str, Any]:
        return b["value"].data

    return [
        _row(blocks, "Price", lambda b: value(b)["price"], fmt_price),
        _row(blocks, "Our value", lambda b: value(b)["fair"], fmt_price),
        _row(blocks, "Our value against the price", lambda b: _gap(value(b)["fair"], value(b)["price"]), _signed, True),
        _row(blocks, "Label", lambda b: value(b)["label"], str),
        _row(blocks, "Confidence", lambda b: value(b)["confidence"], str),
        _row(blocks, "Methods, lowest to highest", lambda b: value(b) if value(b)["low"] is not None else None,
             lambda v: f"{fmt_price(v['low'])} to {fmt_price(v['high'])}"),
    ]


_NEEDS = {"growth": "growth of {}", "ffo": "P/FFO of {}"}


def needs_rows(blocks: Sequence[Dict[str, Any]]) -> List[Row]:
    """What the prices need. Growth is compared with growth only: a bank needs a return, a property owner a multiple."""
    def needs(b: Dict[str, Any]) -> Dict[str, Any]:
        return b["needs"].data

    def text(name: str) -> Row:
        texts = []
        for b in blocks:
            data = needs(b)
            value = data.get(name)
            shown = None if value is None else fmt_ratio(value, 1) if data["kind"] == "ffo" else fmt_pct(value)
            texts.append("Out of range" if data.get("problem") and name == "needed" else NONE if shown is None
                         else _NEEDS.get(data["kind"], "return of {}").format(shown))
        same = len({needs(b).get("kind") for b in blocks if needs(b)}) == 1
        figures = [None if needs(b).get("problem") else needs(b).get(name) for b in blocks]
        return Row("The price needs" if name == "needed" else "Our model assumes", texts, figures if same and name == "needed" else None, False)

    return [
        text("needed"), text("ours"),
        _row(blocks, "Revenue growth in the past", lambda b: needs(b).get("past"), lambda p: f"{fmt_pct(p['growth'])} a year over {p['years']} years"),
        _row(blocks, "Companies of this size that grew as the price needs", lambda b: (needs(b).get("share") or {}).get("share"), passport.share_text, True),
    ]


def rating_rows(blocks: Sequence[Dict[str, Any]]) -> List[Row]:
    def score(name: str) -> Callable[[Dict[str, Any]], Optional[float]]:
        return lambda b: b["rating"].data.get(name)

    return [_row(blocks, "Rating, of 100", score("rating"), _count, True), _row(blocks, "Inside its sector", score("sector_rating"), _count, True),
            *(_row(blocks, label, score(name), _count, True) for name, label in BLOCK_LABELS.items())]


def flag_rows(blocks: Sequence[Dict[str, Any]]) -> List[Row]:
    def flags(b: Dict[str, Any]) -> Dict[str, Any]:
        return b["flags"].data

    def answered(b: Dict[str, Any]) -> bool:
        return bool(flags(b)[rf.SERIOUS] + flags(b)[rf.WATCH] + flags(b)[rf.CLEAR])

    depth = {flags(b)["full"] for b in blocks}
    return [
        _row(blocks, "Serious flags", lambda b: flags(b)[rf.SERIOUS] if answered(b) else None, _count, False if len(depth) == 1 else None),
        _row(blocks, "Which", lambda b: (", ".join(flags(b)["names"]) or "None") if answered(b) else None, str),
        _row(blocks, "To watch", lambda b: flags(b)[rf.WATCH] if answered(b) else None, _count, False if len(depth) == 1 else None),
        _row(blocks, "Checks without data", lambda b: flags(b)[rf.NO_DATA], _count),
        _row(blocks, "Read", lambda b: flags(b)["full"], lambda full: "Statements and SEC documents" if full else "Annual statements"),
    ]


def style_rows(blocks: Sequence[Dict[str, Any]]) -> List[Row]:
    rows = []
    for name in STYLES:
        found = [b["styles"].data.get(name) for b in blocks]
        usable = [f if f and f["enough"] else None for f in found]
        rows.append(Row(name, [NONE if f is None else f"{f['passed']} of {f['checks']}{', fits' if f['fits'] else ''}" for f in usable],
                        [None if f is None else f["passed"] / f["checks"] for f in usable], True))
    return rows


def opinion_rows(blocks: Sequence[Dict[str, Any]]) -> List[Row]:
    def brokers(b: Dict[str, Any]) -> Dict[str, Any]:
        return b["opinions"].data if b["opinions"].data["count"] else {}

    def spread(b: Dict[str, Any]) -> Optional[float]:
        data = brokers(b)
        return (data["high"] - data["low"]) / data["median"] if data and data["median"] else None

    return [
        _row(blocks, "Middle broker target", lambda b: brokers(b).get("median"), fmt_price),
        _row(blocks, "Against the price", lambda b: _gap(brokers(b).get("median"), b["value"].data["price"]), _signed, True),
        _row(blocks, "Targets, lowest to highest", lambda b: brokers(b) or None, lambda d: f"{fmt_price(d['low'])} to {fmt_price(d['high'])}, {d['count']} firms"),
        _row(blocks, "Spread of the targets", spread, fmt_pct),
        _row(blocks, "Known investors with shares", lambda b: b["opinions"].data["investors"], lambda d: f"{d['owners']} of {d['read']}"),
    ]


def report_rows(blocks: Sequence[Dict[str, Any]]) -> List[Row]:
    def last(name: str) -> Callable[[Dict[str, Any]], Any]:
        return lambda b: (b["report"].data.get("last") or {}).get(name)

    return [
        _row(blocks, "Last report", last("date"), lambda d: f"{d:%b %d, %Y}"),
        _row(blocks, "Earnings against what was expected", last("surprise"), lambda v: f"{v:+.1f}%", True),
        _row(blocks, "Price the day after", last("move"), _signed, True),
        _row(blocks, "Next report, estimate", lambda b: b["report"].data.get("next"), lambda d: f"{d:%b %d, %Y}"),
    ]


GROUPS: Tuple[Tuple[str, Callable[[Sequence[Dict[str, Any]]], List[Row]]], ...] = (
    ("Value", value_rows), ("What the price needs", needs_rows), ("Rating, 100 is the best", rating_rows), ("Red flags", flag_rows),
    ("Investment styles", style_rows), ("Who thinks what", opinion_rows), ("Reports", report_rows))


def sector_rows(bundles: Dict[str, Dict[str, Any]]) -> Tuple[Optional[str], List[Row]]:
    """Metrics of the sector for the last fiscal year, when all companies belong to the same set of metrics."""
    schemes = {sm.scheme_of(b["info"].get("sector"), b["info"].get("industry")) for b in bundles.values()}
    scheme = schemes.pop() if len(schemes) == 1 else None
    if scheme is None:
        return None, []
    tables = [company_table(ticker, scheme, to_float(b["info"].get("market_cap"))) for ticker, b in bundles.items()]
    sector = sector_guide.sector_data(scheme)[0]
    spreads = sm.spreads(sector[[c for c in sector.columns if c in sm.by_key(scheme)]]) if len(sector) else {}
    rows = []
    for metric in sm.METRICS[scheme]:
        last = [to_float(t[metric.key].iloc[-1]) if len(t) and metric.key in t else None for t in tables]
        middle = spreads.get(metric.key)
        rows.append(Row(metric.name, [*(metric.text(v) for v in last), metric.text(middle.median) if middle else NONE],
                        None if metric.better is None else [*last, None], bool(metric.better)))
    return scheme, rows


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
REVENUE, MARGIN, RETURN = "Revenue", "Margin after tax", "Return on capital"
_COLUMNS = {REVENUE: "revenue", MARGIN: "margin", RETURN: "return"}


def fiscal_year(end: pd.Timestamp) -> int:
    """Calendar year that holds the middle of a fiscal year, so that a January end belongs to the year before."""
    return (end - pd.Timedelta(days=180)).year


def histories(bundles: Dict[str, Dict[str, Any]]) -> Dict[str, pd.DataFrame]:
    """Revenue, margin and return on capital of every company by fiscal year, ten years at most."""
    found = {}
    for ticker, b in bundles.items():
        table = roc.returns_by_year(load_figures(ticker, b["financial_data"], b["info"]), 10)
        table.index = [fiscal_year(end) for end in table.index]
        found[ticker] = table[~table.index.duplicated(keep="last")]
    return found


def indexed(tables: Dict[str, pd.DataFrame], name: str) -> Tuple[pd.DataFrame, Optional[int], List[str]]:
    """
    Every company at 100 in the first year that all of them have. Also that year and the companies left out because they
    have no figure, or start at or below zero, where an index means nothing.
    """
    table = pd.DataFrame({ticker: t[_COLUMNS[name]] for ticker, t in tables.items()}).sort_index()
    usable = table.dropna(axis=1, how="all")
    while len(usable.columns):
        common = usable.dropna()
        if common.empty:
            shortest = usable.notna().sum().idxmin()
            usable = usable.drop(columns=shortest)
            continue
        start = common.index[0]
        bad = [c for c in usable if usable.at[start, c] <= 0]
        if not bad:
            return usable.loc[start:] / usable.loc[start] * 100, start, [c for c in table if c not in usable]
        usable = usable.drop(columns=bad)
    return pd.DataFrame(), None, list(table)


def stretched(table: pd.DataFrame) -> bool:
    """Whether the lines are too far apart for an even scale."""
    figures = table.to_numpy(dtype=float)
    return bool(np.nanmin(figures) > 0 and np.nanmax(figures) / np.nanmin(figures) > WIDE_SCALE) if table.notna().any().any() else False


def history_figure(table: pd.DataFrame, companies: Sequence[str], percent: bool) -> go.Figure:
    """One line per company; a company keeps its colour in every chart."""
    fig = go.Figure()
    for company, colour in zip(companies, LINES):
        if company in table:
            values = table[company]
            shape = "%{y:.1%}" if percent else "%{y:.0f}"
            fig.add_trace(go.Scatter(x=table.index, y=values, name=company, mode="lines+markers", line={"color": colour, "width": 2.5},
                                     hovertemplate=f"{company}: {shape}<extra></extra>"))
    style_figure(fig, height=400, hovermode="x unified", yaxis_tickformat=".0%" if percent else None)
    if not percent:
        if stretched(table):  # one fast company would press the others against the floor
            fig.update_yaxes(type="log", nticks=8)
        fig.add_hline(y=100, line={"color": VIZ_SETTINGS["text_color"], "width": 1, "dash": "dot"})
    fig.update_xaxes(dtick=1)
    return fig


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_bundle(ticker: str) -> Optional[Dict[str, Any]]:
    """What the page of the company works with: annual statements and a year of prices."""
    loader, today = DataLoader(), date.today()
    info = loader.get_company_info(ticker)
    if not info:
        return None
    prices = loader.get_historical_prices(ticker, str(today - timedelta(days=365)), str(today))
    statements = {name: loader.get_financial_statements(ticker, kind, "annual") for name, kind in
                  (("income_statement", "income"), ("balance_sheet", "balance"), ("cash_flow", "cash"))}
    return {"info": info, "prices": prices, "financial_data": build_financial_data(company_info=info, price_data=prices, **statements)}


def collect(tickers: Sequence[str]) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """Passports of the companies, kept in the session for a while, and the companies that could not be read."""
    kept = st.session_state.setdefault(f"{KEY}kept", {})
    found, failed = {}, []
    due = [t for t in tickers if t not in kept or time.time() - kept[t]["at"] > KEEP]
    bar = st.progress(0.0) if due else None
    for ticker in tickers:
        if ticker in due:
            bar.progress(due.index(ticker) / len(due), text=f"Passport of {ticker}, {due.index(ticker) + 1} of {len(due)}")
            try:
                bundle = load_bundle(ticker)
                if bundle:
                    bundle["blocks"] = passport.collect(ticker, bundle["financial_data"], bundle["info"], bundle["prices"])
                    kept[ticker] = {**bundle, "at": time.time()}
            except Exception:
                logger.exception("Passport of %s failed", ticker)
                kept.pop(ticker, None)
                bundle = None
            if not bundle:
                failed.append(ticker)
                continue
        found[ticker] = kept[ticker]
    if bar:
        bar.empty()
    return found, failed


def similar_by_figures(ticker: str, count: int = 5) -> List[Tuple[str, str]]:
    """Symbol and name of the companies of the sector with the closest figures; empty without the universe."""
    path = UniverseStore().path
    return _similar(str(path), path.stat().st_mtime, ticker, count) if path.exists() else []


@st.cache_data(show_spinner=False, max_entries=20)
def _similar(path: str, modified: float, ticker: str, count: int) -> List[Tuple[str, str]]:
    """``modified`` invalidates the cache after an update of the universe."""
    cards, symbol, _ = find_rating(ticker)
    if symbol is None:
        return []
    large = cards[(pd.to_numeric(cards["cap_rank"]) <= 1000) | (cards.index == symbol)]
    return [(s, str(large.at[s, "name"])) for s in closest_companies(large, symbol, count).index]


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
@st.fragment
def render_passports(tickers: Sequence[str]) -> None:
    """The comparison of the chosen companies. Its boxes run this part of the page only."""
    st.html(CSS)
    chosen = list(dict.fromkeys(tickers))
    if len(chosen) > MAX_COMPANIES:
        st.caption(f"The first {MAX_COMPANIES} of {len(chosen)} companies are shown.")
    found, failed = collect(chosen[:MAX_COMPANIES])
    if failed:
        st.caption(f"{NONE} for {', '.join(failed)}: the company could not be read.")
    if not found:
        st.info("None of these companies could be read.")
        return
    blocks, companies = [b["blocks"] for b in found.values()], list(found)
    st.markdown(f"<span style='{BEST};padding:0 0.5rem'>best</span> and <span style='{WORST};padding:0 0.5rem'>worst</span> of the shown "
                "companies. Rows where neither end is better have no colours.", unsafe_allow_html=True)
    with st.container(key=f"{KEY}tables"):
        st.table(styled([Row("Name", [str(b["info"].get("name") or t) for t, b in found.items()]),
                         Row("Industry", [str(b["info"].get("industry") or NONE) for b in found.values()])], companies))
        for title, rows in GROUPS:
            st.markdown(f"##### {title}")
            st.table(styled(rows(blocks), companies))
        _render_sector(found)
    _render_history(found)
    st.caption("Every figure equals the one on the page of the company. Styles and the past of the rating are rules of thumb, opinions do not "
               "feed our value. For research and education only, not investment advice.")


def _render_sector(found: Dict[str, Dict[str, Any]]) -> None:
    st.markdown("##### Metrics of the sector")
    scheme, rows = sector_rows(found)
    if scheme is None:
        st.caption("The companies belong to different sectors, whose metrics can not be compared. Each company has its own on Business, Industry Metrics.")
        return
    st.table(styled(rows, [*found, "Sector, middle company"]))
    st.caption(f"{scheme}: last fiscal year from the annual reports. Middle company of the sector: only companies still listed today.")


def _render_history(found: Dict[str, Dict[str, Any]]) -> None:
    st.markdown("##### History")
    left, right = st.columns([3, 2], vertical_alignment="center")
    name = left.segmented_control("Figure", list(_COLUMNS), default=REVENUE, key=f"{KEY}figure", label_visibility="collapsed") or REVENUE
    percent = name != REVENUE and right.toggle("In percent instead of from 100", key=f"{KEY}percent")
    tables = histories(found)
    if percent:
        table = pd.DataFrame({t: h[_COLUMNS[name]] for t, h in tables.items()}).sort_index()
        start, left_out = None, [t for t in table if table[t].isna().all()]
    else:
        table, start, left_out = indexed(tables, name)
    if table.empty or table.isna().all().all():
        st.info(f"{NONE}: these companies have no year in common with this figure above zero.")
        return
    show_chart(history_figure(table, list(found), percent), key=f"{KEY}history")
    notes = [f"{start} = 100, the first year that all shown companies have." if start else "Each fiscal year in percent."]
    if start and stretched(table):
        notes.append("Equal steps up the scale are equal growth in percent.")
    if left_out:
        notes.append(f"Left out: {', '.join(left_out)}. They have no figure for these years{'' if percent else ', or start at or below zero, where an index means nothing'}.")
    lenders = [t for t, b in found.items() if roc.is_lender(rf.company_kinds(b["info"].get("sector"), b["info"].get("industry")))]
    if name == RETURN:
        notes.append("ROIC; for banks, insurers and other financial companies the return on tangible equity." if lenders else "ROIC: operating profit after tax / average invested capital.")
    if name == MARGIN:
        notes.append("Operating profit after tax / revenue; financial companies: profit for common shares / revenue." if lenders else "Operating profit after tax / revenue.")
    st.caption(" ".join(notes) + " A fiscal year that ends before 30 June counts to the year before.")
