"""Business > Industry Metrics: figures that matter in the sector, by year and against it, and typed-in ones (SPEC F67)."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import COLORS
from StockAnalysisSystem.src.industry import sector_metrics as sm
from StockAnalysisSystem.src.models.capital_allocation import AnnualFacts
from StockAnalysisSystem.src.pages.company_analysis.charts import show_chart, style_figure
from StockAnalysisSystem.src.pages.company_analysis.filing_panel import segments_if_loaded
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import render_section
from StockAnalysisSystem.src.pages.comparison import sector_guide
from StockAnalysisSystem.src.utils import filing_facts as ff
from StockAnalysisSystem.src.utils import report_facts
from StockAnalysisSystem.src.utils import sector_inputs as si
from StockAnalysisSystem.src.utils.financial_data import to_float

KEY = "ov_ind_"
NONE = "No data"
YEARS = 5


def largest_line(ticker: str) -> pd.Series:
    """Share of the largest product, else segment, by fiscal year; empty until the annual reports were read."""
    facts = segments_if_loaded(ticker)
    if facts:
        for axis in ("Product or service", "Segment"):
            table, company = ff.segment_history(facts["segments"], facts["previous_segments"], axis)
            found = {pd.Timestamp(end): line[1] for end in table.columns if (line := ff.largest_line(table[[end]], company))}
            if found:
                return pd.Series(found).sort_index()
    return pd.Series(dtype=float)


def company_table(ticker: str, scheme: str, market_cap: Optional[float]) -> pd.DataFrame:
    """Metrics by fiscal year, oldest first, with the dependence on one product once it is known."""
    table = sm.company_metrics(AnnualFacts(report_facts.get_facts(ticker)), scheme, market_cap)
    if table.empty or "largest_line" not in sm.by_key(scheme):
        return table
    known = largest_line(ticker)
    table["largest_line"] = [next((v for end, v in known.items() if abs((end - year).days) <= 15), None) for year in table.index]
    table["largest_line"] = table["largest_line"].astype(float)
    return table


def standing(metric: sm.Metric, value: Optional[float], sector: pd.DataFrame, ticker: str) -> str:
    """Where the company stands among the others of the sector, in words."""
    if value is None or pd.isna(value) or metric.key not in sector:
        return ""
    others = sector[metric.key].drop(index=ticker, errors="ignore").dropna()
    if len(others) < sm.MIN_COMPANIES:
        return ""
    below = float((others < value).mean())
    if metric.better is None:
        return f"Higher than {below:.0%} of {len(others)}"
    return f"Better than {below if metric.better else float((others > value).mean()):.0%} of {len(others)}"


def shown_table(scheme: str, table: pd.DataFrame, sector: pd.DataFrame, ticker: str) -> pd.DataFrame:
    spreads = sm.spreads(sector[[c for c in sector.columns if c in sm.by_key(scheme)]]) if len(sector) else {}
    years = table.index[-YEARS:]
    rows = []
    for metric in sm.METRICS[scheme]:
        values = table[metric.key] if metric.key in table else pd.Series(index=table.index, dtype=float)
        found = spreads.get(metric.key)
        rows.append({"Metric": metric.name, **{f"{end:%b %Y}": metric.text(values[end]) for end in years},
                     "Sector, middle company": metric.text(found.median) if found else "Differs by company" if metric.own else NONE,
                     "Against the sector": standing(metric, values.iloc[-1], sector, ticker)})
    return pd.DataFrame(rows).set_index("Metric")


def history_chart(values: pd.Series, metric: sm.Metric, median: Optional[float]) -> go.Figure:
    values = values.dropna()
    fig = go.Figure(go.Bar(x=[f"{end:%b %Y}" for end in values.index], y=values, marker_color=COLORS["info"], textposition="outside",
                           text=[metric.text(v) for v in values], hovertemplate="%{x}: %{text}<extra></extra>", cliponaxis=False))
    if median is not None:
        fig.add_hline(y=median, line={"color": COLORS["warning"], "width": 2, "dash": "dot"}, annotation_text=f"Sector today {metric.text(median)}",
                      annotation_position="top left")
    style_figure(fig, title=metric.name, height=360, yaxis_tickformat=".1~%" if metric.kind != sm.TIMES else ".3~g", showlegend=False)
    fig.update_xaxes(type="category")
    return fig


def render_sector_metrics(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> None:
    scheme = sm.scheme_of(company_info.get("sector"), company_info.get("industry"))
    st.subheader("Industry metrics")
    if scheme is None:
        st.info(f"{NONE}: the sector of this company is not known.")
        return
    render_section("Industry metrics", _render_filed, ticker, scheme, to_float(company_info.get("market_cap")))
    render_section("Typed in by hand", _render_typed, ticker, scheme)


def _render_filed(ticker: str, scheme: str, market_cap: Optional[float]) -> None:
    with st.spinner("Reading the annual reports and the sector..."):
        table = company_table(ticker, scheme, market_cap)
        sector, day, missing, _ = sector_guide.sector_data(scheme)
    if table.empty:
        st.info(f"{NONE}: SEC has no annual reports of this company with tagged figures.")
        return
    shown = shown_table(scheme, table, sector, ticker)
    st.table(shown)
    st.caption(f"Set of metrics: {scheme}. Fiscal years from annual reports filed with SEC; the market value is today's. "
               + (f"Sector: last fiscal year of up to {len(sector)} companies, prices of {day}, only companies still listed today. " if len(sector) else
                  "The sector needs the company universe: open Market Screener and download it once. ")
               + "For research and education only, not investment advice; fair value, rating and label do not use it.")
    sector_guide.render_download(scheme, missing, f"{KEY}load")
    _render_reasons(scheme, table)
    known = [m for m in sm.METRICS[scheme] if m.key in table and table[m.key].notna().sum() >= 2]
    if known:
        names = {m.key: m for m in known}
        picked = names[st.selectbox("Metric by year", list(names), format_func=lambda k: names[k].name, key=f"{KEY}metric_{scheme}")]
        found = sm.spread(sector[picked.key]) if picked.key in sector else None
        show_chart(history_chart(table[picked.key], picked, found.median if found else None), key=f"{KEY}chart")
        st.caption(f"{picked.why} Formula: {picked.formula}.")
    with st.expander("Formulas"):
        st.table(pd.DataFrame([{"Metric": m.name, "Formula": m.formula, "Why it matters": m.why} for m in sm.METRICS[scheme]]).set_index("Metric"))


def _render_reasons(scheme: str, table: pd.DataFrame) -> None:
    """Why figures of the newest year are missing, one line per reason."""
    reasons: Dict[str, List[str]] = {}
    for metric in sm.METRICS[scheme]:
        if metric.key not in table or pd.isna(table[metric.key].iloc[-1]):
            reasons.setdefault(sm.reason_missing(metric), []).append(metric.name)
    for reason, names in reasons.items():
        st.caption(f"{NONE} for {', '.join(names)} in the last year. {reason}")
    if priced := [m.name for m in sm.METRICS[scheme] if m.priced]:
        st.caption(f"{', '.join(priced)}: today only, prices of earlier years are not used here.")


# ---------------------------------------------------------------------------
# Typed in by hand
# ---------------------------------------------------------------------------
def _save(ticker: str, scheme: str) -> None:
    state = st.session_state
    try:
        row = si.add(ticker, scheme, state[f"{KEY}field_{scheme}"], state.get(f"{KEY}value"), state.get(f"{KEY}day") or date.today(),
                     state.get(f"{KEY}source", ""))
    except (ValueError, OSError) as exc:
        state[f"{KEY}said"] = f"Not saved. {exc}"
        return
    state[f"{KEY}said"] = f"Saved: {row['name']} {si.text(row)}."
    state[f"{KEY}value"], state[f"{KEY}source"] = None, ""


def _delete(entry_id: str) -> None:
    si.delete(entry_id)
    st.session_state[f"{KEY}said"] = "The figure was removed."


def _render_typed(ticker: str, scheme: str) -> None:
    st.markdown("**Typed in by hand**")
    st.caption("These figures matter here too, but no free source has them. You can copy them from a report; they stay on this computer, are "
               "marked as typed in and change no other figure.")
    newest = si.latest(ticker)
    st.table(pd.DataFrame([{"Metric": f.name, "Value": si.text(newest.get(f.key)), "Date": (newest.get(f.key) or {}).get("date", ""),
                            "Source": f"{newest[f.key]['source']} ({si.MARK})" if f.key in newest else "Not typed in yet"}
                           for f in si.FIELDS[scheme]]).set_index("Metric"))
    names = {f.key: f"{f.name}, {f.unit}" for f in si.FIELDS[scheme]}
    with st.expander("Add a figure", icon=":material/edit:"):
        first, second, third = st.columns([2, 1, 1])
        first.selectbox("Figure", list(names), format_func=names.get, key=f"{KEY}field_{scheme}")
        second.number_input("Value", value=None, key=f"{KEY}value", format="%.4g")
        third.date_input("Date of the figure", key=f"{KEY}day", max_value=date.today())
        st.text_input("Source", key=f"{KEY}source", max_chars=si.MAX_TEXT, placeholder="For example: 10-K for 2025, page 47")
        st.button("Save the figure", key=f"{KEY}save", icon=":material/save:", on_click=_save, args=(ticker, scheme))
    if said := st.session_state.pop(f"{KEY}said", ""):
        st.caption(said)
    rows = si.entries(ticker)
    if rows:
        with st.expander(f"All typed-in figures: {len(rows)}"):
            for row in rows:
                left, right = st.columns([5, 1], vertical_alignment="center")
                left.text(f"{row['date']}  {row['name']}: {si.text(row)}. Source: {row['source']}")
                right.button("Remove", key=f"{KEY}remove_{row['id']}", on_click=_delete, args=(row["id"],))
