"""Scenarios tab of the Valuation section: bear, base and bull case of our own cash flow model (SPEC F63)."""

from __future__ import annotations

import logging
from datetime import date
from typing import Any, Dict, List, Mapping, Optional, Sequence

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import COLORS, VIZ_SETTINGS
from StockAnalysisSystem.src.models import scenarios as sc
from StockAnalysisSystem.src.pages.company_analysis.charts import NEGATIVE, POSITIVE, show_chart, style_figure
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import (
    fmt_pct,
    fmt_price,
    get_statement,
    is_quarterly,
    plain_text,
)
from StockAnalysisSystem.src.pages.company_analysis.returns_panel import company_figures
from StockAnalysisSystem.src.pages.company_analysis.sector_valuation import _fingerprint, base_model, base_valuation
from StockAnalysisSystem.src.utils import journal, rates
from StockAnalysisSystem.src.utils.data_loader import DataLoader
from StockAnalysisSystem.src.valuation import capital

logger = logging.getLogger(__name__)

KEY = "val_scen_"
CASE_COLORS = {sc.BEAR: NEGATIVE, sc.BASE: COLORS["info"], sc.BULL: POSITIVE}
WIDTHS = [2.6, 1.1, 1.1, 1.1, 2]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def rates_of_past_years(financial_data: Mapping[str, Any], base: Mapping[str, Any], key: str, used: float,
                        yields: pd.Series, today: Optional[date] = None) -> List[float]:
    """
    Cost of capital of today's company at the ten-year Treasury yield of the last ten year ends. The history of its own
    beta and debt is not in it. ``used`` is the rate of the model: only the change of the yield is added to it.
    """
    now = (base.get("assumptions") or {}).get("risk_free_rate")
    if now is None or yields.empty:
        return []

    def cost(rate: float) -> float:
        return float(capital.cost_of_capital_for(dict(financial_data), used, rf=rates.RiskFreeRate(rate, "past"))[key])

    year, out = (today or date.today()).year, []
    for end in (pd.Timestamp(y, 12, 31) for y in range(year - sc.YEARS, year)):
        known = yields.loc[end - pd.Timedelta(days=10):end].dropna()
        if len(known):
            out.append(used + cost(float(known.iloc[-1])) - cost(float(now)))
    return out


def _treasury() -> pd.Series:
    """Yields of the last ten years; empty when they can not be loaded, then the rate has no past."""
    year = date.today().year
    try:
        frame = DataLoader().get_macro_indicators(["TREASURY_10Y"], f"{year - sc.YEARS - 1}-12-01", f"{year - 1}-12-31")["TREASURY_10Y"]
    except Exception as exc:  # noqa: BLE001 - one failing source must not break the page
        logger.warning("Treasury yields not loaded: %s", exc)
        return pd.Series(dtype=float)
    return frame.iloc[:, 0].dropna() / 100 if not frame.empty else pd.Series(dtype=float)


def company_scenarios(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> sc.Scenarios:
    """Cases of the company; the past years are read once per set of figures."""
    factory, model, sector, subsector = base_model(ticker, financial_data, company_info)
    base = base_valuation(ticker, financial_data, company_info)
    signature, memo = (ticker, subsector, _fingerprint(financial_data)), st.session_state.get(f"{KEY}memo") or {}
    if memo.get("signature") != signature:
        memo = {"signature": signature, "years": sc.own_years(company_figures(ticker, financial_data, company_info)), "yields": _treasury()}
        st.session_state[f"{KEY}memo"] = memo

    def build(past: Optional[Sequence[float]]) -> sc.Scenarios:
        return sc.build(factory, model, ticker, sector, subsector, financial_data, base, memo["years"], past)

    found = build(None)
    row = next((a for a in found.assumptions if a.key in ("discount_rate", "cost_of_equity")), None)
    if row is None:
        return found
    return build(rates_of_past_years(financial_data, base, "wacc" if row.key == "discount_rate" else "cost_of_equity", row.base, memo["yields"]))


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def _reset() -> None:
    for key in [k for k in st.session_state if isinstance(k, str) and k.startswith((f"{KEY}in_", f"{KEY}chance_"))]:
        del st.session_state[key]


def past_text(past: Optional[sc.Past]) -> str:
    if past is None:
        return ":gray[No data]"
    return f"{fmt_pct(past.low)} / {fmt_pct(past.middle)} / {fmt_pct(past.high)} :gray[({past.years} years)]"


def _render_inputs(found: sc.Scenarios) -> Dict[str, sc.Case]:
    """The table of assumptions; a number outside the company's own years is marked."""
    cases: Dict[str, sc.Case] = {case: {} for case in sc.CASES}
    head = st.columns(WIDTHS, vertical_alignment="bottom")
    for column, text in zip(head, ("Assumption", *sc.CASES, "Own past: least / middle / most")):
        column.markdown(f"**{text}**")
    for row in found.assumptions:
        columns = st.columns(WIDTHS, vertical_alignment="top")
        columns[0].markdown(row.name + (f"  \n:gray[:small[{row.note}]]" if row.note else ""))
        for column, case in zip(columns[1:4], sc.CASES):
            start = row.start(case)
            shown = column.number_input(f"{row.name}, {case}, %", value=round(start * 100, 2), step=0.5, format="%.2f",
                                        key=f"{KEY}in_{case}_{row.key}", label_visibility="collapsed")
            # the field shows two decimals; an untouched one keeps the exact number of the model
            value = start if shown is None or abs(shown - round(start * 100, 2)) < 1e-9 else shown / 100
            cases[case][row.key] = value
            if row.outside(value):
                column.markdown(":orange-badge[:material/warning: never in its past]")
        columns[4].markdown(past_text(row.past))
    return cases


def _render_chances() -> List[Optional[float]]:
    with st.expander("Your own probabilities (optional)"):
        st.caption("Empty on purpose: nobody knows them, and we do not make them up. Fill in all three to see the weighted value.")
        columns = st.columns(3)
        return [column.number_input(f"{case}, %", min_value=0.0, max_value=100.0, value=None, step=5.0, format="%.0f", key=f"{KEY}chance_{case}")
                for column, case in zip(columns, sc.CASES)]


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
def ruler(values: Sequence[Optional[float]], price: Optional[float], fair: Optional[float]) -> go.Figure:
    """Three values, our fair value and the price on one scale."""
    fig, row, ours = go.Figure(), "Scenarios", "Our fair value"
    rows = [ours, row] if fair else [row]
    known = [v for v in values if v is not None]
    fig.add_trace(go.Scatter(x=[min(known), max(known)], y=[row, row], mode="lines", line={"color": COLORS["info"], "width": 12}, opacity=0.25,
                             hoverinfo="skip"))
    places = {sc.BEAR: "top center", sc.BASE: "bottom center", sc.BULL: "top center"}
    for case, value in zip(sc.CASES, values):
        if value is not None:
            fig.add_trace(go.Scatter(x=[value], y=[row], mode="markers+text", text=[f"{case} {fmt_price(value)}"], textposition=places[case],
                                     marker={"color": CASE_COLORS[case], "size": 14, "symbol": "diamond"}, cliponaxis=False, name=case,
                                     hovertemplate=f"{case}: %{{x:$,.2f}}<extra></extra>"))
    if fair:
        fig.add_trace(go.Scatter(x=[fair], y=[ours], mode="markers+text", text=[fmt_price(fair)], textposition="middle right", cliponaxis=False,
                                 marker={"color": COLORS["primary"], "size": 12}, hovertemplate=f"{ours}: %{{x:$,.2f}}<extra></extra>"))
    style_figure(fig, height=110 + 60 * len(rows), showlegend=False, hovermode="closest")
    if price:
        fig.add_vline(x=price, line_dash="dash", line_color=VIZ_SETTINGS["text_color"], annotation_text=f"Price {fmt_price(price)}",
                      annotation_position="top")
    fig.update_xaxes(tickprefix="$", rangemode="tozero", nticks=8)
    fig.update_yaxes(showgrid=False, automargin=True, categoryorder="array", categoryarray=rows, range=[-0.5, len(rows) - 0.3])
    fig.update_layout(margin={"l": 20, "r": 40, "t": 30, "b": 40})
    return fig


def content_of(found: sc.Scenarios, cases: Mapping[str, sc.Case], values: Sequence[Optional[float]], chances: Sequence[Optional[float]]
               ) -> Dict[str, Any]:
    """What is saved to the journal."""
    return {"method": found.method, "values": list(values), "chances": list(chances) if sc.weighted(values, chances) is not None else None,
            "rows": [{"name": a.name, "values": [cases[case][a.key] for case in sc.CASES],
                      "past": [a.past.low, a.past.middle, a.past.high] if a.past else None} for a in found.assumptions]}


def _save(ticker: str, price: Optional[float], fair: Optional[float], content: Mapping[str, Any]) -> None:
    try:
        journal.save_scenarios(ticker, price, fair, content)
    except Exception as exc:  # noqa: BLE001 - a full disk or a damaged file must not break the page
        logger.warning("Scenarios not saved: %s", exc)
        st.session_state[f"{KEY}said"] = f"The scenarios could not be saved: {exc}"
    else:
        st.session_state[f"{KEY}said"] = "Saved to the journal. The reports of this company now have a section with the last saved scenarios."


def _render_results(found: sc.Scenarios, values: Sequence[Optional[float]], chances: Sequence[Optional[float]]) -> None:
    columns = st.columns(3)
    for column, case, value in zip(columns, sc.CASES, values):
        gap = f"{value / found.price - 1:+.0%} to the price" if value is not None and found.price else None
        column.metric(f"{case}, per share", "No data" if value is None else fmt_price(value), gap)
    if None in values:
        st.caption("No data: the model gives no value when the growth after the forecast reaches the cost of capital.")
    if any(value == 0 for value in values):
        st.caption("$0.00 means that the cash flows of this case do not cover the debt or stay negative.")
    if any(value is not None for value in values):
        show_chart(ruler(values, found.price, found.fair_value), key=f"{KEY}ruler")
    if (total := sc.weighted(values, chances)) is not None:
        st.markdown(f"Weighted by **your** probabilities: **{plain_text(fmt_price(total))}** per share.")
    elif any(c is not None for c in chances):
        st.caption("The three probabilities must make 100 %.")


def render_scenarios(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> None:
    """Three cases side by side. The official fair value does not change."""
    st.subheader("Bear, base and bull")
    if is_quarterly(list(get_statement(financial_data, "income_statement").columns)):
        st.info("Choose annual financial statements in the sidebar: this page needs full years.")
        return
    found = company_scenarios(ticker, financial_data, company_info)
    if found.problem:
        st.info(plain_text(f"No scenarios: {found.problem}"))
        return
    st.markdown(f"Base is our model as it is (method: {plain_text(found.method)}). Bear and Bull start from the lower and upper quarter of the "
                "company's own last ten fiscal years. Change any number: the value follows at once, **our fair value does not change**.")
    cases = _render_inputs(found)
    st.button("Back to the starting numbers", key=f"{KEY}reset", on_click=_reset, icon=":material/restart_alt:")
    values = [found.value(cases[case]) for case in sc.CASES]
    chances = _render_chances()
    _render_results(found, values, chances)
    st.button("Save to the journal and the report", key=f"{KEY}save", icon=":material/save:", on_click=_save,
              args=(ticker, found.price, found.fair_value, content_of(found, cases, values, chances)))
    if said := st.session_state.pop(f"{KEY}said", None):
        st.info(plain_text(said))
    st.caption("This is the cash flow method alone; our fair value mixes several methods, so Base and the fair value can differ. Where the "
               "quarter of the past would make Bear better or Bull worse than Base, the number of Base stays. With fewer than five years on "
               "record all cases start from Base. The quarters are a rule of thumb, not tested on history. Not scored; for research and "
               "education only, not investment advice.")
    render_saved_scenarios(ticker, f"{KEY}saved_")


# ---------------------------------------------------------------------------
# Saved
# ---------------------------------------------------------------------------
def saved_table(saved: journal.SavedScenarios) -> pd.DataFrame:
    rows = [{"Assumption": r["name"], **{case: fmt_pct(v, 2) for case, v in zip(sc.CASES, r["values"])},
             "Own past: least / middle / most": " / ".join(fmt_pct(v) for v in r["past"]) if r["past"] else "No data"} for r in saved.rows]
    values = {case: "No data" if v is None else fmt_price(v) for case, v in zip(sc.CASES, saved.values)}
    return pd.DataFrame([*rows, {"Assumption": "Value per share", **values, "Own past: least / middle / most": ""}])


def render_saved_scenarios(ticker: str, key: str) -> None:
    """Saved cases with the price of that day; also shown in the journal of the company."""
    try:
        found = journal.scenarios(ticker)
    except Exception as exc:  # noqa: BLE001 - a damaged file is reported, never replaced
        st.error(plain_text(f"The saved scenarios could not be read: {exc}"))
        return
    if not found:
        return
    st.markdown("**Saved scenarios**")
    for saved in found:
        prices = ", ".join("No data" if v is None else fmt_price(v) for v in saved.values)
        with st.expander(plain_text(f"{saved.created[:10]}: {prices} at a price of {fmt_price(saved.price)}")):
            st.dataframe(saved_table(saved), hide_index=True, width="stretch", key=f"{key}table_{saved.id}")
            total = sc.weighted(saved.values, saved.chances) if saved.chances else None
            mixed = f" Weighted by your probabilities: {fmt_price(total)}." if total is not None else ""
            st.caption(plain_text(f"Method: {saved.method}. Our fair value that day: {fmt_price(saved.fair_value)}.{mixed}"))
            st.button("Delete", key=f"{key}delete_{saved.id}", icon=":material/delete:", on_click=journal.delete_scenarios, args=(saved.id,))
