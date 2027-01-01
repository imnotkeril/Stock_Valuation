"""Business section: how a company earns, its products, regions and orders, and its advantages in figures (SPEC F66)."""

from __future__ import annotations

import logging
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import COLORS, VIZ_SETTINGS
from StockAnalysisSystem.src.models import advantages as adv
from StockAnalysisSystem.src.models import money_flow as mf
from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.models import returns_on_capital as roc
from StockAnalysisSystem.src.models.capital_allocation import AnnualFacts
from StockAnalysisSystem.src.pages.company_analysis.charts import NEGATIVE, POSITIVE, show_chart, style_figure
from StockAnalysisSystem.src.pages.company_analysis.filing_panel import render_filing_facts, segments_if_loaded
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import (
    fmt_money,
    fmt_pct,
    lazy_tabs,
    plain_text,
    render_section,
)
from StockAnalysisSystem.src.pages.company_analysis.red_flags_panel import _annual
from StockAnalysisSystem.src.pages.company_analysis.returns_panel import company_figures, cost_of_capital
from StockAnalysisSystem.src.pages.company_analysis.sector_metrics_panel import render_sector_metrics
from StockAnalysisSystem.src.universe import industry as ind
from StockAnalysisSystem.src.utils import filing_facts as ff
from StockAnalysisSystem.src.utils import journal, report_facts, sec_edgar
from StockAnalysisSystem.src.utils.data_loader import DataLoader

logger = logging.getLogger(__name__)

KEY = "ov_biz_"
NONE = "No data"
YEAR, QUARTER = "Last fiscal year", "Last quarter"
DOLLARS, PERCENT = "Amounts", "Percent of revenue"
BACKLOG = ("RevenueRemainingPerformanceObligation",)
NOT_ADVICE = "Not scored; for research and education only, not investment advice."


def render_business_tabs(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> None:
    lazy_tabs([
        ("How It Earns", partial(render_how_it_earns, ticker, financial_data, company_info)),
        ("Products and Regions", partial(render_products, ticker)),
        ("Advantages", partial(render_advantages, ticker, financial_data, company_info)),
        ("Industry Metrics", partial(render_sector_metrics, ticker, financial_data, company_info)),
    ], "ca_tabs_business")


# ---------------------------------------------------------------------------
# How it earns
# ---------------------------------------------------------------------------
def render_how_it_earns(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> None:
    from StockAnalysisSystem.src.pages.company_analysis.sections import render_business_description

    render_business_description(company_info)
    render_section("How it earns", _render_flow, ticker, financial_data, company_info)


def company_flow(ticker: str, income: pd.DataFrame, kinds: Any, column: Any, months: int) -> Optional[mf.Flow]:
    provision = None
    if rf._FINANCIAL in kinds and rf._INSURER not in kinds:
        provision = mf.filed_amount(report_facts.get_facts(ticker), rf.CONCEPTS["loan_provision"], column, months)
    return mf.flow_of(income, column, kinds, provision)


def products_of(ticker: str, end: pd.Timestamp) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Revenue by product, else by segment, of the fiscal year and of the one before; empty until the annual reports were read."""
    facts = segments_if_loaded(ticker)
    if not facts:
        return {}, {}
    for axis in ("Product or service", "Segment"):
        table, company = ff.segment_history(facts["segments"], facts["previous_segments"], axis)
        if len(table) < 2 or abs((pd.Timestamp(table.columns[-1]) - end).days) > rf.SAME_YEAR_DAYS:
            continue
        last, total = table[table.columns[-1]], company.get(table.columns[-1])
        if total and 0.5 <= last.sum() / total <= 1 + ff.ROUNDING:
            return _amounts(last), _amounts(table[table.columns[-2]]) if table.shape[1] > 1 else {}
    return {}, {}


def _amounts(series: pd.Series) -> Dict[str, float]:
    return {str(name): float(value) for name, value in series.dropna().items() if value > 0}


def _render_flow(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> None:
    st.subheader("From revenue to net income")
    left, right = st.columns(2)
    period = left.radio("Period", [YEAR, QUARTER], key=f"{KEY}period", horizontal=True)
    unit = right.radio("Figures", [DOLLARS, PERCENT], key=f"{KEY}unit", horizontal=True)
    if period == YEAR:
        income = _annual(ticker, financial_data).get("income_statement")
    else:
        income = DataLoader().get_financial_statements(ticker, "income", "quarterly")
    kinds = rf.company_kinds(company_info.get("sector"), company_info.get("industry"))
    columns = sorted(income.columns, reverse=True) if income is not None and not income.empty else []
    months = 12 if period == YEAR else 3
    flow = next((f for c in columns[:2] if (f := company_flow(ticker, income, kinds, c, months))), None)
    if flow is None:
        st.info(f"{NONE}: an income statement with revenue above zero, profit before tax and net income is needed.")
        return
    earlier = mf.same_period_before(columns, flow.end)
    before = company_flow(ticker, income, kinds, earlier, months) if earlier is not None else None
    products, products_before = products_of(ticker, flow.end) if period == YEAR else ({}, {})
    shown = mf.with_products(flow, products)
    if before and shown is not flow:
        before = mf.with_products(before, products_before)
    st.markdown(plain_text(flow_sentence(flow)))
    show_chart(flow_chart(shown, unit == PERCENT), key=f"{KEY}flow")
    st.dataframe(flow_table(shown, before), hide_index=True, width="stretch", key=f"{KEY}lines")
    if not mf.in_steps(flow):
        st.caption("A step of this period ended in a loss, so the picture shows all money that came in against all money that went out.")
    if period == YEAR and not flow.parts and shown is flow:
        st.caption("Revenue by product stands in front of the picture after the annual reports were read in the tab Products and Regions."
                   if not products else "The products of the annual report do not fit into this revenue, so they are not in the picture.")
    st.caption(f"Period to {flow.end:%b %d, %Y}, in {company_info.get('financial_currency') or 'the currency of the reports'}. Source: income "
               "statement from Yahoo Finance" + (", credit losses from the filings with SEC" if rf._FINANCIAL in kinds else "")
               + ". The lines called other are what the named ones do not explain, so everything adds up to the reported net income. " + NOT_ADVICE)


def flow_sentence(flow: mf.Flow) -> str:
    left = flow.net / flow.revenue
    costs = [(name, value) for step in flow.steps for name, value in step.lines if value > 0]
    text = (f"Of every $100 of revenue ${left * 100:,.1f} stayed as net income." if left > 0
            else f"For every $100 of revenue the company lost ${-left * 100:,.1f}.")
    if costs:
        name, value = max(costs, key=lambda c: c[1])
        text += f" The largest cost: {name[0].lower() + name[1:]}, ${value / flow.revenue * 100:,.1f}."
    return text


def flow_chart(flow: mf.Flow, percent: bool) -> go.Figure:
    """Sankey diagram; results are green, costs red, money coming in blue."""
    arrows = [a for a in mf.links(flow) if a.value > 0]
    names = list(dict.fromkeys([n for a in arrows for n in (a.source, a.target)]))
    size = {n: max(sum(a.value for a in arrows if a.source == n), sum(a.value for a in arrows if a.target == n)) for n in names}
    sources = {a.source for a in arrows}

    def color(name: str) -> str:
        if name in mf.PROFITS:
            return POSITIVE
        if name == mf.LOSS or name not in sources:
            return NEGATIVE
        return COLORS["info"]

    def text(value: float) -> str:
        return fmt_pct(value / flow.revenue) if percent else fmt_money(value, 1)

    def faded(name: str) -> str:
        value = color(name).lstrip("#")
        return f"rgba({int(value[:2], 16)},{int(value[2:4], 16)},{int(value[4:6], 16)},0.35)"

    fig = go.Figure(go.Sankey(
        arrangement="snap", textfont={"color": VIZ_SETTINGS["text_color"], "size": 13, "shadow": "none"},
        node={"label": [f"{n}<br>{text(size[n])}" for n in names], "color": [color(n) for n in names], "pad": 32, "thickness": 16,
              "line": {"width": 0}, "hovertemplate": "%{label}<extra></extra>"},
        link={"source": [names.index(a.source) for a in arrows], "target": [names.index(a.target) for a in arrows],
              "value": [a.value for a in arrows], "customdata": [text(a.value) for a in arrows],
              "color": [faded(a.source if a.target in (mf.REVENUE, mf.ALL_MONEY) else a.target) for a in arrows],
              "hovertemplate": "%{source.label} → %{target.label}: %{customdata}<extra></extra>"}))
    style_figure(fig, height=520, showlegend=False, hovermode=None)
    fig.update_layout(margin={"l": 10, "r": 10, "t": 20, "b": 20})
    return fig


_TWINS = {mf.OTHER_COSTS: mf.OTHER_INCOME, mf.OTHER_INCOME: mf.OTHER_COSTS}


def flow_table(flow: mf.Flow, before: Optional[mf.Flow]) -> pd.DataFrame:
    """Lines of the statement with the same period a year before; costs are below zero, results in capitals."""
    earlier = {name: value for name, value, _ in mf.rows(before)} if before else {}
    out = []
    for name, value, result in mf.rows(flow):
        then = earlier.get(name, earlier.get(_TWINS.get(name, "")))
        out.append({"Line": name.upper() if result else name, "Amount": fmt_money(value), "Percent of revenue": fmt_pct(value / flow.revenue),
                    "A year before": NONE if then is None else fmt_money(then),
                    "Change": fmt_pct(value / then - 1, signed=True) if then and then * value > 0 else ""})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Products, regions, orders
# ---------------------------------------------------------------------------
def render_products(ticker: str) -> None:
    st.subheader("Products and regions")
    render_section("Products and regions", render_filing_facts, ticker, "segments")
    render_section("Orders not delivered yet", _render_backlog, ticker)


def backlog_by_year(facts: AnnualFacts) -> pd.DataFrame:
    """
    Orders customers have signed and the company has not delivered, by fiscal year: ``backlog``, ``revenue``. Empty when the
    company does not report them for its newest year.
    """
    years = [end for end in facts.ends() if facts.value(rf.CONCEPTS["revenue"], end) is not None]
    orders = {end: value for end in facts.series(BACKLOG[0], True) if (value := facts.value(BACKLOG, end, True))}
    rows = {end: {"backlog": orders[end], "revenue": facts.value(rf.CONCEPTS["revenue"], end)} for end in years if end in orders}
    table = pd.DataFrame.from_dict(rows, orient="index", columns=["backlog", "revenue"]).astype(float).sort_index()
    return table if len(table) and table.index[-1] == years[-1] else table.iloc[0:0]


def _render_backlog(ticker: str) -> None:
    table = backlog_by_year(AnnualFacts(report_facts.get_facts(ticker)))
    if table.empty:
        st.caption("Orders not delivered yet: the company does not report them in the tags of its newest annual report.")
        return
    st.markdown("**Orders not delivered yet**")
    last, covered = table.iloc[-1], table["backlog"].iloc[-1] / table["revenue"].iloc[-1]
    follows = len(table) > 1 and rf._full_year_apart(table.index[-1], table.index[-2])
    growth = last["backlog"] / table["backlog"].iloc[-2] - 1 if follows else None
    columns = st.columns(3)
    columns[0].metric(f"Orders, {table.index[-1]:%b %Y}", fmt_money(last["backlog"]))
    columns[1].metric("Years of revenue in them", f"{covered:.1f}")
    columns[2].metric("Growth over the year", NONE if growth is None else fmt_pct(growth, signed=True))
    labels = [f"{end:%b %Y}" for end in table.index]
    fig = go.Figure([go.Bar(x=labels, y=table[name] / 1e9, name=title, marker_color=color, hovertemplate=title + ": $%{y:,.1f}B<extra></extra>")
                     for name, title, color in (("backlog", "Orders not delivered yet", COLORS["info"]), ("revenue", "Revenue of the year", COLORS["primary"]))])
    style_figure(fig, height=320, yaxis_title="USD billions")
    fig.update_xaxes(type="category")
    show_chart(fig, key=f"{KEY}backlog")
    st.caption("Remaining performance obligations from the annual reports filed with SEC: contracts signed, work still to be done. Companies may "
               "leave out contracts of less than a year, and customers can cancel some. " + NOT_ADVICE)


# ---------------------------------------------------------------------------
# Advantages
# ---------------------------------------------------------------------------
Row = Tuple[str, str, str]


def _spread_text(series: pd.Series) -> str:
    found = adv.spread(series)
    if found is None:
        return f"{NONE}: " + (f"fewer than {adv.MIN_YEARS} years" if series.notna().any() else "the company does not report it")
    return f"{fmt_pct(found.last)} now, {fmt_pct(found.low)} to {fmt_pct(found.high)} in {found.years} years"


def _place_text(found: Optional[adv.Place], why: str) -> str:
    if found is None:
        return f"{NONE}: {why or 'too few companies of the industry report it'}"
    return (f"Higher than {found.above} of {found.companies} companies in fiscal {found.year} ({fmt_pct(found.value)}, the middle one "
            f"{fmt_pct(found.middle)})")


def _crises_text(found: List[adv.BadYears]) -> str:
    if not found:
        return f"{NONE}: the filings do not have it for the bad years"
    return "; ".join(f"{b.crisis.base_year}: {fmt_pct(b.before)}, {b.worst_year}: {fmt_pct(b.worst)}" for b in found)


def traces(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any], industry: ind.Industry) -> List[Row]:
    """Name of the trace, the figure of the company, and the same against its industry."""
    figures = company_figures(ticker, financial_data, company_info)
    lender = roc.is_lender(figures.kinds)
    margins = adv.margins_by_year(figures)
    out: List[Row] = []

    returns = roc.returns_by_year(figures)["return"].dropna()
    name, cost_name = ("Return on equity", "cost of equity") if lender else ("Return on capital", "cost of capital")
    if len(returns):
        cost = cost_of_capital(ticker, financial_data, company_info, lender)
        out.append((f"{name} above its cost", f"{int((returns >= cost).sum())} of {len(returns)} years", f"Today's {cost_name}: {fmt_pct(cost)}"))
    else:
        out.append((f"{name} above its cost", NONE, ""))

    facts = adv.with_gross_profit(industry.facts) if industry.facts is not None else None

    def against(item: str) -> str:
        return _place_text(adv.place(facts, industry.own, item) if facts is not None and industry.own else None, industry.why)

    if lender:
        out.append(("Steady margin", "Net income to revenue: " + _spread_text(margins["net_margin"]), "Banks and insurers have no gross margin"))
    else:
        out.append(("Steady gross margin", _spread_text(margins["gross_margin"]), against("gross_profit")))
    profit = "Net income" if lender else "Operating income"
    out.append((f"{profit} to revenue in bad years", _crises_text(adv.margin_in_crises(sec_edgar.get_concept_history(ticker), profit)),
                "The year before, then the worst year of 2008-2009, 2020-2021 and 2022-2023"))
    if not lender:
        research = margins["research"].dropna()
        if len(research) and research.index[-1] == margins.index[-1]:
            found = adv.place(ind.with_research(industry), industry.own, "research") if facts is not None and industry.own else None
            out.append(("Research and development to revenue", _spread_text(margins["research"]), _place_text(found, industry.why)))
        else:
            out.append(("Research and development to revenue", "Not reported", ""))
        out.append(("Plants and equipment to revenue", _spread_text(margins["capex"]), against("capex")))
    return out


def share_chart(share: pd.DataFrame, name: str) -> go.Figure:
    fig = go.Figure(go.Bar(x=[str(y) for y in share.index], y=share["share"], marker_color=COLORS["info"], textposition="outside",
                           text=[f"{v:.1%}" for v in share["share"]], customdata=share["companies"],
                           hovertemplate="Fiscal %{x}: %{y:.1%} of %{customdata} companies<extra></extra>"))
    style_figure(fig, title=f"Revenue of the company in the revenue of the industry {name}", height=340, yaxis_tickformat=".0%", showlegend=False)
    fig.update_xaxes(type="category")
    fig.update_yaxes(range=[0, min(float(share["share"].max()) * 1.2, 1.15)])
    return fig


def render_advantages(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> None:
    st.subheader("Advantages in figures")
    with st.spinner("Comparing with the industry..."):
        industry = ind.load(ticker, company_info.get("industry"))
        rows = traces(ticker, financial_data, company_info, industry)
    st.table(pd.DataFrame(rows, columns=["Trace of an advantage", "The company", "Against others"]).set_index("Trace of an advantage"))
    st.caption("A lasting advantage leaves such traces, but they do not prove one: a brand, patents or habits of customers are not in the "
               "accounts. Figures as last reported to SEC. " + NOT_ADVICE)
    share = adv.revenue_share(industry.facts, industry.own) if industry.facts is not None and industry.own else pd.DataFrame()
    if share.empty:
        st.info(f"Share of the industry revenue. {NONE}: {industry.why or 'too few companies of the industry report their revenue to SEC'}.")
    else:
        show_chart(share_chart(share, industry.name), key=f"{KEY}share")
        st.caption(f"{int(share['companies'].iloc[-1])} companies that Yahoo Finance puts into this industry and that file annual reports with "
                   "SEC in dollars. Only companies still listed today: those that failed or were bought are missing, so the share of early years "
                   "is too high. Foreign and private competitors are missing too, so this is not the share of the world market.")
    render_section("Own words", _render_own_words, ticker)


def _save_words(ticker: str) -> None:
    text = str(st.session_state.get(f"{KEY}words_{ticker}") or "")
    try:
        journal.save_advantages(ticker, text)
    except Exception as exc:  # noqa: BLE001 - a full disk or a damaged file must not break the page
        logger.warning("Text about advantages not saved: %s", exc)
        st.session_state[f"{KEY}said"] = f"The text could not be saved: {exc}"
    else:
        st.session_state[f"{KEY}said"] = "Saved. The company report shows it as your opinion." if text.strip() else "The text was removed."


def _render_own_words(ticker: str) -> None:
    st.markdown("**In your own words**")
    saved, key = journal.advantages(ticker), f"{KEY}words_{ticker}"
    if key not in st.session_state:
        st.session_state[key] = saved[1] if saved else ""
    st.text_area("Opinion of the author", key=key, max_chars=journal.MAX_TEXT, height=140,
                 placeholder="Brand, networks, patents, habits of customers, management: what protects this business, and what could break it?")
    st.button("Save my opinion", key=f"{KEY}save", icon=":material/save:", on_click=_save_words, args=(ticker,))
    if said := st.session_state.pop(f"{KEY}said", ""):
        st.caption(said)
    st.caption((f"Written on {saved[0][:10]}. " if saved else "") + "It stays on this computer, goes into the company report marked as the opinion "
               "of the author, and changes no figure of the application.")
