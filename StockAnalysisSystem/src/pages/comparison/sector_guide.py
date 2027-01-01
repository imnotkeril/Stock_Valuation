"""
Sector guide: what matters in a sector and why, how its companies spread, who leads and who lags, which methods value
them and what usually goes wrong (SPEC AC67.2). Context only: fair values, rating and label do not use it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src import config
from StockAnalysisSystem.src.config import COLORS, VIZ_SETTINGS
from StockAnalysisSystem.src.industry import sector_metrics as sm
from StockAnalysisSystem.src.navigation import COMPANY_ANALYSIS, get_active_ticker, go_to
from StockAnalysisSystem.src.pages.company_analysis.charts import show_chart, style_figure
from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.src.utils import sector_inputs
from StockAnalysisSystem.src.valuation.sector_factor import ValuationFactory

KEY = "sector_guide"
NONE = "No data"
LISTED = 8
#: The chart leaves the outer points out, otherwise they press all others into a corner
SHOWN = (0.02, 0.98)
SIZES = {"All companies": 0.0, "Above $1 billion": 1e9, "Above $10 billion": 1e10}
NOT_ADVICE = "For research and education only, not investment advice. Our fair values, ratings and labels do not use this page."


@dataclass(frozen=True)
class Guide:
    """Words of the guide: how the sector earns, and what usually goes wrong in it."""

    lives_on: str
    flags: Tuple[str, ...]


GUIDES: Dict[str, Guide] = {
    "Technology": Guide(
        "Most costs come before the first sale: research, then sales staff. Each further copy costs little, so growth turns into profit late "
        "but quickly. Customers who stay and pay in advance are worth more than a good quarter.",
        ("Revenue grows, but free cash flow does not follow for years.",
         "Pay in shares hides the cost: profit before it looks fine and the share count climbs.",
         "Receivables grow faster than revenue: sales were booked before customers were ready to pay.",
         "Growth slows while the price still counts on the old pace.")),
    "Healthcare": Guide(
        "A patent gives a few years of high prices, then copies arrive. So the value lies in what replaces today's products. Makers of devices "
        "and insurers of patients are steadier and live on volume.",
        ("One product brings most of the revenue and its patent ends soon.",
         "Large purchases instead of own research; goodwill is written off later.",
         "Young companies burn cash and sell new shares every year.",
         "Lawsuits and price rules, which show up in the notes long before the profit.")),
    sm.BANKS: Guide(
        "A bank borrows cheaply from depositors and lends at a higher rate. It earns the difference and fees, and loses on loans that do not "
        "come back. With ten dollars of debt for each dollar of equity small losses matter, so equity decides how much it may lend.",
        ("Loans grow much faster than at other banks: the weakest borrowers come last.",
         "The allowance falls while loans grow, which lifts profit for a while.",
         "Expensive deposits replace cheap ones and the interest margin shrinks.",
         "Large unrealised losses on bonds that have to be sold when depositors leave.")),
    sm.INSURERS: Guide(
        "Premiums come first and claims later, sometimes decades later. The insurer earns on careful prices and on the money it holds in "
        "between. Profit rests on estimates of future claims, so the quality of these reserves matters most.",
        ("Claims and costs above premiums year after year, covered by investment income only.",
         "Reserves of earlier years have to be raised again and again.",
         "Premiums grow fast while prices in the market fall.",
         "Equity falls with bond prices although the business looks fine.")),
    sm.OTHER_FINANCIALS: Guide(
        "Asset managers, brokers, exchanges, payment networks and lenders without deposits. Most need little capital and live on volume: "
        "money under management, trades or payments. Volume follows the markets.",
        ("Clients take money out while rising markets hide it.",
         "Fees fall from year to year and costs do not.",
         "Lenders without deposits depend on markets for every dollar.",
         "Dividends above profit in a weak year.")),
    "Consumer Discretionary": Guide(
        "People buy these goods when they feel well off and wait when they do not. Turnover, rent and stock decide the result, because "
        "margins are thin and goods go out of fashion.",
        ("Goods pile up faster than sales: discounts follow.",
         "Growth comes only from new shops while old ones sell less.",
         "Rent contracts weigh like debt but stand outside of it.",
         "Shares bought back with borrowed money just before a weak year.")),
    "Consumer Staples": Guide(
        "Food, drinks, soap and tobacco sell in any year. Growth is slow, so the brand has to carry price rises, and the cash goes to the "
        "owners. The value lies in how steady all of that is.",
        ("Revenue grows by price only and volumes fall for years.",
         "Advertising is cut to save the profit of the year.",
         "The gross margin falls: cheaper brands take the shelf.",
         "Dividends take nearly all profit and debt pays for the rest.")),
    "Communication Services": Guide(
        "Two kinds of business under one name. Networks spend heavily on equipment and carry debt against steady subscriptions. Media and "
        "internet companies live on attention and advertising.",
        ("Investment in the network stays above what depreciation suggests and debt does not fall.",
         "Subscribers are held only by lower prices.",
         "One advertising product brings most of the revenue.",
         "Costs of content grow faster than subscriptions.")),
    "Industrials": Guide(
        "Long orders, heavy plants and business cycles. Orders show revenue before it comes, margins move with the use of capacity, and money "
        "is tied up in parts and unpaid bills.",
        ("Orders shrink while revenue still looks good.",
         "Profit is booked on long projects and cash does not arrive.",
         "Receivables and inventory grow faster than sales.",
         "Investment below depreciation for years: old equipment makes the margin look better than it is.")),
    "Energy": Guide(
        "Nobody sets the price of his own product. In good years cash pours in, in bad years debt decides who survives. A field empties, so "
        "part of the cash only keeps production where it is.",
        ("Debt looks small against the profit of a good year.",
         "Dividends and buybacks are set as if the price would stay high.",
         "Investment too low to replace what was pumped.",
         "Large write-offs of fields after the price fell.")),
    "Materials": Guide(
        "Metals, chemicals, cement, packaging. Prices come from the market, so the one with the lowest costs wins. Margins swing over the "
        "cycle and the best year is a poor guide to the next.",
        ("The price is judged on the profit of the best year.",
         "New plants are started at the top of the cycle with borrowed money.",
         "Costs of closing mines and plants are far larger than what was set aside.",
         "One metal or one customer carries the whole company.")),
    "Utilities": Guide(
        "Power, gas and water networks with prices set by a regulator. It allows a return on the plants, so profit grows when the plants grow. "
        "Debt is high by design and dividends are the main reason to own them.",
        ("Dividends above profit and new shares to pay for them.",
         "The actual return stays below the allowed one for years.",
         "Debt rises faster than the plants.",
         "Fires, storms or nuclear projects whose costs the regulator does not let through.")),
    "Real Estate": Guide(
        "Trusts own buildings, collect rent and must pay most of the taxable profit out. They grow with new shares and debt, so what counts is "
        "growth per share and the gap between the yield of buildings and the cost of money.",
        ("Dividends above FFO.",
         "FFO grows, FFO per share does not: new shares paid for it.",
         "Much debt falls due while interest rates are higher than before.",
         "One tenant or one kind of building, such as offices, brings most of the rent.")),
}
#: The pair of metrics that says most at a glance: across, then up
PAIRS: Dict[str, Tuple[str, str]] = {
    "Technology": ("revenue_growth_3y", "gross_margin"), "Healthcare": ("research", "operating_margin"), sm.BANKS: ("rotce", "price_to_tangible"),
    sm.INSURERS: ("roe", "price_to_book"), sm.OTHER_FINANCIALS: ("roe", "price_to_book"),
    "Consumer Discretionary": ("inventory_turnover", "gross_margin"), "Consumer Staples": ("gross_margin", "roic"),
    "Communication Services": ("capex", "operating_margin"), "Industrials": ("operating_margin", "roic"), "Energy": ("debt_to_ebitda", "fcf_yield"),
    "Materials": ("operating_margin", "roic"), "Utilities": ("asset_growth", "roe"), "Real Estate": ("ffo_growth", "price_to_ffo"),
}
#: Subsectors of the financial model that belong to each part of the financials
FINANCIAL_PARTS = {sm.BANKS: ("bank",), sm.INSURERS: ("insurance",), sm.OTHER_FINANCIALS: ("asset_manager", "payments", "diversified")}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=20)
def _sector_data(path: str, modified: float, extra_modified: float, scheme: str) -> Tuple[pd.DataFrame, str, int, Dict[str, Tuple[int, int]]]:
    snapshot = UniverseStore(path).load_snapshot()
    if snapshot.empty:
        return pd.DataFrame(), "", 0, {}
    companies = sm.members(snapshot, scheme)
    table = companies[["name", "market_cap"]].copy()
    if len(companies):
        table = table.join(sm.sector_metrics(companies, scheme))
    return table, str(snapshot.attrs["as_of"]), sm.missing_frames(companies, scheme), troubles(companies, scheme)


def sector_data(scheme: str) -> Tuple[pd.DataFrame, str, int, Dict[str, Tuple[int, int]]]:
    """Companies with their metrics, day of the snapshot, requests still to be made, and how often troubles occur."""
    store, extra = UniverseStore(), sm.store()
    if not store.path.exists():
        return pd.DataFrame(), "", 0, {}
    return _sector_data(str(store.path), store.path.stat().st_mtime, extra.path.stat().st_mtime if extra.path.exists() else 0.0, scheme)


def troubles(companies: pd.DataFrame, scheme: str) -> Dict[str, Tuple[int, int]]:
    """Trouble -> (companies that have it, companies that report the figures) in the last fiscal year."""
    table = sm.Table(companies)
    shares = table("diluted_shares") / table.positive("diluted_shares", 1)
    found = {
        "Net loss": (table("net_income") < 0, table("net_income").notna()),
        "Share count up by more than 5%": (shares > 1.05, shares.between(0.55, 1.9)),
    }
    name, earned = ("FFO", table.ffo()) if scheme == "Real Estate" else ("net income", table("net_income"))
    found[f"Dividends above {name}"] = (table("dividends_paid") > earned, table.positive("dividends_paid").notna() & earned.notna())
    if scheme not in sm.FINANCIALS:
        cash, interest = table.free_cash(), table.positive("interest_expense")
        found["Negative free cash flow"] = (cash < 0, cash.notna())
        found["Interest above operating income"] = (table.ebit() < interest, table.ebit().notna() & interest.notna())
    return {name: (int((bad & known).sum()), int(known.sum())) for name, (bad, known) in found.items() if known.sum() >= sm.MIN_COMPANIES}


def methods_table(scheme: str) -> pd.DataFrame:
    """Methods our sector model blends for every kind of company, with their weights."""
    model = ValuationFactory().get_valuation_model("Financials" if scheme in sm.FINANCIALS else scheme)
    wanted = FINANCIAL_PARTS.get(scheme)
    kinds: Dict[str, List[str]] = {}
    for key, label in model.SUBSECTORS.items():
        if wanted and key not in wanted:
            continue
        weights, methods = model.SUBSECTOR_WEIGHTS.get(key, model.DEFAULT_METHOD_WEIGHTS), model.get_available_methods(key)
        used = {name: weights.get(m, 0) for m, name in methods.items() if weights.get(m, 0) > 0}
        total = sum(used.values())
        text = ", ".join(f"{name} {weight / total:.0%}" for name, weight in sorted(used.items(), key=lambda p: -p[1]))
        kinds.setdefault(text, []).append(label)
    return pd.DataFrame([{"Kind of company": "; ".join(labels), "Methods and their weights": text} for text, labels in kinds.items()])


# ---------------------------------------------------------------------------
# Tables and chart
# ---------------------------------------------------------------------------
def metrics_table(scheme: str, table: pd.DataFrame) -> pd.DataFrame:
    """What matters: metric, why, middle company and middle half of the sector."""
    found = sm.spreads(table[[c for c in table.columns if c in sm.by_key(scheme)]])
    rows = []
    for metric in sm.METRICS[scheme]:
        s = found.get(metric.key)
        none = ("Differs by company" if metric.run is None or metric.own else NONE)
        rows.append({"Metric": metric.name, "Why it matters": metric.why, "Middle company": metric.text(s.median) if s else none,
                     "Middle half": f"{metric.text(s.low)} to {metric.text(s.high)}" if s else "", "Companies": str(s.companies) if s else ""})
    return pd.DataFrame(rows)


def ranking(table: pd.DataFrame, metric: sm.Metric, smallest: float = 0.0) -> Tuple[pd.Series, pd.Series]:
    """Leaders and laggards, best and worst first; for a metric without a better side the highest and the lowest."""
    values = table.loc[pd.to_numeric(table["market_cap"], errors="coerce").fillna(0) >= smallest, metric.key].dropna()
    values = values.sort_values(ascending=metric.better is False, kind="stable")
    count = min(LISTED, len(values) // 2)
    return values.head(count), values.tail(count).iloc[::-1]


def pair_chart(table: pd.DataFrame, across: sm.Metric, up: sm.Metric, own: Optional[str] = None) -> Tuple[Optional[go.Figure], int, int]:
    """Figure, companies with both figures, and how many of them lie outside the picture."""
    points = table[table[across.key].notna() & table[up.key].notna()]
    if len(points) < sm.MIN_COMPANIES:
        return None, len(points), 0
    fig, outside = go.Figure(), pd.Series(False, index=points.index)
    for metric, axis in ((across, fig.update_xaxes), (up, fig.update_yaxes)):
        low, high = (float(points[metric.key].quantile(q)) for q in SHOWN)
        if own in points.index:
            low, high = min(low, float(points.at[own, metric.key])), max(high, float(points.at[own, metric.key]))
        outside |= ~points[metric.key].between(low, high)
        room = (high - low) * 0.05 or abs(high) * 0.1 or 0.01
        axis(range=[low - room, high + room], title=metric.name, tickformat=".1~%" if metric.kind != sm.TIMES else ".3~g", zeroline=False)
    form = {m.key: ".1%" if m.kind != sm.TIMES else ".2f" for m in (across, up)}
    for name, rows, colour, size in (("Companies of the sector", points[points.index != own], COLORS["info"], 8),
                                     (str(own), points[points.index == own], COLORS["warning"], 15)):
        if len(rows):
            fig.add_trace(go.Scatter(
                x=rows[across.key], y=rows[up.key], mode="markers", name=name, text=[f"{n} ({t})" for t, n in rows["name"].items()],
                marker={"size": size, "color": colour, "opacity": 0.75 if size < 10 else 1, "line": {"width": 1, "color": VIZ_SETTINGS["background"]}},
                hovertemplate=f"%{{text}}<br>{across.name}: %{{x:{form[across.key]}}}<br>{up.name}: %{{y:{form[up.key]}}}<extra></extra>"))
    fig.add_vline(x=float(points[across.key].median()), line={"color": "#8a8a8a", "width": 1, "dash": "dot"})
    fig.add_hline(y=float(points[up.key].median()), line={"color": "#8a8a8a", "width": 1, "dash": "dot"})
    titles = fig.layout.xaxis.title.text, fig.layout.yaxis.title.text
    style_figure(fig, height=500, xaxis_title=titles[0], yaxis_title=titles[1], showlegend=own in points.index, hovermode="closest")
    return fig, len(points), int(outside.sum())


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def render_download(scheme: str, missing: int, key: str) -> None:
    """Button for the sector figures that are not in the company universe."""
    if not missing:
        return
    if config.OFFLINE_MODE:
        st.caption("Offline mode is on: the figures of this sector cannot be downloaded.")
        return
    st.caption(f"Some figures of this sector are not on this computer yet or are out of date: {missing} requests to SEC, "
               "less than a minute.")
    if not st.button("Load the figures of the sector", key=key, icon=":material/download:"):
        return
    bar = st.progress(0.0, text="Asking SEC ...")
    result = sm.refresh(sm.members(UniverseStore().load_snapshot(), scheme), scheme,
                        progress=lambda stage, done, total: bar.progress(done / max(total, 1), text=f"{stage}: {done} of {total}"))
    st.session_state[f"{key}_failed"] = result["frames_failed"]
    st.rerun()


def _say_failed(key: str) -> None:
    if failed := st.session_state.pop(f"{key}_failed", 0):
        st.caption(f"SEC did not answer {failed} requests. What came is shown; press the button again later.")


def render_sector_guide() -> None:
    left, right = st.columns([2, 1])
    scheme = left.selectbox("Sector", sm.SCHEMES, key=f"{KEY}_scheme",
                            help="Banks, insurers and other financial companies earn in different ways, so each has its own guide.")
    size = right.selectbox("Companies in the lists and the chart", list(SIZES), index=1, key=f"{KEY}_size")
    guide = GUIDES[scheme]
    st.subheader("How the sector lives")
    st.markdown(guide.lives_on.replace("$", "\\$"))

    with st.spinner("Comparing the companies of the sector..."):
        table, day, missing, trouble = sector_data(scheme)
    st.subheader("What matters here")
    shown = metrics_table(scheme, table)
    st.table(shown.set_index("Metric"))
    if table.empty:
        st.info("No figures of the sector: they need the company universe. Open Market Screener and download it once."
                if not day else "No figures of the sector: Yahoo Finance gave no list of its companies. Try again later.")
    else:
        st.caption(f"Last fiscal year of US-listed companies that file with SEC in dollars, prices of {day}. Half of the companies lie in the "
                   f"middle half. A middle value needs at least {sm.MIN_COMPANIES} companies. Sources: SEC, Yahoo Finance.")
    render_download(scheme, missing, f"{KEY}_load")
    _say_failed(f"{KEY}_load")
    with st.expander("Formulas"):
        st.table(pd.DataFrame([{"Metric": m.name, "Formula": m.formula} for m in sm.METRICS[scheme]]).set_index("Metric"))
        st.caption("Without a free source, so you can type them in for a company (Company Analysis, Business, Industry Metrics): "
                   + ", ".join(f.name for f in sector_inputs.FIELDS[scheme]) + ".")

    if not table.empty:
        _render_ranking(scheme, table, SIZES[size])
        _render_pair(scheme, table, SIZES[size])

    st.subheader("What usually goes wrong")
    st.markdown("\n".join(f"- {line}" for line in guide.flags))
    if trouble:
        st.markdown("How often it happened in the last fiscal year: "
                    + "; ".join(f"{name.lower()} {bad / known:.0%} of {known}" for name, (bad, known) in trouble.items()) + ".")
    st.caption("The red flags of one company are in Company Analysis, Risk, Red Flags.")
    st.subheader("How we value these companies")
    st.table(methods_table(scheme).set_index("Kind of company"))
    st.caption("Weights of the methods in our sector model when all of them have data. " + NOT_ADVICE)


def _names(table: pd.DataFrame, values: pd.Series, metric: sm.Metric) -> pd.DataFrame:
    return pd.DataFrame({"Ticker": values.index, "Company": table.loc[values.index, "name"].to_numpy(), metric.name: [metric.text(v) for v in values]})


def _render_ranking(scheme: str, table: pd.DataFrame, smallest: float) -> None:
    metrics: List[sm.Metric] = [m for m in sm.METRICS[scheme] if m.key in table and table[m.key].notna().sum() >= sm.MIN_COMPANIES]
    if not metrics:
        return
    st.subheader("Leaders and laggards")
    names = {m.key: m for m in metrics}
    metric = names[st.selectbox("Metric", list(names), format_func=lambda k: names[k].name, key=f"{KEY}_metric_{scheme}")]
    first, last = ranking(table, metric, smallest)
    if first.empty:
        st.caption("No company of this size reports it.")
        return
    titles = ("Highest", "Lowest") if metric.better is None else ("Leaders", "Laggards")
    for column, title, values in zip(st.columns(2), titles, (first, last)):
        column.markdown(f"**{title}**")
        column.dataframe(_names(table, values, metric), hide_index=True, width="stretch", key=f"{KEY}_{title}")
    note = "" if metric.better is not None else "No side is better by itself here. "
    st.caption(note + "One year of one figure: extreme values often come from a single event, a tiny base or an unusual line in the report. "
               "Only companies still listed today.")
    pick, button = st.columns([2, 1], vertical_alignment="bottom")
    ticker = pick.selectbox("Open a company", [*first.index, *last.index], key=f"{KEY}_ticker_{scheme}_{metric.key}")
    button.button("Analyze", key=f"{KEY}_open", icon=":material/query_stats:", on_click=go_to, args=(COMPANY_ANALYSIS, ticker))


def _render_pair(scheme: str, table: pd.DataFrame, smallest: float) -> None:
    names = {m.key: m for m in sm.METRICS[scheme] if m.key in table}
    st.subheader("Two metrics at once")
    left, right = st.columns(2)
    chosen = []
    for column, label, key, first in ((left, "Across", "x", PAIRS[scheme][0]), (right, "Up", "y", PAIRS[scheme][1])):
        chosen.append(names[column.selectbox(label, list(names), index=list(names).index(first) if first in names else 0,
                                             format_func=lambda k: names[k].name, key=f"{KEY}_{key}_{scheme}")])
    if chosen[0].key == chosen[1].key:
        st.caption("Choose two different metrics.")
        return
    large = table[pd.to_numeric(table["market_cap"], errors="coerce").fillna(0) >= smallest]
    fig, count, outside = pair_chart(large, *chosen, own=get_active_ticker())
    if fig is None:
        st.info(f"{NONE}: only {count} companies of this size report both figures.")
        return
    show_chart(fig, key=f"{KEY}_pair")
    bank = ("Up and to the right: dear, but with a high return. Up and to the left: dear without it. Down and to the right: a high return at a "
            "low price, and worth asking why. ") if scheme == sm.BANKS and [m.key for m in chosen] == list(PAIRS[sm.BANKS]) else ""
    st.caption(f"{bank}Dotted lines: the middle company. {count} companies report both figures"
               + (f"; {outside} with extreme values lie outside the picture" if outside else "") + ".")
