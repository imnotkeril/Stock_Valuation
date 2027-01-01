"""Known Investors page: the portfolio of a manager by quarter, what several of them hold, two side by side (SPEC F77)."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import COLORS
from StockAnalysisSystem.src.pages.company_analysis.charts import show_chart, style_figure
from StockAnalysisSystem.src.pages.company_analysis.opinions.investors_panel import (
    CHANGES,
    read_reports,
    render_gaps,
    render_list,
    reports_read,
)
from StockAnalysisSystem.src.pages.screening.market_history import MAX_VALUE_AGE_DAYS, our_values
from StockAnalysisSystem.src.pages.screening.market_screener import load_scorecard
from StockAnalysisSystem.src.pages.screening.stock_screener import render_analyze_jump
from StockAnalysisSystem.src.utils import holdings_13f, sec_edgar
from StockAnalysisSystem.src.utils import portfolios_13f as pf
from StockAnalysisSystem.src.utils.data_loader import DataLoader

KEY = "ki_"
ONE, SEVERAL, TWO = "One investor", "Held by several", "Two side by side"
ALL = "All"
WORDS = ("New", "Added", "Reduced", "Sold out")
#: Rows of a table about several investors
MOST_ROWS = 100
GAP = "Our value"

Reports = Mapping[str, Mapping[str, Any]]


def render_known_investors() -> None:
    """Render the Known Investors page."""
    st.title("Known Investors")
    st.markdown("What well-known managers reported to SEC: their portfolios by quarter, what several of them hold, two side by side.")
    st.info(f"Large US managers report their shares once a quarter, up to {holdings_13f.DEADLINE_DAYS} days after it ends (form 13F). So "
            "this is a look back. The form shows US shares and options: no short positions, no cash, few foreign shares.", icon=":material/schedule:")
    if not sec_edgar.is_configured():
        st.info(f"Add `{sec_edgar.USER_AGENT_ENV}=\"Your Name you@yourdomain.com\"` to `.env` to load the reports (free; SEC requires a "
                "contact address).", icon=":material/info:")
        return
    managers = holdings_13f.load_managers()
    if not (reports_read(managers) or st.session_state.get(f"{KEY}wanted")):
        st.button("Read the reports", key=f"{KEY}read", icon=":material/description:", type="primary",
                  on_click=st.session_state.update, args=({f"{KEY}wanted": True},))
        st.caption(f"{len(managers)} investors, three years. About a minute the first time, a few seconds later on.")
        return
    loaded = read_reports(managers)["loaded"]
    render_gaps(managers, loaded)
    reports = {title(m): data for m, data in zip(managers, loaded) if data["quarters"]}
    if reports:
        view = st.segmented_control("View", [ONE, SEVERAL, TWO], default=ONE, key=f"{KEY}view", label_visibility="collapsed") or ONE
        {ONE: _render_one, SEVERAL: _render_several, TWO: _render_two}[view](reports)
        st.caption(f"Source: SEC form 13F; security numbers by OpenFIGI. Rating and our value against the price are those of today, not of the quarter; our value is "
                   f"known for companies opened or valued in the last {MAX_VALUE_AGE_DAYS} days. What somebody known holds is no reason on its "
                   "own: the reasons are not in the form. For research and education only, not investment advice.")
    render_list(managers)


def title(manager: holdings_13f.Manager) -> str:
    return manager.investor if manager.investor == manager.firm else f"{manager.investor}, {manager.firm}"


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def read_portfolio(data: Mapping[str, Any], quarter: str) -> pd.DataFrame:
    """Portfolio of a quarter; shares of the quarter before are put on the basis of this one where a stock was split."""
    table = pf.portfolio(data, quarter)
    suspects = table[table["cusip"].isin(pf.maybe_split(table))]
    if suspects.empty:
        return table
    found = pf.tickers(suspects, {})
    splits = {cusip: DataLoader().get_company_extras(ticker).get("splits") or [] for cusip, ticker in found.items()}
    return pf.portfolio(data, quarter, splits) if any(splits.values()) else table


def _read_all(reports: Reports, quarter: str) -> Dict[str, pd.DataFrame]:
    """Portfolios of several investors; the first look at a quarter asks for a few stock splits."""
    bar, tables = st.progress(0.0, text="Comparing the quarters..."), {}
    for i, (name, data) in enumerate(reports.items()):
        bar.progress(i / len(reports), text=f"Comparing the quarters: {name}")
        tables[name] = read_portfolio(data, quarter)
    bar.empty()
    return tables


def known_of(lines: pd.DataFrame) -> pd.DataFrame:
    """The lines with ticker, name, sector, rating and our value against the price."""
    cards = load_scorecard()
    bar = st.progress(0.0, text="Looking up the companies...")
    found = pf.tickers(lines, cards["name"].to_dict() if len(cards) else {}, lambda share: bar.progress(share, text="Looking up the companies..."))
    bar.empty()
    return pf.describe(lines, found, cards, our_values())


def _quarter(reports: Reports, key: str) -> str:
    quarters = sorted({q for data in reports.values() for q in data["quarters"]}, reverse=True)
    return st.selectbox("Quarter that ended on", quarters, key=f"{KEY}{key}")


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
_FORMATS = {"Of the portfolio": "{:.1f}%", "Quarter before": "{:.1f}%", "Change": "{:+.1f}%", "Value": "${:,.0f}M", "Rating": "{:.0f}",
            GAP: "{:+.0f}%", "Average weight": "{:.1f}%", "In common": "{:.1f}%"}


def _show(table: pd.DataFrame, key: str, percent: Sequence[str] = (), words: Sequence[str] = (), height: Any = "auto") -> None:
    """A sortable table: numbers stay numbers, the words of change get their colours."""
    styled = table.style.map(lambda word: f"color: {CHANGES[word]}" if word in CHANGES else "", subset=list(words))
    for column, pattern in {**_FORMATS, **{c: "{:.1f}%" for c in percent}}.items():
        if column in table:
            styled = styled.format(pattern, subset=[column], na_rep="-")
    st.dataframe(styled, hide_index=True, width="stretch", key=f"{KEY}{key}", placeholder="-", height=height,
                 column_config={GAP: st.column_config.Column(help="Our fair value against today's price; minus: the price is above it")})


def portfolio_table(described: pd.DataFrame) -> pd.DataFrame:
    """Columns of the portfolio of one investor."""
    return pd.DataFrame({
        "Ticker": described["ticker"], "Company": described["name"], "Of the portfolio": described["weight"] * 100,
        "Quarter before": described["weight_before"] * 100, "In the quarter": described["change"], "Change": described["change_pct"].where(described["change"] != "Unchanged") * 100,
        "Value": described["value"] / 1e6, "Rating": described["rating"], GAP: described["gap"] * 100, "Sector": described["sector"]})


def shared_table(described: pd.DataFrame, people: str) -> pd.DataFrame:
    """Columns of the companies of several investors; ``people`` is the column with the names, shown last as it is long."""
    counts = {"holders": "Investors", "bought": "Bought", "sold": "Sold"}
    heads = {"holders": "Who", "bought": "Who bought", "sold": "Who sold"}
    order = [people, *(c for c in ("bought", "sold") if c != people)]
    return pd.DataFrame({
        "Ticker": described["ticker"], "Company": described["name"], **{counts[c]: described[c].map(len) for c in order},
        "Average weight": described["weight"] * 100, "Rating": described["rating"], GAP: described["gap"] * 100, "Sector": described["sector"],
        heads[people]: [", ".join(names) for names in described[people]]})


def sector_figure(series: Dict[str, pd.Series]) -> go.Figure:
    """Weight of each sector as bars, one colour per portfolio."""
    order = list(dict.fromkeys(s for weights in series.values() for s in weights.index))[::-1]
    fig = go.Figure([go.Bar(y=order, x=weights.reindex(order).fillna(0.0) * 100, name=name, orientation="h", marker_color=colour,
                            hovertemplate=f"{name}: %{{y}} %{{x:.1f}}%<extra></extra>")
                     for (name, weights), colour in reversed(list(zip(series.items(), (COLORS["primary"], COLORS["info"]))))])
    style_figure(fig, title="Sectors, % of the portfolio", height=max(300, 60 + 34 * len(order)), hovermode="closest")
    fig.update_layout(barmode="group", legend_traceorder="reversed")
    return fig


def value_figure(quarters: pd.DataFrame) -> go.Figure:
    """Value of the reported shares at the end of every quarter."""
    fig = go.Figure(go.Bar(x=pd.to_datetime(quarters.index), y=quarters["value"] / 1e9, marker_color=COLORS["info"],
                           customdata=quarters[["companies", "ten_largest"]],
                           hovertemplate="%{x|%Y-%m-%d}: $%{y:,.1f}B, %{customdata[0]} companies, ten largest %{customdata[1]:.0%}<extra></extra>"))
    style_figure(fig, title="Value of the reported shares, $ billion", height=360, hovermode="closest", showlegend=False)
    return fig


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------
def _render_one(reports: Reports) -> None:
    left, right = st.columns([3, 2])
    with left:
        name = st.selectbox("Investor", list(reports), key=f"{KEY}one")
    data = reports[name]
    with right:
        quarter = _quarter({name: data}, f"quarter_{name}")
    described = known_of(read_portfolio(data, quarter))
    past = pf.by_quarter(data)
    now = past.loc[quarter]
    for column, (label, value) in zip(st.columns(4), (
            ("Shares reported", f"${now['value'] / 1e9:,.1f}B"), ("Companies", f"{now['companies']:.0f}"),
            ("Ten largest", "No data" if pd.isna(now["ten_largest"]) else f"{now['ten_largest']:.0%}"), ("Report filed", data["filed"].get(quarter, "No data")))):
        column.metric(label, value)
    counts = described["change"].value_counts()
    if described["before"].isna().all() and len(described):
        st.caption("There is no report of the quarter before, so the changes are not known.")
        chosen = ALL
    else:
        chosen = st.segmented_control("In the quarter", [ALL, *WORDS], default=ALL, key=f"{KEY}words",
                                      format_func=lambda w: w if w == ALL else f"{w} {counts.get(w, 0)}") or ALL
    shown = described if chosen == ALL else described[described["change"] == chosen]
    if shown.empty:
        st.caption("No such line in this quarter.")
    else:
        _show(portfolio_table(shown), "one_table", words=["In the quarter"], height=520 if len(shown) > 13 else "auto")
        st.caption("Of the portfolio: of all shares in the report. Change: of the number of shares, with stock splits taken out. "
                   "Value in $ million at the end of the quarter.")
        render_analyze_jump(shown["ticker"].dropna().tolist(), f"{KEY}one", shown.dropna(subset=["ticker"]).set_index("ticker")["name"].to_dict())
    left, right = st.columns(2)
    with left:
        weights = {quarter: pf.sector_weights(described)}
        if described["weight_before"].sum() > 0:
            weights[pf.quarter_before(quarter)] = pf.sector_weights(described, "weight_before")
        show_chart(sector_figure(weights), key=f"{KEY}one_sectors")
    with right:
        show_chart(value_figure(past), key=f"{KEY}one_value")
        st.caption("The value moves with prices and with money that clients bring or take, not only with trades.")
    others = pf.other_lines(data, quarter)
    if len(others):
        with st.expander(f"Options and bonds of the report ({len(others)})"):
            st.dataframe(others.style.format({"Shares or face value": "{:,.0f}", "Value of the shares or bonds": "${:,.0f}"}), hide_index=True,
                         width="stretch", key=f"{KEY}others")
            st.caption("For options the form gives the value of the shares behind them, not what the option costs, and does not say whether they "
                       "protect shares or are a bet. They are in none of the figures above; bonds only count in the size of the portfolio.")


def _render_several(reports: Reports) -> None:
    left, right = st.columns([3, 1])
    with left:
        names = st.multiselect("Investors", list(reports), default=list(reports), key=f"{KEY}several")
    with right:
        quarter = _quarter(reports, "several_quarter")
    chosen = {name: reports[name] for name in names if quarter in reports[name]["quarters"]}
    missing = [name for name in names if name not in chosen]
    if missing:
        st.caption(f"No report for this quarter: {'; '.join(missing)}.")
    if len(chosen) < 2:
        st.info("Choose at least two investors with a report for this quarter.", icon=":material/info:")
        return
    table = pf.shared({name.split(", ")[0]: t for name, t in _read_all(chosen, quarter).items()})
    many = {people: table[table[people].map(len) >= 2] for people in ("holders", "bought", "sold")}
    described = known_of(pd.concat([t.head(MOST_ROWS) for t in many.values()]).loc[lambda t: ~t.index.duplicated()])
    st.markdown(f"**{len(many['holders'])} companies** are held by two or more of the {len(chosen)} investors.")
    heads = {"holders": "Held by most", "bought": "Bought by several in the same quarter", "sold": "Sold by several in the same quarter"}
    for people, found in many.items():
        st.subheader(heads[people])
        if found.empty:
            st.caption("No company in this quarter.")
            continue
        shown = described.loc[found.index[:MOST_ROWS]].assign(number=lambda t, p=people: t[p].map(len)).sort_values(["number", "value"], ascending=False)
        _show(shared_table(shown, people), f"several_{people}", height=520 if len(shown) > 13 else "auto")
        if len(found) > MOST_ROWS:
            st.caption(f"The first {MOST_ROWS} of {len(found)} are shown.")
    st.caption(f"Bought: a new stake or at least {pf.REAL_CHANGE:.0%} more shares; sold: sold out or at least {pf.REAL_CHANGE:.0%} fewer. Share classes of a company "
               "are added up. Average weight: among those who hold it. That several hold a company shows that it is popular with them, not that it is cheap.")
    render_analyze_jump(described["ticker"].dropna().tolist(), f"{KEY}several", described.dropna(subset=["ticker"]).set_index("ticker")["name"].to_dict())


def _render_two(reports: Reports) -> None:
    columns = st.columns([3, 3, 2])
    with columns[0]:
        first = st.selectbox("First investor", list(reports), key=f"{KEY}two_a")
    with columns[1]:
        second = st.selectbox("Second investor", [n for n in reports if n != first], key=f"{KEY}two_b")
    if not second:
        st.info("The list has one investor only.", icon=":material/info:")
        return
    pair = {first: reports[first], second: reports[second]}
    with columns[2]:
        quarter = _quarter(pair, "two_quarter")
    missing = [name for name, data in pair.items() if quarter not in data["quarters"]]
    if missing:
        st.info(f"No report for this quarter: {'; '.join(missing)}.", icon=":material/info:")
        return
    both, same = pf.against(*_read_all(pair, quarter).values())
    described = known_of(both)
    common = described[described["same"] > 0]
    short = [name.split(", ")[0] for name in pair]
    for column, (label, value, text) in zip(st.columns(4), (
            ("The same in both", f"{same:.0%}", "For every company the smaller of the two weights, added up. 100% would be two equal portfolios."),
            ("Companies in both", str(len(common)), None),
            (short[0], f"{(described['weight_a'] > 0).sum()} companies", None), (short[1], f"{(described['weight_b'] > 0).sum()} companies", None))):
        column.metric(label, value, help=text)
    st.subheader("In both portfolios")
    if common.empty:
        st.caption("They have no company in common.")
    else:
        _show(pd.DataFrame({
            "Ticker": common["ticker"], "Company": common["name"], short[0]: common["weight_a"] * 100, short[1]: common["weight_b"] * 100,
            f"{short[0]} in the quarter": common["change_a"], f"{short[1]} in the quarter": common["change_b"],
            "Rating": common["rating"], GAP: common["gap"] * 100, "Sector": common["sector"]}),
            "two_common", percent=short, words=[f"{s} in the quarter" for s in short], height=520 if len(common) > 13 else "auto")
    for column, name, mine, other in zip(st.columns(2), short, ("weight_a", "weight_b"), ("weight_b", "weight_a")):
        with column:
            st.markdown(f"**Only {name}, ten largest**")
            only = described[(described[mine] > 0) & (described[other] == 0)].nlargest(10, mine)
            if only.empty:
                st.caption("Nothing that the other does not have.")
            else:
                _show(pd.DataFrame({"Ticker": only["ticker"], "Company": only["name"], "Of the portfolio": only[mine] * 100, "Rating": only["rating"]}),
                      f"two_only_{mine}")
    show_chart(sector_figure({short[0]: pf.sector_weights(described, "weight_a"), short[1]: pf.sector_weights(described, "weight_b")}), key=f"{KEY}two_sectors")
    st.caption("Names: % of the portfolio of each. Share classes of a company are added up.")
    symbols: List[str] = described["ticker"].dropna().tolist()
    render_analyze_jump(symbols, f"{KEY}two", described.dropna(subset=["ticker"]).set_index("ticker")["name"].to_dict())
