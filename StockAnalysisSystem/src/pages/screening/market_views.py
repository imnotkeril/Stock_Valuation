"""Tabs of the Market Screener on top of ten years of history: map, styles, screening by history, record (SPEC F65, F68)."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import COLORS, SECTORS, VIZ_SETTINGS
from StockAnalysisSystem.src.pages.screening.market_history import (
    MAX_VALUE_AGE_DAYS,
    market_styles,
    market_table,
    our_values,
    render_loader,
    render_result,
)
from StockAnalysisSystem.src.pages.screening.stock_screener import render_analyze_jump
from StockAnalysisSystem.src.scoring import by_history, record, styles

LOW, MIDDLE, HIGH, NONE = (168, 72, 92), (70, 70, 70), (47, 111, 181), "#1f1f1f"
RATING, MULTIPLE, CHANGE, VALUE = "Rating", "P/E against the sector", "Change in 3 months", "Price against our value"
COLOURS = (RATING, MULTIPLE, CHANGE, VALUE)
#: What the two ends of the colours stand for, in the order red, grey, blue
LEGEND = {
    RATING: ("0", "50", "100: better than every rated company"),
    MULTIPLE: ("twice the middle P/E of the sector or more", "as the middle", "half of it or less"),
    CHANGE: ("-30% or more", "no change", "+30% or more"),
    VALUE: ("price twice our value or more", "price equals our value", "half of our value or less"),
}
MAP_SIZE = 500
MARKS = {styles.PASSED: "✓", styles.FAILED: "✗", styles.NO_DATA: "?"}


# ---------------------------------------------------------------------------
# Map
# ---------------------------------------------------------------------------
def position(cards: pd.DataFrame, choice: str, table: pd.DataFrame, values: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """Place on the colour scale from -1 (red) to 1 (blue), missing without a figure, and the figure as text."""
    price, cap = pd.to_numeric(cards["price"]), pd.to_numeric(cards["market_cap"])
    if choice == RATING:
        figure = pd.to_numeric(cards["rating"])
        return figure / 50 - 1, figure.map("{:.0f} of 100".format, na_action="ignore")
    if choice == MULTIPLE:
        multiple = cap / pd.to_numeric(cards["net_income_0"]).astype(float).where(lambda s: s > 0)
        middle = multiple.groupby(cards["sector"]).transform("median")
        return -np.log2(multiple / middle).clip(-1, 1), multiple.map("P/E {:.1f}".format, na_action="ignore") + middle.map(", sector {:.1f}".format, na_action="ignore")
    if choice == CHANGE:
        figure = pd.to_numeric(cards["return_3m"]).astype(float) if "return_3m" in cards else pd.Series(np.nan, index=cards.index)
        if "change_3m" in table:
            figure = figure.fillna(table["change_3m"].astype(float).reindex(cards.index))
        return (figure / 0.3).clip(-1, 1), figure.map("{:+.0%}".format, na_action="ignore")
    fair = pd.to_numeric(values["fair_value"]).reindex(cards.index).astype(float) if len(values) else pd.Series(np.nan, index=cards.index)
    fair = fair.where(fair > 0)
    return np.log2(fair / price).clip(-1, 1), (price / fair).map("{:.1f}x our value".format, na_action="ignore") + fair.map(" (${:,.2f})".format, na_action="ignore")


def colour(place: Optional[float]) -> str:
    """Red to grey to blue; companies without a figure stay dark."""
    if place is None or pd.isna(place):
        return NONE
    end, share = (HIGH, place) if place >= 0 else (LOW, -place)
    return "#" + "".join(f"{round(m + (e - m) * share):02x}" for m, e in zip(MIDDLE, end))


def market_map(cards: pd.DataFrame, place: pd.Series, text: pd.Series) -> go.Figure:
    """Companies as tiles inside their sectors; the area is the market value."""
    cap = pd.to_numeric(cards["market_cap"])
    sectors = sorted(cards["sector"].unique())
    fig = go.Figure(go.Treemap(
        ids=[*sectors, *cards.index], labels=[*sectors, *cards.index], parents=[""] * len(sectors) + list(cards["sector"]),
        values=[0] * len(sectors) + list(cap / 1e9), branchvalues="remainder", tiling={"pad": 1}, sort=True,
        customdata=[["", "", ""]] * len(sectors) + [[n, f"${v / 1e9:,.1f}B", "No data" if pd.isna(t) else t] for n, v, t in zip(cards["name"], cap, text)],
        marker={"colors": [VIZ_SETTINGS["background"]] * len(sectors) + [colour(p) for p in place], "line": {"width": 0}},
        texttemplate="%{label}<br>%{customdata[2]}", textfont={"color": "#f2f2f2"},
        hovertemplate="<b>%{label}</b> %{customdata[0]}<br>%{customdata[1]}<br>%{customdata[2]}<extra></extra>"))
    fig.update_layout(template="plotly_dark", paper_bgcolor=VIZ_SETTINGS["background"], height=680, margin={"l": 0, "r": 0, "t": 8, "b": 0},
                      font={"family": VIZ_SETTINGS["font_family"], "size": 13})
    return fig


def _legend(choice: str) -> None:
    swatches = "".join(f"<span style='display:inline-block;width:0.9rem;height:0.9rem;background:{colour(p)};margin:0 0.4rem 0 1rem;"
                       f"vertical-align:-0.1rem'></span>{text}" for p, text in zip((-1.0, 0.0, 1.0, None), (*LEGEND[choice], "no data")))
    st.html(f"<div style='font-size:0.85rem;margin-left:-1rem'>{swatches}</div>")


def render_map(listed: pd.DataFrame) -> None:
    """Map of the largest companies of the chosen list."""
    choice = st.segmented_control("Colour", COLOURS, default=RATING, key="ms_tree_colour") or RATING
    shown = listed[pd.to_numeric(listed["market_cap"]) > 0].nlargest(MAP_SIZE, "market_cap")
    if shown.empty:
        st.info("This list has no companies in the snapshot.")
        return
    place, text = position(shown, choice, market_table(), our_values())
    _legend(choice)
    st.plotly_chart(market_map(shown, place, text), theme=None, key="ms_tree", config={"displaylogo": False})
    known = int(place.notna().sum())
    notes = [f"Area: market value. {known} of {len(shown)} companies have this figure, the rest are dark."]
    if len(shown) < len(listed):
        notes.append(f"The {MAP_SIZE} largest of {len(listed):,} are shown.")
    if choice == VALUE:
        notes.append(f"Our value is known for companies that were opened or valued in the last {MAX_VALUE_AGE_DAYS} days; Value the S&P 500 below fills the list.")
    if choice == MULTIPLE:
        notes.append("Middle of the sector: the companies of this list with a profit.")
    if choice == CHANGE and not known:
        notes.append("Load the history on the tab Styles or update the data to get it.")
    st.caption(" ".join(notes) + f" Prices of {listed.attrs.get('as_of')}. Click a sector to open it.")
    render_analyze_jump(shown.index.tolist(), "ms_tree", shown["name"].to_dict())


# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------
def style_table(found: styles.Results, style: str, cards: pd.DataFrame, least: int, rows: int = 200) -> Tuple[pd.DataFrame, int]:
    """Companies of ``cards`` with at least ``least`` checks passed, a column per check, and how many there are in all."""
    summary = found.summary(style).reindex(cards.index)
    fitting = summary[summary["enough"].fillna(False).astype(bool) & (summary["passed"] >= least)]
    order = fitting.assign(share=fitting["passed"] / fitting["checks"], rating=pd.to_numeric(cards["rating"])).sort_values(
        ["share", "rating"], ascending=False, na_position="last")
    lines: List[Dict[str, object]] = []
    for symbol in order.index[:rows]:
        verdict = next(v for v in found.company(symbol) if v.style == style)
        lines.append({"Ticker": symbol, "Name": cards.at[symbol, "name"], "Sector": cards.at[symbol, "sector"],
                      "Passed": f"{verdict.count(styles.PASSED)} of {len(verdict.lines)}", "Rating": cards.at[symbol, "rating"],
                      **{line.check.name: f"{MARKS[line.state]} {line.check.text(line.value)}" for line in verdict.lines}})
    return pd.DataFrame(lines).fillna({c: "" for line in lines for c in line if c != "Rating"}), len(order)


def render_styles(listed: pd.DataFrame) -> None:
    """Companies by style with the figure behind every check."""
    render_result()
    if not render_loader("styles"):
        return
    found = market_styles()
    if found is None:
        return
    name = st.segmented_control("Style", list(styles.STYLES), default="Value", key="ms_style", label_visibility="collapsed") or "Value"
    style = styles.STYLES[name]
    st.markdown(f"**{name}.** {style.looks_for}")
    left, right = st.columns([2, 1])
    sectors = left.multiselect("Sectors", SECTORS, key="ms_style_sectors", placeholder="All sectors")
    most = max(len(checks) for checks in style.checks.values())
    least = right.slider("Checks passed, at least", 1, most, value=most - 1, key=f"ms_style_least_{name}")
    cards = listed[listed["sector"].isin(sectors)] if sectors else listed
    table, count = style_table(found, name, cards, least)
    st.markdown(f"**{count:,} companies** of {len(cards):,} in this list pass {least} checks or more.")
    if table.empty:
        st.info("No company passes so many checks. Lower the number or choose a larger list.")
        return
    st.dataframe(table, hide_index=True, height=520, key="ms_style_table", column_config={
        "Ticker": st.column_config.TextColumn(pinned=True), "Rating": st.column_config.NumberColumn(format="%.0f")})
    notes = [f"✓ passed, ✗ not passed, ? no data. {styles.RULE} A company is listed with data for at least {styles.MIN_COVERAGE:.0%} of the checks. "
             "Banks, other financial companies and real estate have their own checks, so some columns are empty for them."]
    if count > len(table):
        notes.append(f"The first {len(table)} are shown.")
    if name == "Turnaround":
        notes.append("Purchases of insiders are read on the page of a company only.")
    st.caption(" ".join(notes) + " Only companies still listed today. For research and education only, not investment advice.")
    render_analyze_jump(table["Ticker"].tolist(), "ms_style", dict(zip(table["Ticker"], table["Name"])))


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
def _conditions() -> List[by_history.Chosen]:
    names = {key: condition.name for key, condition in by_history.CONDITIONS.items()}
    keys = st.multiselect("Conditions", list(names), default=["revenue_up"], key="ms_past", format_func=names.get, placeholder="Add a condition")
    chosen = []
    for key in keys:
        condition = by_history.CONDITIONS[key]
        years_column, limit_column, text = st.columns([2, 1, 2], vertical_alignment="center")
        years = years_column.slider(f"{condition.name}: years in a row", by_history.MIN_YEARS, by_history.MAX_YEARS, 5, key=f"ms_past_years_{key}")
        limit = None
        if condition.adjustable:
            limit = limit_column.number_input("Limit, %", -50.0, 200.0, condition.limit * 100, step=1.0, key=f"ms_past_limit_{key}") / 100
        text.caption(condition.how)
        chosen.append(by_history.Chosen(key, years, limit))
    return chosen


def render_by_history(listed: pd.DataFrame) -> None:
    """Companies that met every condition in each of the last years."""
    if not render_loader("past"):
        return
    chosen = _conditions()
    if not chosen:
        st.info("Add at least one condition.")
        return
    table = market_table()
    table = table.loc[table.index.intersection(listed.index)]
    if table.empty:
        st.info("This list has no companies with annual reports.")
        return
    state, gaps = by_history.screen(table, chosen)
    met = listed.loc[state.index[state["state"] == by_history.MET]].sort_values(["rating", "market_cap"], ascending=False, na_position="last")
    st.markdown(f"**{len(met):,} companies** of {len(table):,} meet: {'; '.join(one.text for one in chosen)}.")
    if met.empty:
        st.info("No company meets all of this. Take fewer years or a lower limit.")
    else:
        st.dataframe(pd.DataFrame({
            "Ticker": met.index, "Name": met["name"], "Sector": met["sector"], "Rating": met["rating"],
            "Market cap ($B)": pd.to_numeric(met["market_cap"]) / 1e9, "Last fiscal year": met["fiscal_year_end"]}), hide_index=True, height=420,
            key="ms_past_table", column_config={"Rating": st.column_config.NumberColumn(format="%.0f"), "Market cap ($B)": st.column_config.NumberColumn(format="%.1f")})
        render_analyze_jump(met.index.tolist(), "ms_past", met["name"].to_dict())
    if len(gaps):
        with st.expander(f"Left out because of a gap: {len(gaps)}"):
            st.caption("No known year speaks against these companies, but a year without a figure never counts as met. Young companies, changes of the "
                       "accounts and figures filed under another name are the usual reasons.")
            st.dataframe(pd.DataFrame({"Ticker": gaps.index, "Name": listed["name"].reindex(gaps.index), "Missing": gaps["missing"]}),
                         hide_index=True, key="ms_past_gaps", column_config={"Missing": st.column_config.TextColumn(width="large")})
    st.caption(f"{len(listed) - len(table)} companies of this list have no usable annual reports at SEC, mostly foreign ones. Fiscal years from SEC, dividends by calendar "
               "year from Yahoo Finance. Only companies still listed today.")


# ---------------------------------------------------------------------------
# Record
# ---------------------------------------------------------------------------
def record_figure(rows: pd.DataFrame) -> go.Figure:
    """Best and worst fifth next to each other, the average of all as a line."""
    years = rows["year"].astype(str)
    fig = go.Figure([
        go.Bar(x=years, y=rows["worst"], name="Worst 20% of the rating", marker_color="#a8485c", hovertemplate="Worst 20%: %{y:+.1%}<extra></extra>"),
        go.Bar(x=years, y=rows["best"], name="Best 20% of the rating", marker_color=COLORS["info"], hovertemplate="Best 20%: %{y:+.1%}<extra></extra>"),
        go.Scatter(x=years, y=rows["average"], name="All rated companies", mode="markers", marker={"color": VIZ_SETTINGS["text_color"], "symbol": "line-ew-open", "size": 22},
                   hovertemplate="All: %{y:+.1%}<extra></extra>")])
    fig.update_layout(template="plotly_dark", paper_bgcolor=VIZ_SETTINGS["background"], plot_bgcolor=VIZ_SETTINGS["background"], height=420, barmode="group",
                      hovermode="x unified", legend={"orientation": "h", "y": 1.1}, margin={"l": 10, "r": 10, "t": 40, "b": 10}, yaxis={"tickformat": ".0%"},
                      font={"family": VIZ_SETTINGS["font_family"], "color": VIZ_SETTINGS["text_color"], "size": 13})
    fig.update_xaxes(type="category", showgrid=False)
    return fig


def verdict_text(found: Dict[str, float]) -> str:
    """What the record says in two sentences, whichever way it went."""
    gap = found["best"] - found["worst"]
    first = f"The best fifth was ahead of the worst in {found['ahead']} of {found['years']} years."
    if gap <= 0 or found["ahead"] * 2 <= found["years"]:
        return first + " In this test a high rating did not mean a higher return in the next year."
    return first + " The lead is small against its swings, so do not count on it."


def render_record() -> None:
    """Did the rating work: next-year return by year."""
    table = record.load()
    if table.empty:
        st.info("The file with the record of the rating is missing.")
        return
    st.subheader(record.SURVIVORS)
    st.markdown("Companies that went bankrupt or were taken over are missing. That flatters weak companies most, so the rating may have done better than this chart shows.")
    sample = st.segmented_control("Companies", list(record.SAMPLES), default="top 1000", format_func=record.SAMPLES.get, key="ms_record_sample") or "top 1000"
    rows = table[table["sample"] == sample]
    found = record.summary(rows)
    columns = st.columns(3)
    columns[0].metric("Best 20%, average year", f"{found['best']:+.1%}")
    columns[1].metric("Worst 20%, average year", f"{found['worst']:+.1%}")
    columns[2].metric("All rated, average year", f"{found['average']:+.1%}")
    st.markdown(f"**{verdict_text(found)}**")
    st.plotly_chart(record_figure(rows), theme=None, key="ms_record_chart", config={"displaylogo": False})
    with st.expander("Table"):
        st.dataframe(rows.drop(columns="sample").rename(columns={"year": "Year", "companies": "Companies", "worst": "Worst 20%", "average": "All", "best": "Best 20%"})
                     .style.format({"Worst 20%": "{:+.1%}", "All": "{:+.1%}", "Best 20%": "{:+.1%}"}), hide_index=True, key="ms_record_table")
    st.caption("The rating of 31 December with the reports known on that day and the total return of the next 252 trading days; each group is an equal-weighted average, "
               "extreme returns are capped at the 1st and 99th percentile. The expected growth of earnings has no history and is missing. Past results say nothing certain about the future.")


def style_names(found: styles.Results, symbols: Sequence[str]) -> pd.Series:
    """Names of the styles every company fits, for the table of companies."""
    fits = pd.DataFrame({name: found.summary(name)["fits"] for name in styles.STYLES})
    return fits.apply(lambda row: ", ".join(row.index[row.astype(bool)]), axis=1).reindex(symbols)
