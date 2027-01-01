"""Brokers tab of the Opinions section: targets firm by firm, their record, changes of the estimates (SPEC F55)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src.config import COLORS, VIZ_SETTINGS
from StockAnalysisSystem.src.pages.company_analysis.charts import show_chart, style_figure
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import fmt_pct, fmt_price, latest_close
from StockAnalysisSystem.src.pages.company_analysis.sector_valuation import base_valuation
from StockAnalysisSystem.src.utils import broker_targets, consensus
from StockAnalysisSystem.src.utils.data_loader import DataLoader
from StockAnalysisSystem.src.utils.financial_data import format_large_number, to_float

KEY = "op_brokers_"
#: Yahoo has targets from 2012 on
HISTORY_START = "2012-01-01"
CHART_YEARS = 5
AGES = {"Last 12 months": 12, "Last 6 months": 6, "Last 3 months": 3, "All, also older ones": None}


def load_brokers(ticker: str) -> Dict[str, Any]:
    """Targets, prices and outcomes of the company, computed once per session: ``payload, prices, history, outcomes``."""
    stored = st.session_state.get(f"{KEY}memo") or {}
    if stored.get("ticker") != ticker:
        loader = DataLoader()
        payload = loader.get_broker_history(ticker)
        prices = loader.get_historical_prices(ticker, HISTORY_START) if payload.get("grades") else pd.DataFrame()
        history = broker_targets.target_history(payload, prices)
        stored = {"ticker": ticker, "payload": payload, "prices": prices, "history": history,
                  "outcomes": broker_targets.outcomes(history, prices)}
        if payload:  # a failed download is tried again on the next look
            st.session_state[f"{KEY}memo"] = stored
    return stored


def price_and_value(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any],
                    price_data: pd.DataFrame) -> Dict[str, Any]:
    """``price``, our ``fair`` value and the ``base`` valuation they come from."""
    base = base_valuation(ticker, financial_data, company_info)
    return {"base": base, "price": to_float(base.get("current_price")) or latest_close(price_data),
            "fair": to_float(base.get("value_per_share"))}


# ---------------------------------------------------------------------------
# Tables and chart
# ---------------------------------------------------------------------------
def filter_targets(current: pd.DataFrame, record: pd.DataFrame, months: Optional[int], only_changes: bool,
                   only_record: bool, today: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Rows of the table after the three filters."""
    out = current
    if months:
        out = out[out["date"] >= (today or pd.Timestamp.now()).normalize() - pd.DateOffset(months=months)]
    if only_changes:
        out = out[out["change"].notna() & (out["change"].abs() > 1e-9)]
    if only_record:
        out = out[out["firm"].isin(record["firm"])]
    return out


def targets_table(current: pd.DataFrame, record: pd.DataFrame) -> pd.DataFrame:
    """The columns of the screen; percentages as numbers so that they sort."""
    known = record.set_index("firm")
    number = lambda values: pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(float)  # noqa: E731
    table = pd.DataFrame({
        "Firm": current["firm"].to_numpy(), "Date": current["date"].dt.date.to_numpy(),
        "Grade": current["grade"].fillna("No data").to_numpy(), "Old target": number(current["old_target"].to_numpy()),
        "New target": number(current["target"].to_numpy()), "Change": number(current["change"].to_numpy()) * 100,
        "To price": number(current["to_price"].to_numpy()) * 100, "To our value": number(current["to_value"].to_numpy()) * 100,
        "Usual miss": number(current["firm"].map(known["error"]).to_numpy()) * 100,
        "Miss if price stays": number(current["firm"].map(known["no_change"]).to_numpy()) * 100})
    if current["stale"].any():
        table["Status"] = current["stale"].map({True: "Older than 12 months", False: "Current"}).to_numpy()
    return table


def styled_targets(table: pd.DataFrame) -> Any:
    """Money and percentages as text on the screen; the cells stay numbers for sorting."""
    return (table.style.format("${:,.2f}", subset=["Old target", "New target"])
            .format("{:+.1f}%", subset=["Change", "To price", "To our value"])
            .format("{:.0f}%", subset=["Usual miss", "Miss if price stays"]))


def targets_figure(prices: pd.DataFrame, history: pd.DataFrame, today: Optional[pd.Timestamp] = None) -> go.Figure:
    """Price, every target as a point on its day and the middle target, last five years."""
    start = (today or pd.Timestamp.now()).normalize() - pd.DateOffset(years=CHART_YEARS)
    if len(prices):
        start = min(start, prices.index[-1].tz_localize(None) - pd.DateOffset(years=1))
    close = prices["Close"].copy() if len(prices) else pd.Series(dtype=float)
    if len(close):
        close.index = pd.DatetimeIndex(close.index).tz_localize(None)
        close = close[close.index >= start]
    given = history[history["target"].notna() & (history["date"] >= start)]
    middle = broker_targets.median_path(history, start)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=given["date"], y=given["target"], mode="markers", name="Target of one firm",
                             marker={"color": COLORS["info"], "size": 6, "opacity": 0.45}, text=given["firm"],
                             hovertemplate="%{text}: $%{y:,.2f}<br>%{x|%Y-%m-%d}<extra></extra>"))
    fig.add_trace(go.Scatter(x=close.index, y=close, mode="lines", name="Price",
                             line={"color": VIZ_SETTINGS["text_color"], "width": 1.6}))
    fig.add_trace(go.Scatter(x=middle.index, y=middle, mode="lines", name="Middle target",
                             line={"color": COLORS["warning"], "width": 2.2}))
    style_figure(fig, title="Targets and the price", height=420, yaxis_title="Price (USD)", hovermode="closest")
    return fig


def record_sentence(everyone: Dict[str, Any]) -> str:
    """The record of all firms together in one sentence."""
    verdict = ("closer to the later price than" if everyone["better"] else "no closer to the later price than")
    return (f"**{everyone['targets']} targets of {everyone['firms']} firms** since {everyone['since']:%Y} are older than a year. "
            f"Twelve months later the price was usually **{everyone['error']:.0%}** away from the target, and "
            f"{everyone['no_change']:.0%} away from the price of the day the target was given. So the targets were {verdict} "
            f"\"the price does not change\". The price touched {everyone['touched']:.0%} of the targets within the year.")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def render_brokers(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any],
                   price_data: pd.DataFrame) -> None:
    """Consensus, targets with their record, estimates."""
    own = price_and_value(ticker, financial_data, company_info, price_data)
    _render_consensus(ticker, own["price"], own["fair"])
    with st.spinner("Loading broker targets..."):
        data = load_brokers(ticker)
    _render_targets(ticker, data, own["price"], own["fair"])
    _render_estimates(ticker, data["payload"])


def _render_consensus(ticker: str, price: Optional[float], fair_value: Optional[float]) -> None:
    st.subheader("Analyst consensus")
    summary = consensus.summarize(DataLoader().get_company_extras(ticker).get("analyst"), price, fair_value)
    if not summary:
        st.caption(f"No analyst targets or ratings are available for {ticker}.")
        return
    columns = st.columns(4)
    columns[0].metric("Mean target", fmt_price(summary["targets"]["mean"]),
                      delta=None if summary["target_upside"] is None
                      else f"{fmt_pct(summary['target_upside'], signed=True)} to price", delta_color="off")
    columns[1].metric("Our fair value", fmt_price(fair_value),
                      delta=None if summary["fair_value_upside"] is None
                      else f"{fmt_pct(summary['fair_value_upside'], signed=True)} to price", delta_color="off")
    columns[2].metric("Mean rating", summary["rating"] or "N/A",
                      help=f"{summary['rating_mean']:.1f} on a scale from 1 (strong buy) to 5 (strong sell)."
                      if summary["rating_mean"] else None)
    columns[3].metric("Analysts", summary["analysts"] or "N/A")
    if summary["counts"]:
        st.markdown("Ratings: " + ", ".join(f"{label} **{n}**" for label, n in summary["counts"].items()) + ".")
    if summary["thin"]:
        st.info(f"Only {summary['analysts']} analysts cover {ticker}: the average depends on single opinions.")
    st.caption("External opinion collected by Yahoo Finance. Targets usually look 12 months ahead, tend to be "
               "optimistic and follow the price. They are not used in our fair value or rating.")


def _render_targets(ticker: str, data: Dict[str, Any], price: Optional[float], fair_value: Optional[float]) -> None:
    st.subheader("Targets by firm")
    current = broker_targets.current_targets(data["history"], price, fair_value)
    if current.empty:
        st.caption(f"Yahoo Finance lists no price target of a single firm for {ticker}.")
        return
    record = broker_targets.record(data["outcomes"])
    left, middle, right = st.columns(3, vertical_alignment="bottom")
    age = left.selectbox("Age of the target", list(AGES), key=f"{KEY}age")
    only_changes = middle.checkbox("Only changed targets", key=f"{KEY}changes")
    only_record = right.checkbox("Only firms with a record", key=f"{KEY}record",
                                 help=f"At least {broker_targets.MIN_RECORD} targets on this company older than a year.")
    shown = filter_targets(current, record, AGES[age], only_changes, only_record)
    if shown.empty:
        st.caption("No target passes these filters.")
    else:
        st.dataframe(styled_targets(targets_table(shown, record)), hide_index=True, width="stretch", key=f"{KEY}table",
                     placeholder="No data")
    st.caption("The last target of every firm. Targets older than 12 months are out of the middle target. All figures are "
               "on today's share basis (after splits). Usual miss: distance between the earlier targets of the firm on this "
               "company and the price 12 months later, next to the same distance if the price had not moved; it "
               f"needs {broker_targets.MIN_RECORD} earlier targets.")

    everyone = broker_targets.record_of_all(data["outcomes"])
    st.markdown("**How often the targets came true**")
    if everyone is None:
        st.caption(f"Little history: fewer than {broker_targets.MIN_RECORD} targets are older than a year.")
    else:
        st.markdown(record_sentence(everyone))
        st.caption("Most targets lie above the price, so in years of rising prices they look better than they are. "
                   "\"Usually\" is the median: half of the targets missed by more.")
        if not record.empty:
            with st.expander(f"Record of {len(record)} firms"):
                st.dataframe(_record_table(record), hide_index=True, width="stretch", key=f"{KEY}record_table", placeholder="No data",
                             column_config={c: st.column_config.NumberColumn(format="%.0f%%") for c in
                                            ("Usual miss", "Miss if the price stays", "Targets reached")})
    show_chart(targets_figure(data["prices"], data["history"]), key=f"{KEY}chart")


def _record_table(record: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"Firm": record["firm"], "Targets": record["targets"], "Since": record["since"].dt.year.astype(str),
                         "Usual miss": record["error"] * 100, "Miss if the price stays": record["no_change"] * 100,
                         "Targets reached": record["touched"] * 100,
                         "Closer than \"the price stays\"": record["better"].map({True: "Yes", False: "No"})})


def _render_estimates(ticker: str, payload: Dict[str, Any]) -> None:
    st.subheader("How the estimates change")
    changes, revenue = broker_targets.estimate_changes(payload), broker_targets.revenue_estimates(payload)
    if not changes and not revenue:
        st.caption(f"No estimates are available for {ticker}.")
        return
    if changes:
        st.markdown("**Earnings per share expected**")
        st.dataframe(pd.DataFrame(_eps_rows(changes)), hide_index=True, width="stretch", key=f"{KEY}eps")
    if revenue:
        st.markdown("**Revenue expected**")
        st.dataframe(pd.DataFrame([{
            "Period": r["period"], "Average": format_large_number(r["average"]), "Lowest": format_large_number(r["low"]),
            "Highest": format_large_number(r["high"]), "Growth to the year before": fmt_pct(r["growth"], signed=True),
            "Analysts": str(r["analysts"] or "No data")} for r in revenue]), hide_index=True, width="stretch",
            key=f"{KEY}revenue")
    currencies = sorted({r["currency"] for r in changes + revenue if r["currency"]})
    st.caption(f"Averages of analyst estimates from Yahoo Finance{', in ' + ', '.join(currencies) if currencies else ''}. "
               "Up and down: number of analysts who changed their estimate in the last 30 days.")


def _eps_rows(changes: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    def text(value: Optional[float]) -> str:
        return "No data" if value is None else f"{value:.2f}"

    return [{"Period": r["period"], **{f"{days} days ago": text(r["eps"][days]) for days in (90, 60, 30, 7)},
             "Now": text(r["eps"][0]), "Change in 90 days": fmt_pct(r["change_90"], signed=True),
             "Up, 30 days": text_count(r["up_30"]), "Down, 30 days": text_count(r["down_30"])} for r in changes]


def text_count(value: Optional[int]) -> str:
    return "No data" if value is None else str(value)
