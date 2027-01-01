"""Tab CEO Pay of the Management section: pay against the return of the shares and net income (SPEC F61)."""

from __future__ import annotations

from typing import Any, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from StockAnalysisSystem.src.config import COLORS, VIZ_SETTINGS
from StockAnalysisSystem.src.pages.company_analysis.charts import NEGATIVE, POSITIVE, show_chart, style_figure
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import fmt_money, plain_text
from StockAnalysisSystem.src.utils import proxy_pay

KEY = "sh_pay_"
NONE = "No data"


def _pay(ticker: str) -> Optional[proxy_pay.Pay]:
    """Read once per company and session."""
    stored = st.session_state.get(f"{KEY}memo") or {}
    if stored.get("ticker") != ticker:
        stored = {"ticker": ticker, "pay": proxy_pay.get_pay(ticker)}
        st.session_state[f"{KEY}memo"] = stored
    return stored["pay"]


def _labels(index: pd.Index) -> List[str]:
    return [f"{end:%b %Y}" for end in index]


def pay_chart(pay: proxy_pay.Pay) -> go.Figure:
    """Three charts under one another with the same years: pay, $100 in the shares, net income."""
    total, years = pay.totals.reindex(pay.years.index), pay.years
    labels = _labels(years.index)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.09, row_heights=[0.4, 0.34, 0.26],
                        subplot_titles=("Pay, USD millions", "$100 put into the shares before the first year", "Net income, USD billions"))
    for column, name, color in (("awarded", "Awarded", COLORS["info"]), ("paid", "Actually paid", COLORS["warning"])):
        fig.add_trace(go.Bar(x=labels, y=total[column] / 1e6, name=name, marker_color=color,
                             hovertemplate=name + ": $%{y:,.1f}M<extra></extra>"), row=1, col=1)
    for column, name, color in (("return", "The company", COLORS["primary"]), ("peer_return", "Its peer group", VIZ_SETTINGS["text_color"])):
        if years[column].notna().any():
            fig.add_trace(go.Scatter(x=labels, y=years[column], name=name, mode="lines+markers", line={"color": color, "width": 2},
                                     hovertemplate=name + ": $%{y:,.0f}<extra></extra>"), row=2, col=1)
    income = years["net_income"] / 1e9
    fig.add_trace(go.Bar(x=labels, y=income, name="Net income", showlegend=False, marker_color=[NEGATIVE if v < 0 else POSITIVE for v in income],
                         hovertemplate="Net income: $%{y:,.2f}B<extra></extra>"), row=3, col=1)
    style_figure(fig, height=640)
    fig.update_xaxes(type="category")
    fig.update_xaxes(showticklabels=True, row=3, col=1)
    fig.update_layout(legend={"orientation": "h", "y": -0.07, "yanchor": "top", "x": 0, "xanchor": "left"}, margin={"t": 40, "b": 70})
    return fig


def _change(first: float, last: float) -> Optional[float]:
    return last / first - 1 if first > 0 and last > 0 else None


def same_way(pay: pd.Series, result: pd.Series) -> Optional[tuple]:
    """In how many years pay and result moved in the same direction: ``(years, all years)``; None with fewer than three."""
    steps = pd.DataFrame({"pay": pay, "result": result}).dropna().diff().dropna()
    return (int((steps["pay"] * steps["result"] > 0).sum()), len(steps)) if len(steps) >= 3 else None


def summary(pay: proxy_pay.Pay) -> List[str]:
    """What the table says, in sentences."""
    total, years, out = pay.totals, pay.years, []
    awarded = total["awarded"].dropna()
    if len(awarded):
        last = f"For the year to {awarded.index[-1]:%b %d, %Y} {fmt_money(awarded.iloc[-1])} was awarded"
        paid = total["paid"].get(awarded.index[-1])
        out.append(last + (f", {fmt_money(paid)} counted as actually paid." if paid is not None and not pd.isna(paid) else "."))
    returns = years[["return", "peer_return"]].dropna()
    if len(returns):
        own, peers = returns.iloc[-1]
        out.append(f"$100 in the shares became ${own:,.0f} in {len(years)} years, in the peer group ${peers:,.0f}.")
    income = years["net_income"].reindex(awarded.index).dropna()
    if len(awarded) >= 2 and len(income) >= 2 and income.index[0] == awarded.index[0] and income.index[-1] == awarded.index[-1]:
        pay_change, income_change = _change(awarded.iloc[0], awarded.iloc[-1]), _change(income.iloc[0], income.iloc[-1])
        people = pay.chiefs.groupby("end").size()
        alone = people[awarded.index[0]] == people[awarded.index[-1]] == 1  # the pay of two people is not a raise
        if None not in (pay_change, income_change) and alone:
            out.append(f"Since the first year awarded pay changed by {pay_change:+.0%}, net income by {income_change:+.0%}.")
    if moved := same_way(total["awarded"], years["net_income"]):
        out.append(f"Awarded pay and net income moved the same way in {moved[0]} of {moved[1]} years.")
    return out


def pay_table(pay: proxy_pay.Pay) -> pd.DataFrame:
    """Years newest first; a year with two chief executives has two rows."""
    def dollars(value: Any) -> str:
        return NONE if pd.isna(value) else f"${value:,.0f}"

    rows = []
    for chief in pay.chiefs.iloc[::-1].to_dict("records"):
        year = pay.years.loc[chief["end"]]
        rows.append({"Fiscal year to": f"{chief['end']:%b %d, %Y}", "Chief executive": "" if chief["name"] == "Chief executive" else chief["name"],
                     "Awarded": fmt_money(chief["awarded"]) if not pd.isna(chief["awarded"]) else NONE,
                     "Actually paid": fmt_money(chief["paid"]) if not pd.isna(chief["paid"]) else NONE,
                     "$100 in the shares": dollars(year["return"]), "$100 in the peer group": dollars(year["peer_return"]),
                     "Net income": NONE if pd.isna(year["net_income"]) else fmt_money(year["net_income"])})
    return pd.DataFrame(rows)


def render_pay(ticker: str) -> None:
    """Pay of the chief executive against results. Context only, nothing is scored."""
    st.subheader("Pay of the chief executive")
    with st.spinner("Reading the proxy statement..."):
        pay = _pay(ticker)
    if pay is None:
        st.info(f"{NONE}: no proxy statement of this company with a tagged table of pay against results was found at SEC. Foreign companies "
                "do not file one, and companies new to the stock market have to show the table only later.")
        return
    for text in summary(pay):
        st.markdown("- " + plain_text(text))
    show_chart(pay_chart(pay), key=f"{KEY}chart")
    table = pay_table(pay)
    st.dataframe(table, hide_index=True, width="stretch", key=f"{KEY}table")
    if (pay.chiefs.groupby("end").size() > 1).any():
        st.caption("In a year with more than one chief executive the chart adds their pay up. A leaving or arriving one often gets a one-off award.")
    if not table["Chief executive"].ne("").all():
        st.caption("An empty name: the document does not tag it for that year.")
    st.caption("Awarded: salary, bonus and share awards at their value on the day of the award. Actually paid: an SEC formula, not money received; "
               "it counts share awards at their value at the end of the year, so it rises and falls with the share price and can be negative. The "
               "peer group is chosen by the company.")
    st.caption(f"Source: [proxy statement filed {pay.filed}]({pay.url}); net income from the annual reports. Not scored; for research and "
               "education only, not investment advice.")
