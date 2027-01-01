"""
Passport: the first section of Company Analysis, the whole company on one screen (SPEC F54).

Every figure comes from the function that the detailed section uses, so the two can not differ. A block returns its
``data`` (for reports and comparisons) and its ``lines`` (Markdown); a click on its title opens the section.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from StockAnalysisSystem.src import navigation as nav
from StockAnalysisSystem.src.config import COLORS, VIZ_SETTINGS
from StockAnalysisSystem.src.models import implied
from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.models.thesis import BROKEN
from StockAnalysisSystem.src.pages.company_analysis.charts import show_chart, style_figure
from StockAnalysisSystem.src.pages.company_analysis.events_panel import load_events
from StockAnalysisSystem.src.pages.company_analysis.expectations_panel import (
    price_answers,
    share_text,
    show_value,
    size_share,
)
from StockAnalysisSystem.src.pages.company_analysis.journal_panel import STORE_ERRORS, badges
from StockAnalysisSystem.src.pages.company_analysis.opinions.brokers_panel import load_brokers, price_and_value
from StockAnalysisSystem.src.pages.company_analysis.opinions.investors_panel import owner_count, read_positions
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import (
    canonical_sector,
    fmt_pct,
    fmt_price,
    get_statement,
    is_quarterly,
    item_series,
    plain_text,
    render_section,
)
from StockAnalysisSystem.src.pages.company_analysis.rating_panel import find_rating, metric_table
from StockAnalysisSystem.src.pages.company_analysis.red_flags_panel import count_states, known_flags, shown_checks
from StockAnalysisSystem.src.pages.company_analysis.sector_valuation import base_valuation
from StockAnalysisSystem.src.pages.company_analysis.style_panel import company_styles, short_text
from StockAnalysisSystem.src.scoring import styles
from StockAnalysisSystem.src.scoring.scorecard import BLOCK_LABELS, BLOCKS, MIN_COVERAGE
from StockAnalysisSystem.src.utils import broker_targets, journal
from StockAnalysisSystem.src.utils.financial_data import to_float
from StockAnalysisSystem.src.valuation.accuracy import method_agreement, typical_range, weighted_values

KEY = "pass_"
SHOWN_METRICS = 3
SHOWN_FLAGS = 3
PERCENT = " (%)"  # ending of the metric names of the rating
OURS, BROKERS = "Our model", "Brokers"
#: Small text and narrow gaps: the page has to fit on a screen of 1440x900
CSS = """<style>
.st-key-pass_page {gap: 0.6rem}
.st-key-pass_page [data-testid="stColumn"] {min-width: 10.5rem}
.st-key-pass_page [data-testid="stVerticalBlock"] {gap: 0.15rem}
.st-key-pass_page [data-testid="stMarkdownContainer"] p {font-size: 0.85rem; line-height: 1.35; margin-bottom: 0.25rem}
.st-key-pass_page [data-testid="stMarkdownContainer"] {margin-bottom: 0}
[class*="st-key-pass_card"] {padding: 0.55rem 0.8rem}
.st-key-pass_page button {min-height: 1.5rem; padding: 0}
.st-key-pass_page button p {font-size: 0.95rem !important; font-weight: 600; margin: 0 !important}
.pass-value {font-size: 1.9rem; font-weight: 600; line-height: 1.2}
.pass-row {display: flex; align-items: center; gap: 0.5rem; font-size: 0.8rem; line-height: 1.15}
.pass-row span:first-child {flex: 0 0 6.9rem}
.pass-row span:last-child {flex: 0 0 1.4rem; text-align: right}
.pass-track {flex: 1; height: 0.45rem; border-radius: 0.25rem; background: rgba(255, 255, 255, 0.10)}
.pass-bar {height: 100%; border-radius: 0.25rem}
</style>"""


@dataclass
class Block:
    """One field of the passport: figures, text and the place with the details."""

    title: str
    place: Tuple[str, ...]
    lines: List[str] = field(default_factory=list)
    data: Dict[str, Any] = field(default_factory=dict)


def _money(text: str) -> str:
    return text.replace("$", "\\$")


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------
def value_block(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any], price_data: pd.DataFrame) -> Block:
    """Our value, the range of the methods, the label and how far to trust it."""
    own = price_and_value(ticker, financial_data, company_info, price_data)
    base, fair, price = own["base"], own["fair"], own["price"]
    label = base.get("recommendation") or {}
    methods = weighted_values(base)
    block = Block("Fair value", ("Valuation", "Summary"), data={
        "price": price, "fair": fair, "label": label.get("label"), "confidence": label.get("confidence"),
        "low": min(methods.values(), default=None), "high": max(methods.values(), default=None), "methods": len(methods),
        "usual": typical_range(fair, canonical_sector(company_info, financial_data))})
    if fair is None:
        failed = [f"{m.get('method', key)}: {m['error']}" for key, m in (base.get("valuation_methods") or {}).items()
                  if m.get("error")]
        block.lines = ["**No fair value.** " + plain_text(label.get("rationale") or "The model could not value this company."),
                       *(plain_text(text) for text in failed[:2])]
        return block
    gap = f", {fmt_pct(fair / price - 1, signed=True)} to the price of {fmt_price(price)}" if price else ""
    block.lines.append(_money(f"<span class='pass-value'>{fmt_price(fair)}</span>{gap}"))
    trap = rf.value_trap(known_flags(ticker, financial_data, company_info)[0], fair, price)
    if label.get("label"):
        sure = f", confidence {label['confidence'].lower()}" if label.get("confidence") else ""
        block.lines.append(f"<span style='color:{label.get('color', '#9e9e9e')}'>**{label['label']}**</span>{sure}"
                           + (" :orange-badge[Possible value trap]" if trap else ""))
    agreement = method_agreement(base)
    if agreement:
        spread = f" {fmt_price(block.data['low'])} to {fmt_price(block.data['high'])}" if len(methods) > 1 else ""
        block.lines.append(_money(f":{agreement['color']}-badge[{agreement['label']}]{spread}"))
    if block.data["usual"]:
        block.lines.append(":gray[Pale green bar: the usual miss of our values in this sector]")
    return block


def needs_block(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> Block:
    """The assumption the market price needs, next to ours and to the past."""
    block = Block("What the price needs", ("Valuation", "Expectations"))
    income = get_statement(financial_data, "income_statement")
    if is_quarterly(income.columns):
        block.lines = ["Choose annual financial statements in the sidebar: this needs full years."]
        return block
    answers = price_answers(ticker, financial_data, company_info)
    if not answers:
        block.lines = ["No market price, or no method of this company depends on growth or return."]
        return block
    answer = answers[0]
    block.data = {"kind": answer.kind, "needed": answer.needed, "ours": answer.base, "problem": answer.problem}
    if answer.problem:
        block.lines = [plain_text(answer.problem)]
        return block
    block.lines = [f"{answer.label}: **{show_value(answer, answer.needed)}**", f"Our model: {show_value(answer, answer.base)}"]
    if answer.kind == "growth":
        past = implied.past_growth(item_series(income, "revenue"))
        years = next((y for y in (5, 3) if past.get(y) is not None), None)
        if years:
            block.data["past"] = {"years": years, "growth": past[years]}
            block.lines.append(f"Last {years} years: {fmt_pct(past[years])} a year")
        if found := size_share(answer, implied.latest_revenue(financial_data)):
            years, rate = found
            block.data["share"] = {"years": years, "share": rate["share"], "growth": answer.needed_average[years]}
            block.lines.append(f"{fmt_pct(answer.needed_average[years])} a year over {years} years: **{share_text(rate['share'])}** "
                               "of companies of this size did it")
    fair = to_float(base_valuation(ticker, financial_data, company_info).get("value_per_share"))
    if fair and answer.base_value and (answer.base_value > answer.price) != (fair > answer.price):
        block.lines.append(_money(f"By one method, {answer.method}, which alone gives {fmt_price(answer.base_value)}"))
    return block


def flags_block(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> Block:
    """Counters of the red flags and the names of the serious ones."""
    flags, full = known_flags(ticker, financial_data, company_info)
    counts = count_states(flags, full)
    serious = [c.name for c in shown_checks(flags, full)[0] if flags.current(c.key).state == rf.SERIOUS]
    block = Block("Red flags", ("Risk", "Red Flags"), data={**counts, "names": serious, "full": full})
    if not flags.ends and not full:
        block.lines = ["No annual statements to check."]
        return block
    colors = {rf.SERIOUS: "red", rf.WATCH: "orange"}
    block.lines = [", ".join(f":{colors[s]}[**{n}** {s}]" if n and s in colors else f"**{n}** {s}" for s, n in counts.items())]
    if serious:
        more = f" and {len(serious) - SHOWN_FLAGS} more" if len(serious) > SHOWN_FLAGS else ""
        block.lines.append(f"Serious: {', '.join(serious[:SHOWN_FLAGS])}{more}")
    block.lines.append("With SEC documents" if full else "Annual statements only")
    return block


def _score_row(name: str, score: float, color: str) -> str:
    return (f"<div class='pass-row'><span>{name}</span><div class='pass-track'><div class='pass-bar' "
            f"style='width:{score:.0f}%;background:{color}'></div></div><span>{score:.0f}</span></div>")


def rating_block(ticker: str) -> Block:
    """Overall rating and its seven blocks, 100 is best."""
    block = Block("Rating", ("Overview",))
    cards, symbol, problem = find_rating(ticker)
    if symbol is None:
        block.lines = [_money(problem)]
        return block
    row = cards.loc[symbol]
    scores = {name: float(row[name]) for name in BLOCKS if pd.notna(row[name])}
    block.data = {"rating": to_float(row["rating"]), "sector_rating": to_float(row["sector_rating"]), **scores}
    if block.data["rating"] is None:
        block.lines = [f"Not rated: {row['coverage']:.0%} of the metrics are available, {MIN_COVERAGE:.0%} are needed."]
    else:
        block.lines = [f"**{row['rating']:.0f}** of 100, **{row['sector_rating']:.0f}** in the sector"]
    block.lines.append("".join(_score_row(BLOCK_LABELS[name], score, COLORS["info"]) for name, score in scores.items()))
    return block


def standing(table: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    The metrics with the best and the worst place in the sector. A metric in the better half is never called weak and the
    other way round, so there can be fewer than three.
    """
    known = table.dropna(subset=["Value", "Sector"])
    return (known[known["Sector"] > 50].sort_values("Sector", ascending=False, kind="stable").head(SHOWN_METRICS),
            known[known["Sector"] < 50].sort_values("Sector", kind="stable").head(SHOWN_METRICS))


def metric_text(name: str, value: float) -> str:
    """``Operating margin 31.2%`` from the name and the value of the table behind the rating."""
    return f"{name.removesuffix(PERCENT)} **{value:,.1f}%**" if name.endswith(PERCENT) else f"{name} **{value:,.2f}**"


def standing_blocks(ticker: str) -> Tuple[Block, Block]:
    """Strongest and weakest metrics against the sector."""
    strong, weak = Block("Strongest metrics", ("Overview",)), Block("Weakest metrics", ("Overview",))
    cards, symbol, _ = find_rating(ticker)
    if symbol is None:
        strong.lines = weak.lines = ["No data: the company is not in the rated universe."]
        return strong, weak
    for block, rows in zip((strong, weak), standing(metric_table(cards, symbol))):
        block.data = {"rows": rows[["Metric", "Value", "Sector"]].to_dict("records")}
        block.lines = [f"{metric_text(r['Metric'], r['Value'])} ({r['Sector']:.0f})" for r in block.data["rows"]]
        block.lines = block.lines or ["None in this half of the sector"]
    return strong, weak


def styles_block(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any]) -> Block:
    """How many checks of each investment style the company passes."""
    verdicts, problem = company_styles(ticker, financial_data, company_info)
    block = Block("Investment styles", ("Overview",), data={
        v.style: {"passed": v.count(styles.PASSED), "missing": v.count(styles.NO_DATA), "checks": len(v.lines), "enough": v.enough, "fits": v.fits}
        for v in verdicts})
    block.lines = [f"{'**' + v.style + '**' if v.fits else v.style}: {short_text(v)}" for v in verdicts] or [_money(problem)]
    return block


def opinions_block(ticker: str, price: Optional[float], fair: Optional[float]) -> Block:
    """Brokers and, when they were read, known investors. None of it feeds our value."""
    block = Block("Who thinks what", ("Opinions", "Overall Picture"))
    summary = broker_targets.target_summary(broker_targets.current_targets(load_brokers(ticker)["history"], price, fair))
    block.data = {**summary, "investors": None}
    if summary["count"]:
        gap = f", {fmt_pct(summary['median'] / price - 1, signed=True)} to the price" if price else ""
        block.lines.append(_money(f"Brokers: **{fmt_price(summary['median'])}**{gap}"))
        block.lines.append(_money(f"{summary['count']} firms, {fmt_price(summary['low'])} to {fmt_price(summary['high'])}"))
    else:
        block.lines.append("Brokers: no target in the last 12 months")
    if found := read_positions(ticker):
        positions, read = found
        block.data["investors"] = {"owners": owner_count(positions), "read": read}
        block.lines.append(f"Known investors: **{owner_count(positions)}** of {read} had shares at the last report")
    else:
        block.lines.append("Known investors: not loaded yet, see Opinions, Investors")
    return block


def report_block(ticker: str, sector: str) -> Block:
    """The last report with the reaction of the price, and the next one."""
    block = Block("Reports", ("Reports and News", "Earnings and Dates"))
    found = load_events(ticker, sector)
    if len(found["reactions"]):
        last = found["reactions"].iloc[0]
        expected, surprise = to_float(last["estimate"]), to_float(last["surprise"])
        block.data["last"] = {"date": last["date"], "reported": float(last["reported"]), "estimate": expected,
                              "surprise": surprise, "move": float(last["move"])}
        against = f", expected {expected:.2f}" if expected is not None else ""
        size = f" ({surprise:+.1f}%)" if surprise is not None else ""
        block.lines = [f"Last: **{last['date']:%b %d, %Y}**", f"EPS {last['reported']:.2f}{against}{size}",
                       f"The price moved {fmt_pct(last['move'], signed=True)}"]
    else:
        block.lines = ["Last: no data"]
    coming = next((e for e in found["upcoming"] if e["event"] == "Earnings report"), None)
    if coming:
        block.data["next"] = coming["date"]
        block.lines.append(f"Next: **{coming['date']:%b %d, %Y}**, estimate")
    else:
        block.lines.append("Next: no date known")
    return block


def idea_block(ticker: str) -> Block:
    """The last open idea about the company as it was checked last; reads only the journal."""
    block = Block("My idea", ("Journal",))
    try:
        idea = next(iter(journal.ideas(ticker, only_open=True)), None)
        table = journal.states(idea.id) if idea else None
    except STORE_ERRORS as exc:
        block.lines = [f"The journal could not be read: {plain_text(str(exc))}"]
        return block
    if idea is None:
        block.lines = ["Nothing written yet. Write down why it is good and what would prove you wrong."]
        return block
    now, counts = journal.latest(table), journal.count_states(table)
    broken = now.loc[now["state"] == BROKEN, "text"].tolist()
    block.data = {"id": idea.id, "written": idea.created[:10], "price": idea.price, "states": counts, "broken": broken}
    then = f", price {fmt_price(idea.price)}" if idea.price else ""
    block.lines = [_money(f"Written {pd.Timestamp(idea.created):%b %d, %Y}{then}"), badges(counts)]
    if broken:
        block.lines.append(f"Broken: {plain_text(broken[0])}" + (f" and {len(broken) - 1} more" if len(broken) > 1 else ""))
    if len(now):
        block.lines.append(f":gray[By the report to {pd.Timestamp(now['period'].max()):%b %d, %Y}]")
    return block


# ---------------------------------------------------------------------------
# Ruler
# ---------------------------------------------------------------------------
def ruler_figure(value: Dict[str, Any], brokers: Dict[str, Any]) -> Optional[go.Figure]:
    """Price, our value and the broker targets on one scale; None when there is nothing to compare the price with."""
    price, fair, usual = value.get("price"), value.get("fair"), value.get("usual")
    fig = go.Figure()

    def span(row: str, low: float, high: float, color: str, opacity: float, name: str) -> None:
        fig.add_trace(go.Scatter(x=[low, high], y=[row, row], mode="lines", line={"color": color, "width": 12}, opacity=opacity,
                                 name=name, hovertemplate=f"{name}: %{{x:$,.2f}}<extra></extra>"))

    def point(row: str, x: float, color: str, name: str) -> None:
        fig.add_trace(go.Scatter(x=[x], y=[row], mode="markers+text", text=[fmt_price(x)], textposition="top center", name=name,
                                 marker={"color": color, "size": 13, "symbol": "diamond"}, cliponaxis=False,
                                 hovertemplate=f"{name}: %{{x:$,.2f}}<extra></extra>"))

    if brokers.get("count"):
        span(BROKERS, brokers["low"], brokers["high"], COLORS["info"], 0.4, "Lowest and highest target")
        point(BROKERS, brokers["median"], COLORS["warning"], "Middle target")
    if fair and usual:
        span(OURS, usual["low"], usual["high"], COLORS["primary"], 0.22, "Usual miss of our value")
        point(OURS, fair, COLORS["primary"], "Our value")
    if not fig.data:
        return None
    rows = [r for r, there in ((BROKERS, brokers.get("count")), (OURS, fair and usual)) if there]
    style_figure(fig, height=46 + 42 * len(rows), showlegend=False, hovermode="closest")
    if price:
        fig.add_vline(x=price, line_dash="dash", line_color=VIZ_SETTINGS["text_color"],
                      annotation_text=f"Price {fmt_price(price)}", annotation_position="top")
    fig.update_xaxes(tickprefix="$", rangemode="tozero", nticks=6)
    fig.update_yaxes(categoryorder="array", categoryarray=rows, range=[-0.5, len(rows) - 0.3], automargin=True, showgrid=False)
    fig.update_layout(margin={"l": 10, "r": 20, "t": 20, "b": 20})
    return fig


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def collect(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any], price_data: pd.DataFrame
            ) -> Dict[str, Block]:
    """The whole passport as data, for documents and comparisons."""
    value = value_block(ticker, financial_data, company_info, price_data)
    strong, weak = standing_blocks(ticker)
    return {"value": value, "needs": needs_block(ticker, financial_data, company_info), "rating": rating_block(ticker),
            "flags": flags_block(ticker, financial_data, company_info),
            "opinions": opinions_block(ticker, value.data["price"], value.data["fair"]),
            "report": report_block(ticker, canonical_sector(company_info, financial_data)), "strong": strong, "weak": weak,
            "idea": idea_block(ticker), "styles": styles_block(ticker, financial_data, company_info)}


def _draw(place: Any, name: str, block: Block) -> None:
    with place:
        st.button(block.title, key=f"{KEY}open_{name}", type="tertiary", icon=":material/open_in_new:",
                  on_click=nav.open_tab, args=block.place, help=f"Open {', '.join(block.place)}")
        st.markdown("\n\n".join(block.lines), unsafe_allow_html=True)


def render_passport(ticker: str, financial_data: Dict[str, Any], company_info: Dict[str, Any], price_data: pd.DataFrame,
                    **_: Any) -> None:
    """Draws the frames first and fills them from the fastest to the slowest, so the first figures are there at once."""
    st.html(CSS)
    with st.container(key=f"{KEY}page"):
        top = st.columns([2, 3])
        grid = [*st.columns(4), *st.columns(5)]
        names = ("value", "ruler", "needs", "rating", "flags", "idea", "opinions", "report", "strong", "weak", "styles")
        places = {name: column.container(border=True, height="stretch", key=f"{KEY}card_{name}")
                  for name, column in zip(names, (*top, *grid))}
        st.caption("Titles open the details. In brackets: place in the sector, 100 is the best. For research and education only, not "
                   "investment advice.")
    done: Dict[str, Block] = {}

    def fill(name: str, build: Callable[[], Block]) -> None:
        done[name] = build()
        _draw(places[name], name, done[name])

    def fill_standing() -> None:
        for name, block in zip(("strong", "weak"), standing_blocks(ticker)):
            _draw(places[name], name, block)

    def fill_ruler() -> None:
        value, brokers = (done[name].data if name in done else {} for name in ("value", "opinions"))
        with places["ruler"]:
            figure = ruler_figure(value, brokers)
            if figure:
                show_chart(figure, key=f"{KEY}ruler")
            else:
                st.caption("There is neither a value of ours nor a broker target to compare with the price.")

    def fill_opinions() -> Block:
        value = done["value"].data if "value" in done else {}
        return opinions_block(ticker, value.get("price"), value.get("fair"))

    company = (ticker, financial_data, company_info)
    for label, step in (
            ("Fair value", partial(fill, "value", partial(value_block, *company, price_data))),
            ("Red flags", partial(fill, "flags", partial(flags_block, *company))),
            ("My idea", partial(fill, "idea", partial(idea_block, ticker))),
            ("Rating", partial(fill, "rating", partial(rating_block, ticker))),
            ("Strongest and weakest", fill_standing),
            ("What the price needs", partial(fill, "needs", partial(needs_block, *company))),
            ("Who thinks what", partial(fill, "opinions", fill_opinions)),
            ("Price ruler", fill_ruler),
            ("Investment styles", partial(fill, "styles", partial(styles_block, *company))),
            ("Reports", partial(fill, "report", partial(report_block, ticker, canonical_sector(company_info, financial_data))))):
        render_section(label, step)
