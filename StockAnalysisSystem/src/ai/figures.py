"""Figures an own PDF names for a company against the reported ones (SPEC AC76.1). The model finds them, code checks and compares."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import pandas as pd

from StockAnalysisSystem.src.ai import retrieval
from StockAnalysisSystem.src.ai.documents import Document, column_years, table_context
from StockAnalysisSystem.src.ai.harness import MAX_CHARACTERS, RULES, Run, figures_in, number_lines
from StockAnalysisSystem.src.ai.providers import Provider

METRICS = ("Revenue", "Operating income", "Net income", "Diluted EPS", "Free cash flow")
UNITS = {"thousand": 1e3, "million": 1e6, "billion": 1e9}
#: How a text writes the unit. Code reads it: the model often takes the wrong one
_WRITTEN = {"thousand": r"thousands?\b|\b000s\b|\d ?k\b", "million": r"millions?\b|\d ?(?:mn?|mm)\b|[$\u20ac] ?mn?\b", "billion": r"billions?\b|\d ?bn?\b|[$\u20ac] ?bn?\b"}
MAX_ROWS = 30
SAME = 0.01  # difference up to which two figures count as equal: rounding
PHRASES = ("revenue net sales total", "net income earnings per share diluted EPS", "operating income profit margin", "free cash flow",
           "financial summary forecast estimates table")
FIND = (RULES + " Find the yearly figures of the company for: " + ", ".join(METRICS) + ". Give one entry for every metric and "
        "every year, also for forecasts: a row with three years makes three entries. An entry has the metric, the fiscal year, the amount copied "
        "exactly as the line writes it and the number of the line. Take only figures of the whole company for a whole year. Leave out quarters, segments, growth rates and anything you are not sure about.")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["figures"], "properties": {"figures": {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["metric", "year", "amount", "line"], "properties": {
        "metric": {"type": "string", "enum": list(METRICS)}, "year": {"type": "integer"}, "amount": {"type": "string"},
        "line": {"type": "integer"}}}}}}


@dataclass(frozen=True)
class Figure:
    metric: str
    year: int
    value: float
    quote: str
    place: str
    ours: Optional[float] = None  # None: no reported figure for that year
    year_end: str = ""

    @property
    def difference(self) -> Optional[float]:
        return self.value / self.ours - 1 if self.ours and self.ours > 0 else None

    @property
    def verdict(self) -> str:
        if self.ours is None:
            return "No data"
        return "Same" if abs(self.value - self.ours) <= SAME * abs(self.ours) else "Different"


def compare(provider: Provider, document: Document, history: pd.DataFrame) -> Tuple[List[Figure], int, float]:
    """Figures of the document beside ours, how many were dropped as unproven, and the cost in USD."""
    run = Run(provider)
    found = [document.passages[i] for i in retrieval.find(document.passages, PHRASES, MAX_CHARACTERS)]
    text, lines = number_lines(found)
    if not lines:
        return [], 0, 0.0
    raw = run.ask("answer", FIND, f"{document.title}\n\n{text}", SCHEMA).get("figures")
    raw = raw[:MAX_ROWS] if isinstance(raw, list) else []
    kept = list(dict.fromkeys(f for f in (proven(r, lines) for r in raw) if f))
    return [_with_ours(f, history) for f in kept], len(raw) - len(kept), run.cost


def proven(raw: Any, lines: Sequence[Tuple[str, str]]) -> Optional[Figure]:
    """The figure when its amount, its unit and its year are written in the line or in the heads of its table."""
    try:
        metric, year, number = str(raw["metric"]), int(raw["year"]), int(raw["line"])
        amounts = figures_in(str(raw["amount"]))
    except (KeyError, TypeError, ValueError):
        return None
    if metric not in METRICS or len(amounts) != 1 or not 1 <= number <= len(lines):
        return None
    line, place = lines[number - 1]
    texts = [text for text, _ in lines]
    columns = column_years(texts, number - 1)
    if columns is not None and not any(y == year and amounts[0] in figures_in(cell) for cell, y in columns):
        return None
    context = [lines[i][0] for i in table_context(texts, number - 1)]
    quote = " ... ".join([*context, line])
    if amounts[0] not in figures_in(line) or not re.search(rf"(?<!\d)(?:{year}|(?:FY ?|')?{year % 100:02d}) ?[AEae]?(?!\d)", quote):
        return None
    written = re.sub(r"[^\d.,]", "", str(raw["amount"])).strip(".,")
    factor = 1.0 if metric == "Diluted EPS" else _factor(line, written, context)
    if factor is None and float(amounts[0]) < 1e6:
        return None
    negative = bool(re.search(rf"[(\-\u2212] ?\$? ?{re.escape(written)}", line))
    return Figure(metric, year, float(amounts[0]) * (factor or 1.0) * (-1 if negative else 1), quote, place)


def _factor(line: str, written: str, context: Sequence[str]) -> Optional[float]:
    """The unit right behind the amount, else the only one named in its line or over its table; None when there is none or several."""
    behind = re.search(re.escape(written) + r"\)? ?([A-Za-z]+)", line)
    for text in ([f"1 {behind[1]}"] if behind else []) + [line, " ".join(context)]:
        named = [unit for unit, pattern in _WRITTEN.items() if re.search(pattern, text, re.I)]
        if named:
            return UNITS[named[0]] if len(named) == 1 else None
    return None


def _with_ours(figure: Figure, history: pd.DataFrame) -> Figure:
    """Our figure for that fiscal year. A year that ends by May carries either number, so the closer one counts."""
    if history.empty or figure.metric not in history.index:
        return figure
    row = history.loc[figure.metric].dropna()
    fitting = {end: float(v) for end, v in row.items() if (day := pd.Timestamp(end)).year == figure.year
               or (day.year == figure.year + 1 and day.month <= 5)}
    if not fitting:
        return figure
    end = min(fitting, key=lambda e: abs(fitting[e] - figure.value))
    return Figure(figure.metric, figure.year, figure.value, figure.quote, figure.place, fitting[end], f"{pd.Timestamp(end):%b %Y}")
