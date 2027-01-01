"""
Report builder: which sections a report has and in what order, the user's own text, the look and
saved templates (SPEC F30).

:func:`customise` returns a changed copy, so the generated report can be arranged again and again
without loading data. The disclaimer cannot be removed.
"""

from __future__ import annotations

import base64
import binascii
import io
import re
from dataclasses import replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from StockAnalysisSystem.src.utils import user_store
from StockAnalysisSystem.src.utils.export import DEFAULT_COLOR, Branding, Report, ReportSection, format_value

TEMPLATES_FILE = "report_templates"
BRANDING_FILE = "report_branding"
CONCLUSIONS = "Conclusions"
#: The section with this title lists the sources of the other ones and follows the choice of sections
SOURCES = "Sources"
MAX_LOGO_BYTES = 1_000_000
_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")


# -- Content ----------------------------------------------------------------
def draft_conclusions(report: Report) -> str:
    """First version of the conclusions, one line per finding, from the figures of the report."""
    if report.draft:
        return report.draft
    lines: List[str] = []
    summary = report.section("Valuation Summary")
    if summary:
        price, value = summary.metrics.get("Current Price"), summary.metrics.get("Fair Value (weighted)")
        if price and value:
            side = "below" if value < price else "above"
            lines.append(f"The model fair value is {format_value(value, 'price')} per share, "
                         f"{abs(value / price - 1):.0%} {side} the price of {format_value(price, 'price')}.")
        if summary.metrics.get("Price vs Model"):
            lines.append(f"Price against the model: {summary.metrics['Price vs Model'].lower()}.")
    risk = report.section("Financial Risk")
    if risk and risk.metrics.get("Overall Assessment"):
        lines.append(f"Financial distress risk: {risk.metrics['Overall Assessment']}.")
    metrics = (report.section("Key Metrics") or report.section("Fundamentals") or ReportSection("")).formatted_metrics()
    facts = [f"{label} {metrics[label]}" for label in ("Revenue Growth (YoY)", "Net Margin", "Return on Equity", "Debt / Equity")
             if label in metrics]
    if facts:
        lines.append("Key figures: " + ", ".join(facts) + ".")
    return "\n".join(lines)


def sources_list(sections: Sequence[ReportSection]) -> ReportSection:
    """Every table and chart of ``sections`` with its source, date and address; those of one source stand together."""
    found: Dict[Tuple[str, str], List[str]] = {}
    for section in sections:
        for block in (section, *section.parts):
            if block.source:
                found.setdefault((block.source, block.link), []).append(block.title)
    rows = [{"Table or chart": "; ".join(titles), "Source and date": source[:1].upper() + source[1:], "Address": link or "Counted in this application"}
            for (source, link), titles in found.items()]
    return ReportSection("All tables and charts", table=pd.DataFrame(rows, columns=["Table or chart", "Source and date", "Address"]))


def customise(report: Report, sections: Optional[Sequence[str]] = None, conclusions: str = "",
              comments: Optional[Mapping[str, str]] = None, contents: bool = False,
              branding: Optional[Branding] = None, interactive: bool = False) -> Report:
    """
    Copy of ``report`` with the chosen look.

    Args:
        sections: Section titles in the wanted order; None keeps all. Unknown titles are ignored.
        conclusions: One paragraph per line, at the head of ``report.lead`` or as a first section; empty adds nothing.
        comments: ``{section title: text}``, shown at the end of the section text.
        contents: Add a table of contents (PDF, HTML).
        branding: Name, colour and logo.
        interactive: Charts in the HTML file react to the mouse (a larger file).
    """
    by_title = {s.title: s for s in report.sections}
    chosen = [by_title[t] for t in dict.fromkeys(sections) if t in by_title] if sections is not None \
        else list(report.sections)
    result = []
    paragraphs = [line.strip() for line in str(conclusions or "").splitlines() if line.strip()]
    if paragraphs and report.lead not in {s.title for s in chosen}:
        result.append(ReportSection(CONCLUSIONS, text=paragraphs))
    for section in chosen:
        comment = " ".join(str((comments or {}).get(section.title) or "").split())
        if section.title == SOURCES:
            section = replace(section, parts=[sources_list([s for s in chosen if s is not section])])
        before = paragraphs if report.lead == section.title else []
        after = [f"Comment: {comment}"] if comment else []
        result.append(replace(section, text=[*before, *section.text, *after]) if before or after else section)
    branding = branding or Branding()
    metadata = dict(report.metadata)
    if branding.author:
        metadata["prepared_by"] = branding.author
    return replace(report, sections=result, metadata=metadata, contents=contents, branding=branding,
                   interactive=interactive)


# -- Branding ---------------------------------------------------------------
def check_logo(data: bytes) -> bytes:
    """The picture as PNG; ``ValueError`` when it is too large or not a picture."""
    from PIL import Image

    if len(data) > MAX_LOGO_BYTES:
        raise ValueError("The logo is larger than 1 MB.")
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in ("PNG", "JPEG"):
                raise ValueError("The logo must be a PNG or JPEG picture.")
            image.thumbnail((800, 800))
            out = io.BytesIO()
            image.convert("RGBA").save(out, format="PNG")
            return out.getvalue()
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("The logo must be a PNG or JPEG picture.") from exc


def load_branding() -> Branding:
    data = user_store.load(BRANDING_FILE)
    color = data.get("color")
    logo = None
    if isinstance(data.get("logo"), str):
        try:
            logo = check_logo(base64.b64decode(data["logo"], validate=True))
        except (ValueError, binascii.Error):
            logo = None
    return Branding(author=str(data.get("author") or ""), logo=logo,
                    color=color if isinstance(color, str) and _COLOR.match(color) else DEFAULT_COLOR)


def save_branding(branding: Branding) -> None:
    if not _COLOR.match(branding.color):
        raise ValueError("The colour must look like #19375f.")
    user_store.save(BRANDING_FILE, {
        "author": branding.author, "color": branding.color,
        "logo": base64.b64encode(branding.logo).decode("ascii") if branding.logo else None})


# -- Templates --------------------------------------------------------------
def templates(report_type: str) -> Dict[str, Dict[str, Any]]:
    """Saved templates of one report type: ``{name: {"sections": [...], "contents": bool}}``."""
    saved = user_store.load(TEMPLATES_FILE).get(report_type)
    if not isinstance(saved, dict):
        return {}
    return {name: t for name, t in saved.items() if isinstance(t, dict) and isinstance(t.get("sections"), list)}


def save_template(report_type: str, name: str, sections: Sequence[str], contents: bool) -> str:
    name = user_store.clean_name(name)
    if not sections:
        raise ValueError("Choose at least one section.")
    saved = {**templates(report_type), name: {"sections": list(sections), "contents": bool(contents)}}
    user_store.save(TEMPLATES_FILE, {**user_store.load(TEMPLATES_FILE), report_type: saved})
    return name


def delete_template(report_type: str, name: str) -> None:
    saved = templates(report_type)
    if saved.pop(name, None) is not None:
        user_store.save(TEMPLATES_FILE, {**user_store.load(TEMPLATES_FILE), report_type: saved})
