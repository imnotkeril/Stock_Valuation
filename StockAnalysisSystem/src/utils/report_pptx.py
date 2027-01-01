"""PowerPoint version of a report (ADR-010): a title slide, then one or more slides per section."""

from __future__ import annotations

import io
import logging
from typing import Any, List, Sequence

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Emu, Inches, Pt

from StockAnalysisSystem.src.utils.export import LONG_CELL

logger = logging.getLogger(__name__)

WIDTH, HEIGHT = Inches(13.333), Inches(7.5)
MARGIN = Inches(0.6)
TOP = Inches(1.35)
BODY_WIDTH = WIDTH - 2 * MARGIN
ROW_HEIGHT = Inches(0.36)
MAX_ROWS = 14
#: Rows of a table of sentences; it goes on over several slides
SENTENCE_ROWS = 6
MAX_COLUMNS, WIDE_COLUMNS = 8, 12
#: Characters of running text that fit one slide
TEXT_LIMIT = 1100
BLANK_LAYOUT, TITLE_ONLY_LAYOUT = 6, 5
GREY = RGBColor(0x66, 0x66, 0x66)
DARK = RGBColor(0x22, 0x22, 0x22)
STRIPE = RGBColor(0xF5, 0xF5, 0xF5)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def _xml_text(value: Any) -> str:
    """Text without control characters, which PowerPoint files cannot hold."""
    return "".join(c if c >= " " else " " for c in str(value))


class _Deck:
    def __init__(self, color: str, footer: str):
        self.file = Presentation()
        self.file.slide_width, self.file.slide_height = WIDTH, HEIGHT
        self.accent = RGBColor.from_string(color.lstrip("#").upper())
        self.footer = footer

    def text(self, slide: Any, text: str, left: int, top: int, width: int, height: int, size: int,
             color: RGBColor = DARK, bold: bool = False) -> None:
        frame = slide.shapes.add_textbox(left, top, width, height).text_frame
        frame.word_wrap = True
        for number, line in enumerate(text.split("\n")):
            paragraph = frame.paragraphs[0] if number == 0 else frame.add_paragraph()
            run = paragraph.add_run()
            run.text = _xml_text(line)
            run.font.size, run.font.bold, run.font.color.rgb = Pt(size), bold, color
            paragraph.space_after = Pt(6)

    def slide(self, title: str) -> Any:
        slide = self.file.slides.add_slide(self.file.slide_layouts[TITLE_ONLY_LAYOUT])
        shape = slide.shapes.title
        shape.left, shape.top, shape.width, shape.height = MARGIN, Inches(0.4), BODY_WIDTH, Inches(0.8)
        frame = shape.text_frame
        frame.text, frame.word_wrap, frame.vertical_anchor = _xml_text(title), True, MSO_ANCHOR.MIDDLE
        paragraph = frame.paragraphs[0]
        paragraph.alignment = 1  # left
        paragraph.font.size, paragraph.font.bold, paragraph.font.color.rgb = Pt(28), True, self.accent
        number = len(self.file.slides)
        self.text(slide, f"{self.footer}    {number}", MARGIN, HEIGHT - Inches(0.5), BODY_WIDTH, Inches(0.3), 10, GREY)
        return slide

    def table(self, slide: Any, rows: Sequence[Sequence[str]], left: int, top: int, width: int,
              first_wider: bool) -> None:
        """``rows[0]`` is the header."""
        count = len(rows[0])
        size = 12 if count <= 5 else 10 if count <= MAX_COLUMNS else 9
        table = slide.shapes.add_table(len(rows), count, left, top, width, ROW_HEIGHT * len(rows)).table
        shares = [2.0 if first_wider and i == 0 and count > 1 else 1.0 for i in range(count)]
        for column, share in zip(table.columns, shares):
            column.width = Emu(int(width * share / sum(shares)))
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                cell = table.cell(r, c)
                cell.text = _xml_text(value)
                cell.margin_top = cell.margin_bottom = Inches(0.03)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.fill.solid()
                cell.fill.fore_color.rgb = self.accent if r == 0 else STRIPE if r % 2 == 0 else WHITE
                font = cell.text_frame.paragraphs[0].font
                font.size, font.bold, font.color.rgb = Pt(size), r == 0, WHITE if r == 0 else DARK

    def picture(self, slide: Any, png: bytes, top: int, height: int, caption: str = "") -> None:
        picture = slide.shapes.add_picture(io.BytesIO(png), MARGIN, top, height=height)
        if picture.width > BODY_WIDTH:
            picture.height = int(picture.height * BODY_WIDTH / picture.width)
            picture.width = BODY_WIDTH
        picture.left = int((WIDTH - picture.width) / 2)
        if caption:
            self.text(slide, caption, MARGIN, top + picture.height + Inches(0.05), BODY_WIDTH, Inches(0.3), 11, GREY)


def _text_slides(paragraphs: Sequence[str]) -> List[str]:
    """Paragraphs grouped by slide; a paragraph longer than a slide is split at a space."""
    pages: List[str] = []
    current = ""
    for paragraph in paragraphs:
        rest = paragraph
        while rest:
            piece = rest
            if len(piece) > TEXT_LIMIT:
                cut = piece.rfind(" ", 0, TEXT_LIMIT)
                piece = piece[:cut if cut > 0 else TEXT_LIMIT]
            rest = rest[len(piece):].strip()
            if current and len(current) + len(piece) > TEXT_LIMIT:
                pages.append(current)
                current = piece
            else:
                current = f"{current}\n{piece}" if current else piece
    return [*pages, current] if current else pages


def _section_slides(deck: _Deck, section: Any, chapter: str = "") -> None:
    title, source = section.title, f"Source: {section.source}" if section.source else ""
    first = len(deck.file.slides)
    pages = _text_slides(section.text)
    metrics = [[k, v] for k, v in section.formatted_metrics().items()]
    table = section.display_table()
    if len(pages) == 1 and len(pages[0]) < 260 and (metrics or table is not None or section.image):
        pages, lead = [], pages[0]  # a short text goes above the figures, the table or the chart
    else:
        lead = ""
    for page in pages:
        deck.text(deck.slide(title), page, MARGIN, TOP, BODY_WIDTH, HEIGHT - TOP - Inches(0.7), 16)

    rows_per_table = MAX_ROWS - (2 if lead else 0)
    for start in range(0, len(metrics), 2 * rows_per_table):
        slide = deck.slide(title)
        top = TOP
        if lead and start == 0:
            deck.text(slide, lead, MARGIN, TOP - Inches(0.1), BODY_WIDTH, Inches(0.7), 14)
            top = TOP + Inches(0.75)
        half = BODY_WIDTH // 2 - Inches(0.15)
        block = metrics[start:start + 2 * rows_per_table]
        for side, part in enumerate((block[:rows_per_table], block[rows_per_table:])):
            if part:
                deck.table(slide, [["Metric", "Value"], *part], MARGIN + side * (half + Inches(0.3)), top, half, True)

    if table is not None:
        table_lead = "" if metrics else lead
        columns = (WIDE_COLUMNS if section.wide else MAX_COLUMNS) - int(section.table_index)
        header = ([table.index.name or ""] if section.table_index else []) + [str(c) for c in table.columns[:columns]]
        sentences = table.astype(str).map(len).max().max() > LONG_CELL
        shown = table.iloc[:, :columns] if sentences else table.iloc[:MAX_ROWS - (2 if table_lead else 0), :columns]
        rows = [([str(i)] if section.table_index else []) + [_short(v, 200 if sentences else 90) for v in row]
                for i, row in zip(shown.index, shown.itertuples(index=False, name=None))]
        slide = deck.slide(title)
        if sentences:
            for start in range(SENTENCE_ROWS, len(rows), SENTENCE_ROWS):
                deck.table(deck.slide(title), [header, *rows[start:start + SENTENCE_ROWS]], MARGIN, TOP, BODY_WIDTH, section.table_index)
            rows = rows[:SENTENCE_ROWS]
        if table_lead:
            deck.text(slide, table_lead, MARGIN, TOP - Inches(0.1), BODY_WIDTH, Inches(0.7), 14)
        deck.table(slide, [header, *rows], MARGIN, TOP + (Inches(0.75) if table_lead else 0), BODY_WIDTH,
                   section.table_index)
        if table.shape != shown.shape:
            deck.text(slide, "Part of the table. The Excel and CSV files have all data.", MARGIN,
                      HEIGHT - Inches(0.75), BODY_WIDTH, Inches(0.3), 11, GREY)
    if section.image:
        slide, above = deck.slide(title), lead and not metrics and table is None
        if above:
            deck.text(slide, lead, MARGIN, TOP - Inches(0.1), BODY_WIDTH, Inches(0.7), 14)
        deck.picture(slide, section.image, TOP + (Inches(0.7) if above else 0), Inches(4.4 if above else 5.0), section.image_caption)
    for slide in list(deck.file.slides)[first:]:
        if chapter:
            deck.text(slide, chapter, MARGIN, Inches(0.15), BODY_WIDTH, Inches(0.3), 11, GREY)
        if source:
            deck.text(slide, _short(source, 190), MARGIN, HEIGHT - Inches(0.28), BODY_WIDTH, Inches(0.25), 9, GREY)


def _short(value: Any, limit: int = 90) -> str:
    text = str(value)
    return text if len(text) <= limit else text[:limit - 3].rstrip() + "..."


def to_pptx_bytes(report: Any, meta: str = "") -> bytes:
    """Render a ``Report`` as a .pptx file."""
    look = report.branding
    deck = _Deck(look.color, look.author or "Stock Analysis System")
    slide = deck.file.slides.add_slide(deck.file.slide_layouts[BLANK_LAYOUT])
    if look.logo:
        try:
            slide.shapes.add_picture(io.BytesIO(look.logo), MARGIN, Inches(0.6), height=Inches(0.9))
        except Exception as exc:  # noqa: BLE001 - an image must never break the document
            logger.warning("Could not embed the logo in PPTX: %s", exc)
    deck.text(slide, report.title, MARGIN, Inches(2.4), BODY_WIDTH, Inches(1.3), 38, deck.accent, bold=True)
    details = "\n".join(line for line in (report.subtitle, meta) if line)
    if details:
        deck.text(slide, details, MARGIN, Inches(3.9), BODY_WIDTH, Inches(1.0), 16, GREY)
    if report.disclaimer:
        deck.text(slide, report.disclaimer, MARGIN, Inches(6.3), BODY_WIDTH, Inches(0.8), 12, GREY)
    for section in report.sections:
        _section_slides(deck, section)
        for part in section.parts:
            _section_slides(deck, part, section.title)
    out = io.BytesIO()
    deck.file.save(out)
    return out.getvalue()
