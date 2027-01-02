"""
A report as passages of numbered lines.

A line is one sentence or one table row, and it keeps its place: the item and heading of an annual report, or the page of a PDF.
The model later names lines by number, so a quote is always the text of the report and never something the model wrote.
"""

from __future__ import annotations

import io
import logging
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from StockAnalysisSystem.src.utils import own_documents, report_facts, sec_edgar
from StockAnalysisSystem.src.utils.filing_facts import _FURNITURE, _ITEM
from StockAnalysisSystem.src.utils.guidance import sentences, text_blocks

logger = logging.getLogger(__name__)

CACHE_KIND = "text7"  # change it together with the parser
PASSAGE = 1400  # characters after which a passage ends at the next block
MAX_LINE = 900
UNIT_LINES = 4  # how far above a table its unit may stand
MAX_PDF_PAGES = 400
NEWEST = 8  # reports among which the one of a page of SEC is looked for
MIN_TEXT = 500  # fewer characters in a whole PDF: a scan without text

_POINTS = ("\u2022", "\u25a0", "\u25aa", "\u25cf", "\u2013 ", "- ")
_UNIT = re.compile(r"\bin (?:[a-z]+ ){0,3}(?:thousands|millions|billions)\b|\b(?:thousands|millions|billions) of\b|\bUSD (?:thousands|millions|billions)\b", re.I)
_STATEMENTS = re.compile(r"(?:Condensed |Consolidated )?Consolidated (?:Financial )?Statements?\b|Consolidated Balance|Notes? (?:to|\d)", re.I)  # no chapter goes on into them
CHAPTER_REPEATS = 3  # a line in capitals that stands more often is the head of a page
_QUARTERLY_FOOTER = re.compile(r"^.{0,80}form 10-q.{0,40}$", re.I)
_ITEM_NAMES = {"1": "Business", "1a": "Risk Factors", "1b": "Unresolved Staff Comments", "1c": "Cybersecurity", "2": "Properties",
               "3": "Legal Proceedings", "5": "Market for the Shares", "7": "Management's Discussion",
               "7a": "Market Risk", "8": "Financial Statements", "9a": "Controls and Procedures", "10": "Directors",
               "11": "Executive Compensation", "13": "Related Transactions", "15": "Reports and Exhibits"}


@dataclass(frozen=True)
class Passage:
    place: str
    lines: Tuple[str, ...]

    @property
    def text(self) -> str:
        return " ".join(self.lines)


@dataclass(frozen=True)
class Document:
    key: str  # accession or hash: the same key is the same text
    title: str
    url: str
    passages: Tuple[Passage, ...]


# ---------------------------------------------------------------------------
# Annual reports
# ---------------------------------------------------------------------------
def parse_filing(page: str) -> List[List[Any]]:
    """``[place, lines]`` of every passage of a 10-K page."""
    return _parse(page, _ITEM_NAMES)


def parse_quarterly(page: str) -> List[List[Any]]:
    """The same of a 10-Q page. Its items have other names, and the numbers begin anew in part II, so only the number is given."""
    return _parse(page, {})


def _parse(page: str, names: Mapping[str, str]) -> List[List[Any]]:
    page = re.sub(r"<ix:header\b.*?</ix:header>", "", page, flags=re.S | re.I)
    return _passages(_placed(text_blocks(page), names))


def _placed(blocks: Iterable[str], names: Mapping[str, str]) -> Iterable[Tuple[str, str]]:
    """Blocks with the item and the last heading above them; page furniture is left out."""
    item, chapter, heading = "", "", ""
    blocks = list(_joined(blocks))
    seen = Counter(blocks)
    for block in blocks:
        if _FURNITURE.match(block) or _QUARTERLY_FOOTER.match(block):
            continue
        block = re.sub(r"(?<=[$(\u20ac\u00a3]) \| (?=[\d(])", "", re.sub(r" \| (?=[%)])", "", block))  # a sign in a cell of its own
        plain = block.replace(" | ", " ")
        found = _ITEM.match(plain)
        if found and len(plain) < 200:
            number = found.group(1).lower()
            # A 10-Q that lists its items only at the front ends that list with the exhibits; its text belongs to none of them
            item = "" if not names and number == "6" else f"Item {number.upper()}" + (f", {names[number]}" if number in names else "")
            chapter = heading = ""
            continue
        if _is_chapter(block) and seen[block] <= CHAPTER_REPEATS:
            chapter, heading = "" if block.startswith("FORWARD-LOOKING") else block, ""  # the accounts can follow that one without a heading
        if _is_heading(block):
            heading, chapter = block, "" if _STATEMENTS.match(block) else chapter
        yield ": ".join(part for part in (item, chapter, heading) if part) or "First pages", block


def _joined(blocks: Iterable[str]) -> Iterable[str]:
    """Some reports put every printed line into a block of its own; a line that goes on in small letters belongs to the one before."""
    held = ""
    for block in blocks:
        if len(held) >= 60 and " | " not in held + block and held[-1] not in ".:;!?" and re.match(r"[a-z$]", block):
            held = f"{held} {block}"
            continue
        if held:
            yield held
        held = block
    if held:
        yield held


def _is_chapter(block: str) -> bool:
    """A heading in capitals, such as the name of a segment. Without it "Net loss" under "CORPORATE" reads like the loss of the whole company."""
    return " | " not in block and 6 <= len(block) <= 90 and block.isupper() and bool(re.search(r"[A-Z]{5}", block)) and not re.match(r"PART |FORM |ITEM |\(", block)


def _is_heading(block: str) -> bool:
    return (" | " not in block and 3 <= len(block) <= 90 and block[-1] not in ".:;,?!" and block[0].isupper()
            and bool(re.search(r"[a-z]{3}", block)) and len(block.split()) <= 12)


def _passages(blocks: Iterable[Tuple[str, str]]) -> List[List[Any]]:
    """Neighbouring blocks of one place together, up to about ``PASSAGE`` characters."""
    out: List[List[Any]] = []
    size = 0
    names, gap = "", 0  # the last names of columns, and how many blocks without cells came since the last row
    opening = ""  # the sentence that opens the list we are in
    for place, block in blocks:
        lines = [part for line in ([block] if " | " in block else sentences(block)) for part in _cut(line)]
        inside = bool(out) and " | " in block and " | " in out[-1][1][-1] and size < PASSAGE * 3  # a table stays in one piece
        if out and out[-1][0] != place and size < 100 and out[-1][0].split(":")[0] == place.split(":")[0]:
            out[-1][0] = place  # a heading right under a heading
        elif not out or out[-1][0] != place or (size > PASSAGE and not inside):
            out.append([place, []])
            size = 0
            if opening and block.startswith(_POINTS):
                out[-1][1].append(opening)
        if not block.startswith(_POINTS):
            opening = lines[-1] if block.endswith(":") else ""
        row = " | " in block
        if row and names and not _names_columns(block) and gap <= 2 and not any(_names_columns(line) for line in out[-1][1]):
            out[-1][1].append(names)  # the table goes on under a heading of its own: its columns keep their names
        if row:
            names, gap = block if _names_columns(block) else names, 0
        else:
            gap += 1
            names = names if gap <= 2 else ""
        out[-1][1] += lines
        size += len(block)
    return out


def _cut(line: str) -> List[str]:
    """A run of text without sentence ends is cut at a word."""
    parts = []
    while len(line) > MAX_LINE:
        end = line.rfind(" ", 1, MAX_LINE)
        end = end if end > 0 else MAX_LINE
        parts.append(line[:end])
        line = line[end:].strip()
    return [*parts, line] if line else parts


def table_context(lines: Sequence[str], number: int) -> List[int]:
    """Numbers of the lines without which a table row means nothing: the names of the columns and the unit."""
    if " | " not in lines[number]:
        head = _plain_head(lines, number)
        if head is None:
            return []
        unit = next(([i] for i in range(head, max(head - UNIT_LINES, 0) - 1, -1) if _PLAIN_UNIT.search(lines[i])), [])
        return sorted({head, *unit})
    start = number
    while start and (" | " in lines[start - 1] or (start > 1 and len(lines[start - 1]) < 60 and " | " in lines[start - 2])):
        start -= 1  # a short line between two rows is a heading inside the table
    found = next(([i] for i in range(number - 1, start - 1, -1) if _names_columns(lines[i])), [])
    unit = next(([i] for i in range(number - 1, max(start - UNIT_LINES, 0) - 1, -1) if _UNIT.search(lines[i])), [])
    year = [] if not found or re.search(_YEAR, lines[found[0]]) else _year_above(lines, number, max(start - UNIT_LINES, 0))
    return sorted({*found, *unit, *year})


def _year_above(lines: Sequence[str], number: int, start: int) -> List[int]:
    """The short line with one year over a table whose columns have none: "2025" over Americas, Europe, Japan."""
    return next(([i] for i in range(number - 1, start - 1, -1)
                 if " | " not in lines[i] and len(lines[i]) < 60 and len(set(re.findall(_YEAR, lines[i]))) == 1), [])


def list_context(lines: Sequence[str], number: int) -> List[int]:
    """Number of the sentence that opens the list a point belongs to: "we compete for:" before "advertisers"."""
    if not lines[number].startswith(_POINTS):
        return []
    for i in range(number - 1, max(number - 25, -1), -1):
        if lines[i].endswith(":") and not lines[i].startswith(_POINTS):
            return [i]
    return []


def unit_of(document: Document) -> str:
    """"millions" when the tables of the document are mostly in millions; "" when no table says."""
    found = Counter(m[1].lower() for p in document.passages for line in p.lines for m in re.finditer(r"\bin (?:[a-z]+ ){0,3}(thousands|millions|billions)\b", line, re.I))
    return found.most_common(1)[0][0] if found else ""


def column_years(lines: Sequence[str], number: int) -> Optional[List[Tuple[str, Optional[int]]]]:
    """
    Every cell of a row of figures with the year its column stands for, None for a column without one (a change, a note).
    None when the line is no such row; an empty list when it is one and its columns cannot be told apart.
    """
    line = lines[number]
    if _names_columns(line) or _only_years(line):
        return None
    if " | " in line:
        cells = line.split(" | ")
        cells = cells[1:] if not re.match(r"[$(\d\u20ac\u2212-]", cells[0]) else cells
        heads = [lines[i].split(" | ") for i in table_context(lines, number) if _names_columns(lines[i])]
    else:  # a PDF gives rows without cells
        row = _plain_head(lines, number)
        if row is None:
            return None
        cells, heads = _plain_cells(line), [re.findall(_YEAR, lines[row])]
    if sum(bool(re.search(r"\d", c)) for c in cells) < 2:
        return None
    for head in heads:
        years = [_year(h) for h in head]
        if not any(years):
            # Columns of words, such as regions: one year for all of them, from the line above or from the sentence before the table
            context = [lines[i] for i in table_context(lines, number) if not _names_columns(lines[i])]
            alone = [_year(c) for c in context if len(c) < 60 and _year(c)]
            named = set(alone[-1:]) or {int(y) for c in context for y in re.findall(_YEAR, c)}
            return [] if len(named) > 1 else [(c, next(iter(named), None)) for c in cells]
        for names in (years, years[1:], [y for y in years if y]):
            if len(names) == len(cells):
                return list(zip(cells, names))
    return []


def _plain_cells(line: str) -> List[str]:
    return re.findall(r"\(?[$\u20ac]?\d[\d,.]*%?\)?", line)


def _plain_head(lines: Sequence[str], number: int) -> Optional[int]:
    """Number of the line of years over a row without cells, when there is one figure for every year."""
    cells = _plain_cells(lines[number])
    if len(cells) < 2 or lines[number][-1] in ".:" or _only_years(lines[number]):
        return None
    head = next((i for i in range(number - 1, max(number - 40, 0) - 1, -1) if _only_years(lines[i])), None)
    return head if head is not None and len(re.findall(_YEAR, lines[head])) == len(cells) else None


_PLAIN_UNIT = re.compile(r"\b(?:thousand|million|billion)s?\b|\b(?:mn|bn)\b|[$\u20ac] ?(?:m|bn?)\b", re.I)
_YEAR = r"(?<![\d,.])(?:19|20)\d\d(?![\d,])"


def _year(cell: str) -> Optional[int]:
    found = set(re.findall(_YEAR, cell))
    return int(found.pop()) if len(found) == 1 else None


def _only_years(line: str) -> bool:
    return len(re.findall(_YEAR, line)) >= 2 and not re.search(r"\d", re.sub(_YEAR + r"[AEae]?", "", line))


def _names_columns(line: str) -> bool:
    """A row of years or words, without amounts."""
    return " | " in line and not re.search(r"\d", re.sub(r"\b(?:19|20)\d\d\b|\b\d{1,2}, |\(\d\)", "", line))


def load_report(ticker: str, filing: Dict[str, Any]) -> Optional[Document]:
    """The 10-K or 10-Q of a row of the list of filings; None when it cannot be read."""
    url, quarterly = str(filing["url"]), filing.get("form") == "10-Q"
    name = re.sub(r"\W+", "_", url.split("/data/")[-1])
    parsed = sec_edgar.parsed_document(f"{CACHE_KIND}_{name}", url, parse_quarterly if quarterly else parse_filing)
    if not parsed:
        return None
    return Document(name, f"{ticker.upper()}, {'quarterly' if quarterly else 'annual'} report for {filing['report_date']}", url, _frozen(parsed))


def load_filing(ticker: str, url: str) -> Optional[Document]:
    """The 10-K or 10-Q whose page at SEC has this address; None when it is not in the list of filings or cannot be read."""
    cik, wanted = sec_edgar.get_cik(ticker), report_facts._accession(url)
    if not cik or not wanted:
        return None
    registrants = [cik, *([f"{sec_edgar.PREDECESSOR_CIKS[int(cik)]:010d}"] if int(cik) in sec_edgar.PREDECESSOR_CIKS else [])]
    for registrant in registrants:
        for row in sec_edgar._registrant_filings(registrant, report_facts.FORMS, wanted=NEWEST).to_dict("records"):
            if report_facts._accession(row["url"]) == wanted:
                return load_report(ticker, row)
    return None


def _frozen(parsed: Sequence[Sequence[Any]]) -> Tuple[Passage, ...]:
    return tuple(Passage(str(place), tuple(lines)) for place, lines in parsed)


# ---------------------------------------------------------------------------
# Own PDF
# ---------------------------------------------------------------------------
def pdf_support() -> bool:
    """Whether the package that reads PDF files is installed."""
    try:
        import pypdf  # noqa: F401
    except ImportError:
        return False
    return True


def read_pdf(content: bytes, title: str) -> Document:
    """Text of a PDF with its page numbers. ``ValueError`` says why it cannot be read."""
    import hashlib

    import pypdf

    own_documents.check_pdf(content)
    try:
        reader = pypdf.PdfReader(io.BytesIO(content))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("The PDF is protected with a password.")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise ValueError(f"The PDF has more than {MAX_PDF_PAGES} pages.")
        pages = [page.extract_text() or "" for page in reader.pages]
    except ValueError:
        raise
    except Exception as exc:
        logger.info("PDF could not be read: %s", exc)
        raise ValueError("The PDF is damaged or uses something that cannot be read.") from exc
    if sum(map(len, pages)) < MIN_TEXT:
        raise ValueError("The PDF holds no text, only pictures of pages.")
    blocks = [(f"Page {number}", block) for number, page in enumerate(pages, 1) for block in _pdf_blocks(page)]
    return Document(hashlib.sha256(content).hexdigest()[:32], title, "", _frozen(_passages(blocks)))


def _pdf_blocks(page: str) -> List[str]:
    """Lines of a page: a paragraph is put together again, a line of a table stays a line."""
    out: List[str] = []
    for raw in page.splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        if not line:
            continue
        table = len(re.findall(r"\d[\d,.]*", line)) >= 2 and len(re.findall(r"[A-Za-z]{2,}", line)) <= 8
        joins = out and not table and not out[-1].endswith("\0") and out[-1][-1] not in ".:!?" and len(out[-1]) > 50
        if joins:
            out[-1] += " " + line
        else:
            out.append(line + ("\0" if table else ""))
    return [line.rstrip("\0") for line in out]
