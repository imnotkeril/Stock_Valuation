"""
Opinions the user adds by hand: a link or a PDF with author, date, target and notes (SPEC AC57.3).

Everything stays on this computer in the git-ignored ``data/user`` folder. A PDF is stored under a random name, so a file name
from outside never becomes a path. Nothing is downloaded: paid reports and fund letters are only linked.
"""

from __future__ import annotations

import csv
import logging
import re
import uuid
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional
from urllib.parse import urlparse

from StockAnalysisSystem.src.config import DATA_DIR
from StockAnalysisSystem.src.utils import user_store
from StockAnalysisSystem.src.utils.financial_data import to_float

logger = logging.getLogger(__name__)

LETTERS_FILE = DATA_DIR / "reference" / "fund_letters.csv"
USER_FILE = "own_opinions"
MAX_PDF_BYTES = 25 * 1024 * 1024
MAX_NOTES = 4000


def fund_letters() -> List[Dict[str, str]]:
    """Public pages with letters of funds: author, about, url."""
    with open(LETTERS_FILE, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# ---------------------------------------------------------------------------
# Entries
# ---------------------------------------------------------------------------
def entries(ticker: Optional[str] = None) -> List[Dict[str, Any]]:
    """Saved opinions, newest first, of one company or of all."""
    rows = [r for r in user_store.load(USER_FILE).get("entries") or [] if isinstance(r, dict) and r.get("id")]
    return sorted((r for r in rows if ticker is None or r.get("ticker") == ticker.upper()),
                  key=lambda r: str(r.get("date") or ""), reverse=True)


def add(ticker: str, author: str, day: date, target: Optional[float] = None, url: str = "", notes: str = "",
        pdf: Optional[bytes] = None, pdf_name: str = "") -> Dict[str, Any]:
    """Save an opinion. ``ValueError`` names what is wrong; then nothing is stored."""
    author, url = " ".join(str(author or "").split())[:120], str(url or "").strip()
    if not author:
        raise ValueError("Enter who said it.")
    if day > date.today():
        raise ValueError("The date lies in the future.")
    amount = to_float(target)
    if amount is not None and amount <= 0:
        raise ValueError("The target must be above zero.")
    if url and (urlparse(url).scheme not in ("http", "https") or not urlparse(url).netloc or re.search(r"\s", url)):
        raise ValueError("The link must begin with http:// or https://.")
    if pdf is not None:
        check_pdf(pdf)
    if not (url or pdf or amount or str(notes or "").strip()):
        raise ValueError("Add a link, a PDF, a target or a note.")
    entry = {"id": uuid.uuid4().hex, "ticker": ticker.upper(), "author": author, "date": day.isoformat(), "target": amount, "url": url,
             "notes": str(notes or "").strip()[:MAX_NOTES], "file": bool(pdf), "file_name": safe_name(pdf_name) if pdf else ""}
    if pdf:
        path = _path(entry)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pdf)
    try:
        user_store.save(USER_FILE, {"entries": [*entries(), entry]})
    except OSError:
        _remove_file(entry)
        raise
    return entry


def check_pdf(content: bytes) -> None:
    """``ValueError`` when the content is too large or not a PDF, whatever its name says."""
    if len(content) > MAX_PDF_BYTES:
        raise ValueError(f"The file is larger than {MAX_PDF_BYTES // 1024 ** 2} MB.")
    if not content.startswith(b"%PDF-"):
        raise ValueError("This is not a PDF file.")


def safe_name(name: str) -> str:
    """File name to show and to offer for saving: letters, digits, space, ``.-_()``."""
    stem = re.sub(r"[^\w .()-]", "_", Path(str(name or "").replace("\\", "/")).name).strip(" .")
    stem = re.sub(r"\.pdf$", "", stem, flags=re.I)[:80].strip(" .")
    return f"{stem or 'document'}.pdf"


def _path(entry: Mapping[str, Any]) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", str(entry.get("id"))):  # the store is a file that can be edited by hand
        raise ValueError("unknown document")
    return Path(user_store.USER_DIR) / "documents" / f"{entry['id']}.pdf"


def pdf_content(entry: Mapping[str, Any]) -> Optional[bytes]:
    """The stored PDF, or None."""
    if not entry.get("file"):
        return None
    try:
        return _path(entry).read_bytes()
    except (OSError, ValueError):
        logger.warning("The PDF of an own opinion is missing")
        return None


def delete(entry_id: str) -> None:
    """Remove an opinion together with its PDF."""
    gone = [r for r in entries() if r["id"] == entry_id]
    user_store.save(USER_FILE, {"entries": [r for r in entries() if r["id"] != entry_id]})
    for entry in gone:
        _remove_file(entry)


def _remove_file(entry: Mapping[str, Any]) -> None:
    try:
        _path(entry).unlink(missing_ok=True)
    except (OSError, ValueError):
        logger.warning("Could not delete the PDF of an own opinion")
