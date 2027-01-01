"""
Library of saved reports (SPEC F47): the finished files on disk, exactly as they were on that day.

One folder per report in ``<user data>/reports``: ``report.json`` (type, title, time) and the files.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping

from StockAnalysisSystem.src.utils import user_store

logger = logging.getLogger(__name__)

META = "report.json"


@dataclass(frozen=True)
class SavedReport:
    folder: Path
    report_type: str
    title: str
    saved: datetime
    files: Dict[str, str]  # format -> file name

    def read(self, fmt: str) -> bytes:
        return (self.folder / self.files[fmt]).read_bytes()


def library_dir() -> Path:
    return user_store.USER_DIR / "reports"


def save(report_type: str, title: str, files: Mapping[str, bytes], names: Mapping[str, str]) -> SavedReport:
    """Write ``files`` (format -> bytes) under ``names``. ``report.json`` comes last: without it nothing is listed."""
    saved = datetime.now()
    stem = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")[:60] or "report"
    folder = library_dir() / f"{saved:%Y%m%d_%H%M%S_%f}_{stem}"
    folder.mkdir(parents=True)
    kept = {fmt: Path(names[fmt]).name for fmt in files}
    for fmt, payload in files.items():
        (folder / kept[fmt]).write_bytes(payload)
    meta = {"report_type": report_type, "title": title, "saved": saved.isoformat(), "files": kept}
    (folder / META).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return SavedReport(folder, report_type, title, saved, kept)


def saved_reports() -> List[SavedReport]:
    """Newest first; folders that cannot be read are left out."""
    found = []
    for path in library_dir().glob(f"*/{META}"):
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
            # Path(...).name: an edited report.json must not reach files outside its folder
            files = {fmt: Path(name).name for fmt, name in meta["files"].items()}
            files = {fmt: name for fmt, name in files.items() if (path.parent / name).is_file()}
            found.append(SavedReport(path.parent, str(meta["report_type"]), str(meta["title"]),
                                     datetime.fromisoformat(meta["saved"]), files))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            logger.warning("Saved report %s cannot be read", path.parent.name)
    return sorted(found, key=lambda item: item.saved, reverse=True)


def delete(report: SavedReport) -> None:
    """Remove the report's own files; the folder stays when something else is in it."""
    for name in [*report.files.values(), META]:
        (report.folder / name).unlink(missing_ok=True)
    try:
        report.folder.rmdir()
    except OSError:
        logger.warning("Folder %s is not empty and was kept", report.folder.name)
