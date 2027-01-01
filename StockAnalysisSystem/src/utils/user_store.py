"""
Files of the user in the git-ignored ``data/user`` folder.

Small ones (presets, watchlist, report templates) hold one JSON object. A missing or damaged file reads as empty, and a
write replaces the file in one step, so an interrupted write never loses the previous content.

Records that can not be rebuilt (values by day, ideas) are SQLite files opened with :func:`database`.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Sequence

from StockAnalysisSystem.src.config import DATA_DIR

logger = logging.getLogger(__name__)

USER_DIR = DATA_DIR / "user"


def _path(name: str) -> Path:
    return Path(USER_DIR) / f"{name}.json"


def load(name: str) -> Dict[str, Any]:
    """Content of ``<name>.json``; empty when the file is missing or unreadable."""
    path = _path(name)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        logger.warning("Cannot read %s: %s", path, exc)
        return {}
    return data if isinstance(data, dict) else {}


def save(name: str, data: Mapping[str, Any]) -> None:
    """Replace ``<name>.json``."""
    path = _path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


_MIGRATION_LOCK = threading.Lock()


class NewerFile(RuntimeError):
    """The file was written by a later version of the application."""


@contextmanager
def database(path: Path, migrations: Sequence[str]) -> Iterator[sqlite3.Connection]:
    """
    A transaction on a SQLite file of the user. ``migrations[n]`` takes the file from version n to n + 1 (``PRAGMA
    user_version``); the list only grows, because files of users went through the old steps. A file that can not be read
    raises: nothing here deletes or replaces it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        with _MIGRATION_LOCK:  # the S&P 500 run writes from several threads
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version > len(migrations):
                raise NewerFile(f"{path.name} was written by a newer version of this application.")
            for number, script in enumerate(migrations[version:], start=version + 1):
                connection.executescript(f"BEGIN; {script} PRAGMA user_version = {number}; COMMIT;")
        with connection:  # commit or roll back
            yield connection
    finally:
        connection.close()


def clean_name(name: str) -> str:
    """Name typed by the user with single spaces; ``ValueError`` when nothing is left."""
    name = " ".join(str(name or "").split())
    if not name:
        raise ValueError("Enter a name.")
    return name
