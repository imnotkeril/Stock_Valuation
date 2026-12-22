"""
Small user files (presets, watchlist, report templates) as JSON in the git-ignored ``data/user`` folder.

Every file holds one JSON object. A missing or damaged file reads as empty, and a write replaces the
file in one step, so an interrupted write never loses the previous content.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Mapping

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


def clean_name(name: str) -> str:
    """Name typed by the user with single spaces; ``ValueError`` when nothing is left."""
    name = " ".join(str(name or "").split())
    if not name:
        raise ValueError("Enter a name.")
    return name
