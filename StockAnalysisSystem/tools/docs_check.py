"""
Documentation gate: README, USER_GUIDE, METHODOLOGY and the site in docs/site stay linked, complete and honest.

Run from anywhere:  python StockAnalysisSystem/tools/docs_check.py
Exit 0 = every check passed, 1 = at least one failed (each failure is printed).

Checks:
  1. Every picture README shows exists, and README links docs/METHODOLOGY.md.
  2. docs/METHODOLOGY.md exists and mentions WACC, liquidation, Sortino and Zmijewski.
  3. The phrase "not investment advice" appears in README, USER_GUIDE, METHODOLOGY and the disclaimer of the site.
  4. Every relative markdown link and picture in README, USER_GUIDE, METHODOLOGY and docs/site resolves to an existing file.
  5. The site covers the app: the texts of the learning mode for every page and section stand on some page of it, no
     placeholder is left, every page is in the menu (docs/zensical.toml) and every picture is used.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Iterator, List

import tomllib

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"
USER_GUIDE = ROOT / "docs" / "USER_GUIDE.md"
METHODOLOGY = ROOT / "docs" / "METHODOLOGY.md"
SITE = ROOT / "docs" / "site"
SITE_CONFIG = ROOT / "docs" / "zensical.toml"
LEARNING = ROOT / "StockAnalysisSystem" / "src" / "data" / "reference" / "learning.json"

DISCLAIMER = "not investment advice"
METHODOLOGY_TERMS = ("WACC", "liquidation", "Sortino", "Zmijewski")
IMAGE = re.compile(r"<img src=\"([^\"]+)\"")
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
EXTERNAL_PREFIXES = ("http://", "https://", "mailto:", "#")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def check_readme_links() -> List[str]:
    failures = []
    text = _read(README)
    for target in IMAGE.findall(text):
        if not target.startswith("http") and not (ROOT / target).is_file():
            failures.append(f"README shows a picture that does not exist: {target}")
    if "docs/METHODOLOGY.md" not in text:
        failures.append("README does not link docs/METHODOLOGY.md")
    return failures


def check_methodology() -> List[str]:
    if not METHODOLOGY.is_file():
        return ["docs/METHODOLOGY.md does not exist"]
    text = _read(METHODOLOGY).lower()
    return [f"METHODOLOGY.md does not mention {term}" for term in METHODOLOGY_TERMS
            if term.lower() not in text]


def check_disclaimer() -> List[str]:
    failures = []
    for path in (README, USER_GUIDE, METHODOLOGY, SITE / "reference" / "disclaimer.md"):
        if not path.is_file():
            failures.append(f"{path.relative_to(ROOT)} does not exist")
        elif DISCLAIMER not in _read(path).lower():
            failures.append(f"{path.relative_to(ROOT)} lacks the phrase '{DISCLAIMER}'")
    return failures


def check_relative_links() -> List[str]:
    failures = []
    for path in (README, USER_GUIDE, METHODOLOGY, *sorted(SITE.rglob("*.md"))):
        if not path.is_file():
            continue
        for match in LINK.finditer(_read(path)):
            target = match.group(1).split("#", 1)[0]
            if not target or target.startswith(EXTERNAL_PREFIXES):
                continue
            if not (path.parent / target).resolve().exists():
                failures.append(f"{path.relative_to(ROOT)}: broken link '{match.group(1)}'")
    return failures


def _strings(node: Any) -> Iterator[str]:
    """Every text in nested lists and dicts."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, (list, dict)):
        for child in node.values() if isinstance(node, dict) else node:
            yield from _strings(child)


def check_site() -> List[str]:
    pages = {path.relative_to(SITE).as_posix(): _read(path) for path in sorted(SITE.rglob("*.md"))}
    everything = "\n".join(pages.values())
    failures = [f"docs/site/{name}: placeholder left" for name, text in pages.items() if "[[" in text]
    for kind, texts in json.loads(_read(LEARNING)).items():
        failures += [f"{kind}, {name}: '{part}' of learning.json stands on no page of docs/site"
                     for name, parts in texts.items() for part, text in parts.items() if text not in everything]
    menu = set(_strings(tomllib.loads(_read(SITE_CONFIG))["project"]["nav"]))
    failures += [f"docs/site/{name} is not in the menu of docs/zensical.toml" for name in pages if name not in menu]
    failures += [f"docs/zensical.toml names a page that does not exist: {name}" for name in sorted(menu - set(pages))]
    shown = everything + _read(README)
    failures += [f"docs/site/img/{picture.name} is shown nowhere" for picture in sorted((SITE / "img").iterdir())
                 if f"img/{picture.name}" not in shown]
    return failures


def main() -> int:
    if not README.is_file():
        print("FAIL README.md does not exist")
        return 1
    checks = {
        "readme pictures and METHODOLOGY link": check_readme_links(),
        "METHODOLOGY content": check_methodology(),
        "disclaimer phrase": check_disclaimer(),
        "relative links resolve": check_relative_links(),
        "site covers the app": check_site(),
    }
    failed = 0
    for name, failures in checks.items():
        if failures:
            failed += len(failures)
            for failure in failures:
                print(f"FAIL {name}: {failure}")
        else:
            print(f"OK   {name}")
    print("docs_check: ok" if not failed else f"docs_check: {failed} failure(s)")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
