"""pyproject.toml (uv source of truth) and the pip requirement files must list the same packages."""

import re
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[2]


def _requirements(path: Path) -> set[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    specs = (line.split("#", 1)[0].strip() for line in lines)
    return {re.sub(r"\s+", "", spec).lower() for spec in specs if spec}


def _normalise(specs: list[str]) -> set[str]:
    return {re.sub(r"\s+", "", spec).lower() for spec in specs}


def test_runtime_dependencies_match():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert _normalise(project["project"]["dependencies"]) == _requirements(
        ROOT / "StockAnalysisSystem" / "requirements.txt"
    )


def test_dev_dependencies_match():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert _normalise(project["dependency-groups"]["dev"]) == _requirements(
        ROOT / "StockAnalysisSystem" / "requirements-dev.txt"
    )
