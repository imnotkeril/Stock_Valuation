# ADR-008: uv + uv.lock for reproducible installs

- Status: accepted
- Date: 2026-12-17
- Supersedes: ADR-005

## Context and problem
Installs used pip with minimum versions only, so CI, Docker and local runs could resolve different package versions (a Streamlit minor release broke master CI in December 2026).

## Considered options
1. keep pip + requirements minimums
2. uv with `pyproject.toml` dependencies and a committed `uv.lock`

## Decision
Chosen: option 2. Runtime dependencies and the `dev` group live in `pyproject.toml`; `uv.lock` pins every package (with separate resolutions per Python version where needed, for example SciPy). CI runs `uv sync --locked` on 3.11-3.13 and Docker runs `uv sync --locked --no-dev`. Dependabot (`uv` ecosystem, `lockfile-only`) proposes lock updates. `StockAnalysisSystem/requirements*.txt` stay as a pip fallback with the same minimums; `test_dependency_sync.py` keeps the lists equal.

## Consequences
- Good: every environment gets the same versions; dependency updates arrive as reviewed lock changes.
- Bad: two dependency lists to keep in sync (guarded by a test).
