# Contributing

Thanks for taking a look. The most useful changes are small, tested fixes and clearly described valuation corrections with a source.

## Setup

Requires Python 3.11+.

```bash
uv sync                                  # locked versions from uv.lock, dev tools included
uv run python StockAnalysisSystem/run.py # http://localhost:8501
```

Dependencies live in `pyproject.toml` and are locked in `uv.lock`. After changing them run `uv lock` and mirror the change in `StockAnalysisSystem/requirements*.txt` (pip fallback); `test_dependency_sync.py` fails if the lists drift.

Copy `.env.example` to `.env` only if you need API keys. Never commit `.env*` files or keys. Every key is optional.

## Checks

Run these before you open a pull request. CI runs the lint and test steps on Python 3.11, 3.12 and 3.13.

```bash
python -m ruff check StockAnalysisSystem
STOCK_ANALYSIS_OFFLINE=1 python -m pytest -o addopts="" -p no:warnings
python StockAnalysisSystem/tools/docs_check.py
```

On Windows PowerShell, set the variable with `$env:STOCK_ANALYSIS_OFFLINE = "1"` first.

The test suite is offline and must stay that way: it uses recorded fixtures and synthetic data, never the network.

## Documentation site

The pages are Markdown files in [docs/site](../docs/site/index.md), and the menu is in `docs/zensical.toml`. Build them with [Zensical](https://zensical.org), which is not among the packages of the app:

```bash
uvx zensical@0.1.9 serve -f docs/zensical.toml      # http://localhost:8000, follows your edits
uvx zensical@0.1.9 build -s -f docs/zensical.toml   # writes docs/site_build, fails on a broken link
```

Without uv: `pip install zensical==0.1.9`, then the same commands with `zensical` in place of `uvx zensical@0.1.9`. Run them in the root of the repository.

A new page or section of the app needs its three sentences in `src/data/reference/learning.json` and the same text on a page of the site; `docs_check.py` compares them.

## Pull requests

- Branch from `master`; one topic per pull request.
- Add or update a test for every behaviour change.
- Valuation changes need a golden or hand-computed test, and a matching update to [docs/METHODOLOGY.md](../docs/METHODOLOGY.md).
- Keep the "not investment advice" disclaimer in the README, the UI and any report or export text.
- Lint, tests and the docs check must pass.

## Reporting problems

Use the issue templates. For security problems follow [SECURITY.md](SECURITY.md) instead of opening a public issue.
