# ADR-009: Wide US universe as a local SQLite snapshot built from bulk sources

- Status: accepted
- Date: 2026-12-22
- Deciders: owner (wide universe, "our own Finviz"), implementation session

## Context and problem
Screening, percentiles and ratings need thousands of companies. The per-ticker path (ADR-002) takes about
33 s for 132 names and would hit Yahoo rate limits at 3000.

## Considered options
1. Per-ticker downloads with more workers
2. Bulk sources + parquet files
3. Bulk sources + SQLite (standard library)

## Decision
Option 3. A refresh command builds one row per company; the screener and the ratings read only that snapshot.

| Input | Source | Measured 2026-12-22 |
|---|---|---|
| Listed companies, sector, quote fields | Yahoo screener via `yfinance`, 250 per page, one query per sector | 3688 names >= $300M; 0.6-0.8 s per page |
| Annual fundamentals | SEC XBRL `frames`: one concept, one period, every filer | 2500-6100 filers in 0.5-0.7 s |
| Daily prices, 1 year | `yfinance.download`, batches of 200 | 5.2 s per batch |
| S&P 500 membership | Wikipedia (CC BY-SA, attributed) | 1.2 s |

Russell membership is not stored: the lists are proprietary. "Top 1000", "Top 3000" and "Next 2000" are our own
market-cap ranks and are labelled as such, never as Russell indexes.

## Consequences
- Good: thousands of names in minutes, resumable (each SEC frame is stored once), no new dependency, history per as-of date.
- Bad: `frames` returns the latest filed value without a filing date, so it is **not point-in-time**. Back-tests must use
  `companyfacts` (has `filed`). Filers without US-GAAP facts (most ADRs) have no fundamentals here.
- Supersedes the "no database" constraint for this one local file only: single user, no server, safe to delete and rebuild.

## Confirmation
Offline tests cover the store, the parsers and an interrupted refresh; the refresh command prints row counts and coverage.
