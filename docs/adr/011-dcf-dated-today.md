# ADR-011: DCF is dated today and counts non-operating investments

- Status: accepted (reduced after a historical test)
- Date: 2026-12-23

## Context and problem
DCF values were dated at the last fiscal year end, up to a year ago, and left out long-term securities and equity-method stakes. They also grew the latest free cash flow for ever, so companies building capacity got almost no value.

## Considered options
1. Date the value today (mid-year flows), add investments at book value, tax shield at the marginal rate of 25 %
2. Option 1 plus a steady-state cash flow margin, `NOPAT x (1 - g / RONIC)`, reached over the forecast
3. Higher terminal growth or lower discount rates

## Decision
Option 1, in `valuation/timing.py`. Option 2 was built first and tested on 24 dates (2015-2026, SEC data as filed). Switching its parts off one at a time in Industrials and Technology showed that the steady-state margin alone made the values worse. The rule for option 1 was written down before the test on the other nine sectors: lower 12-month miss on most dates before and from 2020, ordering not worse. Result: 8 of 10 and 11 of 11 dates. Option 3 would only fit the values to the price.

## Consequences
- Good: typical 12-month miss in the nine sectors 55 -> 53 %; the value no longer depends on when the fiscal year ended.
- Bad: the gain is small, and Real Estate and Utilities do not improve. The ranking of companies is not better.
- Open: a year of heavy investment is still carried forward (METHODOLOGY, K1).
