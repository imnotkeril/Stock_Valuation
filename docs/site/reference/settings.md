# Settings

## In the sidebar

| Control | Effect |
|---|---|
| **Learning mode** | Three plain sentences on top of every page and section: what it is, what is good, where it misleads. Off when you open the app; changes nothing else |
| **Price history** | The range of the price charts of a company |
| **Annual** or **Quarterly** | The statements that Company Analysis shows |
| **Data & settings**, **Clear cached data** | Deletes stored downloads, so that the next look loads fresh data. Your own data stays |

## In the file `.env`

All names with their effect are under [Optional keys](../start/keys.md). Start the app again after a change.

- **Your own risk-free rate:** `STOCK_ANALYSIS_RISK_FREE_RATE=4.5` replaces the 10-year Treasury yield from FRED. Every result shows the rate with its source and date.
- **Work without the internet:** `STOCK_ANALYSIS_OFFLINE=1` uses stored data only.

## What cannot be set

- The premium for shares is fixed at 4.4%. See the [methodology](../method/how-the-valuation-works.md).
- The weights of the methods are fixed for each sector. Every tab shows them.

To see what another assumption would do, use the sliders under [Models](../company/valuation.md#models) or [Scenarios](../company/valuation.md#scenarios).

## Where your data is

| Folder in `StockAnalysisSystem/src/data` | Holds | Cleared by the button |
|---|---|---|
| `user` | Journal, watchlist, history of values, presets, templates, saved reports, your documents and deals | No |
| `universe` | The list of companies with ratings, and ten years of history | No |
| `cache` | Downloads from the providers | Yes |

**Make a copy** of the folder `user` now and then. It is the only one that cannot be downloaded again. The journal alone can also be saved on the page [Idea Journal](../pages/idea-journal.md#keep-a-copy).

## Commands

Run them in the folder of the project. With uv put `uv run` in front.

| Command | What it does | Time |
|---|---|---|
| `python StockAnalysisSystem/run.py` | Starts the app | Seconds |
| `python StockAnalysisSystem/run.py --server.port 8600` | Starts it on another port | Seconds |
| `python StockAnalysisSystem/tools/refresh_universe.py` | Updates [Market Screener](../pages/market-screener.md), as the button on the page does | About 6 minutes the first time |
| `python StockAnalysisSystem/tools/validate_scores.py` | Tests the rating on history. Downloads several GB in small answers and keeps an extract | About 15 minutes |
| `python StockAnalysisSystem/tools/similar_cases_study.py` | Builds the cases for [Similar Situations](../company/valuation.md#similar-situations) from the data of the command above | - |
| `python StockAnalysisSystem/tools/live_valuation_check.py AAPL JPM XOM` | Prints the fair value of the tickers you name | Seconds for each |

For Similar Situations run `refresh_universe.py`, `validate_scores.py` and `similar_cases_study.py` in this order. Once a year, after 30 June, repeat them and add `--rebuild` to the last one.
