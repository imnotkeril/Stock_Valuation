<p align="center"><img src="docs/screenshots/social-preview.png" alt="Stock Analysis System: company passport and market map" width="900"></p>

<h1 align="center">Stock Analysis System</h1>
<p align="center"><b>What a US company is worth, what its price expects, and what could prove you wrong: in a local Streamlit app.</b><br>
Ten sector models give one fair value from the methods that suit the business, next to red flags by year, ratings of about 3,500 companies, an idea journal and reports with sources.</p>

<p align="center">
  <a href="#screenshots"><b>Screenshots</b></a> &nbsp;·&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="docs/site/index.md">Documentation</a> &nbsp;·&nbsp;
  <a href="docs/METHODOLOGY.md">Methodology</a> &nbsp;·&nbsp;
  <a href="CHANGELOG.md">Changelog</a>
</p>

<p align="center">
  <a href="https://github.com/imnotkeril/Stock_Valuation/actions/workflows/ci.yml"><img src="https://github.com/imnotkeril/Stock_Valuation/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/tests-1999%20passing-brightgreen" alt="1999 tests passing">
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-blue?logo=python&logoColor=white" alt="Python 3.11 | 3.12 | 3.13">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT license"></a>
</p>

<p align="center">
  <img src="docs/site/img/03-aapl-fair-value.jpg" alt="Fair value summary for Apple: weighted fair value $191.16 against a $337.33 price, far above the model value, confidence High" width="900">
</p>

> **For research and education only. This is not investment advice.** Every value the app shows is a model estimate built from public data (Yahoo Finance, FRED, SEC EDGAR). No output is a recommendation to buy or sell a security, and the app never trades. There is no hosted demo: it runs locally in a minute (see [Quickstart](#quickstart)).

## Highlights
- **One fair value per company, built for its sector.** 10 sector models (banks get residual income and justified P/B, REITs get NAV and P/FFO, tech gets SBC-adjusted DCF) blended by documented weights, with a label for the price against the model and a High / Medium / Low confidence.
- **One cost of capital everywhere.** Risk-free rate from FRED `DGS10`, ERP 4.4 %, Blume beta, clamped WACC (ADR-007); the DCF tab fades growth to terminal and deducts stock-based compensation.
- **A company on one screen.** The passport shows value, price, what the price needs, rating, red flags, opinions, the last report and your idea; every title opens the details.
- **Red flags by fiscal year.** 29 checks over up to ten years, each cell with its figure, rule and source, next to distress models, stress tests and market risk.
- **A journal that can prove you wrong.** Write why a company interests you and which figures would break the idea; every new report is checked against them.
- **Annual reports that answer.** A free language model on your own computer (or Claude by key) answers from 10-K reports, and code takes the quote behind every sentence from the filing. Optional.
- **Documents with sources.** A dossier of about 20 pages as PDF, PowerPoint or HTML, and an Excel workbook of the company with live formulas and three linked statements.
- **Company ratings over about 3500 US stocks.** Seven factor blocks ranked within the sector, five investor profiles, presets, sector heatmap, CSV / JSON export; tested on history with the data known at the time ([results](docs/METHODOLOGY.md#98-historical-test-of-the-rating): only a weak link to later returns).
- **Every number explained.** [docs/METHODOLOGY.md](docs/METHODOLOGY.md) lists each formula, default, bound and known bias; golden hand-computed tests pin the models.

## Architecture
```mermaid
flowchart LR
  U[Browser] --> S[Streamlit pages<br/>company, comparison, screening,<br/>forecasting, reports]
  S --> F[ValuationFactory<br/>10 sector models]
  S --> M[Models<br/>ratios, distress, risk, forecasts]
  F --> C[Cost of capital<br/>capital.py]
  F --> L[DataLoader + disk cache]
  M --> L
  S --> Q[Ratings<br/>scoring + universe snapshot, SQLite]
  Q --> Y
  Q --> E
  C --> L
  L --> Y[Yahoo Finance]
  L --> R[FRED DGS10 + macro]
  L --> E[SEC EDGAR]
  L --> K[Finnhub / Alpha Vantage / FMP<br/>optional keys]
```
Pages call the valuation factory and the analysis models; all market data goes through one `DataLoader` with a disk cache (`StockAnalysisSystem/src/data/cache`, git-ignored) that serves the last copy when a provider is down. The Market Screener reads a local SQLite snapshot (ADR-009). No server database, no accounts, no background jobs. Design decisions live in [`docs/adr/`](docs/adr/) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## What it does
Eleven pages, and 47 sections for every company.

| Area | What you get |
|---|---|
| **Company analysis** | Passport of the company on one screen (value, what the price needs, rating, red flags, opinions, reports, your idea), price chart with moving averages and volume, key statistics, business profile, performance vs. the sector ETF, technical indicators |
| **Depth of a company** | How revenue becomes net income, products, regions and orders by year, traces of an advantage against the industry, returns on capital by year, multiples against the own past, bear / base / bull scenarios, where the money went over ten years, pay of the chief executive against results |
| **Memory** | Idea journal with measurable conditions checked after each report, a page about what each report brought, and Home with what is new at the companies you watch and the reports of the next four weeks |
| **Rating and events** | Company rating with percentiles per metric, analyst consensus next to the model value, next earnings and dividend dates, price reaction to past reports, dividend and buyback history |
| **Company sections** | SEC EDGAR filings, 10-year XBRL history, segments and risk-factor changes from the last two 10-K reports (needs `SEC_EDGAR_USER_AGENT`); holdings of known investors (13F), owners above 5%, insider trades (Form 4) and forecasts of the company against what came (8-K results releases) from the same source |
| **Financials** | Income statement, balance sheet, cash flow, margins, growth/CAGR, common-size statements, financial health score, ratios with sector benchmarks, A1-A4 / P1-P4 liquidity grouping |
| **Valuation** | Weighted fair value, where the price stands against it, and a confidence level; DCF tab on unlevered FCF with growth fade and SBC; APV; relative multiples on live sector medians; asset-based value and liquidation value; sector model; precedent transactions (cross-check) |
| **Sector models** | A dedicated model for every GICS sector, with subsector methods and adjustable assumptions (see below) |
| **Risk** | Red flags by fiscal year (29 checks with exceptions by kind of company, each cell with its rule and source), Altman Z (variant chosen by sector), Springate, Zmijewski (probit), Piotroski F, Beneish M, Taffler, sensitivity tornado with the values the market price needs, liquidity and solvency, scenario and revenue stress tests, volatility, VaR / CVaR, max drawdown, Sharpe, Sortino, Treynor, Calmar, information ratio and Jensen's alpha vs. the S&P 500 |
| **Ask the Report** | A language model on your own computer (Ollama, free) or Claude (key, paid) answers from annual reports; each sentence stands with a quote that code took from the report. The same model explains a report under an idea of the journal and drafts the conclusions of a document. Optional |
| **News** | Headlines with sentiment, daily sentiment chart, peers (Finnhub; Alpha Vantage with a premium key) |
| **Comparison** | Peer comparison (performance, ratios, valuation), sector analysis vs. the market, side-by-side comparison of several sectors |
| **Screening** | Market Screener over about 3500 US companies by rating, profile and metric, with a market map, investment styles and conditions over 3-10 years; portfolios of known investors from form 13F; up to six companies side by side; ratio-based stock screener with presets and saved templates, and a valuation filter for under- and over-valued stocks |
| **Forecasting** | Forecasts of company figures, bull/base/bear scenarios, FRED macro indicators; price models (ARIMA, exponential smoothing, machine learning, neural network) as an experiment, measured against "the price does not change" |
| **Macro context** | Yield curve, New York Fed recession probability, growth / inflation phase; context only, never an input of a valuation |
| **Reports** | Dossier of a company (about 20 pages), passport, note after a report, comparison and sector overview as PDF, PowerPoint, Excel, CSV, JSON or HTML, with source and date under every table; choose and order sections, edit conclusions, add logo and colour; an Excel workbook of a company with live formulas and three linked statements |
| **Explanations** | The calculation behind a ratio with its inputs and a link to the filing; learning mode with three plain sentences for every section |

### Sector-specific valuation

`ValuationFactory` maps each company to a specialised model. Every model declares its subsectors, methods and user-adjustable assumptions, and the UI builds its controls from that declaration.

| Sector (GICS) | Model | Examples of methods |
|---|---|---|
| Technology | `TechnologySectorValuation` | SBC-adjusted DCF, revenue DCF, EV/Revenue & EV/EBITDA multiples, Rule-of-40 adjusted multiples |
| Financials | `FinancialSectorValuation` | Residual income / excess return, justified P/B, P/E, dividend discount (common equity; no DCF) |
| Energy | `EnergySectorValuation` | DCF, reserve-based NAV, sum-of-the-parts, contracted cash flows |
| Utilities | `UtilitiesValuation` | Regulated asset base, dividend discount, multiples; DCF with power-price scenarios for independent producers |
| Consumer Discretionary, Consumer Staples | `RetailSectorValuation` | Retail DCF, multiples, store-based / unit economics, sum-of-the-parts |
| Industrials | `ManufacturingSectorValuation` | Cycle-normalised DCF, replacement value, multiples, earnings power value |
| Materials | `MaterialsValuation` | DCF with price scenarios, mine NAV, replacement value, multiples, earnings power value |
| Real Estate | `RealEstateValuation` | NAV (cap rate on NOI), P/FFO and P/AFFO (Nareit FFO), real estate DCF |
| Healthcare | `HealthcareValuation` | R&D-capitalised DCF, healthcare multiples, pipeline rNPV |
| Communication Services | `CommunicationValuation` | DCF, multiples, subscriber/user-based valuation on cash margin, content library value |

All models return the same result schema (`BaseValuation.build_valuation_result`): per-method values, a weighted fair value, upside versus the current price, a label and a confidence level. Method weights and subsector overrides are listed in [docs/METHODOLOGY.md §6](docs/METHODOLOGY.md#6-sector-models-and-blending-weights).

## Screenshots
All shots are 1920x1080 from a local run on live data (prices through 2026-12-31).

| | |
|---|---|
| ![Home: Market figures, every tool, recently viewed companies; with a watch list also what is new.](docs/site/img/01-home.jpg) | ![Passport (AAPL): One screen: fair value with its usual miss, what the price needs, rating, red flags, opinions, reports.](docs/site/img/02-aapl-passport.jpg) |
| **Home.** Market figures, every tool, recently viewed companies; with a watch list also what is new. | **Passport (AAPL).** One screen: fair value with its usual miss, what the price needs, rating, red flags, opinions, reports. |
| ![Fair value (AAPL): SBC-adjusted DCF and multiples weighted into $191.16, with the range the past misses give.](docs/site/img/03-aapl-fair-value.jpg) | ![What the price expects (AAPL): The growth the price needs, next to our model, the past of the company and the analysts.](docs/site/img/04-aapl-expectations.jpg) |
| **Fair value (AAPL).** SBC-adjusted DCF and multiples weighted into $191.16, with the range the past misses give. | **What the price expects (AAPL).** The growth the price needs, next to our model, the past of the company and the analysts. |
| ![Interactive DCF (AAPL): Unlevered FCF, growth fade, SBC deducted, WACC from FRED; a cross-check of the sector model.](docs/site/img/05-aapl-dcf.jpg) | ![Red flags (AAPL): 29 checks by fiscal year, each cell with its rule and source.](docs/site/img/06-aapl-red-flags.jpg) |
| **Interactive DCF (AAPL).** Unlevered FCF, growth fade, SBC deducted, WACC from FRED; a cross-check of the sector model. | **Red flags (AAPL).** 29 checks by fiscal year, each cell with its rule and source. |
| ![Who thinks what (AAPL): Our value and every broker target on one scale, and where the difference comes from.](docs/site/img/07-aapl-opinions.jpg) | ![How it earns (AAPL): From revenue to net income in amounts or percent.](docs/site/img/08-aapl-how-it-earns.jpg) |
| **Who thinks what (AAPL).** Our value and every broker target on one scale, and where the difference comes from. | **How it earns (AAPL).** From revenue to net income in amounts or percent. |
| ![Bank valuation (JPM): Residual income, justified P/B and DDM instead of a DCF: $272.83.](docs/site/img/09-jpm-fair-value.jpg) | ![Market map: The S&P 500 by size, coloured by rating, valuation, price change or our value.](docs/site/img/10-market-map.jpg) |
| **Bank valuation (JPM).** Residual income, justified P/B and DDM instead of a DCF: $272.83. | **Market map.** The S&P 500 by size, coloured by rating, valuation, price change or our value. |
| ![Known investors: Portfolios from form 13F by quarter, side by side.](docs/site/img/11-known-investors.jpg) | ![Peer comparison (JPM): JPM against five banks: value, what the price needs, rating, flags; then performance and ratios.](docs/site/img/12-peer-comparison.jpg) |
| **Known investors.** Portfolios from form 13F by quarter, side by side. | **Peer comparison (JPM).** JPM against five banks: value, what the price needs, rating, flags; then performance and ratios. |
| ![Sector guide: How a sector earns, its economics over ten years and its leaders.](docs/site/img/13-sector-guide.jpg) | ![Reports: A dossier, note, comparison or workbook: choose the sections, edit the conclusions, download.](docs/site/img/14-reports.jpg) |
| **Sector guide.** How a sector earns, its economics over ten years and its leaders. | **Reports.** A dossier, note, comparison or workbook: choose the sections, edit the conclusions, download. |
| ![Journal (AAPL): Why this company, and the figures that would prove you wrong, checked after each report.](docs/site/img/aapl-journal.jpg) | ![Ask the Report (AAPL): A local language model answers from the annual report; every sentence stands with its quote.](docs/site/img/aapl-ask.jpg) |
| **Journal (AAPL).** Why this company, and the figures that would prove you wrong, checked after each report. | **Ask the Report (AAPL).** A local language model answers from the annual report; every sentence stands with its quote. |
| ![After the report (AAPL): What one report changed: results, unusual moves, promises, flags, targets.](docs/site/img/aapl-after-report.jpg) | ![Scenarios (AAPL): Bear, base and bull from the company's own ten years; change any figure.](docs/site/img/aapl-scenarios.jpg) |
| **After the report (AAPL).** What one report changed: results, unusual moves, promises, flags, targets. | **Scenarios (AAPL).** Bear, base and bull from the company's own ten years; change any figure. |

## Quickstart
Requirements: Python 3.11+ (CI runs 3.11, 3.12 and 3.13).

```bash
git clone https://github.com/imnotkeril/Stock_Valuation.git
cd Stock_Valuation
uv sync                                  # exact versions from uv.lock, dev tools included
uv run python StockAnalysisSystem/run.py
```

Without [uv](https://docs.astral.sh/uv/): `python -m venv .venv`, activate it, `pip install -r StockAnalysisSystem/requirements.txt` (minimum versions), then `python StockAnalysisSystem/run.py`.

Open http://localhost:8501 (health check: `/_stcore/health`). Pick a quick-start ticker on Home, or choose **Company Analysis** in the sidebar, type a name or ticker and press Enter.

### Docker
The image needs a `.env` file (copy `.env.example`; empty values are fine).
```bash
docker build -f StockAnalysisSystem/Dockerfile -t stock-analysis .
docker run -p 127.0.0.1:8501:8501 --env-file .env stock-analysis
```

## Configuration
Copy `.env.example` to `.env` (repository root or `StockAnalysisSystem/`). Every setting is optional: Yahoo Finance and FRED work without a key, and a feature that needs a missing key explains what to add.

| Variable | Purpose |
|---|---|
| `ALPHA_VANTAGE_API_KEY` | Fallback for prices and symbol search; company overview and news sentiment only with a premium key |
| `FINNHUB_API_KEY` | Company news and peers |
| `FINANCIAL_MODELING_PREP_API_KEY` | Recent M&A announcements on Valuation > Precedents |
| `SEC_EDGAR_USER_AGENT` | Your name and e-mail (SEC requirement) for filings and 10-year XBRL history; required for the Market Screener ratings |
| `ANTHROPIC_API_KEY` | Claude on Reports and News > Ask the Report; a free model through [Ollama](https://ollama.com) needs no key |
| `STOCK_ANALYSIS_OFFLINE` | `1` = never call external APIs, serve cached data only |
| `STOCK_ANALYSIS_RISK_FREE_RATE` | Fix the risk-free rate in percent instead of the live FRED 10-year yield |

Use **Data & settings > Clear cached data** in the sidebar to force a refresh. Optional packages: `prophet` (Prophet forecasts), `pypdf` (own PDF on Ask the Report), `anthropic` (Claude).

## Testing
| Task | Command |
|---|---|
| Install dev tools | `uv sync` (or `pip install -r StockAnalysisSystem/requirements-dev.txt`) |
| Tests (offline, 1999) | `python -m pytest -o addopts="" -p no:warnings` |
| Lint | `python -m ruff check StockAnalysisSystem` |
| Docs check | `python StockAnalysisSystem/tools/docs_check.py` |

The suite never touches the network: it uses statements and prices recorded from Yahoo Finance for Apple and Microsoft, synthetic companies for every sector, golden hand-computed values for DCF, WACC, APV, residual income and DDM, and drives every Streamlit page with `streamlit.testing.v1.AppTest`. CI installs the locked versions (`uv sync --locked`) and runs ruff and pytest on Python 3.11-3.13 for every push and pull request. Live checks against real data run with `python StockAnalysisSystem/tools/live_valuation_check.py`.

## Using the models from Python
```python
from StockAnalysisSystem.src.utils.data_loader import DataLoader
from StockAnalysisSystem.src.valuation.sector_factor import ValuationFactory

factory = ValuationFactory(DataLoader())
result = factory.get_company_valuation("AAPL")
print(result["value_per_share"], result["potential_upside"], result["recommendation"]["label"])
for key, method in result["valuation_methods"].items():
    print(method["method"], method["value_per_share"])
```

## Project structure
```
StockAnalysisSystem/
├── run.py                         # Launcher (python StockAnalysisSystem/run.py)
├── Dockerfile
├── requirements.txt / requirements-dev.txt   # pip fallback; uv uses pyproject.toml + uv.lock at the root
├── tools/
│   ├── build_base_rates.py        # Counts how often companies grew that fast (data/reference/base_rates.csv)
│   ├── docs_check.py              # Checks links, pictures, disclaimer, and that the site covers every page and section
│   ├── live_valuation_check.py    # Live fair values for given tickers (network)
│   ├── refresh_universe.py        # Builds or updates the Market Screener snapshot
│   ├── similar_cases_study.py     # Tests similar situations on history and builds their cases
│   └── validate_scores.py         # Tests the rating on history (long download)
├── src/
│   ├── main.py                    # App shell: navigation, company selection, data loading
│   ├── navigation.py              # Page names and cross-page navigation helpers
│   ├── config.py                  # Settings, sector names, DCF parameters, risk-free fallback
│   ├── utils/
│   │   ├── data_loader.py         # yfinance / Alpha Vantage / FRED access with caching
│   │   ├── rates.py               # Risk-free rate (override -> FRED DGS10 -> fallback)
│   │   ├── filing_facts.py        # Segments and risk-factor changes from 10-K reports
│   │   ├── financial_data.py      # Robust statement line-item lookup, canonical data bundle
│   │   ├── guidance.py            # Forecasts of the company in its results releases
│   │   ├── insider.py             # Insider transactions from SEC Form 4
│   │   ├── news_sentiment.py      # Finnhub and Alpha Vantage news
│   │   ├── sec_edgar.py           # SEC EDGAR filings and XBRL history
│   │   ├── journal.py, whats_new.py, user_store.py   # Ideas, news of watched companies, your own data
│   │   ├── holdings_13f.py, portfolios_13f.py        # Known investors from form 13F
│   │   ├── report_layout.py, report_pptx.py          # Layout of PDF and PowerPoint reports
│   │   ├── visualization.py       # Shared Plotly charts
│   │   └── export.py              # Excel / CSV / JSON / HTML / PDF exports
│   ├── models/                    # Ratios, distress models, red flags, expectations, scenarios, returns on capital,
│   │                              # conditions of an idea, stress tests, precedents, similar cases, forecasting
│   ├── valuation/
│   │   ├── capital.py             # One cost of capital for every model (ADR-007)
│   │   ├── base_valuation.py      # Unified valuation contract, recommendation and confidence
│   │   ├── dcf_models.py          # Multi-stage, forecast-driven, Monte Carlo and scenario DCF
│   │   ├── apv.py                 # Adjusted present value
│   │   ├── liquidation.py         # Orderly and forced liquidation value
│   │   ├── sector_factor.py       # ValuationFactory: sector -> model
│   │   └── sector_specific/       # One model per sector
│   ├── ai/                        # Ask the Report, comment for the journal, text for reports: passages, models, checked quotes, limit
│   ├── universe/                  # Wide US universe: bulk sources, refresh, SQLite store (ADR-009)
│   ├── scoring/                   # Factor metrics, rating, profiles, export, historical test
│   ├── industry/                  # List of 132 large caps, sector benchmarks and metrics, live sector medians
│   ├── data/                      # reference/ (tables shipped with the app); cache/, user/, universe/ are git-ignored
│   └── pages/                     # Streamlit pages (company analysis, comparison, screening, ...)
└── tests/                         # Offline test suite, including golden hand-computed values
```

## Data sources and limitations
- Market data and fundamentals come from Yahoo Finance via `yfinance` (unofficial API: availability and field coverage vary by company).
- The risk-free rate is FRED `DGS10`; SEC filings, holdings of known investors and insider trades come from SEC EDGAR; news comes from Finnhub and Alpha Vantage when their keys are set.
- Statement history is limited to what the provider returns (typically 4-5 annual periods; SEC EDGAR adds up to 10 years).
- Peer Comparison, Stock Screener and Valuation Filter use a curated list of about 130 large-cap US companies (`src/industry/universe.py`); the Market Screener covers about 3500.
- Valuation outputs depend heavily on assumptions and on known simplifications; the open items are listed in [docs/METHODOLOGY.md §10](docs/METHODOLOGY.md#10-known-biases-and-open-items).

## Security
The app is local and single-user: it binds to `localhost` (Docker binds `0.0.0.0` inside the container), has no accounts and never places orders. API keys are read from `.env` only and never committed. Your journal, watchlist and templates stay in `StockAnalysisSystem/src/data/user` on your computer. Text leaves it only if you choose Claude and agree to it first. See [SECURITY.md](.github/SECURITY.md) for reporting.

## Documentation
The [documentation](docs/site/index.md) describes every page and section with pictures: [install and run](docs/site/start/install.md), [your first company](docs/site/start/first-company.md), [typical tasks](docs/site/tasks/value-a-company.md), [Company Analysis](docs/site/company/index.md), [settings and commands](docs/site/reference/settings.md), [troubleshooting](docs/site/reference/troubleshooting.md). It can also be [built as a site](.github/CONTRIBUTING.md#documentation-site) with a menu and a search.

[Methodology](docs/METHODOLOGY.md) · [Architecture](docs/ARCHITECTURE.md) · [Decisions](docs/adr/) · [Changelog](CHANGELOG.md)

## Contributing
Issues and pull requests are welcome; see [CONTRIBUTING.md](.github/CONTRIBUTING.md).

## License
MIT. See [LICENSE](LICENSE).
