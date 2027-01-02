# Optional keys

Valuation, statements, risk and comparison work without any key. Each setting below adds something. A part that misses its setting says what to add.

## How to set them

1. Copy `.env.example` to `.env` in the root of the project.
2. Write the values behind the names.
3. Start the app again.

The file `.env` stays on your computer and is not part of the repository. Never put it into a message, a picture or a bug report.

## What each one adds

| Setting | Adds | Where to get it |
|---|---|---|
| `SEC_EDGAR_USER_AGENT` | Ten years of history, filings, products and regions, known investors, insider trades, red flags over more years, ratings in Market Screener | Nothing to order: write your own name and e-mail, for example `Jane Doe jane@example.com`. SEC asks for a contact |
| `FINNHUB_API_KEY` | Headlines and their tone under [News](../company/reports-and-news.md#news) | finnhub.io, free |
| `ALPHA_VANTAGE_API_KEY` | Second source of prices and search; tone of news by company needs their paid plan | alphavantage.co, free |
| `FINANCIAL_MODELING_PREP_API_KEY` | Latest takeovers under [Precedents](../company/valuation.md#precedents) | financialmodelingprep.com |
| `ANTHROPIC_API_KEY` | Claude instead of a free local model in [Ask the Report](../company/ask-the-report.md); also needs `pip install anthropic` | platform.claude.com, paid per use |
| `STOCK_ANALYSIS_OFFLINE` | `1` means: never call the internet, use stored data only | - |
| `STOCK_ANALYSIS_RISK_FREE_RATE` | A risk-free rate of your own in percent, for example `4.5` | - |

**Start with `SEC_EDGAR_USER_AGENT`.** It is free, takes a minute and opens the largest part of the app.

## A language model on your own computer

[Ask the Report](../company/ask-the-report.md), the AI comment in the journal and the AI text for reports need a model. The free way:

1. Install [Ollama](https://ollama.com).
2. Get a model: `ollama pull qwen3.5:9b` (about 6.5 GB; it ran on a graphics card with 8 GB).
3. Keep Ollama running. The model appears in the list **Model** in the app.

Nothing leaves your computer this way.

## Optional packages

| Package | Adds |
|---|---|
| `pypdf` | **Check my PDF** in Ask the Report |
| `anthropic` | Claude |
| `prophet` | One more price model on the page Forecasting |
