# Owner's knowledge base vs the software (2026-11-26)

Source: `E:\Main\Main\Папки\WildMarketCapital\База знаний, Шаблоны и тд` (owner's notes, Russian PDFs;
the Notion page "Finance clerk guide" was not readable here - no Notion connector in the session).
The software was built from textbook methods, not from these notes; this file maps one to the other.

## Covered
| Note | In the software |
|---|---|
| Income approach: DCF, DDM, capitalisation, WACC, CAPM | DCF tab + sector DCFs, DDM (Gordon), WACC/CAPM (Blume beta), APV |
| Comparative approach: multiples, precedent transactions | Relative tab, Precedents tab |
| Cost approach: NAV | Asset-Based tab (haircut slider), REIT NAV |
| Fundamental models: DCF, DDM, RIM, multiples, SOTP | all present (RIM = financial-sector excess return) |
| Ratios: liquidity, profitability, leverage, efficiency, valuation (P/E, P/S, P/B, P/CF, P/FCF, PEG, ROE, ROA, ROIC) | Financials > Ratios, Overview key ratios |
| Risk: stress testing, VaR, drawdown, volatility, Z-score | Risk tab (Altman/Springate/Zmijewski, scenarios, VaR/CVaR) |
| Sectors (11 S&P sectors, key metrics) | 8 sector models; NIM, loan/deposit, FFO/P-FFO, NAV, cap rate, occupancy, reserves, ARPU, churn, same-store, inventory turnover, rate base, backlog, R&D/revenue, dividend yield |

## Gaps (candidates, owner decides)
| Gap | Source note | Effort |
|---|---|---|
| Liquidation value as a separate method | Оценка бизнеса 3.2 | small |
| Value adjustments: control premium, excess/non-core assets, contingent liabilities | Оценка бизнеса 5.x | medium (inputs are user-entered) |
| Sortino, Treynor, Calmar, Information ratio, Jensen's alpha on the Risk tab | Список моделей §2 | small |
| Capital adequacy (CET1) for banks | Секторы, Financials | blocked: not in yfinance statements |
| Materials / Utilities / Staples as own models (today: manufacturing / energy / retail) | Секторы 6, 8, 10 | medium |
| Insider transactions | Фундаментальная оценка 11.4 | small with Finnhub key |
| Russian A1-A4 / P1-P4 balance liquidity grouping | Финанализ из универа | small |
| Qualitative: Porter five forces, moat, management | Фундаментальная оценка 3-4 | out of scope (not computable) |

Out of scope by SPEC §6: portfolio optimisation (Markowitz, Black-Litterman, Kelly), GARCH family,
microstructure / HFT, stat-arb, macro (Notion Macro folder; owner dropped MacroLens ideas).

## Update 2026-12-26: Notion guides and GitHub stars
Read in Notion: "Finance clerk guide" and its main pages on company valuation, red flags, factor investing, S&P 500 sectors and the list of models. Read later the same day: the university notes, "Оценка бизнеса", "Практические рекомендации по оценке бизнеса", "Top 60 Quantitative Trading Research Ideas" and the four AI research guides (trading, not for this app). The only new gap in them is the financial stability type (own working capital against inventories).
Closed since the table above: insider transactions, value adjustments, liquidation value, A1-A4 / P1-P4 grouping.
Already present: Rule of 40, bank efficiency ratio, EV/FCF, labour productivity, Beneish, Piotroski, the factor blocks (quality, value, growth, safety, momentum).

| Still missing | Guide | Data |
|---|---|---|
| One red-flag checklist with trends (receivables or inventory growing faster than sales, profit up while cash flow falls, goodwill share, short interest, auditor change, restatement) | Красные флаги | statements, yfinance, SEC 8-K item codes |
| Multiples against the company's own past | Финансовые мультипликаторы | prices and SEC history |
| ROIC minus WACC over years | Акции в секторах | statements |
| Order backlog | Секторы S&P 500 | SEC `RevenueRemainingPerformanceObligation`, found for BA, LMT, CRM |
| P/TBV and ROTCE for banks | Специфика оценки по типам бизнеса | statements |
| Own models for Materials and Utilities | Секторы S&P 500, the original brief | statements; changes fair values |

Blocked: CET1 / Tier 1 is not in the SEC company facts of JPM and BAC either. Same-store sales, churn, ARPU and drug pipelines have no free structured source.

GitHub stars (`imnotkeril/awesome-stars`, 425 repositories, judged by category and description only):
- this app: FinanceDatabase, fja05680/sp500, alphalens-reloaded, FinceptTerminal, Financial-Modeling-Prep-API, anthropics/financial-services, TradingAgents, FinGPT, lightweight-charts, awesome-quant;
- Portfolio app: quantstats, ffn, FinQuant, gs-quant; MacroLens: fredapi.

## Update 2026-12-26: services and repositories reviewed
The review is a table in the owner's Notion, page "Invest": https://app.notion.com/p/442ae63d56cc81808203ff5d457f9f3c (42 rows on services, 20 on GitHub). Its "Проверка" column says whether the site was opened or judged from reviews; prices marked as coming from guides date from 2025.

Ideas worth taking, none approved yet:

| Idea | Seen at |
|---|---|
| Rating shown as plain yes/no checks with the figure behind each | Simply Wall St |
| Red flags with severity and a "possible value trap" mark | GuruFocus, Stock Rover |
| Multiples against the company's own mean, high and low | TIKR, Koyfin |
| ROIC minus WACC over years | New Constructs |
| Required discount grows with uncertainty | Morningstar |
| Changes of analyst forecasts | Seeking Alpha |
| Growth implied by the terminal multiple, in the Excel DCF | Macabacus |
| Point-in-time S&P 500 membership when validating the rating | fja05680/sp500, alphalens-reloaded |
| Report structure and the AI memo (F39) | anthropics/financial-services, TradingAgents |
| Cross-check of our formulas | FinanceToolkit |

Limits: FinceptTerminal is AGPL-3.0, so take ideas only, no code. Before payments the data needs a commercial licence: Financial Datasets lists $2,000 a month, FMP needs an Enterprise contract, Yahoo gives no such right.

## Update 2026-12-26: second, deeper look and the idea list
Eight rows were added to the same Notion table: Fiscal.ai, Alpha Spread, thesis trackers (Clargus, AllMind, FN2), Hudson Labs, Mauboussin's base rates, AlphaSense and Hebbia, Validea, Stock Unlock and Qualtrim.

Approved in principle by the owner (each still needs a SPEC row and a plan task): "above / below the model value" instead of Buy / Sell, price forecasts moved to the background, snapshots of rating and fair value, company passport, "what the price implies", idea journal, sector depth, better reports and the AI memo. The deep study of a company and its report must stay a strength next to the quick passport. Design and payments: dropped for now.

New ideas, not approved yet:

| Idea | Seen at | Data |
|---|---|---|
| Base rates: how often companies of this size grew that fast, next to the growth the price implies | Mauboussin (Morgan Stanley) | our SEC facts |
| Similar situations in the past and what followed over 3-5 years | none found | our SEC facts; survivors only |
| Investment style checks with a reason for every pass and fail | Validea, Koyfin | have |
| Price against our own fair value by year | Alpha Spread, GuruFocus | have, 2015-2026 |
| Bear, base and bull values with the company's past next to each assumption | Alpha Spread | have |
| How management spends the money: buybacks and the price paid, goodwill, dilution, return on new capital | Morningstar | have |
| Red flags by year, 8-K events, SEC comment letters | Hudson Labs, GuruFocus | SEC |
| Page after each report: what changed in facts, value and red flags | Hudson Labs, Fiscal.ai | have, SEC |
| Click a figure to see its formula and the filing | Fiscal.ai | have, SEC |
| Money flow diagram from revenue to profit | Fiscal.ai | have |
| CEO pay against results | none found | SEC proxy statement; not in the company concept API |
| One set of questions to several annual reports at once | AlphaSense, Hebbia | needs the AI memo first |

Already in the app: segments, products and regions, and paragraphs added to or removed from the risk factors (F38).

Idea journal, proposed design: the app drafts 3-5 measurable conditions from its own numbers, the user edits and accepts them, and after every new report the app marks each one as holding, weakening or broken with the figure and its source. No AI and no copying from other services. AI text is an optional later layer.
