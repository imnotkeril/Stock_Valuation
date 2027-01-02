# Changelog

All notable changes to Stock Analysis System. Format: [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), versioning: [SemVer](https://semver.org/). Dates are commit dates.

## Repository and documentation (2027-01-02)
- About 80 functions and constants that nothing used, and two modules nobody imported, are removed. Fair values, ratings and labels do not change.
- README, SECURITY and ARCHITECTURE describe the application as it is now: passport, red flags, journal, language models, reports, and what leaves your computer.
- **Documentation site** in `docs/site`: how to start, typical tasks, every page and section with pictures, the method, settings, troubleshooting, FAQ and a
  glossary. It reads on GitHub and builds into a site with a menu and a search. `docs/USER_GUIDE.md` now points to it.
- `docs_check.py` also checks that the site covers every page and section of the app, and runs with the tests.
- New screenshots of the sections of a company and of the pages. They were taken with an empty user folder.
- Docker: the documented command publishes the port on your own computer only, and your own data (`src/data/user`) is no longer copied into the image.

## AI texts and the shareholder meeting (2027-01-02)
- **Journal**: **Explain the last report with AI** under an idea. Code lists how your conditions changed; a language model looks in the quarterly or annual
  report for the reasons the company gives, each with its quote. One comment is kept for each report. No condition changes.
- **Reports, Customise**: **Write the conclusions with AI** puts a few connected paragraphs from the figures of the document into the field of the
  conclusions, where you can edit them or go back to the text before. A sentence with a figure the document does not hold is left out.
- **Reports and News, Earnings and Dates**: the date of the next **shareholder meeting**, read from the proxy statement filed with SEC; also in the dossier.
- **Ask the Report**: the place of a quote names the segment it is about, so that the loss of one segment does not read like a loss of the company.
- All of it works with the free model on your own computer; without a model nothing else changes. If you gave your consent to Claude, the application asks again, because
  the figures of your documents can now be sent as well.
- Fixed: **Customise** closed itself at the first click after a dossier, a comparison or a sector report was built. A few lines of these reports say more clearly
  what a rate is counted for (a year) and what is due (debt).
- Fair values, ratings and labels do not change.

## Ask the Report (2027-01-02)
- **Reports and News, Ask the Report**: a language model answers a question from up to ten annual reports, writes a memo on the latest one, or puts the
  yearly figures of your own PDF beside the reported ones. Every sentence stands with its quote and place; code takes the quote from the report and drops
  what it does not prove, such as a figure from the column of another year.
- Works with a free model on your own computer (Ollama) or with Claude by key. Without either, the section says what to do and nothing else changes.
- Claude: consent before the first use, highest cost beside the button, monthly limit.
- An answer can be put into a new idea of the journal. Optional packages: `pypdf` (own PDF), `anthropic` (Claude).
- Fair values, ratings and labels do not change.

## Checks before release (2027-01-02)
- **Fixed: wrong source data in the company rating.** Net income of 67 companies (Arista, FedEx, Medtronic, Schwab) came from a proxy statement
  in another unit, so their returns read as zero; the annual report decides now. 46 banks and lenders (M&T, Huntington, Zions) and two property owners report only fees
  as revenue there; their revenue is "No data" instead of a wrong margin and growth. **Ratings of these companies change**, those of others
  in their sectors a little. Refresh the company list on Market Screener to get the corrected figures.
- The historical test of the rating was counted again with the corrected bank figures: the conclusions are the same.
- Sector and industry names from the data provider are escaped before they are shown.
- Fair values and labels do not change.

## Similar situations (2027-01-02)
- **Valuation, Similar Situations**: companies of the sector that once were in a similar situation, and what became of them in 3 and 5 years. Labelled "Examples,
  not a forecast": a test on eight past years, with rules written down beforehand, found no power to tell the later return.
- Fair values, ratings and labels do not change.

## Reports (2027-01-02)
- **Reports, Dossier**: everything about one company in ten chapters, and **Passport** on two pages, as PDF, PowerPoint or HTML. Every table and
  chart has its source and date; conclusions with reasons for and against are drafted by rules and can be edited.
- **Reports, Note**: what one of the last eight reports changed. **Comparison** (two to six companies) and **Sector** are new documents and replace the old ones.
- **Reports, Workbook**: one company in Excel with live formulas and no macros: ten years of statements, ratios, a forecast of three linked
  statements, the cash flow model, similar companies, three scenarios and checks.
- **How** next to ratios and metrics opens the calculation: formula, inputs, period, line of the annual report and a link to the filing.
- **Learning mode** in the sidebar: three plain sentences at the start of every page and section. Off by default.
- Fixed: earnings per share of the ten-year history are on today's share basis, so a split no longer looks like a fall; a total of all sales is no
  longer named as a product a company depends on; the list of similar companies appears right after the first download of the universe.
- Fair values, ratings and labels do not change.

## Sectors and market (2027-01-01)
- **Sector Analysis, Sector guide**: how each of the 13 groups of companies earns, the figures that matter there, leaders and laggards, a chart of any two figures.
- **Business, Industry Metrics**: the same figures for one company by year and against the sector; what no service has can be typed in with its source.
- **Investment styles** on Overview, on the Passport and in the Market Screener: value, quality, growth, dividends and turnaround as lists of checks with their
  figures, with own lists for financial companies and real estate.
- **Market Screener** has four new tabs: Map, Styles, By history (conditions over 3-10 years) and Did it work (the next year's return of the best and the worst
  fifth of the rating; the best was ahead in 5 of 12 years). Companies show styles and serious flags.
- **Peer Comparison, Passports**: up to six companies side by side with the best and the worst of each row.
- **Known Investors** is a new page: portfolios of 20 managers by quarter, what several of them hold, two side by side.
- Fair values, ratings and labels do not change.

## Depth of a company (2027-01-01)
- **Business** has three tabs. How It Earns: the way from revenue to net income as a picture, for a year or a quarter, with own lines for
  banks and insurers. Products and Regions: revenue by segment, product and region over four years, dependence on one of them, orders not
  delivered yet. Advantages: what a lasting advantage leaves in the figures, against the industry, and room for your own words.
- **Financials, Returns on Capital**: what every dollar in the business earned by year against what it costs. Under Balance Sheet: when the
  debt has to be repaid, and the type of financial stability.
- **Valuation, History**: multiples of today against the company's own 5 and 10 years; by button the price and our value at the end of every
  year since 2015, from the reports known then.
- **Valuation, Scenarios**: bear, base and bull case of the cash flow method with your own figures, saved and added to reports.
- **Management** has three tabs: Dividends and Buybacks; Where the Money Goes (ten years of sources and uses, the price paid for
  buybacks, new shares, acquisitions); CEO Pay (pay against the return of the shares and net income).
- Fair values, ratings and labels do not change.

## Memory: ideas, reports and what is new (2026-12-28)
- **Journal** is a new section of every company: why you follow it and three to five conditions that can prove you wrong, proposed from
  the company's own past. After each report every condition is judged: holding, weakening, broken or no data.
- **Idea Journal** is a new page: all ideas with price and value then and now, their conditions, the next report, lessons of closed ideas,
  save and load as a file. The Passport shows your idea too.
- **Reports and News, After the Report**: what any of the last eight reports brought, in nine parts: results against forecasts, changes that are
  unusual for the company, promises, red flags, SEC documents, our value, broker targets, reaction of the price, your idea.
- **Reports and News, Events**: SEC documents of the company with a filter by weight.
- **Home, What is new**: what changed at the companies you watch since the last check, most important first; a click opens the place. Next to
  it the reports of the next four weeks and the state of your ideas. Checked on opening after 24 hours or by button.
- Fair values, ratings and labels do not change.

## Company passport (2026-12-27)
- **Passport** is the new first section of Company Analysis: fair value, a ruler with the price and the broker targets, what the price
  needs, rating, red flags, opinions, reports, strongest and weakest metrics on one screen of 1440x900. A click on a title opens
  the section; the figures are the same there.
- The company header is shorter: the date of the data stands next to the sector.

## Red flags by year (2026-12-27)
- **Risk, Red Flags**: 29 checks of debt, liquidity, profit, quality of earnings, dilution, documents, market and price, with
  exceptions for banks, real estate, utilities, shops, raw materials and biotech. One column per fiscal year, up to ten with SEC
  data; a click on a cell shows the figure, the rule and the source.
- **Valuation, Summary** and **Sector Model**: a note "Possible value trap" when the price is below the model value and there are at
  least two serious flags or three years of falling revenue. Fair values, ratings and labels do not change.
- **Risk** has five tabs: Red Flags, Financial Health, Stress Tests, Market Risk, Crises and Economy.

## Agreement of methods (2026-12-27)
- **Valuation, Summary** and **Sector Model**, valuation report: a badge next to the fair value tells whether the methods agree, differ or
  argue, and how far such values were from later prices in the sector. Fair values do not change.

## How long growth must last (2026-12-27)
- **Valuation, Expectations**: how many years growth must last before the value reaches the price, at our rate, at the past rate of the
  company, at the rate analysts expect and at 10%, with the share of companies that kept that pace for 10 years.
- Real estate trusts are explained by the price per dollar of FFO and by the cap rate instead of the cash flow model, with FFO per share
  by year. Fair values do not change.

## Known investors, insiders and funds (2026-12-27)
- **Opinions, Investors**: shares of the company held by 20 known investors (SEC form 13F) with the weight in their portfolio, the change
  to the last quarter and up to 12 quarters of history; owners above 5% with the age of their statement. The list can be edited.
- **Opinions, Insiders and Funds**: trades of directors straight from SEC Form 4, purchases and own sales apart from sales under a plan;
  short positions; largest funds and institutions. The Finnhub key is no longer needed for it.
- **Opinions, Letters and Documents**: own entries with a link, a PDF, a target and notes, kept on this computer; a target appears in the
  overall picture as "Added by me". Links to public letters of 12 funds and companies.
- **Opinions, Company Outlook**: what the company forecasts in its last results release, as short quotes, and "Promised and delivered":
  its earlier ranges for revenue and earnings per share against the reported figures.
- After a refusal by SEC the application pauses for ten minutes and names the reports that are missing.

## What brokers think (2026-12-27)
- **Opinions** starts with **Overall Picture**: price, our value with its usual miss and every current broker target on one scale,
  and "Where we differ and why" with the parts that can be calculated (time, growth).
- **Brokers** lists the last target of every firm with its change, the distance to the price and to our value, and how far earlier
  targets of that firm on this company missed. Below: targets and price over five years, changes of the estimates.

## Price forecasts in the background (2026-12-26)
- **Forecasting** is the last page of the menu, and its price models are the last tab, **Experimental: price models**.
- After a run the page says whether the models were closer to the real price than "the price does not change" on past periods they
  did not see. It replaces the backtest of a single period.

## What the price expects (2026-12-26)
- New tab **Valuation, Expectations**: the revenue growth and margin at which our model gives exactly the market price; for banks and
  insurers the return on equity, for regulated utilities the growth of their assets. The fair value does not change.
- Next to it: the growth of the company so far, the estimate of analysts, and how many companies of the same size grew that fast.
- Fixed: the ten-year history from SEC filings lost years when a company changed the tag of its revenue (Apple and Microsoft among
  others, 20 of 30 large companies checked, now 4 with a gap in the earliest years).

## Value history (2026-12-26)
- The app stores price, fair value, range, label and confidence of a company once a day when you open it. New tab **Valuation,
  History** shows them as a chart and a table and marks the day the method changed.
- Market Screener: **Value the S&P 500** does the same for every member, with stop and resume; **What changed** compares any two dates.

## Price against the model (2026-12-26)
- The label of a valuation now says where the price stands: **Far below, Below, Close to, Above, Far above model value**. The bands,
  the colours and the values did not change. Buy, Hold and Sell are shown only as words of brokers.
- Next to it: a guide for 3-5 years, and a note when the gap is smaller than the usual miss of the model in the sector.
- Reports and exports: the column "Recommendation" is now "Price vs model".

## Sections of Company Analysis (2026-12-26)
- New layout: **Overview, Business, Financials, Valuation, Opinions, Management, Risk, Reports and News, Peers**. Nothing was removed.
- Only the open section is calculated: a click takes about 0.4 seconds instead of 4. Inputs survive a visit to another section.
- Tabs have their padding and background back (the styling was written for an older Streamlit).
- Fair values are frozen by a test: new features may not move them.

## Value adjustments (2026-12-26)
- Valuation: tab **Adjustments** - the fair value after pension deficits, clean-up, legal claims and disputed taxes (filled in from SEC
  annual reports, editable), and the highest takeover premium that value covers. A what-if: the fair value does not change.

## Similar companies (2026-12-26)
- Market Screener: tab **Similar companies** - groups of companies with similar numbers inside a sector, described in words, and
  the ten closest companies to any one. Changes no fair value or rating.

## Excel model, past crises, report library (2026-12-23)
- Reports: **Save to library** keeps the finished files on this computer; saved reports can be downloaded again or deleted.
- DCF tab: **download as Excel with formulas** - your current inputs, the forecast and the sensitivity grid recalculate in Excel.
- Risk tab: **results in past crises** - revenue, profit, cash flow and dividends in 2008-2009, 2020-2021 and 2022-2023
  against the year before, from SEC annual reports.

## Links with the economy and peers (2026-12-23)
- Risk tab: **sensitivity to the economy** - how the share moved with real rates, expected inflation, oil and the dollar.
- Peer Comparison: **correlation** of weekly returns, the peer that moves most alike and the most independent one.
- Dividends tab: five-year **dividend projection** with the payout ratio if earnings stay flat.
- Home: market line with S&P 500, Nasdaq, VIX, 10-year Treasury yield and oil.
- None of these changes a fair value, a rating or a recommendation.

## Valuation accuracy (2026-12-23)
- DCF: the value is as of today instead of the last fiscal year end; cash arrives in the middle of the year.
- Long-term securities and equity-method stakes count towards the equity value (Apple, Alphabet, Coca-Cola, Sempra).
- Interest tax saving at the marginal rate of 25 %; the DCF tab deducts minority interest and preferred stock.

## Past accuracy and annual report facts (2026-12-23)
- The fair value shows how far it usually was from the price 12 months later (historical test, by sector), on the page and in
  the reports. The texts under the label no longer read like a forecast.
- Overview > SEC filings: **Segments and risks** reads the last two 10-K reports: revenue by segment, product and region, and
  paragraphs added to or removed from the risk factors. No AI. **Annual history** adds the level and spread of returns.
- The latest 10-K is also found for Exxon Mobil (new registrant) and for banks with long filing lists.
- Clicking "Load from SEC EDGAR" no longer makes the tabs below jump back to the first one.

## Share classes fix (2026-12-23)
- Value per share counts every share class: Alphabet, Berkshire, Meta, Visa, Nike, UPS and Estée Lauder were overstated.

## [Unreleased]

### Added
- **Market Screener** over about 3500 US-listed companies: a local snapshot built from bulk sources (ADR-009), a rating from seven
  factor blocks ranked within the sector, five investor profiles, presets, sector heatmap and map, "What changed", CSV and
  JSON export. (T28-T32)
- **Company rating and analyst consensus** on Overview, next to the model's fair value. The rating never feeds the fair value. (T33)
- **Dividends tab**: history, streaks, payout from earnings and free cash flow, buybacks, effect of the share count on EPS. (T34)
- **Events**: next earnings and dividend dates, price reaction to past reports against the sector ETF. (T35)
- **Earnings quality** on Risk: Piotroski checklist, Beneish M-score, accruals, Taffler, productivity. (T36)
- **Watchlist and recently viewed companies** on Home. (T37)
- **Macro context**: yield curve, New York Fed recession probability, growth / inflation phase. (T38)
- **Sensitivity tornado**, the assumption values the market price needs, operating break-even. (T39)
- **Report builder**: choose and order sections, templates, own conclusions and comments, logo and colour, table of contents;
  **PowerPoint** reports (ADR-010) and interactive charts in HTML. (T41, T42)
- **Historical test of the rating** with the data known at the time: `tools/validate_scores.py`, results in METHODOLOGY 9.8. (T45)

### Changed
- **Materials companies have their own model**: DCF with three price scenarios and paid-for growth, mine NAV for miners, January
  2026 multiples. Fair values change (for example LIN 144 -> 188, NUE 114 -> 149). Packaging companies moved here. (T43)
- **Utilities have their own model**: rate base less deferred taxes with authorised ROE and equity ratio; independent power
  producers are no longer valued as regulated companies. Fair values change (for example AEP 90 -> 104, CEG 57 -> 97). (T44)

### Fixed
- The 10-year SEC history of companies that re-registered under a new holding company (XOM, SYY) was empty.
- Download buttons on Reports cut off their labels in narrow windows.

## [1.0.0] - 2026-11-27

First public release: a local Streamlit app for sector-specific valuation, screening and risk analysis of US large caps, for research and education only.

### Added
- **Liquidation value** on Valuation > Asset-Based: orderly and forced value per share from asset-class recovery
  rates (cash 100 %, receivables, inventory, long-term investments, PP&E, other; intangibles 0), minus all
  liabilities, floored at zero, with editable rates. A floor only: not part of the weighted fair value. (F22, T22)
- **Risk-adjusted ratios** on Risk > Market risk: Sortino, Treynor, Calmar, information ratio and Jensen's alpha
  next to Sharpe, against the S&P 500 (SPY), each with a one-line definition and N/A when its input is missing. (F22, T23)
- **Insider transactions** on Overview with `FINNHUB_API_KEY`: recent Form 4 trades and a 90-day summary of
  open-market buys and sells; without the key the section explains how to enable it. (F22, T24)
- **A1-A4 / P1-P4 liquidity grouping** on Financials > Ratios with the four absolute-liquidity conditions and a
  verdict (Sheremet / Savitskaya method, mapped to the US GAAP balance sheet). (F22, T25)
- **One cost of capital for every model** (`valuation/capital.py`, ADR-007): risk-free rate from FRED DGS10 with a
  user override (`STOCK_ANALYSIS_RISK_FREE_RATE`), stale-cache and constant fallbacks; ERP 4.4 %; Blume beta;
  cost of debt clamped to rf + 0.5-8 %; WACC clamped to 6-20 %. (R1, R2)
- **Recommendation confidence** (High / Medium / Low) with reasons; Low softens Buy and Sell labels. (R6)
- **Relative valuation on live sector medians** from the cached universe (at least five companies, at most 30 days old,
  dated); irrelevant multiples are dropped per sector. (R8, T12)
- **Precedents sample**: a labelled, illustrative five-deal sample on request; precedents are a cross-check, not weighted. (R12, T16)
- **Golden-value tests** for DCF projection, APV, WACC, residual income and the justified P/B, hand-computed. (R13, T17)
- **Methodology document** `docs/METHODOLOGY.md`: how every number is made, sources, known biases and open items.
- **Docs gate** `StockAnalysisSystem/tools/docs_check.py`: screenshots and METHODOLOGY linked from README, disclaimer
  phrase present in README, USER_GUIDE and METHODOLOGY, every relative link resolves.

### Changed
- **DCF tab** starts from unlevered free cash flow (interest added back after tax); growth fades to terminal growth
  by default; SBC is deducted by default when reported; terminal growth above rf is flagged. (R9, T13)
- **Peer Comparison and Sector Analysis** open with a hint and a main-area run button; results stay when the view
  changes. (R10, T14)
- Enter on a single US match in the sidebar search analyses the company at once; foreign listings are not counted
  as matches. (U6-U9, T14, T19)
- **Sector notes (static)** tab on Sector Analysis, with a caption that the text is static. (T14)
- Screener and valuation-filter fetches run in parallel under a shared rate limit with progress. Cold-cache
  screener run: 3 min 20 s -> 33 s (owner measurement, T15). Valuation filter hides implausible results (|upside| > 100 %)
  unless ticked, and shows the method behind each value. (R4, R11, T15)
- Banks and insurers: no free-cash-flow penalty in the Risk tab and Peer Comparison. (R5)
- Stress tests use `rf + ERP` (not a fixed 9 %) as the discount rate. (ADR-007)
- Risk tab shows the risk-free rate with its source and date.

### Fixed
- **Full-system re-test (PR #3):** subsector terminal-growth defaults and override sliders start at the value the model
  actually uses; utilities terminal growth agrees across tabs; the provider beta is labelled as such; Energy subsector
  terminal growth pinned and documented.
- **Leases are no longer debt** (leases are after rent in cash flows and EBITDA); debt comes from one balance-sheet period,
  so the WACC, every equity bridge and the multiples share one debt figure. (S-D1)
- **Banks and insurers use common equity** and net income to common stockholders when reported (book value, ROE, P/B,
  excess return, DDM). (W-D8, S-D3)
- **Generic FCFF deducts SBC once** (no deduction when FCF fell back to net income). (W-D3)
- **APV terminal tax shield** is a fixed-debt perpetuity discounted at Kd, not a growing shield at Kd (the value
  had been about double). (W-D2)
- **Telecom subscriber and user value** uses a cash margin (EBIT after tax + D&A - capex), not the EBITDA margin. (S-D4)
- **REIT FFO** follows Nareit: net income less property-sale gains, plus impairments and D&A. (S-D2)
- **One tax rule** (ADR-007) for the WACC, the FCFF add-back and the driver NOPAT. (W-D5b)
- **Terminal growth is capped at the risk-free rate** in the engine and the sector models, with a note. (W-D7)
- **Zmijewski probability** is the probit `Phi(X)`, not a logistic. (distress models)
- **DCF tab SBC window**: the 3-year average base deducts the 3-year average SBC. (W-D9)
- Switching company resets only the company-specific controls; a bank after a tech company shows bank defaults. (R3)
- A one-step pick ignores foreign listings. (T19)
- Confidence counts only methods that ran. (review round 1, R-01)
- Method-difference text no longer uses absolute wording; the Peer Comparison helpers are defined before the main guard. (review round 1, R-05, R-07)
- Filter relative leg drops multiples irrelevant to the sector; a raising progress callback cancels queued work;
  stale cached company info is left out of live medians. (R-08 to R-11, round 2)

### Documentation
- `README.md`: feature table for the current app, screenshots, configuration names from `.env.example`, run / test /
  lint / Docker commands, disclaimer. Reports export HTML, Excel, CSV, JSON and PDF (Excel and PDF when their packages
  are installed).
- `docs/USER_GUIDE.md`: updated for the new tabs, the search, the run buttons, the sector notes, precedents, liquidation,
  the risk ratios, insider transactions with `FINNHUB_API_KEY`, and the A1-A4 / P1-P4 grouping, with screenshots.
- `docs/SPEC.md`: F20, F21 and F22 marked Done.

### Known open items
- Terminal value does not tie reinvestment to growth in the forecast-driven DCF; the debt tax shield uses the effective
  rate, not the marginal rate; the DCF tab does not deduct minority interest and preferred stock; the VZ DCF tab
  (about 235 against a price near 47 at the review date) is driven by the 6 % WACC floor and telecom default growth.
  See `docs/METHODOLOGY.md` section 10.

## Earlier unreleased work - branch `claude/peaceful-euler-aq2j08`

### Added
- **Neural network price forecast** - "Neural Network (MLP)" model on the Forecasting page
  (scikit-learn, two hidden layers, no new dependency). (2026-11-24)
- **Precedent transactions** - Valuation > Precedents: your own deal table (editor + CSV import),
  median and interquartile deal multiples applied to revenue and EBITDA, optional Financial
  Modeling Prep feed of recent M&A announcements. (2026-11-24)
- **News tab** - company news from Finnhub and Alpha Vantage with sentiment scores, daily
  sentiment chart and Finnhub peers; keys optional. (2026-11-24)
- **Scenario analysis** on the Risk tab - five macro shocks (rates +200 bp, recession, margin
  squeeze, de-rating, stagflation) with interest cover, and the 2008 / 2020 / 2022 crises as
  beta-implied and actual drawdowns. (2026-11-24)
- **Sum of the parts in every sector model** - two-segment SOTP with adjustable split and
  multiples (EV/EBITDA; P/E for Financials); off by default. (2026-11-24)
- **APV** - adjusted present value tab on Valuation (unlevered DCF + interest tax shields). (2026-11-24)
- **SEC EDGAR** - recent filings and 10 years of reported financials on the Overview tab
  (needs `SEC_EDGAR_USER_AGENT`). (2026-11-23)
- **Compare sectors** view on Sector Analysis and **saved screener templates**. (2026-11-23)
- Unified specification, plan, QA report and the documents of the earlier `chore/audit` copy
  under `docs/`. (2026-11-23)

### Changed
- The local server listens on localhost only; Docker keeps `0.0.0.0`. (2026-11-23)
- Deprecated Streamlit `use_container_width` replaced by `width="stretch"`. (2026-11-23)
- Financials: negative free cash flow is explained instead of flagged for banks and insurers. (2026-11-23)

### Fixed
- Duplicate sidebar navigation (Streamlit listed `src/pages/` above the app menu). (2026-11-23)
- Empty price history no longer breaks the historical-crisis table. (2026-11-24)

### Security
- Guard test against API keys hard-coded in the source. Keys that were hard-coded in an old
  `config.py` remain in git history and must be rotated by the owner.

## 2026-11-20
- Sector models for every GICS sector on a shared contract, Valuation and Risk tabs,
  forecasting engine (ARIMA, ETS, linear, random walk, ML, ensembles, backtests), page fixes,
  280 offline tests, app shell polish.

## 2026-11-04
- Application shell, unified valuation contract, offline test infrastructure (work in progress).

## 2025-06-06 and earlier (`master`)
- First version of the analysis library and README.
