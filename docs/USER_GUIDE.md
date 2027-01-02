# User guide

Stock Analysis System is a local web app for analysing and valuing US large-cap companies.
It is for research and education only. Its output is not investment advice.

For how each number is computed (inputs, defaults, bounds, known biases) read
[METHODOLOGY.md](METHODOLOGY.md). This guide covers what you do in the app.

![Home](site/img/01-home.jpg)

## 1. Start

```
uv sync
uv run python StockAnalysisSystem/run.py
```

Without uv: `python -m venv .venv`, activate it, `pip install -r StockAnalysisSystem/requirements.txt`, `python StockAnalysisSystem/run.py`.

Open http://localhost:8501. The app only listens on this computer. Docker:
`docker build -f StockAnalysisSystem/Dockerfile -t stock-analysis .` then
`docker run -p 127.0.0.1:8501:8501 --env-file .env stock-analysis`.

## 2. Optional keys (`.env`)

Copy `.env.example` to `.env`. Everything works with Yahoo Finance and FRED alone. Each key unlocks
one extra feature; a feature without its key tells you what to add and does not raise an error.

| Setting | Unlocks | Where to get it |
|---|---|---|
| `SEC_EDGAR_USER_AGENT` | SEC filings, 10-year history, products and regions; known investors and insider trades; fundamentals of the **Market Screener** (without it there are no ratings) | Your own `Name email@domain` (SEC requires a contact) |
| `FINNHUB_API_KEY` | **Reports and News > News** (headlines, sentiment, peers) | finnhub.io, free |
| `ALPHA_VANTAGE_API_KEY` | News: per-ticker sentiment (premium key); price fallback | alphavantage.co, free |
| `FINANCIAL_MODELING_PREP_API_KEY` | Valuation > Precedents: recent M&A feed | financialmodelingprep.com |
| `ANTHROPIC_API_KEY` | **Reports and News > Ask the Report** with Claude instead of a free model on your computer; also needs `pip install anthropic` | platform.claude.com, paid per use |
| `STOCK_ANALYSIS_OFFLINE=1` | Never call the internet; use cached data only | - |

Data is cached in `StockAnalysisSystem/src/data/cache`. **Data & settings > Clear cached data** in the
sidebar forces a refresh. Your own data (screener templates and presets, watchlist,
report templates and look, precedent deals) is in `StockAnalysisSystem/src/data/user`. The company list with ratings is in
`StockAnalysisSystem/src/data/universe`; clearing the cache does not delete it.

## 3. Find a company

1. In the sidebar, type a company name or ticker in **Search company or ticker**.
2. The **Matches** list shows the candidates. If there is exactly one US match, press **Enter** and the
   company is analysed at once (no need to click **Analyze company**). Foreign listings (for example
   `AAPL.SAO`) are not counted as matches.
3. With several matches, choose one in the list and click **Analyze company**.
4. Pick the **Price history** range and **Annual** or **Quarterly** statements.

The header shows the price, the change over the chart range (the date range is in the tooltip), market cap and
P/E. Prices are as of the date shown under the header.

## 4. Pages

**Learning mode** is a switch under the list of pages. With it on, every page and every section of a company begins with three plain
sentences: what it is, what is good, where it misleads. It is off when you open the app and changes nothing else.

### Home
Feature overview, company search, quick-start tickers (one per sector) and a sector ETF snapshot.
- **Market line**: S&P 500, Nasdaq, VIX, 10-year Treasury yield and oil, latest price and change.
- **What is new**: what changed at the companies on your watchlist, and at those with an open idea, since the last check: a broken
  condition, a red flag, an SEC document, a new report, our value (from 5%), a known investor in or out, broker targets. The most important
  stands first. The button with the ticker opens the place. A line stays until you click **Mark all as read**, at most 60 days.
  The first look at a company only stores how it is now.
- **When it is checked**: on opening Home once 24 hours have passed, or by **Check now**. Nothing runs while the app is closed. If you
  click elsewhere meanwhile, the next visit goes on with the rest. When SEC or Yahoo refuses, the page says when to try again.
- **Reports in the next 4 weeks**: dates are estimates until the company confirms them.
- **My ideas**: how many open ideas hold, weaken or are broken; the worst condition of an idea decides.
- **Watchlist**: click **Watch** next to a company name on Company Analysis to add it. The table shows rating and price from
  the last Market Screener update.
- **Recently viewed**: the last ten companies you opened.
- **Macro context**: recession probability from the yield curve and the growth / inflation phase. Details are on Sector
  Analysis. Context only: it changes no fair value and no rating.

### Company Analysis
Each company has sections. Only the open one is calculated, so switching is quick, and your inputs (DCF sliders, edited
tables) stay while you look at another section. A new company starts from its own defaults in the section you had open.

| Section | What you see |
|---|---|
| Passport | The company on one screen; see below |
| Overview | Price chart with moving averages, key statistics, **company rating**, **investment styles**, financial snapshot, key ratios vs. sector, performance vs. sector ETF, technical indicators |
| Business | **How It Earns** (what the company does, the way from revenue to net income), **Products and Regions** (revenue by segment, product and region, by button; orders not delivered yet), **Advantages** (their traces in the figures, your own words), **Industry Metrics** (figures that matter in this sector); see below |
| Financials | Income statement, balance sheet, cash flow, margins, growth, common-size statements, ratios vs. sector benchmarks with the **A1-A4 / P1-P4 liquidity grouping**, **10-year history** from SEC EDGAR (button), **Returns on Capital** by year; Balance Sheet also shows when the debt has to be repaid and the type of financial stability |
| Valuation | **Summary** (weighted fair value), **Models** (DCF, APV, Relative, Asset-Based with liquidation value, Sector Model, Precedents), **Expectations** (what the price needs), **Scenarios** (bear, base, bull), **Adjustments** (what-if), **History** (multiples against the own past, our value by year, what the app showed on earlier days), **Similar Situations** (examples from the past, not a forecast) |
| Opinions | What others think: **Overall Picture** (everyone on one price scale, where we differ), **Brokers** (targets firm by firm with their record), **Investors** (known investors from form 13F, owners above 5%), **Insiders and Funds** (trades of directors, short positions, largest funds), **Company Outlook** (forecasts of the company and how earlier ones came out), **Letters and Documents** (your own entries, public letters of funds); the SEC parts need `SEC_EDGAR_USER_AGENT` |
| Management | **Dividends and Buybacks** (history, years of increases, payout, effect of the share count on EPS, simple five-year dividend projection), **Where the Money Goes** (sources and uses of cash over ten years), **CEO Pay** (pay against results) |
| Risk | **Red Flags** (checks by fiscal year), **Financial Health** (score, Altman Z / Springate / Zmijewski, earnings quality, productivity, liquidity and solvency vs. sector), **Stress Tests** (revenue stress test, macro shocks, 2008 / 2020 / 2022, sensitivity by button), **Market Risk** with the risk-adjusted ratios, **Crises and Economy** (results in past crises, sensitivity to the economy) |
| Reports and News | **After the Report** (what a report brought), **Events** (SEC documents by weight), **Earnings and Dates** (next report, dividend and shareholder meeting, price moves after reports), **SEC Filings** (list; new and removed risk factors), **Ask the Report** (a language model answers from annual reports, every sentence with its quote), **News** with sentiment (needs a Finnhub or Alpha Vantage key) |
| Journal | Your idea about the company and the conditions that can prove you wrong; see below |
| Peers | Comparison with sector peers |

#### Passport
The first section of every company. Each title opens the section the figures come from; the figures are the same there.

- **Fair value**: our value, distance to the price, label with confidence, how far the methods agree, a possible value trap.
- **Ruler**: price, our value with its usual miss in the sector, and the lowest, middle and highest broker target on one scale.
- **What the price needs**: the growth, return or multiple at which our model gives the market price, next to our assumption, the
  past and how many companies of this size managed it.
- **Rating**: place in the market and in the sector, and the blocks behind it. **Strongest** and **weakest metrics**: up to three
  figures in the better and in the worse half of the sector; the number in brackets is the place, 100 is the best.
- **Red flags**: counters of today. "Annual statements only" means that the SEC documents were not loaded under Risk yet.
- **Who thinks what**: broker targets, and known investors once they were loaded under Opinions, Investors.
- **Reports**: the last report against the estimate, the move of the price, the next date (an estimate).
- **My idea**: the state of your conditions, or a way to write the first idea.
- **Investment styles**: how many checks of each style the company passes; a style that fits is bold.

#### Business: how it earns, products, advantages
- **How It Earns** draws the income statement as a flow. Every step closes, so the parts add up to the net income reported. Choose the last
  fiscal year or quarter, amounts or percent of revenue. When a step ended in a loss, the picture shows all money in against all money out.
- **Products and Regions**: click **Read the last two annual reports**. Up to four years, growth, and a note when one line brings more than
  half of the revenue. **Orders not delivered yet** appear only when the company reports them.
- **Advantages** lists traces a lasting advantage leaves: years with a return above the cost of capital, steady margins, results in bad years,
  spending on research and plants, and the share in the revenue of its industry. They do not prove an advantage. The share counts only
  companies that are listed today and file with SEC in dollars, so it is not the share of the world market.
- **Industry Metrics**: six to eight figures that people look at in this sector, by year and against the middle company. The sector side is loaded once by button.
  Figures that no data service has (proved reserves, occupancy, Tier 1 ratio) can be typed in with their day and source.
- **In your own words** is kept on this computer and goes into the company report, marked as the opinion of the author.

#### Management: where the money goes, pay
Needs `SEC_EDGAR_USER_AGENT`.
- **Where the Money Goes**: what came in and what it was used for by fiscal year; the parts add up to the change of cash. Below it the average
  price paid for buybacks, new shares against bought ones, and what acquisitions cost. A year whose figures do not fit together has no price.
- **CEO Pay**: pay awarded and "actually paid" (an SEC formula, not money received) next to $100 in the shares, $100 in the peer group and net
  income, up to five years. Young companies and some foreign ones do not publish this table; the page then says so.

#### Reading the Valuation summary
- **Fair value** is the weighted average of the methods that ran, for the default method weights of the
  company's sector. Methods that cannot be computed are left out and listed.
- **Upside / downside** is the fair value against the current price.
- **Price against the model** says where the price stands: Far below model value (upside above +25 %), Below (above +10 %),
  Close to (above -10 %), Above (above -25 %), Far above model value (the rest). It is a guide for 3-5 years, not a
  one-year forecast and not advice. When the gap is smaller than the usual miss in the sector, the page says so.
- **Confidence** (High, Medium, Low) counts the reasons the value may be less reliable: methods disagreeing, a
  terminal value above 80 % of a DCF, few usable methods, short statement history, or an implausible upside.
  With Low confidence the label is softened to "Below model value" or "Above model value", and the reasons are
  listed. An upside above +-100 % is marked as implausible: check the inputs before using it.
- **Methods roughly agree, differ or argue** compares the highest and the lowest method behind the fair value. Where the
  methods agreed, past values were closer to later prices in six sectors; in the others the badge is gray and the text says
  that agreement did not help. The fair value itself does not change.
- **Past accuracy** says how far the fair value usually was from the price 12 months later, by sector. In the historical
  test half of the values were further away than the range shown. The label compares price and model value; it is not
  a forecast.

#### Scenarios tab
- The **base** case is our own model with nothing changed, so it equals the cash flow value on the page. **Bear** and **bull** start from the
  weaker and the better quarter of the company's own past years.
- Change any figure; the value follows. Banks use return on equity, growth, payout and cost of equity instead of margins.
- Saved scenarios stay on this computer and can go into the company and valuation reports. They never change the fair value.

#### History tab
- **Against its own past**: today's multiples on the scale of the last 5 and 10 years, each week with the figures known in that week.
- **Our value by year** (button): price and fair value at each year end since 2015, by today's method from reports filed before that day. The
  application did not publish these values then, and the method is today's, so they carry some hindsight.
- Price, fair value, range, label and confidence are stored once a day when you open a company with complete annual
  statements. Days you did not open it stay empty: nothing is filled in afterwards.
- A dotted line marks the day the valuation method changed, so a jump there is ours and not the company's.
- **Delete history** removes one company or all of them, for good. The data is in
  `StockAnalysisSystem/src/data/user/history.db`; "Clear cached data" does not touch it.

#### DCF tab
- The cash flow is **unlevered** (interest added back after tax). This is a change from earlier versions, which
  counted interest twice.
- Growth **fades** linearly to the terminal growth rate by default; switch the fade off to keep the forecast
  growth flat.
- **SBC** (stock-based compensation) is deducted by default when the company reports it. Stock-based pay is a real
  cost; turn the deduction off only to compare with a reported-FCF view.
- Terminal growth above the risk-free rate is flagged; stable growth cannot exceed the economy's nominal growth.
- The WACC on the slider starts from the shared cost of capital (same rate as the Sector Model and APV). Its
  components (risk-free rate with date, ERP, beta, cost of debt, tax) are in the assumptions.

- **Download as Excel with formulas** saves the model with your current inputs. Blue cells are inputs: change one in Excel and
  the value and the sensitivity grid recalculate. The number of forecast years is fixed in the file.

#### APV, Relative, Asset-Based
- **APV** values the company without debt and adds the tax shield of its debt. It does not apply to banks and
  insurers, and the tab says so.
- **Relative** multiples use live sector medians from the companies already in your cache (at least five per
  multiple, dated, at most 30 days old). Without enough cached data it uses static sector medians and names
  them. P/B is dropped for sectors where book value says little; banks are not valued on EV/EBITDA or P/S.
  The "Used" column shows what was applied.
- **Asset-Based**: the net asset value and the **Liquidation value** section. It shows orderly and forced
  liquidation value per share from asset-class recovery rates (cash 100 %, receivables, inventory, PP&E, other
  assets, intangibles 0) minus all liabilities. Edit the recovery rates in the table to test your own view. It
  is a floor for distressed companies and is **not** part of the weighted fair value. Not computed for banks and
  insurers.

#### Sector Model
Sector-specific methods with adjustable assumptions. Enable the overrides to change assumptions. **Sum of the
Parts**: set the second segment's share (from the segment note of the annual report) and both multiples. With
share 0 the method is not run and does not affect the fair value.

#### Precedents
- Add deals to the table (date, acquirer, target, sector, EV/Revenue and/or EV/EBITDA, source) and click **Save
  deals**, or import a CSV with the same columns.
- **Load an illustrative sample** adds five fictional deals so you can see the layout. The sample is labelled,
  and it is not saved until you save it. A warning appears whenever sample rows feed the numbers.
- Precedents are a **cross-check only and not part of the weighted fair value.** Deal multiples include a control
  premium, so they are usually above trading multiples.

#### Expectations

What you would have to believe to pay the market price. The app changes one assumption until the model gives exactly that price:
revenue growth and margin for most companies, return on equity for banks and insurers, growth of the assets for regulated utilities,
price per dollar of FFO and cap rate for real estate trusts.

- The chart puts the needed growth next to our assumption, the past of the company and the estimate of analysts. "2% of companies" means:
  so many US companies with revenue of the same size grew at least that fast over the same number of years.
- Growth over 5 and 10 years appears after **Load from SEC EDGAR**.
- **How long growth must last** keeps a growth rate for more years until the value reaches the price: our rate, the past of the company,
  the analysts and 10 %. The last column shows how many companies of this size kept that pace for 10 years.
- **FFO** (funds from operations) is profit plus depreciation without gains from sold buildings: the usual profit measure of real estate.
- "The model does not reach the price" means that no value in the allowed range explains the price with this method.
- The page needs annual statements. It never changes the fair value.

#### Similar Situations

Up to 50 companies of the same sector that once had a similar size, growth, margin, price and debt, and what became of their share and their revenue in the
next years, against the middle company of the sector. These are **examples, not a forecast**: our test on eight past years found that they do not tell how the
share will do. Use them for questions: why did one go well and the other not? With fewer than 30 close cases the section says so and draws nothing.

The cases are not part of the download. `python StockAnalysisSystem/tools/validate_scores.py` (long download) and then
`python StockAnalysisSystem/tools/similar_cases_study.py` build them on your computer; run both again once a year, after 30 June.

#### Adjustments
- A **what-if**: the fair value, the label and the reports do not change.
- **Fill in claims from SEC EDGAR** lists pension deficits, site clean-up, legal claims and disputed taxes from the last annual
  report. Change amounts and probabilities, delete rows or add your own claims and assets.
- **Control premium** shows an offer above the market price and the highest premium that the adjusted value covers.

#### How: the calculation behind a figure
**How** next to a ratio (Overview, and Financials, Ratios) or under a metric of the three statements opens the calculation: the formula in words, the same
with numbers, and every input with its period, the name of the line in the annual report, and a link to the first report that has this figure.
- Links to reports need `SEC_EDGAR_USER_AGENT`. Without it the formula and the inputs are still there.
- The figures come from Yahoo Finance, which sorts some lines in its own way. When the report gives another figure, the window shows both.
- There is no button where the page shows a figure of another source than the calculation.

#### Financials: returns on capital, debt, stability
- **Returns on Capital**: operating profit after tax per dollar of debt and equity in the business, by year. Green years earned more than the
  capital costs today. Banks show the return on tangible equity against the cost of equity.
- **When the debt has to be repaid** (Balance Sheet): repayments of the next five years against cash.
- **Type of financial stability** (Balance Sheet) compares own working capital with inventories. It is a textbook rule; large companies that buy
  back shares often look weak in it.

#### Risk: red flags
- One row per check, one column per fiscal year. **!!** is serious, **!** is to watch, no mark is clear; "no data" is never counted
  as clear. Click a cell to see the figure, the rule and the source.
- At first the table shows about four years of statements. **Load from SEC EDGAR** adds up to ten years, changes of the auditor, late
  or withdrawn reports, changes of CEO and CFO, letters with SEC, insiders, short positions and the price (up to two minutes the
  first time).
- Checks that have no meaning for the kind of company are left out and named under the table.
- A flag is a reason to read further. The limits are rules of thumb and were not tested for predictive power.
- **Possible value trap** next to the fair value means: the price is below the model value, but there are at least two serious flags or
  three years of falling revenue.

#### Risk: ratios
The market risk block shows the classic measures and the risk-adjusted ratios with one-line definitions under them:

- **Sharpe**: return above the risk-free rate per unit of volatility.
- **Sortino**: like Sharpe, but only downside volatility counts.
- **Treynor**: return above the risk-free rate per unit of market beta (N/A when beta is zero or negative).
- **Calmar**: annual return divided by the largest drawdown (trailing 36 months where the history allows).
- **Information ratio**: return above the S&P 500 per unit of tracking error.
- **Jensen's alpha**: return above what the stock's beta predicts from the S&P 500.

The benchmark is the S&P 500 (SPY). When it is unavailable, the benchmark-based ratios show N/A. Each ratio is
N/A when its input is missing. The header caption gives the risk-free rate and its source and date.

#### Risk: earnings quality and sensitivity
- **Piotroski F-score** (0-9) counts nine checks of improving fundamentals. **Beneish M-score** above -1.78 means the
  accounts resemble those of known manipulators; fast growth and large acquisitions raise it too, so treat it as a reason to
  look closer, not as proof. **Taffler** was estimated on UK industrial companies in 1983 and is an extra check only.
- **Run sensitivity** moves one assumption at a time and shows which ones change the fair value most. For the strongest
  ones it also shows the value at which the model gives exactly today's price.

#### Risk: sensitivity to the economy
Shows how the share moved over up to five years when real interest rates, expected inflation, oil or the dollar changed and the
market did not. A grey dot or "No clear link" means the past does not separate the effect from zero. It is not a forecast.

#### Risk: results in past crises
Loads annual reports from SEC EDGAR on request (needs `SEC_EDGAR_USER_AGENT`) and compares the worst year of 2008-2009,
2020-2021 and 2022-2023 with the year before. The last row says when revenue was back at the old level.

#### Investment styles
Under Overview. Value, quality, growth, dividends and turnaround are lists of five to seven checks; each shows its figure, what is needed and how it is counted.
Banks, insurers and real estate have their own lists. With data for fewer than 70% of the checks there is no verdict. The limits are rules of thumb.
The ten years behind them are loaded once in Market Screener, Styles (10 to 15 minutes).

#### Rating, consensus, events
- **Company rating** compares the company with others (100 is best); it needs a Market Screener update. See
  [Market Screener](#market-screener). It is separate from the fair value: a good company can be expensive.
- **Opinions, Brokers** shows brokers' targets next to the model's fair value and how far earlier targets missed. It is an outside opinion and feeds nothing.
- **Events and earnings reactions**: next earnings and dividend dates, the next shareholder meeting (from the proxy statement filed with SEC; the company can still move it), and how the share moved after past reports compared
  with its sector ETF.

#### Reports and News: after the report, events
Needs `SEC_EDGAR_USER_AGENT`.
- **After the Report.** Choose one of the last eight reports. Nine parts tell what it brought: results against forecasts, changes that are unusual
  for this company, promises of the company, red flags that came or went, SEC documents since the report before, our value before and after,
  broker targets in the two weeks after, the move of the price against its usual move, and your idea. A part without data says why.
- "Our value" can only be compared when the app stored a value before and after the report, so it fills up with time.
- **Events.** SEC documents of the company, newest first; the filter shows serious ones, those to watch, or all.

#### Journal
- **Write**: why the company, in your own words, and three to five conditions such as "Operating margin at least 28%". The app proposes them
  from the company's own past; change the figure, take another metric, or mark the one that would prove you wrong.
- **States**: *holding*; *weakening* is beyond the limit by at most a tenth of it; *broken* is further; *no data* never counts as broken.
- **Checks** happen when you open the company, by **Check for new reports** on the Idea Journal page, and with What is new on Home. Earlier states
  are never rewritten.
- **Close** an idea with an outcome and a lesson. You can open it again.
- **Explain the last report with AI** needs a model, see [Ask the Report](#ask-the-report). Code lists how your conditions changed. The model looks in that quarterly
  or annual report for the reasons the company gives, each with its quote. They are the company's own words on its results, and about the topics of your conditions only;
  a condition about the price has none. One comment is kept for each report. It never changes the state of a condition.

#### SEC filings, segments and risks
Needs `SEC_EDGAR_USER_AGENT`; click **Load from SEC EDGAR**.
- **Annual history**: ten years of reported figures, growth, and how stable the returns were (median, worst and best year).
- **Segments and risks**: click **Read the last two annual reports**. You get revenue by segment, product and region, and
  the paragraphs added to or removed from the risk factors since last year. Numbers come from the report's own tags and
  names from its tag names, so a line can be a subtotal of others; the caption says when lines do not add up.
  A company that rewrites the section (JPMorgan in 2025) gives long lists without new risks.

#### Opinions: investors, insiders and funds
- **Investors.** Press *Load from SEC EDGAR*; the first time takes about a minute. Reports come up to 45 days after the quarter ends, so
  this is a look back. *Of the portfolio* shows how much the stake matters to that investor. Under *Edit the list of investors* you can
  add a manager by its CIK (company search on sec.gov) or go back to the standard list.
- **Owners above 5%** come from their own statements. *Older than a year* means that today's stake may be quite different.
- **Insiders and Funds.** Purchases with own money, sales by own decision and sales under a plan fixed in advance are counted apart. Below:
  short positions and the largest funds and institutions.
- **Company Outlook.** Short quotes with figures from the last results release, with a link. *Promised and delivered* sets earlier ranges for
  revenue and earnings per share against what was reported. Only ranges that can be read without doubt count, so the table is empty for
  many companies. Results above the range are usual: companies choose ranges they expect to reach.
- **Letters and Documents.** *Add an opinion or a document* keeps a report, article or letter you have read: who, when, target, link, PDF, your
  own words. Everything stays on this computer. Below are links to public letters of funds.

#### Ask the Report
**Reports and News > Ask the Report.** A language model reads annual reports for you. It needs a model; the rest of the application does not.

- **Free, on your computer:** install [Ollama](https://ollama.com), get a model (`ollama pull qwen3.5:9b`, about 6.5 GB; it ran on a graphics card with 8 GB)
  and keep Ollama running. The model appears in the list **Model**. Nothing leaves your computer. An answer takes about half a minute.
- **Claude, paid:** `pip install anthropic`, set `ANTHROPIC_API_KEY` in `.env`, restart. Before the first use the section asks for your consent, because
  passages and questions then go to Anthropic in the USA. The highest cost stands beside the button, and a monthly limit (5 USD unless you change it) stops further requests.

Three things to do:
1. **Ask a question**, in any language, to up to ten reports: several years of this company, or the latest reports of other companies.
2. **Write a memo**: business, dependence, results, money, disputes, and risks that are new since last year.
3. **Check my PDF**: yearly revenue, operating and net income, EPS and free cash flow in a PDF of yours beside what the company reported. Needs `pip install pypdf`.

Under each sentence stands the quote from the report and its place. Code takes the quote from the report, not the model. A sentence is left out when its figure
is not in the quote, when the figure belongs to another year, or when a second look finds that the quote does not prove it; the section says how many were left out.
**An empty answer does not mean that the report is silent**: the model sees only the passages found for your question. Read the quote before you rely on a sentence.
The last ten answers of a company are kept on your computer. **Use in the journal** puts an answer into a new idea, where you can rewrite it.

### Idea Journal
All ideas in one table: price and our value then and now, how many conditions hold, weaken or are broken, the next report. The filter shows
only broken ones. Closed ideas show which conditions broke most often when you were wrong. **Save or load the journal as a file** makes a
copy; an idea that is already here is never overwritten. It is not a portfolio: it holds no quantities and no money. The journal stays on
this computer, in `StockAnalysisSystem/src/data/user`.

### Peer Comparison
Compare a company with its sector peers on growth, profitability, valuation and price performance. The page
opens empty with a hint and a **run** button in the main area; the results stay when you change the view.
**Passports** puts up to six companies side by side: value, what the price needs, rating, red flags, styles, opinions, reports, metrics of the sector and
history from 100. Blue is the best and red the worst of the row. The first look takes up to a minute. Under the sector peers the list also offers
companies with similar figures.
**Correlation** (Performance Comparison) shows which peers move together with the company and which move on their own.

### Sector Analysis
- **Single sector**: sector ETF vs. market, leading companies, metric comparison, valuation heatmap, outlook.
  Opens with a **run** button in the main area.
- **Sector guide**: how each sector earns, the figures that matter there and why, the middle company, leaders and laggards, a chart of any two figures, how often
  losses, new shares and uncovered dividends occur, and the methods our model uses. Data by button (under a minute).
- **Sector notes (static)**: a tab with reference notes written into the app (value drivers, risks, typical
  ratios). These are text, not live data.
- **Compare sectors**: pick 2-6 sectors - growth of 100 vs. SPY, return / volatility / drawdown / Sharpe, median
  fundamentals of each sector's largest companies, leading sector per metric.

- **Macro context**: yield curve, New York Fed recession probability, growth / inflation phase and how sectors did in each
  phase in the past.

### Market Screener
Ranks about 3500 US-listed companies (market cap of $300M or more) by seven blocks: quality, value, growth, safety, shareholder
yield, earnings quality and momentum. Each score is a percentile: 90 means better than 90 % of the companies.
- **First use**: click the update button on the page, or run `python StockAnalysisSystem/tools/refresh_universe.py`. It takes
  about 6 minutes; later updates are shorter. An interrupted update continues where it stopped.
- **Companies**: choose a list (S&P 500, Top 1000, Next 2000, Top 3000, All), a ranking (overall or one of five profiles), a
  minimum score, sectors and metric filters. Presets fill these in; save your own under a name. Export as CSV or JSON.
  The columns Styles and Serious flags appear after the history was loaded.
- **Map**: the area is the market value. Colour it by rating, P/E against the sector, change in three months, or the price against our value. Click a sector
  to open it. Dark means no data.
- **Styles**: companies by investment style with the figure behind every check. Here you load **ten years of every company** once: 10 to 15 minutes; an interrupted
  download continues where it stopped.
- **By history**: "revenue grew 5 years in a row", "return on capital above 15% in 10 years" and eight more conditions. Companies with a missing year are not in the
  result; they are listed below with the years that are missing.
- **Did it work**: what the best and the worst fifth of the rating returned in the next year, year by year. Read it before you trust the rating.
- **Sectors**: heatmap of sector medians and a map of any two metrics.
- **Similar companies**: groups of companies with similar size, margin, growth, valuation, debt, volatility and dividend inside
  one sector, and the ten closest companies to the one you choose. Similar numbers do not mean the same business.
- **What changed**: differences between any two update dates (needs at least two).
- **Value the S&P 500** adds today's price and fair value of every member to its history (3 to 4 minutes). **Stop** keeps what is
  finished, and the next start continues with the rest. When Yahoo Finance refuses requests, the run stops by itself.
- Companies with too little data are listed without a rating. How well the rating worked in the past is in
  [METHODOLOGY.md section 9.8](METHODOLOGY.md#98-historical-test-of-the-rating).

### Known Investors
Needs `SEC_EDGAR_USER_AGENT`. **Read the reports** loads three years of form 13F of 20 managers (about a minute the first time).
- **One investor**: the portfolio at the end of any of the last 12 quarters, what was new, added, reduced or sold out, sectors, and today's rating and our value
  where we know them. Options and bonds of the report are listed apart.
- **Held by several**: companies that two or more of the chosen investors hold, bought or sold in the same quarter.
- **Two side by side**: how much of two portfolios is the same, and what only one of them has.
- Reports come up to 45 days after the quarter ends and show US shares only. Popular with known investors does not mean cheap.
- The list of investors is the one of Opinions, Investors; you can edit it in both places.

### Stock Screener
Choose a strategy preset or build filters (sector, market cap, ratio ranges) and click **Run screen**.
**Save filters as template** stores the current filters under a name; saved templates appear in the Strategy list
with "(saved)" and can be deleted there. The first run with an empty cache downloads the universe; fetches run in
parallel under a rate limit. The later runs use the cache and are much faster.

### Valuation Filter
Ranks companies by the upside of their model fair value over the market price. Results with an upside beyond
+-100 % are hidden unless you tick **Include implausible results**, and each row shows the method that produced
its value. Adjust multiple discounts and DCF assumptions.

### Forecasting
**Financial Metrics** (revenue, earnings, margins), **Scenarios** (bear, base, bull) and **Economic Indicators** from FRED (free,
no key).

**Experimental: price models** is the last tab: ARIMA, exponential smoothing, linear trend, random walk, machine learning,
**neural network (MLP)**, ensembles, Prophet (needs `prophet`). The models continue the past price line and know nothing about
the company. After a run the page says in large letters whether they were closer to the real price than the plain assumption "the
price does not change", tested on up to six past periods the models did not see. Nothing from this tab enters a valuation, a
rating or a report.

### Reports
Choose a type, a company or sector, and click **Generate**.

| Type | What you get |
|---|---|
| Dossier | Everything about one company in ten chapters, about 20 pages: main page, business, industry, ten years of finances, management, valuation, opinions, risks, what would break your idea, sources |
| Passport | One company on two pages |
| Note | What one of the last eight reports changed, 2-4 pages |
| Comparison | Two to six companies side by side, 4-8 pages |
| Sector | One sector on 6-12 pages: how it earns, its metrics, leaders and laggards, the largest companies |
| Workbook | One company in Excel with live formulas; see below |
| Company, Valuation | The shorter reports with the sections you switch on |

- **Dossier, Read the filings** loads segments, new risks, documents and known investors; the first time takes a minute or two. Without it these
  parts say "No data", unless they were read before.
- Under every table and chart of the dossier, passport, note, comparison and sector report stand its source and date. A part without data says why.
- The **conclusions** are written by fixed rules from the figures of the document: value, what the price needs, up to three reasons for and
  three against. They are a draft: edit them under **Customise** before you show the document to anybody.
- **Write the conclusions with AI** (under **Customise**, needs a model, see [Ask the Report](#ask-the-report)) writes up to four connected paragraphs from the figures of this
  document only. A sentence with a figure or a year the document does not hold is left out. The draft takes the place of the text in the field: read it, edit it, press
  **Apply**, or **Back to the text before**. *Where the sentences come from* shows the lines behind each one. When you generate the document again, an unedited AI
  draft gives way to the one by rules, so that old figures do not stay.

**Workbook.** An Excel file without macros. Begin with the sheet Contents.
- Ten years of statements with a link to each report, ratios, a forecast of income statement, balance sheet and cash flow that fit together, the cash
  flow model of the DCF tab, similar companies, and three scenarios. Banks and insurers get a model of return on equity and a short forecast instead.
- Blue cells are inputs: change one and everything after it recalculates. The notes at the right say where a first value comes from.
- The sheet **Checks** says whether the balance sheet closes in every year and whether the file still equals the app. After you change an input the
  second kind of check differs, as it should.
- The forecast is a starting point for your own figures and not our opinion. It does not enter the fair value.

**Save to library** keeps a finished report with its date. **Saved reports** at the bottom of the page downloads the original
files again or deletes them.

All types except the workbook download as **PDF, PowerPoint, Excel, CSV, JSON** or **HTML**. PDF,
PowerPoint and Excel are offered when their packages are installed (`fpdf2`, `python-pptx`, `openpyxl`). The HTML file is
self-contained and opens in any browser. Every report carries the research-only disclaimer.

Under **Customise** you can choose and order the sections, edit the drafted conclusions, comment on sections, set logo, colour
and author, and switch the table of contents and the interactive HTML charts on or off. **Apply** renews the files. Save a
set of sections as a template to reuse it.

## 5. Settings you can change

- **Risk-free rate**: by default the FRED 10-year Treasury yield (`DGS10`), cached for a day. To use your own rate,
  set the environment variable `STOCK_ANALYSIS_RISK_FREE_RATE` to a value such as `4.5` (percent) or `0.045`
  (fraction). The source and date are shown with every result.
- **Equity risk premium**: fixed at 4.4 % (Damodaran's implied US estimate, rounded). Changing it requires a code
  change; see METHODOLOGY.md, section 3.
- **Method weights and assumptions**: each tab shows them. Weights are normalised over the methods that ran.

## 6. Limits
- Yahoo Finance is unofficial: coverage varies by company and statements cover 4-5 years
  (SEC EDGAR adds up to 10).
- Peer Comparison, Stock Screener and Valuation Filter cover about 130 large US companies; the Market Screener about 3500.
- Every valuation depends on its assumptions. Check the per-method details, then adjust them.
- Known biases and open items are listed in [METHODOLOGY.md section 10](METHODOLOGY.md#10-known-biases-and-open-items).
- Sentiment scores are context, not trading signals.

## 7. Disclaimer

For research and education only. Nothing in this app, its reports or its exports is investment advice, a
recommendation to buy or sell a security, or a forecast of a share price.
