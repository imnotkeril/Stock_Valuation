# Methodology: how every number is made

This document describes what the Stock Analysis System computes, from which inputs, with which
defaults and bounds. It describes the code as of 2026-12-22. Where a choice is a simplification or a known bias, it says so in
[Known biases and open items](#10-known-biases-and-open-items).

Research and education only. Every output is a model estimate built on public, sometimes delayed
or incomplete data and on assumptions you can change. It is not investment advice, and it is not
a forecast of any share price.

Sources for the choices below: [`research/METHODOLOGY_RESEARCH.md`](https://github.com/imnotkeril/Stock_Valuation/blob/master/docs/research/METHODOLOGY_RESEARCH.md)
(three source-checked audits and their dispositions), [`adr/007-cost-of-capital.md`](https://github.com/imnotkeril/Stock_Valuation/blob/master/docs/adr/007-cost-of-capital.md),
and the code paths named in each section. Primary references: Damodaran, NYU Stern
(<https://pages.stern.nyu.edu/~adamodar/>); McKinsey, *Valuation*; CFA Institute curricula; Blume (1975),
*J. Finance*; Hamada (1972); Myers (1974); Harris & Pringle (1985); Altman (1968, 2000); Springate (1978);
Zmijewski (1984); Sortino & Price (1994); Sharpe (1994); Jensen (1968); Young (1991); Graham & Dodd (1934);
Nareit FFO White Paper (2018 restatement); Sheremet & Negashev, *Metodika finansovogo analiza*.

## 1. Data

| Input | Source | Notes |
|---|---|---|
| Prices, company info, statements | Yahoo Finance (`yfinance`) | Unofficial API; statements cover 4-5 years. Canonical line items in `utils/financial_data.py` |
| 10-year Treasury yield | FRED `DGS10` (public CSV, no key) | Risk-free rate, see section 2 |
| SEC filings and 10-year XBRL history | SEC EDGAR (`SEC_EDGAR_USER_AGENT`) | Company Analysis (Business, Financials, Reports and News) |
| Insider trades, 13F holdings, owners above 5% | SEC EDGAR (`SEC_EDGAR_USER_AGENT`); security numbers through OpenFIGI (no key) | Sections 9.6, 9.20 |
| Short interest, largest funds | Yahoo Finance | Section 9.20 |
| News sentiment | Finnhub, Alpha Vantage (keys) | Lexicon score on headlines; context, not a signal |
| Precedent deals | User table, optional FMP M&A feed | Section 6 |
| Sector benchmarks | Static table in `industry/benchmarks.py` | Section 8 |

Cache: `StockAnalysisSystem/src/data/cache`. When a provider fails, the last cached copy is used.
Offline mode (`STOCK_ANALYSIS_OFFLINE=1`) reads the cache only.

## 2. Risk-free rate

Code: `utils/rates.py`, `risk_free_rate()`. Order of sources:

1. User override: environment variable `STOCK_ANALYSIS_RISK_FREE_RATE`, as a fraction (`0.045`) or a
   percent (`4.5`). Values outside 0-20 % are ignored with a warning.
2. FRED `DGS10`, latest valid observation, percent divided by 100. Cached for a day; a stale cached copy
   is used if FRED is down. An implausible value (outside 0-20 %) is rejected.
3. Fallback constant `config.RISK_FREE_RATE_FALLBACK` = 4.5 %.

The rate, its source and its as-of date are stored with every result (`risk_free_rate`,
`risk_free_rate_source`, `risk_free_rate_as_of`) and shown in the UI. The rate is the same on every tab.
At the T19 live run (2026-11-26) FRED gave 4.91 % as of 2026-11-24.

## 3. Cost of capital (one module for every model)

Code: `valuation/capital.py` (ADR-007). The generic DCF, every sector model, APV, the stress tests and the
Sharpe-type ratios read their rates from this module, so one company has one discount rate.

| Item | Rule | Constant |
|---|---|---|
| Equity risk premium (ERP) | Constant, Damodaran's implied US ERP (4.42 % in the July 2026 update), rounded | 4.4 % (`EQUITY_RISK_PREMIUM`) |
| Raw beta | `yfinance` beta (`market_data.beta`, else `company_info.beta`) | - |
| Adjusted beta | Blume: `0.67 x raw + 0.33`, clamped to 0.3-3.0. 1.0 when the raw beta is unknown | `BETA_BOUNDS` |
| Cost of equity (Ke) | CAPM: `rf + beta x ERP`, clamped to 4.5-25 % | `COST_OF_EQUITY_BOUNDS` |
| Pre-tax cost of debt (Kd) | Interest expense / total debt, clamped to `[rf + 0.5 %, rf + 8 %]`. Without the inputs: `rf + 2 %` | `DEBT_SPREAD_BOUNDS`, `DEFAULT_DEBT_SPREAD` |
| After-tax Kd | `Kd x (1 - 25 %)`: interest saves tax at the marginal rate, 21 % federal plus about 4 % state | `MARGINAL_TAX_RATE` |
| Tax rate (t) | Latest reported effective rate (`tax_rate` row; else tax provision / pretax income). 21 % when the rate is not between 0 and 50 %. Capped at 35 % | `DEFAULT_TAX_RATE`, `MAX_TAX_RATE` |
| Debt (D) | Borrowings from one balance-sheet period: long-term plus current borrowings; else Total Debt minus Capital Lease Obligations. Lease liabilities are excluded (see below) | `utils/financial_data.debt_excluding_leases` |
| Equity (E) | Market cap; else shares x price; else book equity; else no market value (sector default WACC) | - |
| WACC | `E/(D+E) x Ke + D/(D+E) x after-tax Kd`, clamped to 6-20 %. The unclamped value is kept as `unbounded_wacc` | `WACC_BOUNDS` |

Rules that matter for reading the output:

- **Leases are not debt.** Operating-lease liabilities are inside Yahoo's Total Debt. Cash flows and
  EBITDA are already after rent, so counting the leases as debt as well would count them twice. The same
  debt figure is used in the WACC, the equity bridges, and the multiples' enterprise value.
- **Banks and insurers use common equity.** Book value is Common Stock Equity (preferred stock
  excluded) and net income is Net Income Common Stockholders, when reported. Without those rows the
  total equity and net income rows are used.
- **The WACC floor binds for some companies.** A highly levered company can sit on the 6 % WACC floor
  (for example CHTR in the ADR-007 table). The unclamped WACC is kept in the result as `unbounded_wacc`.
- **Terminal growth is capped at rf.** Stable growth cannot exceed the risk-free rate (a proxy for
  nominal economic growth, Damodaran). A capped value is noted in the result and in the DCF tab's warning.

Effect (ADR-007): moving the risk-free rate from 3 % to about 4.9 % raises the cost of equity for a beta-1
company from 8.5 % to about 9.3 %. The ADR-007 table gives AAPL's fair value as 193.91 at rf 3 % and 184.47 at
the current rate.

## 4. Discounted cash flow

### 4.1 Generic DCF engine (`valuation/base_valuation.py`, `dcf_models.py`)

- **Cash flow base: unlevered FCF (FCFF).** Reported free cash flow, plus after-tax interest
  (`|interest| x (1 - t)`), minus stock-based compensation (SBC) per period. If FCF had to fall back to
  net income (already after SBC), SBC is not deducted again. Stock-based compensation is deducted once.
- **Growth fade.** Growth falls linearly from the first forecast year to the terminal growth rate in the
  final year. Defaults: generic 2 %, sector
  defaults 1-3 % (`config.py`), all capped at rf.
- **Terminal value.** Gordon growth on the final cash flow: `CF(n) x (1 + g) / (WACC - g)`. The model
  requires WACC > g.
- **Discounting.** The value is as of today: cash arrives in the middle of each year, and the part of the first
  forecast year that has already passed is left out. Equity value = EV - debt + cash + non-operating investments -
  minority interest - preferred stock. Investments are equity-method stakes and long-term securities at book value;
  securities are left out for Industrials and Utilities (they back insurance or decommissioning), and both for
  Financials and Real Estate. Multiples do not add them. Value per share = equity / shares outstanding.
  Shares cover all classes: market cap / price when that is more than 2 % above the reported count, unless the
  balance-sheet count is nearer to the reported one (partnership units, as at Charter and Simon Property).
- **Variants** (`dcf_models.py`): multi-stage DCF (growth fades in stages), forecast-driven DCF (revenue,
  margin and reinvestment drivers: NOPAT, sales-to-capital), Monte Carlo DCF (distribution of the inputs),
  scenario DCF, and the sector DCF used by the tech and retail models.

### 4.2 DCF tab (`pages/company_analysis/valuation.py`, `page_helpers.py`)

The tab is an interactive DCF with a sensitivity grid. Its defaults:

- **Starts from unlevered FCF.** `UFCF = FCF + |interest| x (1 - t)` per period, using the same tax rate
  as the WACC. The chart and radio are labelled "unlevered". This replaced the earlier levered base, which
  counted interest twice (once in the cash flow, once through the net-debt deduction).
- **Base:** latest year, or a 3-year average (selectable).
- **SBC deducted** by default when reported. With the 3-year average base, the 3-year average SBC is
  deducted (same window).
- **Growth fades** to the terminal rate by default (switchable).
- **Terminal growth** above rf shows a warning; the slider value is kept.
- **Equity bridge and dates:** the same as in the engine (4.1).

### 4.3 Sector cash-flow variants

Sector models use the same engine with their own inputs; see section 5 for each.

## 5. Adjusted present value (`valuation/apv.py`)

- **Unlevered cost of equity** `ku = rf + beta_u x ERP`. `beta_u` is the Blume-adjusted beta unlevered with
  Hamada: `beta_u = beta_L / (1 + (1 - t) x D/E)`.
- **Unlevered cash flow** = levered FCF + after-tax interest (same as the DCF base).
- **Unlevered value** = PV of the unlevered cash flows at `ku`, with a Gordon terminal value.
- **Tax shields** = `t x D` each year, discounted at Kd. Debt is treated as fixed in amount (Myers 1974,
  consistent with Hamada).
- **Terminal shield:** a level perpetuity, `t x D / Kd`, discounted at Kd. Growing the shield at g while
  discounting at Kd overstated it (research finding W-D2, fixed in a6bde27): with Kd 6 % and g 3 % the old
  value was twice `t x D`. The total PV of shields is now `t x D` under the fixed-debt assumption.
- **Equity value** = APV - debt + cash. Distress costs are not modelled.

APV is not shown for banks and insurers (the tab says so).

## 6. Sector models and blending weights

Every sector model returns the same result: one value per method, a weighted fair value, upside versus the
price, and a label (section 7). **Weights are normalised over the methods that actually ran**
(`base_valuation.summarize_valuations`). A method that cannot be computed (missing inputs) is excluded
and listed, so the table below need not sum to 1 for every company. Subsector tables override the default.

| Sector model (file) | Default weights | Subsector overrides (examples) |
|---|---|---|
| Generic (`base_valuation.DEFAULT_METHOD_WEIGHTS`) | DCF 0.5, relative 0.3, asset-based 0.1, dividend discount 0.1 | - |
| Technology (`tech_sector.py`) | DCF 0.50, revenue DCF 0.50, Rule of 40 0.20, EV/Revenue 0.10, EV/EBITDA 0.20, P/E 0.20 | SaaS: DCF 0.45, Rule of 40 0.25, EV/Revenue 0.10, EV/EBITDA 0.20. Semiconductors: DCF 0.45, EV/EBITDA 0.30, P/E 0.25 |
| Financials (`financial_sector.py`) | Excess return 0.35, justified P/B 0.25, P/E 0.20, dividend discount 0.20; FCF DCF and EV/EBITDA 0 | Bank, insurance and diversified use the default; asset managers and payments use FCF DCF and multiples |
| Energy (`energy_sector.py`) | DCF 0.40, relative 0.25, dividend discount 0.15, reserve NAV 0.35, sum of the parts 0.30, contracted DCF 0.35, project DCF 0.35 | Downstream: DCF 0.6, relative 0.4 |
| Utilities (`utilities.py`) | Regulated asset base 0.5, dividend discount 0.25, relative 0.25 | Independent power producers: DCF 0.6, relative 0.4. Renewables: fleet DCF 0.6, relative 0.4 |
| Consumer (`retail_sector.py`) | DCF 0.5, relative 0.3, unit economics 0.2, sum of the parts 0.2, dividend discount 0.15 | E-commerce: DCF 0.6, relative 0.4, sum of the parts 0.2. Grocery and staples have their own tables |
| Industrials (`manufacturing.py`) | DCF 0.4, relative 0.3, earnings power 0.2, replacement value 0.1, dividend discount 0.1 | Automotive: DCF 0.3, relative 0.3, earnings power 0.2, replacement value 0.2 |
| Materials (`materials.py`) | DCF 0.4, relative 0.3, earnings power 0.1, replacement value 0.1, dividend discount 0.1, sum of the parts 0.15 | Commodity chemicals and steel: DCF 0.35, relative 0.3, replacement value 0.2, earnings power 0.15. Miners: mine NAV 0.4, relative 0.3, DCF 0.2, replacement value 0.1 |
| Real Estate (`real_estate.py`) | NAV 0.35, P/FFO 0.30, DCF 0.20, dividend discount 0.15, relative 0.40 | Real estate services: DCF 0.6, relative 0.4 |
| Healthcare (`healthcare.py`) | R&D-adjusted DCF 0.5, relative 0.3, pipeline rNPV 0.3, dividend discount 0.1 | Biotechnology: R&D DCF 0.3, relative 0.2, rNPV 0.5 |
| Communication (`communication_sector.py`) | DCF 0.45, relative 0.3, subscriber 0.25, user-based 0.25, dividend discount 0.15 | Telecom: DCF 0.45, relative 0.25, subscriber 0.15, dividend discount 0.15 |

Method notes that change the number:

- **Financials.** Ke is the CAPM cost of equity (section 3). Excess return: `BV0 + sum (ROE - Ke) x BV(t-1) /
  (1 + Ke)^t` plus a terminal excess (opening book of year n). Justified P/B = `(ROE - g) / (Ke - g)`.
  Dividend discount: Gordon at Ke with stable payout `1 - g/ROE`; near-term g = ROE x retention. Fee
  businesses may use FCF DCF and EV/EBITDA. Distress scores do not apply.
- **Energy.** Reserve NAV: mid-cycle NOPAT rescaled from the reference price to the mid-cycle oil price
  (`oil_price` parameter, default $65/bbl) and paid as an annuity over the reserve life at WACC.
- **Utilities.** Rate base = net PP&E - deferred taxes. Its equity part (authorised equity ratio, default 50.5 %,
  gas 50 %) earns the authorised ROE (default 9.75 %, gas 9.65 %: US rate case averages, S&P Global RRA, 12 months to
  September 2026; equity ratios: CPUC cost of capital decision for 2026). Each forecast year pays `(ROE - g) x E`, with g = past growth of net PP&E kept within
  2-8 %; afterwards E is worth `(ROE - g) / (Ke - g)` at terminal growth. The debt part counts at book value and all debt
  of the group is deducted, so holding company debt lowers the value. Equity-method stakes and unregulated business
  lines are not valued separately, which understates companies such as Sempra. Independent power producers have no
  rate base: they get the price-scenario DCF below (power price +/- 10 %).
- **Materials.** DCF on the average operating margin of all years; added revenue is paid for with new capital at
  today's capital / revenue; selling prices low / base / high (weights 25 / 50 / 25 %) with costs unchanged; the
  tax rate is at least 21 %. Mine NAV: after-tax cash flow over the remaining mine life, no terminal value.
  Benchmark multiples of Materials and Utilities: Damodaran, US companies, January 2026.
- **Technology.** SBC is a real expense (deducted in the DCF). Rule of 40 uses the reported FCF margin
  before SBC (the industry convention).
- **Communication.** Subscriber and user-based values use a cash margin per customer:
  `EBIT x (1 - t) + D&A - capex` (3-year averages; capex defaults to D&A), not the EBITDA margin
  (finding S-D4, fixed in 5ba4387).
- **Real estate.** NAV = NOI / cap rate + cash - debt - preferred - minority, with EBITDA as the NOI proxy.
  FFO = net income to common - gains on sale + impairments + D&A (Nareit definition), with missing rows
  counted as zero and a note (fixed in 5ba4387; the real-estate-only D&A is not in Yahoo's data, so total
  D&A is used).
- **Healthcare.** R&D is capitalised (amortised over N years) for the adjusted EBIT. rNPV = sum of
  probability-weighted programme cash flows. Remaining development costs are not risk-weighted.
- **Manufacturing.** Earnings power value = normalised NOPAT / WACC; replacement value = the asset base at
  replacement cost. Cyclical margins are averaged over all years. Materials companies have their own model.
- **Retail.** Same-store growth on the mature base plus the NPV of new units (value / (1 + r) minus build cost).

## 7. Relative valuation, label and confidence

### 7.1 Multiples used for the relative leg

- **Live sector medians** (preferred): median P/E, P/S, P/B and EV/EBITDA of the sector's universe companies
  whose company info is already cached (the app never downloads for this). Needs at least 5 companies per
  multiple. Cached info older than 30 days (`LIVE_MAX_AGE_DAYS`) is not used. The date of the oldest file
  used is shown as `as_of`.
- **Static medians** (fallback): long-run medians by sector in `valuation/base_valuation.SECTOR_MULTIPLES`
  (for example Technology P/E 25, EV/EBITDA 18; Financials P/E 12, P/B 1.3). The source is named in the
  UI. Defaults for an unknown sector: P/E 16, EV/EBITDA 11, EV/Revenue 2.
- **Irrelevant multiples are dropped** (`industry/benchmarks.irrelevant_multiples`). P/B is used only in
  Financials, Real Estate, Utilities, Energy and Materials. For Financials, P/S and EV/EBITDA are also
  dropped. The "Used" column shows what was applied; averages use only the multiples used.
- **Implausible values** outside 0.01x-20x of the share price are treated as failed inputs, not as valuations.

### 7.2 Price against the model: thresholds (`base_valuation.RECOMMENDATION_THRESHOLDS`)

Upside = fair value / price - 1 (weighted fair value).

| Upside | Label |
|---|---|
| above +25 % | Far below model value |
| above +10 % | Below model value |
| above -10 % | Close to model value |
| above -25 % | Above model value |
| the rest | Far above model value |

The label describes the price, not an action: Buy, Hold and Sell are words of brokers and appear only for them. When
|ln(fair value / price)| is smaller than ln(1 + miss) of the sector (section 7.3), the note says that the gap says little.

Upside above +-100 % is reported as implausible and asks the user to check the inputs.

### 7.3 Confidence (`base_valuation.assess_confidence`)

Each condition adds penalty points. 0 points = High, 1 = Medium, 2 or more = Low.

- Methods spread more than 30 % of the fair value (1 point), or more than 60 % (2 points); spread counted only
  with two or more methods. One usable method: 1 point.
- A DCF method whose terminal value is above 80 % of its value: 1 point.
- Fewer than 60 % of the weighted methods usable (only methods that ran count): 1 point.
- Fewer than three annual statements: 1 point.
- Upside beyond +-100 %: 2 points.

With Low confidence "Far below" and "Far above" are softened to "Below model value" and "Above model value" with a neutral
colour; "Close to model value" is unchanged. The reasons are listed next to the badge.

**Past accuracy** (`valuation/accuracy.py`): miss = exp(median |ln(fair value / price 12 months later)|) - 1, by sector, from a
test on 24 dates (2015-2026) with SEC data as filed; range = fair value / (1 + miss) to fair value x (1 + miss). All sectors:
55 %, against 21 % for "the price stays". Only companies still listed were tested, so the true miss is probably larger.
The table is fixed; repeat the test after a change to a valuation model.

**Agreement of methods** (`method_agreement`): highest value of the weighted methods / lowest. Up to 1.6 the methods roughly
agree, from 3 they argue, between they differ (rounded thirds of the same test). Past miss of all sectors: 42 %, 50 % and
71 %; a single method 107 %. Figures are shown for the six sectors where agreement went with a smaller miss both before and
from 2020 (Consumer Discretionary, Consumer Staples, Financials, Real Estate, Technology, Utilities). In the others the test
did not show it or had too few values, and the page says so. The note never changes the fair value, the label or Confidence.

### 7.4 Precedent transactions (not weighted)

Valuation > Precedents applies the median and interquartile range of deal EV/Revenue and EV/EBITDA to the
company's revenue and EBITDA. The result is a **cross-check only: it is not part of the weighted fair value**
(finding R12, T16). Deal data is the user's own table (editor or CSV). A sample of five illustrative,
fictional deals can be loaded on request; the sample is labelled and not saved until you save it. Deal
multiples include a control premium, so they sit above trading multiples. The optional FMP feed returns the
latest five M&A announcements on the free plan.

### 7.5 Liquidation value (`valuation/liquidation.py`)

A floor for asset-heavy or distressed companies. It is never part of the weighted fair value.

- Gross recovery = sum over asset classes of book value x recovery rate.
- Liquidation cost = cost % x gross recovery.
- Equity = gross recovery - liquidation cost - **all** liabilities at 100 % of book; per share = max(equity, 0)
  / shares outstanding.
- Asset classes come from the latest balance sheet. "Other" is the residual of total assets, so nothing is
  counted twice.

| Asset class | Orderly | Forced |
|---|---|---|
| Cash & short-term investments | 100 % | 100 % |
| Receivables | 85 % | 70 % |
| Inventory | 60 % | 35 % |
| Long-term investments | 90 % | 75 % |
| PP&E (net) | 50 % | 25 % |
| Goodwill & intangibles | 0 % | 0 % |
| Other assets | 30 % | 10 % |
| Liquidation costs (% of gross recovery) | 5 % | 10 % |

Orderly = sale over 6-12 months to strategic buyers; forced = fire sale within weeks. Rates are editable on
the Valuation tab (Asset-Based). Not computed for banks and insurers.

## 8. Sector benchmarks and comparison

- Sector ratio benchmarks (`industry/benchmarks.SECTOR_BENCHMARKS`) are approximate large-cap sector medians,
  written into the app. They are not per-number sourced. An optional override file in the sector data folder
  is written only by `update_benchmarks`.
- Sector ETFs (`industry/universe.SECTOR_ETFS`) are the performance benchmark for a company and for the
  sector comparison.
- Sector notes (Sector Analysis tab) are static reference text, not data.
- The universe is about 130 large US companies (`industry/universe.py`). Screener and valuation-filter
  results are limited to it.

## 9. Ratios, risk and performance

### 9.1 Financial ratios (`models/ratio_analysis.py`, `models/financial_statements.py`)

- Current ratio = current assets / current liabilities. Quick ratio = (cash + short-term investments +
  receivables) / current liabilities (an approximation when some current-asset rows are missing).
- ROE = net income / average total equity. ROA = net income / average total assets.
- ROIC = NOPAT / average invested capital, NOPAT = EBIT x (1 - t) (fallback uses latest debt + equity).
- Interest coverage = EBIT / interest expense. Debt / equity = total debt / total equity (undefined when
  equity is negative).

### 9.2 Market risk (`pages/company_analysis/risk.py`, `models/performance_ratios.py`)

Daily simple returns, 252 trading days a year.

| Measure | Definition |
|---|---|
| Annual return | Compound annual growth rate over the price history |
| Volatility | Standard deviation of daily returns x sqrt(252) |
| Sharpe | (annual return - rf) / volatility. rf is the rate in section 2 |
| Max drawdown | Minimum of price / running maximum - 1 |
| VaR 95 % / 99 % | Historical 1-day: 5th / 1st percentile of daily returns |
| CVaR 95 % | Mean of the daily returns at or below VaR 95 % |
| Sortino | `mean(r - rf_d) x 252 / (DD x sqrt(252))`, with downside deviation `DD = sqrt(mean over ALL N days of min(r - rf_d, 0)^2)`, rf_d = rf / 252 (Sortino & Price 1994). Divides by N, not by the count of down days |
| Beta | OLS slope of daily excess returns on the S&P 500 (SPY) excess returns, same window |
| Treynor | (annual return - rf) / beta. N/A when beta <= 0 |
| Jensen's alpha | annual return - [rf + beta x (benchmark return - rf)] (Jensen 1968) |
| Information ratio | mean(r - benchmark) x 252 / (std(r - benchmark) x sqrt(252)). Tracking error is against SPY, not rf |
| Calmar | CAGR / abs(max drawdown) over the trailing 36 months (756 trading days), or the whole history when shorter (labelled). N/A without a drawdown |

Benchmark: S&P 500 (SPY), `MARKET_BENCHMARK` in `risk.py`. When SPY history is missing, beta, Treynor,
Jensen and IR show N/A rather than a guess. Each ratio has a one-line definition in the UI.

### 9.3 Scenario and stress tests

Revenue stress and the five macro shocks (rates +200 bp, recession, margin squeeze, de-rating,
stagflation) change EV/EBITDA and show interest cover. The 2008, 2020 and 2022 crises are shown as
beta-implied drawdowns and as actual drawdowns. The stress-test discount rate is `rf + ERP` for a beta-1
company (`capital.market_discount_rate`), not a fixed constant.

### 9.4 Distress models (`models/bankruptcy_models.py`)

Not applied to banks or insurers (the models were estimated on non-financial firms).

- **Altman Z (1968)**, public manufacturers: `1.2 A + 1.4 B + 3.3 C + 0.6 D + 1.0 E`, D = market equity /
  total liabilities. Safe above 2.99; distress below 1.81.
- **Altman Z' (private firms)**: `0.717 A + 0.847 B + 3.107 C + 0.420 D + 0.998 E`, D = book equity /
  total liabilities. Cut-offs 2.90 / 1.23.
- **Altman Z'' (non-manufacturers)**: `6.56 A + 3.26 B + 6.72 C + 1.05 D` (no sales term). Cut-offs 2.60 /
  1.10. The "emerging" label uses this score (the 3.25 emerging-market constant is not added; the zones are
  equivalent once shifted).
- Variant choice by sector: Z for manufacturers with market value, Z' when there is no market value, Z''
  for non-manufacturers and for software or internet names.
- **Springate (1978)**: `S = 1.03 WC/TA + 3.07 EBIT/TA + 0.66 EBT/CL + 0.40 Sales/TA`. S below 0.862 is failing.
- **Zmijewski (1984)**: `X = -4.336 - 4.513 NI/TA + 5.679 TL/TA + 0.004 CA/CL`. A probit model:
  `P = Phi(X)`, the standard normal CDF (fixed in 6c04793; it had used a logistic link). Classification at
  P = 0.5 (X = 0).

### 9.5 Liquidity grouping A1-A4 / P1-P4 (`models/balance_liquidity.py`)

Russian balance-sheet method (Sheremet & Negashev; Savitskaya), mapped onto the yfinance (US GAAP) balance
sheet, latest period.

| Group | Meaning | Mapping |
|---|---|---|
| A1 | Most liquid assets | Cash and short-term investments |
| A2 | Quickly realisable | Receivables |
| A3 | Slowly realisable | Rest of current assets (inventory, prepaid and other) |
| A4 | Hard to realise | Non-current assets |
| P1 | Most urgent liabilities | Payables |
| P2 | Short-term liabilities | Rest of current liabilities (short-term debt, deferred revenue, other) |
| P3 | Long-term liabilities | Total liabilities - current liabilities |
| P4 | Permanent liabilities | Total equity including minority interest |

A3 and P2 are residuals, so the groups add up to total assets and to liabilities plus equity. Verdict:
absolutely liquid when A1 >= P1, A2 >= P2, A3 >= P3 and A4 <= P4 (the last follows from the others on a
balanced sheet and is checked as a consistency test). Also shown: current liquidity (A1 + A2) - (P1 + P2)
and prospective liquidity A3 - P3.

### 9.6 Insider transactions (`utils/insider.py`)
- **Source:** SEC Form 4 and 4/A of the last two years, read from EDGAR and kept for good (a filing never changes). No key.
- **Kinds:** purchases with own money (code P) and sales on the market (S) are apart from grants, exercised options, tax
  withholding and gifts. A sale counts as made *under a plan* when its footnote names Rule 10b5-1; without such a footnote the box
  on the cover counts for all market trades of the filing.
- **Double reports:** an amendment replaces the lines of the same person, day and code; one market trade reported by several members
  of a group counts once. Forms in which the company itself reports about another issuer are left out.
- **Summary:** value, trades and people over 12 months. It feeds neither the fair value nor the rating.

### 9.7 Company rating (`scoring/`, `universe/`)

The rating compares companies with each other. It never feeds a fair value or the label.

- **Universe**: US-listed companies with a market cap of $300M or more and a price of $1 or more (Yahoo screener), one share
  class per company. Annual fundamentals come from SEC XBRL frames, prices from Yahoo. "Top 1000" and "Top 3000" are ranks by
  market cap, not an index.
- **Checks of the SEC figures** (`universe/fact_checks.py`). The SEC tables of one figure for all companies keep what was filed last, often the
  proxy statement, and some of these give net income in thousands or millions. A net income below a thousandth of revenue (without revenue:
  below 0.01 % of assets) or above five times both is not used; the company's annual report decides. Some banks tag only their fees as
  revenue: contract revenue below 3 % of assets, or total revenue below 1 %, at a company without current assets is "No data".
- **Metrics** are ranked within the sector (market-wide below 20 values) as percentiles, 100 is best. A missing value stays missing.
- **Seven blocks** average their metrics (at least half must exist) and are ranked again: quality, value, growth, safety,
  shareholder yield, earnings quality, momentum. Financials and Real Estate use their own metric sets.
- **Rating** = weighted average of the blocks: quality 25 %, value 20 %, safety 20 %, growth 10 %, shareholder yield 10 %, earnings
  quality 10 %, momentum 5 %. The weights are a judgement. A company needs four blocks, including quality or safety, and 70 % of
  its metrics.
- **Profiles** (long-term quality, value, income, defensive, short-term) use other weights over the same blocks.

### 9.8 Historical test of the rating

`tools/validate_scores.py` recalculates the rating at 54 quarter ends (2013-06 to 2026-09) with SEC facts already filed on that
date, then compares it with total returns from the next trading day. Returns are capped at the 1st and 99th percentile of each
date. IC = rank correlation between score and return; t-values are Newey-West. About 1500 companies per date.

| 12-month IC (t) | All | Top 1000 | All, before 2020 | All, from 2020 |
|---|---|---|---|---|
| Rating | 0.028 (1.4) | 0.040 (2.1) | 0.037 (2.5) | 0.017 (0.4) |
| Quality | 0.029 (1.3) | 0.043 (2.0) | 0.051 (1.8) | 0.002 (0.1) |
| Value | 0.014 (0.5) | 0.010 (0.3) | -0.043 (-1.1) | 0.080 (2.0) |
| Growth | 0.008 (0.5) | 0.010 (0.5) | 0.035 (1.3) | -0.023 (-2.3) |
| Safety | 0.002 (0.1) | 0.010 (0.5) | 0.024 (1.2) | -0.024 (-0.6) |
| Shareholder yield | 0.045 (2.4) | 0.062 (2.9) | 0.036 (1.9) | 0.055 (1.7) |
| Earnings quality | 0.011 (0.8) | 0.020 (1.4) | 0.029 (2.0) | -0.010 (-0.4) |
| Momentum | 0.006 (0.3) | 0.013 (0.6) | 0.023 (0.9) | -0.015 (-0.3) |

- **The rating is not a proven return forecast.** The link is weak and faded after 2020. The best-rated fifth did not earn more
  than the worst-rated fifth: 12-month difference -4.9 points (t -1.3) for all companies, -0.9 (t -0.3) for the top 1000.
- Many combinations were tested, so a few t-values near 2 are expected by chance.
- **Survivorship bias**: only companies listed today are included. Failed and acquired ones are missing, which probably flatters
  the low-rated group. The size of the effect is unknown.
- Sectors are today's, expected EPS growth is missing, and about 1070 companies lack usable history.
- The default weights were not changed: the evidence is too weak, and equal weights gave the same result (0.029).

### 9.9 Earnings quality (`models/earnings_quality.py`, `models/bankruptcy_models.py`)

- **Piotroski F-score (2000)**: nine yes / no checks of profitability, funding and efficiency.
- **Beneish M-score (1999)**, eight variables: `-4.84 + 0.920 DSRI + 0.528 GMI + 0.404 AQI + 0.892 SGI + 0.115 DEPI - 0.172 SGAI +
  4.679 TATA - 0.327 LVGI`. Above -1.78 the accounts resemble those of known manipulators; many false alarms among fast growers.
- **Accruals** = (net income - operating cash flow) / average assets.
- **Taffler (1983)** was estimated on UK industrial companies. It is shown as an extra check outside the overall assessment.
- None of them applies to banks and insurers.

### 9.10 Macro context (`utils/macro.py`)

Context only: nothing here feeds a fair value, a rating or the label.

- Recession probability 12 months ahead: `Phi(-0.5333 - 0.6330 x spread)`, spread = monthly average of the 10-year minus 3-month
  Treasury yield (Estrella and Mishkin 1996, coefficients of the New York Fed).
- Phase: direction of growth (yearly change of industrial production) and inflation (CPI) over six months, the four phases of
  the Investment Clock (Merrill Lynch 2004).

### 9.11 Sensitivity and break-even (`models/sensitivity.py`)

One assumption at a time moves down and up: percentages by one point, other inputs by a tenth. For the three strongest ones the
model also finds the value that gives exactly the market price. Operating break-even = how far revenue can fall before
operating income reaches zero or no longer covers interest.

### 9.12 Dividends and events (`models/shareholder_returns.py`, `utils/events.py`, `utils/consensus.py`)

- The dividend rate of a year is its last regular payment, so an ex-date that moves across New Year is not read as a raise or a
  cut. A payment above twice the typical one that does not repeat counts as special.
- Earnings reactions: share price move on the first trading day after a report minus the sector ETF, and the next five days.
- Analyst targets and ratings are brokers' opinions collected by Yahoo Finance. They feed nothing.

### 9.13 Links with the economy and with peers (`models/market_links.py`)

Context only: nothing here feeds a fair value, a rating or the label.

- Macro sensitivity: one regression of up to five years of Friday-to-Friday share returns on the S&P 500 (SPY) and four FRED
  series together: 10-year real yield (`DFII10`), 10-year expected inflation (`T10YIE`), WTI oil (`DCOILWTICO`), broad dollar
  index (`DTWEXBGS`). Rates enter as differences, prices as percentage changes. At least 104 common weeks.
- Each effect is therefore on top of the market move and with the other factors unchanged. The 95 % interval uses Newey-West
  errors with 4 lags; "No clear link" means it includes zero. Weeks that a series does not cover to the end are dropped.
- With four factors, one falsely "clear" link in about five companies is expected by chance alone.
- Correlation on Peer Comparison: weekly returns over the selected period, at least 26 common weeks per pair.
- Dividend projection (`shareholder_returns.project_dividends`): dividend of the last 12 months, growth from the median of the
  past 3, 5 and 10-year rates (0 to 15 %) fading evenly to 2.5 % in year five. Not shown after a cut within five years.

### 9.14 Results in past crises (`models/crisis_resilience.py`)

Context only, from SEC EDGAR annual figures. Each crisis compares its worst fiscal year with the year before it: 2008-2009
with 2007, 2020-2021 with 2019, 2022-2023 with 2021. A fiscal year that ends in January to May counts as the year before.

- One reporting concept is used for all years of a comparison, so the change of revenue definition in 2018 cannot look like a
  fall. Without one concept that covers every year the table says "No data".
- No percentage is given when the worst year is negative or the base year is not positive.
- Banks and insurers show no operating income or operating cash flow.

### 9.15 Similar companies (`scoring/similar.py`)

Context only, inside one sector of the chosen list. Seven characteristics: market cap, operating margin, revenue growth over
three years, earnings yield, debt / assets, volatility and dividend yield. Financials and Real Estate use net margin and
equity / assets instead. Each one is a rank inside the sector, so outliers have no extra weight.

- Groups: k-means on the ranks. The number of groups is the largest from five down to two that repeats when a random fifth of the
  companies is left out (adjusted Rand index of 0.7 or more, ten repeats). If none does, the most stable split is shown and
  the page says that the borders are blurry.
- A company may lack one characteristic (it then counts as average for the groups); with two gaps it is left out.
- Closest companies: smallest average difference in rank places over the characteristics both companies have.
- Check on 2026-12-26, top 1000, weekly returns of about two years minus the average return: in all 11 sectors the ten closest companies
  moved more alike with a company than the rest of its sector did (Technology 0.23 against 0.10, Financials 0.33 against 0.15).
  The characteristics are today's, so this describes the same period and predicts nothing.
- The groups are a continuum cut into parts, not natural classes. The business itself is not compared.

### 9.16 Value adjustments (`models/value_adjustments.py`)

A what-if on the Valuation tab. It feeds no fair value, label, rating or report.

- Effect per share = amount x probability x (1 - 25 % where the payment lowers taxable income) / shares.
- Amounts come from the balance sheet date of the last annual report in SEC data: pension and retiree deficit, asset retirement
  obligations, legal claims (booked, and possible but not booked), unrecognized tax benefits. Pension surpluses are not
  netted. Where a claim is tagged in several ways the largest total counts. Cases reported only by segment, in the text or under a company's own tag are not found.
- Starting probabilities are a judgement: 100 % for pensions, clean-up and booked legal claims, 50 % for possible legal claims and
  disputed taxes, 0 % for clean-up of utilities, which recover it from customers and hold separate funds for it.
- Operating leases are not listed: rent already lowers the cash flow. Yearly pension and clean-up payments do so too, so a full
  deduction can count a part twice.
- The control premium is taken on the market price. The highest premium covered = adjusted value / price - 1.

### 9.17 How often companies grew that fast (`models/base_rates.py`)

The share of companies of the same size whose revenue grew at least at a given yearly rate over 3, 5 or 10 years. Source:
annual revenue in SEC filings, fiscal years 2006 to 2026, 1,442 companies with revenue of at least $1 billion. The table
(`src/data/reference/base_rates.csv`) is built by `tools/build_base_rates.py`.

- One observation is one company and one start year. Groups by revenue in the start year: $1-5, 5-25, 25-100 and over 100 billion.
- Zero and negative revenue is left out. An observation is dropped when revenue changed more than five times within one year.
- A group with fewer than 100 observations is not shown.
- Limits: only companies listed today are in the sample, so the true shares are lower; growth bought with acquisitions counts
  as growth; start years of one company overlap, so observations are not independent. The figures are nominal.

### 9.18 What the price implies (`models/implied.py`)

One assumption is changed until one method of the sector model gives exactly the market price; all others stay as in the
valuation. It never changes the fair value.

| Company | Solved on | Assumption |
|---|---|---|
| Most sectors, payments, asset managers | the cash flow method (DCF) | first-year revenue growth; margin at our growth |
| Banks, insurers, diversified financials | excess return method | long-run return on equity |
| Regulated utilities | regulated asset base | growth of the regulated assets |
| Real estate trusts | P/FFO method and net asset value | price per dollar of FFO; cap rate |

- Multiples do not depend on growth, so the weighted fair value is not used for the search.
- Search: 25 points over the range the model allows (for example -10 % to 60 % growth in Technology), then bisection. The value
  at the solution differs from the price by at most 0.5 %. With several solutions the one nearest to our assumption is shown.
- When the model does not reach the price inside the range, the page says so and names the highest or lowest value.
- Free cash flow margin: the value of the business is proportional to it, so the answer is exact; searched up to 70 % of revenue.
- Growth is compared with other companies (9.17) as an average over 5 and 10 years, not by the first year.
- **How long growth must last.** The growth of the first year is kept for `k` more years, then the slowdown and the terminal value of
  the model follow. Each extra year multiplies all later cash flows by `(1 + g)` and moves them one year away:
  `V(k) = V + Σ(j=1..k) CF·(1+g)^j·d/(1+r)^(j-1) + L·(q^k - 1)`, with `q = (1+g)/(1+r)`, `CF` the last cash flow at that pace, `d` the
  discount factor of the next year and `L` the present value of everything after it. Up to 40 years. Margins stay. In the method for
  oil and materials with three price scenarios this uses the base scenario, so it is an approximation there.
- It is shown for our growth, the past of the company, the analysts' estimate for the next fiscal year and 10 % for comparison. Rates
  less than 0.5 points above the long-run rate are left out. The share of companies is the one for 10 years (9.17).
- **Real estate trusts.** Depreciation of buildings and purchases of new ones make free cash flow a poor base, so the cash flow
  method is not used here. The needed rise of FFO per share is `price / value at our multiple - 1`; the number of years is that rise at
  the yearly FFO growth of the reported years, without discounting. FFO per share of past years uses average diluted shares, or
  the mean of the opening and closing shares of the year where Yahoo gives no average (then without the first year).

### 9.19 Price targets of brokers (`utils/broker_targets.py`, `pages/company_analysis/opinions/`)
Outside opinion: it never enters the fair value, the rating or the label.
- **Source:** Yahoo Finance (`upgrades_downgrades`), from 2012 on for most large companies. Names of one house are joined (for
  example "JPMorgan" and "JP Morgan"). A target of zero means that none was given.
- **Splits:** Yahoo keeps some targets as they were given and has restated others. A target within 60 days of a split takes the basis
  that fits the price; one that is unclear and lies 60 to 400 days before a split is dropped.
- **Middle target:** median of the last target per firm, not older than 12 months. Older ones are shown as such.
- **Record:** each target older than a year against the price 12 months later (last close within the window), `|price / target - 1|`,
  next to the same distance for "the price does not change"; and how often the price touched the target within the year. Medians.
  At least 5 targets, else "Little history". Targets mostly lie above the price, so rising years make them look good.
- **Checked on 2026-12-27** on 17 large companies with a year of data: closer than "the price does not change" on 11. Apple 16 %
  against 27 %, JPMorgan 15 % against 25 %, but Exxon 16 % against 14 %.

**Where we differ.** The distance between the middle target and our value is taken apart only where it can be calculated:
- *Time:* the target is a price in 12 months. `target - target / (1 + our cost of equity)`.
- *Growth:* the analysts' revenue growth of this and next fiscal year replaces ours in the cash flow method, later years keep our
  growth. Every later cash flow and the terminal value move with the revenue level; margins, discount rate and the other methods stay.
  Not for banks, insurers and regulated utilities, whose main method does not start from revenue.
- *The rest* (later growth, margins, discount rate, multiples) is not split, because brokers do not publish these figures here. The
  two parts are calculated one at a time, so they need not add up exactly.

### 9.20 Known investors and large owners (`utils/holdings_13f.py`, `utils/cusip_map.py`, `utils/ownership.py`)
Outside opinion: it never enters the fair value, the rating or the label.
- **13F:** the last 12 quarters of 20 managers (`data/reference/known_investors.csv`; the list can be edited in the app). Due 45 days
  after a quarter; it shows long US positions and options, no short positions and no cash.
- **Values** are dollars in filings since 2023-01-03 and thousands before. Some managers kept thousands longer: a median price per share
  below $0.50 marks them.
- **Amendments:** a restatement replaces the report, "new holdings" are added, unless they repeat half of the list or more. Two entities
  of one manager in the same quarter: the larger figure per security.
- **Which line is the company:** the security number (CUSIP) is translated by OpenFIGI. A number unknown there counts only when the issuer
  name fits strictly, the class looks like ordinary shares and its price per share is within 10 % of the confirmed line.
- **Change and holding time** compare neighbouring quarters only, on today's split basis. A quarter with a filing that could not be read is
  left out and named, because half a report would look like a sale. Options never count as shares.
- **No longer files:** no report for two quarters that were due. *Reports through another manager:* the newest filing is a 13F-NT.
- **Owners above 5 %:** the newest 13D or 13G of each owner in three years; below 5 % it is left out. A statement older than a year is
  marked: passive owners have to update it rarely. Statements filed under the wrong company are dropped by the issuer name.
- **Short interest:** exchange figures through Yahoo with their date; days to cover = shares sold short / usual daily volume.
- **SEC limits:** at most 8 requests a second; after a refusal (403, 429) the application asks nothing for ten minutes and says so.

### 9.21 Own entries and letters (`utils/own_documents.py`)
- An own entry (author, date, target, link, notes, PDF) stays in `src/data/user` on this computer. Its target appears in the overall picture
  as "Added by me" for 12 months and never enters the middle target, our value or the rating.
- A PDF is checked by its first bytes and size (25 MB) and stored under a random name. The program downloads no reports and copies no fund
  letters; `data/reference/fund_letters.csv` holds links to public pages only.

### 9.22 Forecasts of the company (`utils/guidance.py`)
- Source: results releases, exhibits 99 of form 8-K with item 2.02, the last nine. No language model: fixed patterns only.
- **Quotes**: at most six short passages with a figure that speak of the future or stand under a heading such as "Fiscal 2026 Guidance".
  A period in front of a passage comes from that heading. Standard warnings and sentences about past results are left out.
- **Ranges that count**: total revenue in dollars and GAAP diluted earnings per share, for the next quarter or the running fiscal year,
  with both bounds in the text ("$73-76 billion", "$65 billion, plus or minus 2%"). The period is the only one named in the sentence, else
  the one of the last sentence before it in the paragraph, else the one of the closest heading. Not counted: growth rates, adjusted,
  comparable or organic figures, parts of the company, single values, two different ranges for one period, a middle below 0.4 or above
  2.5 times the figure a year before.
- **Result**: the figure of the 10-Q or 10-K as first filed, below, inside or above at the precision of the bounds. A fourth quarter of
  revenue is the year less nine months; earnings per share cannot be split that way and stay without a result. For a fiscal year the
  earliest range that could be read counts, and none given after the third quarter.
- Checked on 45 companies on 2026-12-27 (173 ranges, 135 with a result): every reported figure but one was
  found in the next release of the company (the other differs by rounding). 25 of the 45 publish no range that counts; many name figures only in the call.
- Companies choose ranges they expect to reach: "above" is the custom. The record feeds neither the value nor the rating.

### 9.23 Red flags by year (`models/red_flags.py`, `utils/sec_events.py`, `utils/officers.py`)
Each check gives clear, watch, serious, not applicable or no data for each of up to ten fiscal years. The table `CHECKS` holds
the limits and the exceptions by kind of company. Shown in Risk, Red Flags; without SEC data only the checks of the
statements run.

- **Source of a cell**: annual statements of Yahoo Finance first, else the figures tagged in 10-K reports. One cell never mixes them.
  From SEC, a year and the year before come out of one filing, so splits and restatements are not growth. Years are compared only
  when they are 330-400 days apart.
- **Debt** excludes leases. EBITDA = operating profit + depreciation. Little or negative equity is "watch" instead of "serious" when
  the company earned money over the known years and debt is within 3 times equity plus the shares it bought back.
- **Exceptions**: banks and insurers skip debt, liquidity and margin checks; banks have their own. Real estate skips net debt / EBITDA,
  debt / equity and the current ratio. For utilities debt due within a year and the current ratio are only watched, because they renew
  their debt all the time. A balance below 1 % of revenue is too small for a comparison of growth.
- **Documents**: an event stands in the fiscal year in which it was filed; "now" is the time since the last year end. Letters with SEC
  staff can also concern an offering. Officers come from the certificates under each 10-K and 10-Q of three years: a change needs one
  person to leave and another to come.
- **Today**: the last fiscal year for statements, the worse of that year and "now" for documents.
- **Possible value trap**: price below the model value and at least two serious flags or three years of falling revenue.
- **Limits**: V, MA and other card companies count as financials, so most checks do not apply. Bad loans and Tier 1 capital have no free
  structured source. The limits are common rules of thumb and were not tested for predictive power. They never change the fair value.

### 9.24 Conditions of an idea (`models/trailing.py`, `models/thesis.py`, `utils/journal.py`)
- **Figures** are sums of the last twelve months at the end of a quarter: last fiscal year, plus this year so far, less the same months of last
  year. Only what had been filed by that day counts. When a part was restated by more than 2% between two filings, the figure is missing.
- **States**: holding within the limit, weakening beyond it by at most 10% of the limit, broken further, no data otherwise. The band is a rule
  of thumb and was not tested.
- **Proposals** come from the last five years of the company and its kind (banks, real estate, loss-making and raw-material companies have
  their own metrics), rounded to a plain number.
- **History**: a state belongs to one report and is never rewritten, only followed by a new one.

### 9.25 After a report (`models/report_review.py`)
- **Unusual change**: the change of a figure since the report before, divided by the median change of the 20 reports before it (at least 8).
- **Our value** before and after are the stored values of those days. The new one is taken from the seventh day on when there is one, because Yahoo Finance shows new
  statements with a delay. Other reasons of a move are named: the risk-free rate (from 0.1 points) or a new method of this application.
- **Broker targets** count for 14 days after the results. **Red flags** compare the twelve months to the report with those to the report before.

### 9.26 What is new (`utils/whats_new.py`)
- A check compares a company with its state at the last check. The first state brings no news. A part that could not be read keeps its earlier
  state, so a gap is never news.
- **Order**: condition that proves you wrong, other broken condition, serious SEC document, serious flag, report, our value, weakening
  condition, other flag, other document, known investor, broker targets.
- **Our value** counts from 5% since it was last told, so small steps add up. SEC documents count up to 150 days after their date, because letters
  are published late. An investor counts only when reports of both quarters were read. The limits are rules of thumb.

### 9.27 Figures as known then (`utils/point_in_time.py`)
- A figure counts from the day its filing was made; a restatement replaces it only from the day of the restated filing. A figure older than 460
  days is a gap. Share counts are put on today's split basis, like the prices, so price times shares is the market value of that day.

### 9.28 Returns on capital, own multiples, debt, stability (`models/returns_on_capital.py`)
- **ROIC** = operating profit after tax / average capital of the start and the end of the year; capital is debt without leases plus equity less
  cash and short-term investments. Lenders get **ROTCE**: profit for common shares / average equity without preferred stock, goodwill and
  other intangible assets. Every year is compared with **today's** cost of capital, because past ones are not stored.
- **Return on new capital**: change of operating profit after tax / change of capital over 3 and 5 years; not shown when capital hardly changed.
- **Multiples against the own past**: weekly, market value of the week against the twelve months known then (9.27). The band is the middle half
  of the weeks; it needs two years of weeks.
- **Repayments of debt**: years 1-5 from the newest annual report against cash; long-term debt only, no leases.
- **Financial stability**: own working capital (equity less non-current assets) against inventories (Sheremet, Negashev). Rule of thumb,
  not tested on history.

### 9.29 Value by year (`valuation/past_values.py`)
- Fair value at each year end since 2015: today's method on annual reports filed before the day, with the price, the ten-year Treasury yield
  and a beta of up to five years before it. Method, sector multiples and growth limits are those of today, which is hindsight.

### 9.30 Scenarios (`models/scenarios.py`)
- **Base** runs the cash flow method unchanged. **Bear** and **bull** start from the lower and upper quartile of the company's own fiscal years
  (at least 5) and never lie on the wrong side of the base. Where the model has no margin or capital expenditure of its own, a percentage point
  changes the cash flow of every forecast year by that share of revenue, the margin after tax.

### 9.31 Where the money goes (`models/capital_allocation.py`)
- Lines of the cash flow statements filed with SEC, the newest filing of each year. Investing and financing each close with their own rest, so the
  parts add up to the reported change of cash.
- **Average buyback price** = cash spent / shares bought in the same fiscal year, only when it lies within 15% of the range of prices of that year.

### 9.32 Pay of the chief executive (`utils/proxy_pay.py`)
- The table "pay versus performance" of the newest proxy statement, by its `ecd` tags. Net income comes from the annual reports, because some
  companies tag it in the wrong unit. Two chief executives in one year have a figure each.

### 9.33 How a company earns (`models/money_flow.py`)
- Lines of the income statement; each step closes with the rest ("Other costs, net" or "Other income, net"), so they add up to net income. Banks start
  from net interest income and other income and show credit losses; insurers show the claims of customers.

### 9.34 Traces of an advantage (`models/advantages.py`, `universe/industry.py`)
- Ten fiscal years of the company; a spread needs 5. **Bad years** are the worst of 2008-2009, 2020-2021 and 2022-2023 against the year before.
- **Against others**: the companies Yahoo Finance puts into the industry that file annual reports with SEC in dollars, at least 5 of them. The newest
  year counts once 80% of the companies of the year before have reported it. Only companies still listed today, so shares of early years are
  too high.

### 9.35 Metrics of a sector (`industry/sector_metrics.py`)
- 13 sets of 6-8 figures: one per sector, with financial companies split into banks, insurers and others. The company and the companies of the sector go
  through the same formula; the sector comes from the last annual figures of all US companies at SEC (the "frames" of its data service).
- **Middle company** and **middle half** need at least 5 companies with the figure. Only companies still listed today.
- How many companies tag a figure (fiscal 2025, of those in the Market Screener): research 323 of 410 in technology and 298 of 445 in health care;
  orders not delivered yet 189 and 133; net interest income 201, deposits 199 and allowance for bad loans 183 of 204 banks; premiums 70 and claims 58
  of 77 insurers; inventory 227 of 282; plants 63 of 65 utilities; FFO 129 of 158 real estate companies.
- **Not reported in a form that can be read**: for example proved reserves, bad loans, the Tier 1 ratio, same-store sales, occupancy. They can be typed in with day and
  source, are marked as typed in and feed nothing.

### 9.36 Ten years of every company (`universe/history.py`)
- Figures of the last eleven fiscal years (ten years of growth) from the SEC frames and month-end prices with dividends and splits from Yahoo Finance. Shares and per-share
  figures are on today's split basis. A company that reports no diluted share count has its plain one for the whole series.
- Years are counted back from the end of the last fiscal year of each company, by the period end of every figure and not by the calendar year of the frame.
- **Coverage** (2,668 companies): revenue 2,375 for the last year and 1,485 ten years back, net income 2,667 and 1,786, capital expenditure 2,191 and 1,604,
  debt 1,915 and 1,320, operating income 2,073 and 1,407. Foreign companies that file under IFRS are missing.

### 9.37 Investment styles (`scoring/styles.py`)
| Style | Most companies | Banks; other financial companies where the same | Real estate |
|---|---|---|---|
| Value | P/E below the middle company of the sector; EV/EBITDA below its own usual; Free cash flow above 5% of the market value; Our value above the price by more than the usual miss; Revenue did not fall in any of 3 years; Piotroski score of 5 or more | P/E below the middle company of the sector; Price to tangible book value below the sector; Our value above the price by more than the usual miss; Revenue did not fall in any of 3 years; Return on equity above its cost in 4 of 5 years; More equity than the middle company of the sector | Price to FFO below the middle company of the sector; EV/EBITDA below its own usual; Our value above the price by more than the usual miss; Revenue did not fall in any of 3 years; FFO per share did not fall over 3 years |
| Quality | Return on capital above its cost in 4 of 5 years; Free cash flow above zero in each of 5 years; Debt below 2 years of EBITDA; Interest covered 8 times; Gross margin kept within 2 points over 5 years; Operating margin steadier than in the sector; Piotroski score of 6 or more | Return on equity above its cost in 4 of 5 years; A profit in each of 5 years; More equity than the middle company of the sector; Return on equity steadier than in the sector; Fewer than 2% new shares a year; Allowance for bad loans not below the sector | FFO above zero in each of 5 years; Less debt than the middle company of the sector; Interest covered 3 times by EBITDA; Operating margin steadier than in the sector; FFO per share did not fall over 3 years |
| Growth | Revenue grows 10% a year or more; Growth does not slow down; Earnings per share grow 10% a year or more; Operating margin is rising; Fewer than 2% new shares a year; P/E to growth below 2 | Revenue grows 10% a year or more; Growth does not slow down; Earnings per share grow 10% a year or more; Return on equity is rising; Fewer than 2% new shares a year; P/E to growth below 2 | Revenue grows 10% a year or more; Growth does not slow down; FFO per share grows 5% a year or more; Operating margin is rising |
| Dividends | 10 years without a lower dividend; Dividend below 70% of profit (utilities 80%); Free cash flow pays the dividend 1.2 times; Yield above the middle payer of the sector; Dividend grew faster than prices over 5 years; Less debt than the middle company of the sector | 10 years without a lower dividend; Dividend below 70% of profit; Yield above the middle payer of the sector; Dividend grew faster than prices over 5 years; More equity than the middle company of the sector | 10 years without a lower dividend; Dividend below 85% of FFO; Operating cash flow pays the dividend 1.2 times; Yield above the middle payer of the sector; Dividend grew faster than prices over 5 years; Less debt than the middle company of the sector |
| Turnaround | Revenue or margin a fifth below the peak; Both last quarters better than a year before; Cash covers the debt due within a year; Debt below 4 years of EBITDA; Insiders bought with their own money; Price 30% below its 3-year high | Profit or return a fifth below the peak; Both last quarters better than a year before; More equity than the middle company of the sector; Price below tangible book value; Insiders bought with their own money; Price 30% below its 3-year high | FFO per share or margin a fifth below the peak; Both last quarters better than a year before; Interest covered 2 times by EBITDA; Less debt than the middle company of the sector; Insiders bought with their own money; Price 30% below its 3-year high |

- Insurers and other financial companies use the list of the banks, for quality: Return on equity above its cost in 4 of 5 years, A profit in each of 5 years, More equity than the middle company of the sector, Return on equity steadier than in the sector, Fewer than 2% new shares a year.
- **No verdict** below data for 70% of the checks; a style **fits** when 70% of all its checks are passed. An open check never counts as passed. A loss below a
  price is "not passed", not "no data".
- "Of the sector" is the middle company of the same set as in 9.35, from 5 companies on. Dividends applies only to companies that pay one.
- **The limits are rules of thumb and were not tested on history.** A style describes a company; it says nothing about its return.
- On 1 January 2027 value fitted 65 companies, quality 480, growth 300, dividends 309 and turnaround 55.

### 9.38 Market map, screening by history, flags of the market (`pages/screening/market_views.py`, `scoring/by_history.py`, `scoring/market_flags.py`)
- **Map**: area is the market value. P/E is market value / net income of the last fiscal year; companies with a loss have none. Our value counts for 120 days.
- **Conditions over 3-10 years**: revenue grew, revenue grew by more than, made a profit, earnings per share grew, free cash flow above zero, return on capital above, return on equity above, operating margin above, dividend not cut, no more shares than the year before. One year that fails decides. A company that fails no known year but has
  a gap is listed apart with the years that are missing; it never counts as met.
- **Flags of the market** use the checks and limits of 9.23 that annual figures can answer: Net debt / EBITDA, Profit covers interest, Debt due within a year, Debt / equity, Current ratio, Operating cash flow, Operating margin, Gross margin, Profit up, cash down, Goodwill in assets, Profit not backed by cash, Capital spending / depreciation, Number of shares. Receivables, inventories, SEC documents and insiders are not in the market data, so the company page can show more flags.

### 9.39 Did the rating work (`scoring/record.py`, `data/reference/rating_record.csv`)
- The rating of every 31 December with the reports known on that day, and the total return of the next 252 trading days of the best and the worst
  fifth, 2014 to 2025 (12 years). Written by `tools/validate_scores.py`.
- **Result for the 1,000 largest companies**: best fifth +13.0% a year on average, worst fifth +13.7%, all rated +12.2%; the best fifth was ahead in 5 of 12 years.
  A high rating did not mean a higher return in the next year.
- Only companies still listed today are in the test. Bankrupt and taken-over companies are missing, which flatters weak companies most.

### 9.40 Passports side by side (`pages/comparison/peer_passports.py`)
- The same figures as on each company's page. **Best** and **worst** are marked only in rows where one end is better and the figures differ.
- History starts at 100 in the first fiscal year that all companies have; a fiscal year counts to the calendar year that holds its middle. When the highest point is
  more than 5 times the lowest, equal steps of the scale are equal percentages.
- **Similar companies** are the nearest ones of 9.15.

### 9.41 Portfolios of known investors (`utils/portfolios_13f.py`, `pages/known_investors.py`)
- **Weight**: value of the shares / value of all shares and bonds of the report. Options are in no weight.
- **Change** is that of the number of shares. Where shares rise by 30% or more while the price per share falls by 30% or more (or the other way
  round), the list of stock splits is asked and the earlier number put on today's basis. A new security number with exactly the same company name
  is the same stake (Aptiv, TE Connectivity).
- **Several investors**: share classes of a company are added up, funds are not. "Bought" is a new stake or at least 5% more shares, "sold" a stake sold out or at least
  5% fewer, because money that clients bring or take moves every position a little.
- **The same in both**: the smaller of the two weights of every company, added up.
- Rating and our value are today's and not those of the quarter. Another share class (GOOG) takes what is known of the company.

### 9.42 Documents (`pages/dossier.py`, `pages/report_templates.py`)
- Dossier, passport, note, comparison and sector report call the functions behind the pages and calculate nothing of their own, so a document
  cannot differ from the page of the same day. Each table and chart carries its source and date; a part that fails says so and the rest goes on.
- **Reasons for and against** are fixed rules in a fixed order, three of each at most: the gap between price and value when it is larger than the usual miss of the
  sector; serious red flags; growth the price needs when fewer than 10% of companies of this size managed it; return on capital above its cost in at least 80% (for) or at
  most 40% (against) of the years known; one product with more than half of the revenue; revenue falling for two years or more; the strongest and weakest metrics;
  investment styles that fit. The limits are rules of thumb and were not tested on history. Fewer reasons found are said and not filled up.
- Earnings per share of past years are on today's share basis, after later splits.

### 9.43 Company workbook (`pages/company_workbook.py`, `utils/sheet_math.py`)
- Each formula is written together with the value the program gets for it. Recalculated in Microsoft Excel 16 on 2027-01-02 for AAPL, JPM, XOM, PLD, FIG and MSFT:
  5,316 formulas, no error and no different value, also after inputs were changed.
- **Statements**: figures tagged in the annual reports, else those of Yahoo Finance, which are marked.
- **Forecast**: revenue growth starts at the rate of our model (else the three-year average between -5% and 25%) and slows evenly to the growth after the
  forecast; the margin moves evenly to the one our model expects at the end. Interest, tax, depreciation, investment, payouts and stock compensation start
  from the last year or from the average of three. Interest is counted on the borrowings at the start of the year, so nothing refers to itself.
- **What closes the balance**: cash. When it falls below its least share of revenue (the last one, 5% at most), the company borrows the difference.
- The cash flow of the three statements is set against that of the DCF sheet. The two rest on different assumptions, so a difference is normal and is shown.
- Banks and insurers: excess return on equity instead of a cash flow model, because their debt is raw material and not financing.

### 9.44 Calculation behind a figure (`utils/provenance.py`)
- 51 figures. The words, the numbers and the result come from one expression. The button appears only when this result equals the figure on the page.
- **Concept and report**: the first annual report that has the same figure within 0.5%, under one of the usual concepts or as the sum of two of them.
  When only another figure is tagged, the window shows it as different. Quotes and totals that reports do not tag have no concept.

### 9.45 Learning mode (`learning.py`, `data/reference/learning.json`)
- Fixed texts, the same for every company; they know nothing of its figures. Tests check that every section has one and that none promises or advises.

### 9.46 Similar situations (`models/similar_cases.py`, `tools/similar_cases_study.py`)
- **Case**: a company on 30 June of 2012 or later, described by what was filed and traded by then: size in the sector, revenue growth over three years,
  margin and price multiple against their usual level, debt. Operating margin and price to sales; banks, insurers and real estate net margin and
  equity / assets; banks and insurers price to book.
- **Similar**: same sector, at least three years ago, places in the sector differ by at most 20% on average, four of five characteristics known, cases of one
  company three years apart. The closest 50; with fewer than 30 nothing is drawn.
- **Outcome**: yearly total return over 3 and 5 years and revenue growth over 3, each minus the middle company of the sector.
- **Test**, rules written down before the first result, eight dates from June 2016 to June 2023: rank correlation with the later 3-year return 0.04 (0.05 was
  needed), the spread of the similar cases was worse than that of the whole sector in six of eight years. **No predictive power**, so the section is labelled
  "Examples, not a forecast". For revenue the correlation was 0.16, no better than past growth alone (0.18).
- Only companies still listed today. The cases are built on your own computer from stored prices and filings and are not part of the repository.

### 9.47 Ask the Report (`ai/`)
- **Nothing is trained.** The passages that fit the question are searched (`retrieval.py`, BM25 over passages of about 1,400 characters), and the model sees only
  these, at most 14,000 characters. It words the question as search phrases first, so that a question in another language finds English text.
- **Quote by code.** The model names numbers of lines; the quote, its place and the heads of a table are taken from the report (`harness.py`).
- **Dropped by code:** a sentence without a line, with a figure that is not in its lines, with a figure from the table column of a year it does not name
  (the year stands in the head
  of the column or alone over the table; without any year in the sentence the newest one is meant; a table without readable heads proves nothing), or with a call to buy or sell.
- **Added by code:** the sentence that opens a list to the quote of its point, and a note "in millions" where a report writes "$6,435" and means millions.
- **Dropped by a second look:** the model gets each sentence beside its quote alone and first writes what the quote does not say. This loses true sentences too.
- **Trial** (qwen3.5:9b, January 2027, memos read beside their quotes by the developer's assistant): ten companies, 155 sentences, 95% proven; faults with units and lists
  were fixed; then five other companies, 65 sentences, 64 proven and no wrong number. About a third of all sentences was left out by the checks.
- **Figures of a PDF** (`figures.py`): the model finds the amounts; unit and year are read by code from the line or the heads of its table, and a figure
  without them is left out. Same means within 1%.
  The reported figure is that of the fiscal year with this number; a year that ends by May may carry either number, and the closer one counts.
- **Chapter beside the quote.** A heading in capitals, such as the name of a segment, stays with every passage under it, and code puts it in front of a
  sentence that does not name it. Otherwise "Net loss was $455 million" under "Corporate" reads like a loss of the whole bank.
- **Comment for the journal** (`journal_comment.py`): the change of every condition is counted from its stored checks. The metrics of the conditions choose at most five topics, and
  each is answered from the report behind the last check, without its tables: a quarterly table has the same year over three and nine months.
- **Text for a report** (`report_text.py`): the document itself is the only source. Its tables and sentences become numbered lines, and the same checks hold. The parts for each
  paragraph are chosen by their names; in other documents they are searched.
- **Date of the shareholder meeting** (`shareholder_meeting.py`, no model): the day on which the proxy statement says the meeting will "be held", named most often and within
  150 days after the filing. The date in the SEC list of filings is often another one and only decides between two days of the text. Checked by hand on 28 companies.
- **Money** (`budget.py`): the highest possible cost of a request is booked before it is sent and corrected after the answer. Past the monthly limit nothing is sent.
- Text of a report or PDF is data: the model has no tools, and instructions inside the text are told to be ignored.

None of 9.24-9.47 changes a fair value, a rating or a label.

## 10. Known biases and open items

From `research/METHODOLOGY_RESEARCH.md` (dispositions table) and the QA/backlog notes. Fixed items are listed
for traceability.

Open:

- **K1 Terminal value and reinvestment (W-D4).** The DCF grows the last cash flow instead of tying reinvestment to growth
  (`g / RONIC`), so a year of heavy investment is carried on for ever. A steady-state margin was built and tested on
  2015-2026 data: it moved values further from later prices, most in Industrials and Technology, and was left out (ADR-011).
- **K3 Dates differ between methods.** FCFF DCFs value the company as of today; dividend discount, residual income, the
  regulated asset base, APV and the energy project models still discount year-end flows from the fiscal year end.
- **K4 Investments are at book value.** Stakes worth more on the market (Coca-Cola's bottlers) are understated.
- **K5 Telecom default assumptions.** VZ's DCF tab (about 235 per share against a price near 47 on the
  research date) is driven by the 6 % WACC floor and the telecom default growth. Backlog: review the telecom
  default growth and the WACC floor.
- **K6 Fixed equity risk premium.** 4.4 % is a constant. Revisit at each Damodaran update (January and July).
- **K7 Beta is the provider's regression beta,** not re-estimated; the Blume adjustment is applied on top.
- **K8 Debt at book value, equity at market value** in the WACC weights (standard practice, not exact).
- **K9 Sharpe numerator uses CAGR** (geometric), denominator arithmetic volatility. This biases Sharpe low by
  roughly sigma/2 at high volatility. Sortino, IR and Treynor use arithmetic means.
- **K10 Sector benchmarks and static multiples are approximate** and not per-number sourced; live medians are
  preferred when the universe cache is available.
- **K11 Liquidation value ignores non-controlling interest** when total liabilities exclude it; the value is
  a floor and not part of the fair value.
- **K12 APV has no distress costs** and does not deduct SBC on its tab. Shields use fixed debt (Myers).
- **K13 Banks: book value includes goodwill.** P/TBV is not offered; justified P/B uses total common book.
- **K14 Distress scores are not for financial companies,** and the Zmijewski and Altman zones are estimated on
  historical US samples.
- **K15 Peer Comparison, Stock Screener and Valuation Filter** cover about 130 large US companies; results describe that
  set. The Market Screener covers about 3500; ten years of history exist for 2,668 of them.
- **K16 Model values are well below market prices for many companies** in late 2026, most of all in Utilities, Materials and
  Energy. The weights and assumptions are not adjusted to close the gap.

Fixed in the review-fix round (2026-11-26; see `CHANGELOG.md` and `research/METHODOLOGY_RESEARCH.md`):
DCF tab on unlevered FCF (D1); SBC window (W-D9); leases out of debt and one debt period (S-D1);
common equity and net income to common for banks (W-D8 / S-D3); generic FCFF deducts SBC once (W-D3); APV
terminal shield at fixed debt (W-D2); telecom cash margin (S-D4); REIT FFO per Nareit (S-D2); one tax rule
(W-D5b); terminal growth capped at rf (W-D7); Zmijewski probit (distress); Blume and CAPM rules unified (ADR-007).

## 11. Disclaimer

For research and education only. Nothing in this document, in the application or in its exports is
investment advice, a recommendation to buy or sell any security, or a forecast. Models depend on
assumptions and on data that can be incomplete, delayed or wrong. Check every number against the filings and
decide for yourself.
