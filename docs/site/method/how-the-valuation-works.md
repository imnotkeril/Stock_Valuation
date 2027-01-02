# How the valuation works

This page explains the fair value without formulas. Every formula, default and limit is in the [full methodology](full-methodology.md).

## From reports to one value

1. **Read the accounts.** Statements and prices come from Yahoo Finance; history and filings come from SEC.
2. **Choose the model.** Ten models cover the sectors of the US market, because a bank, a mine and a software company do not earn in the same way.
3. **Run the methods of this model.** Each gives a value per share.
4. **Weigh them.** The fair value is the weighted average of the methods that could run. A method without its data is left out and named, and the others share its weight.
5. **Judge the result.** The app compares the value with the price and says how reliable the value is.

## The methods

| Method | The idea | Used for |
|---|---|---|
| **Cash flow (DCF)** | A business is worth the cash it will bring, and cash in ten years is worth less than cash today | Most companies |
| **Multiples** | Similar companies cost so many times their earnings, so this one may too | Most companies |
| **Return above cost (residual income)** | Equity is worth more than in the books when it earns more than investors demand | Banks and insurers |
| **Dividends** | A share is worth the dividends it will pay | Steady payers, utilities, banks |
| **Assets** | What the property, reserves or plants are worth | Real estate, energy, mines |
| **Sum of the parts** | Each business is valued on its own | Companies with different businesses |

## What goes into a cash flow value

- **The cash flow** is what the business earns before interest, after tax and investments. Pay in shares counts as a cost.
- **Growth** begins with the rate the model expects and slows down year by year to a low lasting rate. That last rate is never above the yield of government bonds.
- **The discount rate** is what investors demand for the risk. It is built from the 10-year Treasury yield, a premium for shares of 4.4%, the beta of the company and the cost of its debt. Every part of the app uses the same rate for a company, held between 6% and 20%.

## Price against the model

The label tells where the price stands, from "Far below model value" to "Far above model value". The limits are 10% and 25%, see [Valuation](../company/valuation.md#summary). It describes the price. It does not tell you what to do.

## Confidence

High, Medium or Low. Each of these takes points away:

- the methods are more than 30% apart, or more than 60%, which counts double;
- only one method could be used, or too few of them;
- more than 80% of a cash flow value lies after the forecast;
- there are fewer than three annual statements;
- the value is more than 100% away from the price, which counts double.

## How good were such values?

We repeated the valuation on 24 dates from 2015 to 2026 with the reports known on each day. Half of the values were more than 55% away from the price a year later. "The price stays where it is" missed by 21%. So a fair value is a guide for years and a way to ask questions, not a forecast for the next twelve months. Companies that disappeared are missing from the test, so the true miss is probably larger.

## What never changes the fair value

Ratings, red flags, broker targets, known investors, scenarios, adjustments, AI texts, the economy and forecasts of the share price. They stand next to the value so that you can weigh them yourself.

## Known weak points

- The premium for shares is a fixed number.
- A year with unusually large investments is carried into the future.
- Stakes in other companies count at book value.
- Yahoo Finance sorts some lines of a report in its own way.

The complete list is in section 10 of the [full methodology](full-methodology.md#10-known-biases-and-open-items).
