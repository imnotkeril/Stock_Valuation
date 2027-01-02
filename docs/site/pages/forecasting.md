# Forecasting

Lines drawn from past figures into the future, three cases that you can change, and figures of the economy.

![Forecast of the revenue of Apple](../img/forecasting.jpg)
*Several models and their average, with the range of uncertainty.*

Type a ticker at the top, then choose a tab. Nothing on this page enters a fair value, a rating or a report.

## Financial Metrics

Choose metrics such as revenue, net income or margins, annual or quarterly statements, how many periods to forecast, and the models. Click **Run metric forecast**. With too few reported periods the table says so instead of giving a figure.

## Scenarios

Change revenue growth, net margin, exit P/E and probability of the bear, base and bull case. The price each case implies follows at once. For scenarios built on the valuation model and the company's own past, use [Valuation, Scenarios](../company/valuation.md#scenarios).

## Economic Indicators

Inflation, unemployment, interest rates, GDP, retail sales, industrial production, house prices and consumer sentiment from FRED, without a key. Click **Load data and forecast**. **Joint VAR forecast** lets two or more indicators influence each other.

## Experimental: price models

These models continue the line of past prices: ARIMA, exponential smoothing, a linear trend, a random walk, machine learning and a neural network; Prophet needs its own package. They know nothing about the company.

After **Run price forecast** the page tells in large letters whether the models were closer to the real price than the plain assumption "the price does not change". The test uses up to six past periods the models did not see.

Metrics, scenarios and price forecasts can be downloaded as CSV.

> [!NOTE]
> **What is good.** A forecast helps when it shows how much the result changes with the assumption.
>
> **Where it misleads.** Price models know nothing about the company; compare them with the plain assumption that the price does not change.
