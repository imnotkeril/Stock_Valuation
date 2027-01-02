# Market Screener

About 3,500 US companies ranked against each other; 90 means better than 90 of 100 companies in that block.

![List of companies with their ratings](../img/screener.jpg)
*Companies by rating, with the marks of the seven blocks.*

## First use

1. Set `SEC_EDGAR_USER_AGENT`, see [Optional keys](../start/keys.md). Without it companies are listed without a rating.
2. Click **Download the universe**. It takes around 6 minutes; later updates take 2 to 3. An update that was interrupted goes on where it stopped.
3. For styles, conditions over years and serious flags click **Load ten years of history** under **Styles** once. It takes 10 to 15 minutes.

The list holds US-listed companies with a market value of $300 million or more.

## The rating

Every metric is ranked against companies of the same sector. The ranks form seven blocks, and the blocks form a rating from 0 to 100.

| Block | Asks |
|---|---|
| **Quality** | How much does the business earn on its money? |
| **Value** | How cheap is it against earnings, cash and assets? |
| **Growth** | How fast do revenue and profit grow? |
| **Safety** | How much debt, how steady? |
| **Shareholder yield** | What goes to the owners as dividends and buybacks? |
| **Earnings quality** | Does the profit arrive as cash? |
| **Momentum** | How did the share do lately? |

The rating compares companies with each other. It does not say whether the price is right; that is the task of [Valuation](../company/valuation.md). **How the ratings work** on the page shows the weights. Companies with data for less than 70% of it have no rating.

## Companies

- **Preset** fills in all settings. Four are built in: Quality at a fair price, Steady dividends, Growing and profitable, and Low debt, low volatility. **Save preset** keeps your own.
- **List:** S&P 500, Top 1000, Next 2000, Top 3000 or All. Top means by market value.
- **Rank by** the overall rating or a profile: Long-term quality, Value, Income, Defensive, Short-term.
- **Minimum score**, **Sectors** and **Metric filters** narrow the list. A chosen metric also becomes a column.
- **Export CSV** and **Export JSON** save the list.

## Map

![Market map coloured by rating](../img/10-market-map.jpg)
*The area is the market value. Dark means no data.*

**Colour** switches between the rating, P/E against the sector, the change in 3 months, and the price against our value. Click a sector to open it.

## Styles

![Companies that pass the checks of the value style](../img/screener-styles.jpg)
*Every check with its figure.*

Choose value, quality, growth, dividends or turnaround, and how many checks a company has to pass. The limits are rules of thumb and were not tested on history.

## By history

![Companies whose revenue grew five years in a row](../img/screener-history.jpg)
*Conditions over several years.*

Choose one or more of ten conditions, such as "Revenue grew" or "Return on capital above", and for how many years in a row they must hold. Companies with a missing year are left out and listed below with the years that are missing.

## Sectors

A table of the middle values of every sector, and a map of any two metrics for sectors or companies.

## Similar companies

Groups of companies with similar size, margin, growth, valuation, debt, swings and dividend inside one sector, and the ten closest to the company you choose. Similar figures do not mean the same business.

## What changed

The differences between two update dates. It needs at least two updates.

## Did it work

![Return of the best and the worst fifth of the rating by year](../img/screener-did-it-work.jpg)
*The next year of the best and the worst fifth of the rating.*

Read this before you trust the rating. In our test of the 1,000 largest companies the best fifth was ahead of the worst in 5 of 12 years, so a high rating did not mean a higher return in the next year. Companies that disappeared are missing from the test.

## Value the S&P 500

This run stores today's price and our value for every member of the index, in 3 to 4 minutes. The map and the tables use these values. **Stop** keeps what is finished, and the next start goes on with the rest. When Yahoo Finance refuses, the run stops by itself.

> [!NOTE]
> **What is good.** High marks in several blocks are rarer and say more than one very high mark.
>
> **Where it misleads.** The rank compares companies and not prices with values; open the tab Did it work to see in which years the rating failed.
