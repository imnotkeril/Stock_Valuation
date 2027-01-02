# Valuation

What one share may be worth, by which methods, and what the market price asks you to believe. How the methods work is explained in [How the valuation works](../method/how-the-valuation-works.md).

## Summary

Our estimate of what one share is worth, as a weighted average of several methods, next to the price.

![Fair value of Apple](../img/03-aapl-fair-value.jpg)
*Each method, its weight and its distance to the price.*

**Price against the model** says where the price stands:

| Fair value against the price | Label |
|---|---|
| more than 25% above | Far below model value |
| 10% to 25% above | Below model value |
| 10% below to 10% above | Close to model value |
| 10% to 25% below | Above model value |
| more than 25% below | Far above model value |

**Confidence** is High, Medium or Low. It falls when the methods disagree, when most of a cash flow value lies after the forecast, when few methods could be used, when there are fewer than three annual statements, or when the gap to the price is implausible. The reasons are listed. With Low confidence "Far" is dropped from the label.

**Methods roughly agree, differ or argue:** this note compares the highest and the lowest method. **Past accuracy** tells how far such values usually were from the price a year later in this sector.

Banks are valued from their return on equity instead of cash flows:

![Fair value of JPMorgan](../img/09-jpm-fair-value.jpg)
*The bank model: residual income, price to book, P/E and dividends.*

> [!NOTE]
> **What is good.** Similar values of the methods and High confidence leave fewer reasons for doubt, though agreement helped only in some sectors.
>
> **Where it misleads.** The value rests on assumptions about many years; in the past it was often far from the price a year later.

## Models

Six tabs show the methods one by one.

### DCF

The value of all cash the company may earn in the future, counted back to today, because later money is worth less.

![Cash flow model of Apple](../img/05-aapl-dcf.jpg)
*Move a slider and the value follows.*

- **Sliders:** discount rate (WACC), growth, terminal growth, years of the forecast.
- **Fade growth to terminal growth:** growth slows down step by step instead of stopping at once.
- **Deduct stock-based compensation:** pay in shares is a real cost. Switch it off only to compare with other sources.
- **Download as Excel with formulas:** blue cells are inputs; Excel recalculates the value and the sensitivity grid.
- This tab is a cross-check. Your sliders do not change the fair value of the Summary.

> [!NOTE]
> **What is good.** Move the sliders: a value that stays above the price under weaker assumptions is sturdier than one that needs every one of them.
>
> **Where it misleads.** Most of the value lies in the years after the forecast, so a small change of growth or discount rate moves it a lot.

### APV

The same future cash valued as if there were no debt, with the tax saved by interest added separately.

> [!NOTE]
> **What is good.** A small tax part means that the value comes from the business and not from borrowing.
>
> **Where it misleads.** It counts the benefit of debt more easily than its danger, and it does not suit banks and insurers.

### Relative

The price the company would have if the market paid the sector's usual multiple for its profit, sales or equity.

- The multiples are live medians of the sector when at least five companies are stored, otherwise long-run medians. The page names the source.
- The column **Used** shows which multiples count. Price to book is left out where book value says little; banks are not valued on EV/EBITDA or sales.

> [!NOTE]
> **What is good.** Several multiples with a similar answer say more than one.
>
> **Where it misleads.** When the whole sector is expensive this method calls an expensive share fair, and better companies rightly cost more.

### Asset-Based

What would be left for the owners if everything were sold and all debts were paid.

**Liquidation value** estimates a sale of everything, in an orderly way or in a hurry. You can edit what share of each asset would come back. It is not part of the fair value and is not computed for banks and insurers.

> [!NOTE]
> **What is good.** A price close to this value is rare and limits how much of it depends on future profit.
>
> **Where it misleads.** Book values are not prices of a sale, and for companies that live on ideas or brands this value is far too low.

### Sector Model

The methods people use for this kind of company, for example returns on equity for banks or FFO for real estate.

![Sector model of Apple](../img/aapl-sector-model.jpg)
*The methods of the sector with assumptions you can change.*

Switch the overrides on to change assumptions. **Sum of the parts** needs the share of the second segment from the annual report; with share 0 the method is not run.

> [!NOTE]
> **What is good.** Check whether its main assumption fits what the company reached in its own past years.
>
> **Where it misleads.** Special methods have special assumptions; one wrong share or multiple changes the whole sum.

### Precedents

What buyers paid for whole companies of this kind; you enter the deals yourself.

- Add deals to the table and click **Save deals**, or import a CSV with the same columns.
- **Load an illustrative sample** adds five made-up deals to show the layout. They are marked and not saved until you save them.
- Precedents are a cross-check and not part of the fair value.

> [!NOTE]
> **What is good.** Recent deals of the same size and business are the only ones worth a comparison.
>
> **Where it misleads.** Buyers pay extra for control and sometimes too much, so this value is usually above the price of a single share.

## Expectations

The question turned round: how fast would the company have to grow for today's price to be right?

![What the price of Apple expects](../img/04-aapl-expectations.jpg)
*The growth the price needs, next to our model, the past and the analysts.*

- One assumption is changed until the model gives exactly the market price: growth for most companies, return on equity for banks and insurers, growth of the assets for regulated utilities, price per dollar of FFO for real estate.
- "2% of companies" means: so many US companies with revenue of the same size grew at least that fast over the same number of years.
- **How long growth must last** keeps a growth rate for more years until the value reaches the price.
- "The model does not reach the price" means that no value in the allowed range explains the price.

> [!NOTE]
> **What is good.** A need below the company's own past and below what many companies reached leaves room for disappointment.
>
> **Where it misleads.** The answer depends on the other assumptions of the model, and a low need can have a good reason.

## Scenarios

Three stories with their values: weaker years, our base case and better years of the company's own past.

![Scenarios of Apple](../img/aapl-scenarios.jpg)
*Bear and bull start from the weaker and the better quarter of the company's own years.*

Change any figure; the value follows. **Back to the starting numbers** undoes your changes. **Save to the journal and the report** keeps the scenarios on this computer and puts them into reports.

> [!NOTE]
> **What is good.** Ask what would remain in the bear case before you look at the bull case.
>
> **Where it misleads.** These are not limits: reality can be worse than the bear case, and no case has a probability.

## Adjustments

A place to take away what the accounts only hint at, such as pensions, lawsuits or clean-up costs.

- **Fill in claims from SEC EDGAR** lists pension deficits, site clean-up, legal claims and disputed taxes from the last annual report.
- Change amounts and chances, delete rows, or add claims and assets of your own.
- **Control premium** shows an offer above the market price and the highest premium the adjusted value covers.

> [!NOTE]
> **What is good.** It is reassuring when the value changes little even with careful amounts.
>
> **Where it misleads.** The amounts and chances are your guesses; fair value, label and reports do not use them.

## History

Today's multiples against the last ten years, and our value next to the price year by year.

![Multiples of Apple against its own past](../img/aapl-history.jpg)
*Today's multiple on the scale of the last 5 and 10 years.*

- **Multiples against the own past:** choose the multiple and 5 or 10 years; each week is counted with the figures known in that week.
- **Price against the value by year**, by the button **Count the years since 2015:** price and value at each year end, by today's method from reports filed before that day.
- **What this application showed:** price, value, range and label are stored once a day when you open the company. Days you did not open it stay empty. A dotted line marks the day our method changed.
- **Delete history** removes one company or all of them, for good.

> [!NOTE]
> **What is good.** A multiple low for this company is interesting when the business has not become worse.
>
> **Where it misleads.** The past values use today's method, so they know a little of what came later, and an old average is no law.

## Similar Situations

Companies of the same sector that once had a similar size, growth, margin, price and debt, and how their next years went.

![Similar cases to Apple and what became of them](../img/aapl-similar.jpg)
*Every dot is a past case; the line marks the middle one.*

These are examples and not a forecast: our own test on eight past years found that they do not tell how the share will do. With fewer than 30 close cases nothing is drawn.

The cases are not part of the download. Two commands build them on your computer, see [Commands](../reference/settings.md#commands).

> [!NOTE]
> **What is good.** Use the cases as material for questions: look up one that went well and one that did not, and ask what made the difference.
>
> **Where it misleads.** Our test on past years found that such cases do not tell the later return, and failed companies are missing among them.
