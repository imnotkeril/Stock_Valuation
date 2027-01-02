# FAQ

**Is it free?**
Yes. The code is open under the MIT license, and the main parts work without a key. Some providers and Claude cost money if you choose them.

**Is there a version on the web?**
No. The app runs on your own computer.

**Does anything leave my computer?**
The app asks the data providers for the companies you look at. Your journal, notes and documents stay with you. With Claude your question and the passages found go to Anthropic, after you agreed to it; a model on your own computer sends nothing.

**Which companies does it cover?**
Any company that Yahoo Finance knows can be opened. The models are made for US companies. Market Screener ranks about 3,500 of them; Peer Comparison, Stock Screener and Valuation Filter offer about 130 large ones.

**Why is the fair value so far from the price?**
The price can hold hopes the model does not share, or the model can be wrong. Open [Expectations](../company/valuation.md#expectations) to see what the price needs, and read the confidence.

**Does a high rating mean that the share will rise?**
No. In our test on the past the best-rated companies did not earn more than the worst-rated ones. See [Did it work](../pages/market-screener.md#did-it-work).

**Why does the DCF tab show another value than the Summary?**
The Summary weighs several methods of the sector. The DCF tab is one general method with your sliders, meant as a cross-check.

**Why does a site or a broker show another value?**
Growth, discount rate and the treatment of pay in shares differ. Broker targets look one year ahead. [Where we differ and why](../company/opinions.md#overall-picture) splits the gap.

**How often is the data renewed?**
Prices when you open a company, as of the date below its name. Downloads are stored and used again for a time; **Clear cached data** forces new ones. Market Screener is renewed only when you ask.

**Can it hold my portfolio or trade?**
No. It knows neither quantities nor accounts.

**Can I use the models in my own code?**
Yes, see "Using the models from Python" in the [README](https://github.com/imnotkeril/Stock_Valuation#using-the-models-from-python).

**Where do I report a mistake?**
In the [issues of the repository](https://github.com/imnotkeril/Stock_Valuation/issues). For a security problem follow the [security page](https://github.com/imnotkeril/Stock_Valuation/blob/master/.github/SECURITY.md).
