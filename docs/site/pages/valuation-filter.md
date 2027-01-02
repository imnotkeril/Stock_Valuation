# Valuation Filter

Companies sorted by the distance between their price and the value of our model.

![Companies priced below their model value](../img/valuation-filter.jpg)
*Price, value, distance, and the method behind it.*

## Run it

1. Choose the approach in the sidebar:
    - **Sector model** values each company as under [Valuation](../company/valuation.md).
    - **Relative** uses the multiples of the sector.
    - **Combined** takes 60% of the first and 40% of the second.
2. Choose sector, subsector and market value.
3. Set the limits. **Margin of Safety** is how far the price must be below the value, 25% at the start. The other sliders move the discount rate and the growth of every model. For **Relative** and **Combined** you set how far each multiple must lie below that of the sector.
4. Click **Run Valuation Analysis**. It values up to about 130 companies and takes a while the first time.

## Read the result

- **Summary Table** lists the companies with the method that gave the value and the range of the methods.
- **Detailed Analysis** shows one company with its figures, notes and price history.
- **Sector Breakdown** and **Fair Value Distribution** show where the companies found come from.
- A distance of more than 100% usually means bad inputs. Such companies are hidden, and the page names them. **Include implausible results** brings them back.
- **Download Results as CSV** saves the table.

> [!NOTE]
> **What is good.** Use the top of the list as a list of questions: why does the market pay less than the model expects?
>
> **Where it misleads.** Errors of the model or of the data make large distances too, so they can stand first on this list.
