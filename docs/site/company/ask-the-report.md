# Ask the Report

A language model looks for the answer to your question in the annual reports and shows the lines it found.

![An answer with its quotes](../img/aapl-ask.jpg)
*Under every sentence stands the quote and its place in the report.*

Open it under **Reports and News, Ask the Report**. It is optional: the rest of the app works without a model.

## Choose a model

| | On your computer | Claude |
|---|---|---|
| Cost | Free | Paid per use; the highest cost stands beside the button |
| What leaves your computer | Nothing | The question and the passages found, sent to Anthropic in the USA after your consent |
| Set up | [Ollama and a model](../start/keys.md#a-language-model-on-your-own-computer) | `pip install anthropic` and `ANTHROPIC_API_KEY` |
| Time for an answer | About half a minute on a graphics card with 8 GB | Depends on the service |

For Claude a monthly limit (5 USD unless you change it) stops further requests.

## Three things to do

Click **Load from SEC EDGAR** first, so that the app finds the reports. It needs `SEC_EDGAR_USER_AGENT`, see [Optional keys](../start/keys.md).

1. **Ask a question**, in any language, to up to ten reports: several years of one company, or the latest reports of several companies.
2. **Write a memo** on the latest report: business, dependence, results, money, disputes, and risks that are new since last year.
3. **Check my PDF** puts the yearly revenue, operating income, net income, EPS and free cash flow of a PDF of yours beside what the company reported. Needs `pip install pypdf`.

## How it keeps the model honest

- Code searches the passages that fit your question. The model sees only these.
- The model names lines; **code takes the quote from the report**, so a quote cannot be made up.
- A sentence is left out when its figure is not in the quote, when the figure belongs to another year, or when a second look finds that the quote does not prove it. The section says how many were left out.
- The last ten answers of a company are kept on your computer. **Use in the journal** puts an answer into a new idea.

> [!NOTE]
> **What is good.** Read the quote under each sentence, because the quote is the report and the sentence is not.
>
> **Where it misleads.** An empty answer means that nothing was found and not that the report says nothing about it.

The same model and the same checks write the [comment in the journal](journal.md#ai-comment-on-the-last-report) and the [conclusions of a report](../pages/reports.md#write-the-conclusions-with-ai). How well it did in our trial is in the [methodology](../method/full-methodology.md).
