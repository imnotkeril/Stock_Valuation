# Troubleshooting

## The app does not start

| You see | Do this |
|---|---|
| `python` is not recognised | Install Python 3.11 or newer from python.org, then open a new window |
| `No module named streamlit` | The packages are missing or the environment is not active. Run `uv sync`, or activate `.venv` and repeat the `pip install` line of [Install](../start/install.md) |
| `Port 8501 is not available` | The app may already run: open <http://localhost:8501>. Otherwise it takes the next free port; open the address printed in the window, or [choose a port](../start/install.md#another-port) |
| PowerShell refuses to run `Activate.ps1` | Skip the activation and call Python directly: `.venv\Scripts\python.exe StockAnalysisSystem\run.py` |
| Docker says that `.env` is missing | Copy `.env.example` to `.env`; empty values are fine |

## A part is empty

| You see | Why, and what to do |
|---|---|
| "No data" | The provider has no figure. It is never counted as zero. Foreign and young companies have more gaps |
| A hint to add `SEC_EDGAR_USER_AGENT` | This part reads from SEC. See [Optional keys](../start/keys.md) |
| No rating | Market Screener was never updated, the company is not in its list, or it has data for less than 70% of the metrics |
| No model in Ask the Report | Start Ollama and get a model, see [A language model on your own computer](../start/keys.md#a-language-model-on-your-own-computer) |
| Similar Situations is empty | Its cases are built on your computer, see [Commands](settings.md#commands) |
| News is empty | It needs a key of Finnhub or Alpha Vantage |
| A known investor has no report for the quarter | Reports come up to 45 days after the quarter ends |

## Figures look wrong

1. Click **How** next to the figure. You see the inputs, their period and the line of the report.
2. Compare it with the linked filing. Yahoo Finance sorts some lines in its own way.
3. Open **Data & settings** in the sidebar and click **Clear cached data**, then open the company again.
4. A value more than 100% away from the price usually means an input that does not fit. Read the reasons next to the confidence.

## A provider refuses

Yahoo Finance and SEC limit how much one computer may ask. Wait some minutes and try again. Long runs keep what is finished and go on from there. Meanwhile the app shows the data it has stored.

## A page shows an error

The rest of the app goes on. Open **Technical details** below the message, copy the text and [open an issue](https://github.com/imnotkeril/Stock_Valuation/issues). Leave out keys and your `.env`.
