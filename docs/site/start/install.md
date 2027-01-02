# Install and run

## What you need

- Windows, macOS or Linux.
- Python 3.11, 3.12 or 3.13.
- An internet connection for fresh data. Without it the app shows what it has stored.

## With uv (recommended)

[uv](https://docs.astral.sh/uv/) installs exactly the versions the project was tested with.

```bash
git clone https://github.com/imnotkeril/Stock_Valuation.git
cd Stock_Valuation
uv sync
uv run python StockAnalysisSystem/run.py
```

Open <http://localhost:8501>.

## With pip

### Windows

```powershell
git clone https://github.com/imnotkeril/Stock_Valuation.git
cd Stock_Valuation
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r StockAnalysisSystem/requirements.txt
python StockAnalysisSystem/run.py
```

### macOS and Linux

```bash
git clone https://github.com/imnotkeril/Stock_Valuation.git
cd Stock_Valuation
python3 -m venv .venv
source .venv/bin/activate
pip install -r StockAnalysisSystem/requirements.txt
python StockAnalysisSystem/run.py
```

## With Docker

```bash
docker build -f StockAnalysisSystem/Dockerfile -t stock-analysis .
docker run -p 127.0.0.1:8501:8501 --env-file .env stock-analysis
```

Copy `.env.example` to `.env` first, because the second command reads it. The address `127.0.0.1` keeps the app on your own computer: it has no password.
What you save inside the container, such as the journal, is lost with the container.

## Another port

If 8501 is taken, the app uses the next free port and prints its address in the window. To choose one yourself, add it:

```bash
python StockAnalysisSystem/run.py --server.port 8600
```

## Stop, start again, update

- **Stop:** press `Ctrl+C` in the window where the app runs.
- **Start again:** run the last command once more. Your journal, watchlist and templates are still there.
- **Update:** `git pull`, then `uv sync` (or the `pip install` line) and start the app.

## Check that it runs

<http://localhost:8501/_stcore/health> answers `ok`. If something else happens, see [Troubleshooting](../reference/troubleshooting.md).

Next: [your first company](first-company.md).
