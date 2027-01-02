# Build from the repository root:
#   docker build -f StockAnalysisSystem/Dockerfile -t stock-analysis .
#   docker run -p 127.0.0.1:8501:8501 --env-file .env stock-analysis
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

WORKDIR /app

# Exact versions from uv.lock (no dev tools)
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache

COPY .streamlit .streamlit
COPY StockAnalysisSystem StockAnalysisSystem

RUN useradd --create-home --uid 1000 app \
    && mkdir -p StockAnalysisSystem/src/data/cache StockAnalysisSystem/src/data/sector_data \
    && chown -R app:app /app
USER app

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)" || exit 1

CMD ["streamlit", "run", "StockAnalysisSystem/src/main.py", "--server.address=0.0.0.0", "--server.port=8501"]
