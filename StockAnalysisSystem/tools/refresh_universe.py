"""
Build or update the universe snapshot used by the Market Screener.

    python StockAnalysisSystem/tools/refresh_universe.py

Safe to interrupt: the next run continues with what is missing.
"""

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from StockAnalysisSystem.src.universe.build import RefreshError, refresh_universe


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    started = time.time()

    def progress(stage: str, done: int, total: int) -> None:
        if done == total or done % 25 == 0 or total <= 25:
            print(f"[{time.time() - started:6.0f}s] {stage}: {done}/{total}", flush=True)

    try:
        summary = refresh_universe(progress=progress)
    except RefreshError as exc:
        print(f"Refresh failed: {exc}")
        return 1
    for key, value in summary.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
