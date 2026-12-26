"""Per-ticker work on a small thread pool with a shared rate limit (review R11 / U11)."""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, List, Optional, Sequence

logger = logging.getLogger(__name__)

#: Worker threads for per-ticker downloads; Yahoo tolerates a handful of parallel requests.
DEFAULT_WORKERS = 6
#: Shared rate limit: at least this many seconds between two task starts across all workers.
MIN_START_INTERVAL = 0.05


class RateLimiter:
    """Thread-safe spacing of task starts (``wait()`` blocks until the next slot)."""

    def __init__(self, min_interval: float = MIN_START_INTERVAL):
        self.min_interval = max(float(min_interval), 0.0)
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.min_interval
        if start > now:
            time.sleep(start - now)


def _attach_streamlit_context() -> Callable[[], None]:
    """Thread initializer that lets worker threads use ``st.cache_data`` without context warnings."""
    try:
        from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
        ctx = get_script_run_ctx()
    except Exception:  # noqa: BLE001 - streamlit internals moved: workers still run, only without the context
        return lambda: None
    if ctx is None:
        return lambda: None
    return lambda: add_script_run_ctx(threading.current_thread(), ctx)


def parallel_map(func: Callable[[Any], Any], items: Sequence[Any], workers: int = DEFAULT_WORKERS,
                 progress_callback: Optional[Callable[[int, int, str], None]] = None,
                 label: Callable[[Any], str] = str, limiter: Optional[RateLimiter] = None) -> List[Any]:
    """
    ``[func(item) for item in items]`` on a thread pool, results in input order.

    An exception in ``func`` gives ``None`` for that item (logged), never aborts the batch.
    ``progress_callback(done, total, label(item))`` runs in the calling thread, so it may touch Streamlit.
    """
    items = list(items)
    total = len(items)
    limiter = limiter or RateLimiter()

    def run(item):
        limiter.wait()
        return func(item)

    results: List[Any] = [None] * total
    if workers <= 1 or total <= 1:
        for i, item in enumerate(items):
            try:
                results[i] = run(item)
            except Exception:
                logger.exception("Task failed for %s", label(item))
            if progress_callback:
                progress_callback(i + 1, total, label(item))
        return results
    with ThreadPoolExecutor(max_workers=min(workers, total), initializer=_attach_streamlit_context()) as pool:
        futures = {pool.submit(run, item): i for i, item in enumerate(items)}
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                i = futures[future]
                try:
                    results[i] = future.result()
                except Exception:
                    logger.exception("Task failed for %s", label(items[i]))
                if progress_callback:
                    progress_callback(done, total, label(items[i]))
        except BaseException:
            # Streamlit rerun / stop (raised from the progress bar) or Ctrl+C: drop queued downloads
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return results
