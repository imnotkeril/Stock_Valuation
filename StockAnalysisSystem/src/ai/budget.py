"""Consent before the first upload, what a run may cost, and the limit for a month (SPEC AC76.2)."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from datetime import date
from typing import Any, Callable, Dict, Iterator, Mapping

from StockAnalysisSystem.src.ai.providers import ModelError, Provider, Reply
from StockAnalysisSystem.src.utils import user_store
from StockAnalysisSystem.src.utils.financial_data import to_float

FILE = "ai"
#: Another name whenever more kinds of text are sent than the person agreed to, so that the application asks again
CONSENT = "consent_2"
DEFAULT_LIMIT = 5.0  # USD a month
_LOCK = threading.Lock()


class NotAllowed(ModelError):
    """No consent, or the limit would be passed; nothing was sent."""


def consent_given() -> bool:
    return bool(user_store.load(FILE).get(CONSENT))


def set_consent(given: bool) -> None:
    _store(**{CONSENT: date.today().isoformat() if given else None})


def limit() -> float:
    value = to_float(user_store.load(FILE).get("limit"))
    return value if value is not None and value >= 0 else DEFAULT_LIMIT


def set_limit(value: float) -> None:
    _store(limit=max(0.0, float(value)))


def spent(month: str = "") -> float:
    """USD of this month, requests without a known price counted at their highest cost."""
    return to_float((user_store.load(FILE).get("spent") or {}).get(month or _month())) or 0.0


def _month() -> str:
    return date.today().isoformat()[:7]


def _store(**changes: Any) -> None:
    with _LOCK:
        user_store.save(FILE, {**user_store.load(FILE), **changes})


def _add(amount: float, month: str) -> None:
    with _LOCK:
        data: Dict[str, Any] = user_store.load(FILE)
        months = dict(data.get("spent") or {})
        months[month] = max(0.0, round((to_float(months.get(month)) or 0.0) + amount, 6))
        user_store.save(FILE, {**data, "spent": months})


def ask(provider: Provider, system: str, text: str, schema: Mapping[str, Any], max_tokens: int) -> Reply:
    """``provider.ask`` behind the consent and the limit. The highest cost is booked first and corrected afterwards."""
    if provider.local:
        return provider.ask(system, text, schema, max_tokens)
    if not consent_given():
        raise NotAllowed("The text is not sent without your consent.")
    with _booked(provider.highest_cost(len(system) + len(text) + len(str(schema)), max_tokens)) as settle:
        reply = provider.ask(system, text, schema, max_tokens)
        settle(reply.cost)
    return reply


@contextmanager
def _booked(highest: float) -> Iterator[Callable[[float], None]]:
    month = _month()
    if spent(month) + highest > limit():
        raise NotAllowed(f"The next request could pass your limit of {limit():.2f} USD a month.")
    _add(highest, month)
    try:
        yield lambda cost: _add(cost - highest, month)
    except ModelError as exc:
        if not exc.billed:
            _add(-highest, month)
        raise
