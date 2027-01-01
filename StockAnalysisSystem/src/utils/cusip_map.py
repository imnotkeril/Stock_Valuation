"""
CUSIP -> US ticker through OpenFIGI (free, no key), and matching of issuer names for the lines it does not know.

Only the CUSIP is sent. Answers are kept for good in ``CACHE_DIR/cusip_map.json``, unknown ones for 30 days. Without a key
the service takes 25 requests a minute with ten CUSIPs each, so callers ask only for lines whose name could be the company.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import requests

from StockAnalysisSystem.src import config
from StockAnalysisSystem.src.utils.parallel import RateLimiter

logger = logging.getLogger(__name__)

URL = "https://api.openfigi.com/v3/mapping"
BATCH = 10
TIMEOUT_SECONDS = 20
UNKNOWN_TTL_SECONDS = 30 * 24 * 3600
_LIMITER = RateLimiter(2.5)
_LOCK = threading.Lock()

#: Words of company names that say nothing about which company it is
FILLER = {"the", "and", "of", "inc", "incorporated", "corp", "corporation", "co", "cos", "company", "companies", "plc", "ltd",
          "limited", "nv", "sa", "ag", "se", "lp", "llc", "group", "grp", "holdings", "holding", "hldgs", "hldg", "hld", "new",
          "del", "de", "class", "cl", "com", "trust", "tr"}


def ticker_form(ticker: str) -> str:
    """One spelling for share classes: ``BRK/B`` and ``BRK.B`` are ``BRK-B``."""
    return re.sub(r"[/. ]", "-", str(ticker or "").strip().upper())


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------
def _path() -> Path:
    return Path(config.CACHE_DIR) / "cusip_map.json"


def _load() -> Dict[str, List]:
    try:
        data = json.loads(_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _request(cusips: Sequence[str]) -> List[Dict]:
    """One request for up to ten CUSIPs (network only; patched in tests). CUSIPs that begin with a letter are CINS."""
    _LIMITER.wait()
    jobs = [{"idType": "ID_CINS" if c[:1].isalpha() else "ID_CUSIP", "idValue": c, "exchCode": "US"} for c in cusips]
    response = requests.post(URL, json=jobs, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.json()


def cached(cusips: Iterable[str]) -> Dict[str, Optional[str]]:
    """What is known without a request; unknown ones come back as None until it is time to ask again."""
    with _LOCK:
        known, now = _load(), time.time()
    return {c: known[c][0] for c in cusips if c in known and (known[c][0] is not None or now - known[c][1] <= UNKNOWN_TTL_SECONDS)}


def tickers(cusips: Iterable[str]) -> Dict[str, Optional[str]]:
    """CUSIP -> ticker; None where the service knows none. CUSIPs that could not be asked are left out."""
    wanted = sorted({c for c in cusips if c})
    with _LOCK:
        known, now = _load(), time.time()
        missing = [c for c in wanted if c not in known or (known[c][0] is None and now - known[c][1] > UNKNOWN_TTL_SECONDS)]
        if missing and not config.OFFLINE_MODE:
            for start in range(0, len(missing), BATCH):
                part = missing[start:start + BATCH]
                try:
                    answers = _request(part)
                except Exception as exc:  # noqa: BLE001 - network, rate limit
                    logger.info("OpenFIGI unavailable: %s", exc)
                    break
                for cusip, answer in zip(part, answers):
                    found = (answer.get("data") or [{}])[0].get("ticker") if isinstance(answer, dict) else None
                    known[cusip] = [ticker_form(found) if found else None, now]
            try:
                _path().parent.mkdir(parents=True, exist_ok=True)
                _path().write_text(json.dumps(known), encoding="utf-8")
            except OSError:
                logger.warning("Could not write the CUSIP cache")
    return {c: known[c][0] for c in wanted if c in known}


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------
def name_words(name: str) -> List[str]:
    """Telling words of a company name in lower case."""
    text = re.sub(r"['’`]", "", str(name or "").lower())
    words = re.findall(r"[a-z0-9]+", text)
    return [w for w in words if w not in FILLER] or words


def _same_word(a: str, b: str) -> bool:
    """Equal, or one is an abbreviation of the other (``amer`` / ``america``, ``exxon`` / ``exxonmobil``)."""
    return a == b or (min(len(a), len(b)) >= 3 and (a.startswith(b) or b.startswith(a)))


def could_be(line: str, names: Sequence[str]) -> bool:
    """Loose: worth asking the service. Word order differs between sources (``LILLY ELI & CO``)."""
    words = name_words(line)[:2]
    return any(_same_word(a, b) for name in names for a in words for b in name_words(name)[:2])


def same_name(line: str, names: Sequence[str]) -> bool:
    """Strict: the same telling words, abbreviated or in another order, or the same letters without spaces."""
    words = name_words(line)
    for name in names:
        other = name_words(name)
        if "".join(words) == "".join(other):
            return True
        if len(words) == len(other) and all(any(_same_word(a, b) for b in other) for a in words) \
                and all(any(_same_word(a, b) for a in words) for b in other):
            return True
    return False
