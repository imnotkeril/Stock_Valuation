"""
The language model behind the section: an open one on this computer (Ollama), or Claude with the user's key.

Both answer the same call: instructions, a text and a JSON schema in, parsed JSON and the token counts out. The model gets no
tools, so a text inside a report cannot make it do anything.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Protocol, Tuple

import requests

from StockAnalysisSystem.src import config

logger = logging.getLogger(__name__)

#: Only this computer: a report sent to Ollama never leaves it
OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_TIMEOUT = 600
CONTEXT = 16384  # tokens of the local model for question, passages and answer
KEY_ENV = "ANTHROPIC_API_KEY"
CLAUDE = "claude-opus-5-6"
#: USD per million tokens, input and output (price list of December 2026); an unknown model counts as the dearest
PRICES = {CLAUDE: (4.0, 20.0), "claude-opus-5": (5.0, 25.0), "claude-opus-4-8": (5.0, 25.0)}
DEAREST = (5.0, 25.0)


class ModelError(RuntimeError):
    """The model gave no usable answer; the text is for the user. ``billed``: the request may have cost money."""

    def __init__(self, message: str, billed: bool = False):
        super().__init__(message)
        self.billed = billed


@dataclass(frozen=True)
class Reply:
    data: Dict[str, Any]
    tokens_in: int
    tokens_out: int
    cost: float = 0.0


class Provider(Protocol):
    name: str
    local: bool

    def ask(self, system: str, text: str, schema: Mapping[str, Any], max_tokens: int) -> Reply: ...

    def highest_cost(self, characters: int, max_tokens: int) -> float: ...


# ---------------------------------------------------------------------------
# A model on this computer
# ---------------------------------------------------------------------------
def local_models() -> List[str]:
    """Names of the chat models that Ollama has on this computer, smallest first; empty when it is not running."""
    try:
        found = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2).json()["models"]
        return [m["name"] for m in sorted(found, key=lambda m: m["size"]) if "completion" in m.get("capabilities", ["completion"])
                and "embed" not in m["name"] and not m.get("remote_host")]
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return []


class Local:
    """A model served by Ollama on this computer: free, and nothing leaves it."""

    local = True

    def __init__(self, model: str):
        self.name = model

    def highest_cost(self, characters: int, max_tokens: int) -> float:
        return 0.0

    def ask(self, system: str, text: str, schema: Mapping[str, Any], max_tokens: int) -> Reply:
        body = {"model": self.name, "stream": False, "think": False, "format": schema,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
                "options": {"temperature": 0, "seed": 1, "num_ctx": CONTEXT, "num_predict": max_tokens}, "truncate": False}
        try:
            response = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=OLLAMA_TIMEOUT)
            answer = response.json()
        except requests.Timeout as exc:
            raise ModelError("The model on this computer needed more than ten minutes. Try a smaller one.") from exc
        except (requests.RequestException, ValueError) as exc:
            raise ModelError("Ollama does not answer. Start it and try again.") from exc
        if not response.ok:
            logger.warning("Ollama refused: %s", answer.get("error"))
            raise ModelError(f"Ollama could not run {self.name}.")
        if answer.get("done_reason") != "stop":
            raise ModelError("The answer of the model was cut off.")
        return Reply(_json(answer.get("message", {}).get("content", "")), answer.get("prompt_eval_count", 0), answer.get("eval_count", 0))


def _json(text: str) -> Dict[str, Any]:
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise ModelError("The answer of the model could not be read.", billed=True) from exc
    if not isinstance(data, dict):
        raise ModelError("The answer of the model could not be read.", billed=True)
    return data


# ---------------------------------------------------------------------------
# Claude
# ---------------------------------------------------------------------------
def claude_state() -> Tuple[bool, str]:
    """Whether Claude can be used, and otherwise what is missing."""
    if config.OFFLINE_MODE:
        return False, "Offline mode is on (`STOCK_ANALYSIS_OFFLINE`), and Claude needs the internet."
    if not os.environ.get(KEY_ENV, "").strip():
        return False, f"Add `{KEY_ENV}=` with your own key to `.env` and restart the application."
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False, "Install the package `anthropic` and restart the application."
    return True, ""


def price(model: str, tokens_in: int, tokens_out: int) -> float:
    """USD for the tokens of one model."""
    per_in, per_out = PRICES.get(model, DEAREST)
    return (tokens_in * per_in + tokens_out * per_out) / 1e6


class Claude:
    """Claude through the official package. The text goes to Anthropic, so the caller asks for consent first."""

    name = CLAUDE
    local = False

    def highest_cost(self, characters: int, max_tokens: int) -> float:
        """Upper end: at most one token for 2.5 characters of a report, the full answer, the dearest model that may step in."""
        return (characters / 2.5 * DEAREST[0] + max_tokens * DEAREST[1]) / 1e6

    def ask(self, system: str, text: str, schema: Mapping[str, Any], max_tokens: int) -> Reply:
        import anthropic

        try:
            with anthropic.Anthropic().beta.messages.stream(
                    model=self.name, max_tokens=max_tokens, system=system, messages=[{"role": "user", "content": text}],
                    output_config={"effort": "medium", "format": {"type": "json_schema", "schema": dict(schema)}},
                    # A harmless report of a drug maker can be declined by mistake: another Claude model then answers
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default") as stream:
                message = stream.get_final_message()
        except anthropic.AuthenticationError as exc:
            raise ModelError(f"Anthropic does not accept the key. Check `{KEY_ENV}` in `.env`.") from exc
        except anthropic.RateLimitError as exc:
            raise ModelError("Anthropic accepts no more requests for now. Try again later.") from exc
        except anthropic.APIConnectionError as exc:
            raise ModelError("Anthropic could not be reached.", billed=True) from exc
        except anthropic.APIStatusError as exc:
            logger.warning("Anthropic refused: status %s", exc.status_code)
            started = exc.status_code < 400 or exc.status_code >= 500  # an error inside a stream that already ran
            raise ModelError("Anthropic did not answer. The credit of the account may be used up.", billed=started) from exc
        usage = message.usage
        cost = price(message.model, usage.input_tokens, usage.output_tokens)
        if message.stop_reason != "end_turn":
            logger.info("Claude stopped: %s", message.stop_reason)
            raise ModelError("Claude gave no complete answer.", billed=True)
        content = next((b.text for b in reversed(message.content) if b.type == "text"), "")
        return Reply(_json(content), usage.input_tokens, usage.output_tokens, cost)
