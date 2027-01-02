"""Passages of a report that belong to a question: BM25 over words, several wordings of one question merged by rank."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Sequence

from StockAnalysisSystem.src.ai.documents import Passage

K1, B = 1.2, 0.75  # usual BM25 constants
DEPTH = 40  # passages of each wording that take part
RANK_CONSTANT = 60  # usual constant of reciprocal rank fusion
_STOP = frozenset(["a", "an", "and", "are", "as", "at", "be", "been", "by", "do", "does", "for", "from", "had", "has", "have", "how", "in", "is", "it", "its", "of", "on", "or", "our", "that", "the", "their", "them", "there", "they", "this", "to", "was", "we", "were", "what", "when", "which", "who", "why", "will", "with", "you", "your", "company", "report", "any", "much", "many"])


def words(text: str) -> List[str]:
    """Lower-case words without the most common ones, cut to a rough stem."""
    return [_stem(w) for w in re.findall(r"[a-z][a-z0-9&'-]*|\d[\d,.]*\d|\d", text.lower()) if w not in _STOP]


def _stem(word: str) -> str:
    for ending in ("ments", "ment", "ings", "ing", "ies", "ers", "er", "ed", "es", "s", "y", "e"):
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            return word[: -len(ending)]
    return word


def rank(passages: Sequence[Passage], query: str) -> List[int]:
    """Numbers of the passages that share words with the query, best first."""
    texts = [Counter(words(f"{p.place} {p.text}")) for p in passages]
    sizes = [sum(t.values()) for t in texts]
    mean = sum(sizes) / len(sizes) if sizes else 0
    scores: Dict[int, float] = {}
    for word in set(words(query)):
        holders = [i for i, t in enumerate(texts) if word in t]
        weight = math.log(1 + (len(texts) - len(holders) + 0.5) / (len(holders) + 0.5))
        for i in holders:
            count = texts[i][word]
            scores[i] = scores.get(i, 0) + weight * count * (K1 + 1) / (count + K1 * (1 - B + B * sizes[i] / mean))
    return sorted(scores, key=lambda i: (-scores[i], i))


def find(passages: Sequence[Passage], queries: Sequence[str], characters: int) -> List[int]:
    """Numbers of the best passages over all wordings that fit into so many characters, in the order of the report."""
    merged: Dict[int, float] = {}
    for query in queries:
        for place, i in enumerate(rank(passages, query)[:DEPTH]):
            merged[i] = merged.get(i, 0) + 1 / (RANK_CONSTANT + place)
    chosen, used = [], 0
    for i in sorted(merged, key=lambda i: (-merged[i], i)):
        if used + len(passages[i].text) <= characters:
            chosen.append(i)
            used += len(passages[i].text)
    return sorted(chosen)
