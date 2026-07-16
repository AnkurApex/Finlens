"""
Simple in-memory semantic cache for Phase 5.

This is intentionally process-local and conservative. It records exact query
normalizations and near-duplicate hits using cosine similarity over embeddings.
Production cache persistence can be added later without changing callers.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

from retrieval.embeddings import SentenceTransformerEmbedder


@dataclass
class CacheEntry:
    question: str
    vector: list[float]
    response: dict[str, Any]
    created_at: float


class SemanticCache:
    def __init__(self, threshold: float = 0.97, ttl_seconds: int = 3600) -> None:
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self._entries: list[CacheEntry] = []
        self._embedder = SentenceTransformerEmbedder()
        self.hits = 0
        self.misses = 0

    def get(self, question: str) -> dict[str, Any] | None:
        now = time.time()
        vector = self._embedder.embed(question)
        self._entries = [e for e in self._entries if now - e.created_at <= self.ttl_seconds]
        for entry in self._entries:
            if _cosine(vector, entry.vector) >= self.threshold:
                self.hits += 1
                return entry.response
        self.misses += 1
        return None

    def put(self, question: str, response: dict[str, Any]) -> None:
        self._entries.append(
            CacheEntry(
                question=question,
                vector=self._embedder.embed(question),
                response=response,
                created_at=time.time(),
            )
        )

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


def _cosine(a: list[float], b: list[float]) -> float:
    denom = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    if denom == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / denom
