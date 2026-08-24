"""Embedding providers for ActiQ RAG.

The default ``LocalHashEmbedding`` is deterministic and dependency-free:
hashed bag-of-words with sublinear term frequency and L2 normalisation. A
provider-backed embedding implementation can be added later behind the same
protocol without touching ingestion or retrieval logic.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

EMBED_DIM = 256

TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was",
    "what", "when", "where", "which", "who", "will", "with",
}


def tokenize(text: str) -> list[str]:
    tokens = TOKEN.findall(text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


class EmbeddingProvider(Protocol):
    name: str

    def embed(self, text: str) -> list[float]: ...


class LocalHashEmbedding:
    """Deterministic hashed embedding; identical input yields identical output."""

    name = "local_hash"

    def _bucket(self, token: str) -> int:
        digest = hashlib.md5(token.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "little") % EMBED_DIM

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * EMBED_DIM
        counts: dict[int, int] = {}
        for token in tokenize(text):
            idx = self._bucket(token)
            counts[idx] = counts.get(idx, 0) + 1
        norm = 0.0
        for idx, count in counts.items():
            weight = 1.0 + math.log(count)  # sublinear TF
            vector[idx] = weight
            norm += weight * weight
        if norm > 0:
            norm = math.sqrt(norm)
            vector = [v / norm for v in vector]
        return vector


def cosine_similarity(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))
