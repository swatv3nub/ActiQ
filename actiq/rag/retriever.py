"""RAG retrieval (spec §8).

The retriever returns content plus structural source metadata and relevance
scores. Retrieved text is never treated as automatically authoritative:
source_type/verification travel with every hit, and content passes through
the injection guard before reaching the agent.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from actiq.rag.embeddings import EmbeddingProvider, LocalHashEmbedding
from actiq.rag.guard import GuardResult, guard
from actiq.rag.vector_store import LocalVectorStore

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    id: str
    raw_content: str
    guarded_content: str
    source: str
    source_type: str
    updated_at: str
    score: float
    injection_risk: bool = False
    metadata: dict = field(default_factory=dict)

    @property
    def verification(self) -> str:
        if self.source_type == "mock_database":
            return "VERIFIED"
        if self.injection_risk:
            return "UNKNOWN"
        return "PARTIALLY_VERIFIED"


@dataclass
class RetrievalResult:
    status: str  # ok | no_index | none
    chunks: list[RetrievedChunk] = field(default_factory=list)
    detail: str | None = None


class Retriever:
    def __init__(
        self,
        store: LocalVectorStore,
        embedding: EmbeddingProvider | None = None,
    ) -> None:
        self.store = store
        self.embedding = embedding or LocalHashEmbedding()

    @classmethod
    def from_path(
        cls,
        vector_store_path: str | Path,
        embedding: EmbeddingProvider | None = None,
    ) -> "Retriever":
        path = Path(vector_store_path) / "index.json"
        store = LocalVectorStore.load(path, embedding=embedding)
        return cls(store=store, embedding=embedding)

    @property
    def is_ready(self) -> bool:
        return len(self.store) > 0

    def search(self, query: str, k: int = 4) -> RetrievalResult:
        if not self.is_ready:
            return RetrievalResult(
                status="no_index",
                detail="Knowledge index has not been ingested yet.",
            )
        hits = self.store.search(query, k=k)
        chunks: list[RetrievedChunk] = []
        for hit in hits:
            guarded: GuardResult = guard(hit.content)
            chunk = RetrievedChunk(
                id=hit.id,
                raw_content=hit.content,
                guarded_content=guarded.content,
                source=hit.source,
                source_type=hit.source_type,
                updated_at=hit.updated_at,
                score=hit.score,
                injection_risk=guarded.injection_risk,
                metadata={**hit.metadata, "matched_patterns": guarded.matched_patterns},
            )
            chunks.append(chunk)
            if guarded.injection_risk:
                logger.warning(
                    "rag injection risk detected source=%s patterns=%s",
                    hit.source,
                    guarded.matched_patterns,
                )
        return RetrievalResult(
            status="ok" if chunks else "none",
            chunks=chunks,
            detail=None if chunks else "No relevant knowledge found.",
        )
