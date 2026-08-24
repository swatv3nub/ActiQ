"""Local JSON-persisted vector store (spec §8).

A deliberately simple cosine-similarity index: the whole corpus is small
(company policies), so linear scan is fast and keeps deployment trivial.
The index is persisted under ``VECTOR_STORE_PATH`` so ingestion is
repeatable and restarts do not require re-embedding.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

from actiq.rag.embeddings import EmbeddingProvider, LocalHashEmbedding, cosine_similarity

logger = logging.getLogger(__name__)


@dataclass
class VectorRecord:
    id: str
    content: str
    source: str
    source_type: str
    updated_at: str
    metadata: dict
    vector: list[float]


@dataclass
class SearchHit:
    id: str
    content: str
    source: str
    source_type: str
    updated_at: str
    metadata: dict
    score: float


@dataclass
class LocalVectorStore:
    path: Path | None = None
    embedding: EmbeddingProvider = field(default_factory=LocalHashEmbedding)
    records: list[VectorRecord] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # --- persistence --------------------------------------------------------

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(r) for r in self.records]
        self.path.write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
        logger.info("vector store saved records=%s path=%s", len(self.records), self.path)

    @classmethod
    def load(cls, path: Path, embedding: EmbeddingProvider | None = None) -> "LocalVectorStore":
        store = cls(path=path, embedding=embedding or LocalHashEmbedding())
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            store.records = [VectorRecord(**item) for item in payload]
            logger.info("vector store loaded records=%s", len(store.records))
        return store

    # --- operations ---------------------------------------------------------

    def add(
        self,
        *,
        doc_id: str,
        content: str,
        source: str,
        source_type: str,
        updated_at: str,
        metadata: dict | None = None,
    ) -> None:
        with self._lock:
            self.records = [r for r in self.records if not r.id.startswith(doc_id)]
            self.records.append(
                VectorRecord(
                    id=doc_id,
                    content=content,
                    source=source,
                    source_type=source_type,
                    updated_at=updated_at,
                    metadata=metadata or {},
                    vector=self.embedding.embed(content),
                )
            )

    def clear(self) -> None:
        with self._lock:
            self.records.clear()

    def __len__(self) -> int:
        return len(self.records)

    def search(self, query: str, k: int = 4) -> list[SearchHit]:
        query_vector = self.embedding.embed(query)
        with self._lock:
            scored = [
                (
                    cosine_similarity(query_vector, record.vector),
                    record,
                )
                for record in self.records
            ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            SearchHit(
                id=record.id,
                content=record.content,
                source=record.source,
                source_type=record.source_type,
                updated_at=record.updated_at,
                metadata=dict(record.metadata),
                score=round(score, 4),
            )
            for score, record in scored[:k]
            if score > 0.01
        ]
