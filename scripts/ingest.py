"""Seed the ActiQ database and rebuild the RAG vector index.

Usage:
    python scripts/ingest.py            # seed DB + rebuild knowledge index
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from actiq.app_context import build_app_context  # noqa: E402
from actiq.config import get_settings  # noqa: E402
from actiq.rag.ingest import RAGIngestor  # noqa: E402


def main() -> int:
    settings = get_settings()
    context = build_app_context(settings)
    chunks = RAGIngestor(store=context.retriever.store, repo=context.repo).ingest()
    print(f"Ingestion complete: {chunks} chunks indexed.")
    print(f"Vector store: {settings.vector_store_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
