"""RAG ingestion (spec §8).

Loads knowledge documents from ``data/knowledge/`` plus the structured mock
datasets, normalises them into documents with metadata, chunks long text,
embeds each chunk and persists a vector index. Ingestion is repeatable:
rebuilding replaces the previous index.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path

from actiq.db.repository import Repository
from actiq.rag.embeddings import EmbeddingProvider, LocalHashEmbedding
from actiq.rag.vector_store import LocalVectorStore

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
KNOWLEDGE_DIR = DATA_DIR / "knowledge"

MAX_CHUNK_CHARS = 900


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def chunk_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Paragraph-based chunking; headings stay attached to their section."""
    lines = text.splitlines()
    chunks: list[str] = []
    current: list[str] = []
    size = 0

    def flush() -> None:
        nonlocal current, size
        joined = "\n".join(current).strip()
        if joined:
            chunks.append(joined)
        current, size = [], 0

    for line in lines:
        if size + len(line) + 1 > max_chars and current:
            flush()
        current.append(line)
        size += len(line) + 1
        if line.startswith("#") and size > 0 and len(current) > 1:
            # A heading starts a new logical block once something precedes it;
            # keep it simple: never split mid-paragraph on headings here.
            pass
    flush()
    return chunks


def load_knowledge_files(knowledge_dir: Path | None = None) -> list[dict]:
    knowledge_dir = knowledge_dir or KNOWLEDGE_DIR
    documents: list[dict] = []
    if not knowledge_dir.exists():
        logger.warning("knowledge dir missing: %s", knowledge_dir)
        return documents
    for path in sorted(knowledge_dir.glob("*.md")):
        content = path.read_text(encoding="utf-8")
        stat = path.stat()
        updated = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
        documents.append(
            {
                "content": content,
                "source": path.name,
                "source_type": "company_document",
                "updated_at": updated.isoformat(timespec="seconds"),
                "metadata": {"title": path.stem.replace("_", " ").title()},
            }
        )
    return documents


def structured_dataset_documents(repo: Repository) -> list[dict]:
    """Expose key mock-database rows as retrievable documents."""
    documents: list[dict] = []

    employees = repo.list_employees()
    by_team: dict[str, list] = {}
    for employee in employees:
        days = ", ".join(employee.attendance_days or [])
        by_team.setdefault(employee.team, []).append(
            f"{employee.name} ({employee.role}) — office {employee.office_location}, "
            f"in-office days: {days}."
        )
    for team, members in sorted(by_team.items()):
        documents.append(
            {
                "content": (
                    f"Team {team} roster: " + " ".join(members)
                ),
                "source": "employee_directory.json",
                "source_type": "mock_database",
                "updated_at": utc_now_iso(),
                "metadata": {"team": team},
            }
        )

    desks_by_office: dict[str, list] = {}
    for desk in repo.list_desks():
        desks_by_office.setdefault(desk.office_location, []).append(
            f"{desk.id} floor {desk.floor} zone '{desk.zone}' "
            f"features: {', '.join(desk.features or []) or 'none'}."
        )
    for office, desks in sorted(desks_by_office.items()):
        documents.append(
            {
                "content": f"Desks at {office}: " + " ".join(desks),
                "source": "desks.json",
                "source_type": "mock_database",
                "updated_at": utc_now_iso(),
                "metadata": {"office": office},
            }
        )
    return documents


class RAGIngestor:
    def __init__(
        self,
        store: LocalVectorStore,
        embedding: EmbeddingProvider | None = None,
        knowledge_dir: Path | None = None,
        repo: Repository | None = None,
    ) -> None:
        self.store = store
        self.embedding = embedding or LocalHashEmbedding()
        self.knowledge_dir = knowledge_dir or KNOWLEDGE_DIR
        self.repo = repo

    def build_documents(self) -> list[dict]:
        documents = load_knowledge_files(self.knowledge_dir)
        if self.repo is not None:
            documents.extend(structured_dataset_documents(self.repo))
        return documents

    def ingest(self) -> int:
        """Rebuild the vector index from all sources. Returns chunk count."""
        documents = self.build_documents()
        self.store.clear()
        total_chunks = 0
        today = date.today().isoformat()
        for document in documents:
            sections = [
                section
                for section in self._split_markdown_sections(document["content"])
                if section.strip()
            ]
            for idx, section in enumerate(sections):
                for sub_idx, chunk in enumerate(chunk_text(section)):
                    doc_id = (
                        f"{document['source']}::s{idx}::c{sub_idx}::{today}"
                    )
                    metadata = dict(document.get("metadata", {}))
                    metadata.update(
                        {
                            "verification": "verified"
                            if document["source_type"] != "company_document"
                            else "unverified_policy",
                            "ingested_on": today,
                        }
                    )
                    self.store.add(
                        doc_id=doc_id,
                        content=chunk,
                        source=document["source"],
                        source_type=document["source_type"],
                        updated_at=document["updated_at"],
                        metadata=metadata,
                    )
                    total_chunks += 1
        self.store.save()
        logger.info(
            "rag ingestion complete docs=%s chunks=%s", len(documents), total_chunks
        )
        return total_chunks

    @staticmethod
    def _split_markdown_sections(content: str) -> list[str]:
        """Split markdown into heading-delimited sections (heading kept)."""
        lines = content.splitlines()
        sections: list[list[str]] = []
        for line in lines:
            if line.startswith("#") and sections:
                sections.append([line])
            elif line.startswith("#"):
                sections.append([line])
            else:
                if not sections:
                    sections.append([])
                sections[-1].append(line)
        return ["\n".join(section) for section in sections]
