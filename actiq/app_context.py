"""Application context: wires configuration, DB, services, RAG and LLM.

Built once at startup and injected into routes/orchestrator, keeping every
component testable with fakes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from actiq.agent.sessions import SessionStore
from actiq.config import Settings, get_settings
from actiq.db.repository import Repository, build_engine
from actiq.db.seed import Seeder
from actiq.providers.calendar import CalendarProvider, build_calendar_provider
from actiq.providers.factory import build_primary_and_fallback
from actiq.providers.llm import LLMProvider
from actiq.rag.retriever import Retriever
from actiq.services.commute import CommuteService
from actiq.services.desks import DeskService
from actiq.services.employees import EmployeeService
from actiq.services.meetings import MeetingService

logger = logging.getLogger(__name__)


@dataclass
class AppContext:
    settings: Settings
    repo: Repository
    seeder: Seeder
    employees: EmployeeService
    desks: DeskService
    meetings: MeetingService
    commute: CommuteService
    retriever: Retriever
    llm_provider: LLMProvider | None
    llm_fallback: LLMProvider | None
    sessions: SessionStore


def build_app_context(
    settings: Settings | None = None,
    *,
    llm_provider: LLMProvider | None = None,
    ensure_seed: bool = True,
) -> AppContext:
    """Create a fully wired application context.

    ``llm_provider`` overrides configuration for tests/offline use.
    """
    settings = settings or get_settings()
    repo = Repository(build_engine(settings.database_url))
    repo.create_all()
    seeder = Seeder(repo)
    if ensure_seed:
        from datetime import date as date_cls

        seeder.ensure_seeded(date_cls.today())

    employee_service = EmployeeService(repo)
    desk_service = DeskService(repo)
    calendar: CalendarProvider = build_calendar_provider(repo)
    meeting_service = MeetingService(calendar)

    # Maps adapter selection happens inside CommuteService via env key.
    commute_service = CommuteService(employee_service)

    try:
        retriever = Retriever.from_path(settings.vector_store_path)
    except Exception as exc:  # noqa: BLE001 - broken index must not kill startup
        logger.warning("vector store unavailable (%s); starting without RAG", type(exc).__name__)
        from actiq.rag.vector_store import LocalVectorStore
        from pathlib import Path

        retriever = Retriever(store=LocalVectorStore(path=Path(settings.vector_store_path) / "index.json"))

    if llm_provider is not None:
        primary, fallback = llm_provider, None
    else:
        primary, fallback = build_primary_and_fallback(settings)

    return AppContext(
        settings=settings,
        repo=repo,
        seeder=seeder,
        employees=employee_service,
        desks=desk_service,
        meetings=meeting_service,
        commute=commute_service,
        retriever=retriever,
        llm_provider=primary,
        llm_fallback=fallback,
        sessions=SessionStore(ttl_minutes=settings.session_ttl_minutes),
    )
