"""Agent orchestration tests using MockLLMProvider (spec §6, §10, §19)."""

from datetime import date

import pytest

from actiq.agent.graph import Orchestrator
from actiq.app_context import build_app_context
from actiq.config import Settings
from actiq.db.repository import Repository, build_engine
from actiq.db.seed import Seeder
from actiq.providers.mock import MockLLMProvider
from actiq.rag.ingest import RAGIngestor


@pytest.fixture()
def context(tmp_path):
    def _build(llm=None):
        settings = Settings(
            llm_provider="gemini",
            gemini_api_key="unused-in-tests",
            database_url=f"sqlite:///{tmp_path / 'agent.db'}",
            vector_store_path=str(tmp_path / "vectorstore"),
        )
        ctx = build_app_context(
            settings,
            llm_provider=llm,
            ensure_seed=False,
        )
        Seeder(ctx.repo).ensure_seeded(today=date(2026, 8, 24))
        # Ingest knowledge so the RAG tool is usable.
        ingestor = RAGIngestor(store=ctx.retriever.store, repo=ctx.repo)
        ingestor.ingest()
        return ctx

    return _build


def test_commute_query_uses_commute_tool(context):
    llm = MockLLMProvider(structured_reply={"answer": "Leave at 08:10."})
    orch = Orchestrator(context(llm=llm))
    state = orch.handle(
        user_id="emp_001",
        query="When should I leave home to reach the office by 9?",
        plan_date=date(2026, 8, 24),
    )
    assert state.intent.value == "COMMUTE"
    assert "CommutePlannerTool" in state.tools_used
    assert state.facts["CommutePlannerTool"]["recommended_departure"] == "08:10"
    assert any(s.name == "Commute Routes Dataset" for s in state.sources)
    assert state.verification.name == "PARTIALLY_VERIFIED"
    assert state.answer == "Leave at 08:10."
    # The LLM received the facts as data.
    assert "<facts>" in llm.calls[-1][1].content


def test_desk_query_uses_desk_data(context):
    llm = MockLLMProvider(structured_reply={"answer": "You have desk D-101 booked."})
    orch = Orchestrator(context(llm=llm))
    state = orch.handle(user_id="emp_001", query="Do I have a desk booked today?")
    assert state.intent.value == "DESK"
    assert "DeskAvailabilityTool" in state.tools_used
    assert state.facts["DeskAvailabilityTool"]["has_booking_today"] is True
    assert any(s.name == "Desk Database" for s in state.sources)
    assert state.verification.value == "VERIFIED"
    assert state.answer.startswith("You have desk")


def test_meeting_query_uses_calendar_data(context):
    llm = MockLLMProvider(structured_reply={"answer": "Two meetings."})
    orch = Orchestrator(context(llm=llm))
    state = orch.handle(
        user_id="emp_001",
        query="What meetings do I have today?",
        plan_date=date(2026, 8, 24),
    )
    assert state.intent.value == "MEETING"
    assert "MeetingLookupTool" in state.tools_used
    assert state.facts["MeetingLookupTool"]["meeting_count"] == 2
    assert any(s.type == "calendar" for s in state.sources)


def test_team_query_uses_employee_data(context):
    llm = MockLLMProvider(structured_reply={"answer": "Alex and Priya are in."})
    orch = Orchestrator(context(llm=llm))
    state = orch.handle(
        user_id="emp_001",
        query="Who from my team is in the office today?",
        plan_date=date(2026, 8, 24),
    )
    assert state.intent.value == "TEAM"
    assert "TeamStatusTool" in state.tools_used
    names = [m["name"] for m in state.facts["TeamStatusTool"]["in_office"]]
    assert set(names) >= {"Alex Sharma", "Priya Nair"}
    assert any(s.name == "Employee Directory" for s in state.sources)


def test_knowledge_query_uses_rag(context):
    llm = MockLLMProvider(structured_reply={"answer": "Up to 14 days ahead."})
    orch = Orchestrator(context(llm=llm))
    state = orch.handle(
        user_id="emp_001",
        query="What is the policy for booking desks in advance and quiet zones?",
        plan_date=date(2026, 8, 24),
    )
    assert "KnowledgeSearchTool" in state.tools_used
    assert any(s.type == "rag" for s in state.sources)


def test_mixed_query_uses_multiple_tools(context):
    llm = MockLLMProvider(structured_reply={"answer": "Combined plan ready."})
    orch = Orchestrator(context(llm=llm))
    state = orch.handle(
        user_id="emp_001",
        query=(
            "I need to reach the office by 9, have a meeting at 10, "
            "and want a desk near my team."
        ),
        plan_date=date(2026, 8, 24),
    )
    assert state.intent.value == "MIXED"
    used = set(state.tools_used)
    assert {"CommutePlannerTool", "MeetingLookupTool", "DeskAvailabilityTool"} <= used
    assert len(state.sources) >= 3
    assert state.answer == "Combined plan ready."


def test_llm_failure_falls_back_to_template(context):
    failing = MockLLMProvider(fail_times=99)
    orch = Orchestrator(context(llm=failing))
    state = orch.handle(
        user_id="emp_001",
        query="When should I leave to reach the office by 9 AM?",
        plan_date=date(2026, 8, 24),
    )
    assert state.error is None
    assert "Leave around 08:10" in state.answer
    assert "08:10" in state.answer


def test_unknown_user_handled_gracefully(context):
    llm = MockLLMProvider()
    orch = Orchestrator(context(llm=llm))
    state = orch.handle(user_id="ghost", query="When should I leave for the office?")
    assert state.error is None
    assert state.confidence <= 0.45


def test_general_query_without_index_gives_note(tmp_path):
    settings = Settings(
        llm_provider="gemini",
        gemini_api_key="x",
        database_url=f"sqlite:///{tmp_path / 'g.db'}",
        vector_store_path=str(tmp_path / "vs"),
    )
    ctx = build_app_context(settings, llm_provider=MockLLMProvider(), ensure_seed=False)
    Seeder(ctx.repo).ensure_seeded(today=date(2026, 8, 24))
    orch = Orchestrator(ctx)
    state = orch.handle(user_id="emp_001", query="hello there")
    assert state.intent.value == "GENERAL"
    assert "commute" in state.facts["_general_note"].lower()
    assert state.tool_calls == []


def test_session_store_records_digests(tmp_path):
    settings = Settings(
        llm_provider="gemini",
        gemini_api_key="x",
        database_url=f"sqlite:///{tmp_path / 's.db'}",
        vector_store_path=str(tmp_path / "vs"),
    )
    ctx = build_app_context(settings, llm_provider=MockLLMProvider(), ensure_seed=False)
    Seeder(ctx.repo).ensure_seeded(today=date(2026, 8, 24))

    orch = Orchestrator(ctx)
    orch.handle(
        user_id="emp_001",
        query="What meetings do I have today?",
        session_id="sess-1",
        plan_date=date(2026, 8, 24),
    )
    session = ctx.sessions.get_or_create("sess-1", "emp_001")
    assert session.last_tool_results == ["MeetingLookupTool"]
    assert len(session.messages) == 2

    # Another user cannot read someone else's session.
    other = ctx.sessions.get_or_create("sess-1", "emp_002")
    assert other.messages == []
