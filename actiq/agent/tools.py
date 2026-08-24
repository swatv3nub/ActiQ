"""Agent tools (spec §9).

Each tool wraps exactly one deterministic service and returns a *facts*
dictionary plus structural source metadata. Tools never call an LLM and
never invent values: every number/flag in ``facts`` comes from the service
result, so the composer cannot fabricate database or API state.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import date, datetime, time as dt_time
from typing import Any

from actiq.agent.intents import ExtractedParams
from actiq.agent.state import AgentState, SourceInfo, ToolCallRecord, Verification
from actiq.rag.retriever import Retriever
from actiq.services.commute import CommuteService
from actiq.services.desks import DeskService
from actiq.services.employees import EmployeeService
from actiq.services.meetings import MeetingService

logger = logging.getLogger(__name__)


def _to_source(entry: dict) -> SourceInfo:
    return SourceInfo(
        name=entry.get("name", "unknown"),
        type=entry.get("type", "unknown"),
        verification=getattr(Verification, entry.get("verification", "UNKNOWN"), Verification.UNKNOWN),
        detail=entry.get("detail"),
    )


@dataclass
class ToolOutcome:
    tool_name: str
    status: str
    facts: dict[str, Any]
    sources: list[SourceInfo]
    assumptions: list[str]
    # Aggregate level for this tool's contribution when it differs from the
    # raw source levels (e.g. calculated recommendations -> PARTIALLY_VERIFIED).
    verification: Verification | None = None


class CommutePlannerTool:
    name = "CommutePlannerTool"

    def __init__(self, commute_service: CommuteService) -> None:
        self._commute = commute_service

    def run(self, state: AgentState, params: ExtractedParams) -> ToolOutcome:
        started = time.perf_counter()
        arrive_by = params.arrive_by or dt_time(9, 0)
        result = self._commute.plan_arrival(
            employee_id=state.user_id,
            on_date=state.plan_date,
            arrive_by=arrive_by,
            destination_override=params.destination_text,
        )
        if not result.available:
            return ToolOutcome(
                tool_name=self.name,
                status="unavailable",
                facts={
                    "status": "unavailable",
                    "detail": result.detail,
                    "origin": result.origin,
                    "destination": result.destination,
                },
                sources=[],
                assumptions=[],
            )

        if result.arrival_deadline != (arrive_by.strftime("%H:%M")):
            # estimate_departure path adjusted the deadline; keep it honest.
            pass

        facts = {
            "status": "ok",
            "recommended_departure": result.recommended_departure,
            "duration_minutes": result.duration_minutes,
            "estimated_arrival": result.estimated_arrival,
            "arrival_deadline": result.arrival_deadline,
            "origin": result.origin,
            "destination": result.destination,
            "travel_mode": result.travel_mode,
            "provider": result.provider,
            "provider_detail": result.detail,
        }
        sources = [_to_source(s) for s in result.sources]
        return ToolOutcome(
            tool_name=self.name,
            status="ok",
            facts=facts,
            sources=sources,
            assumptions=list(result.assumptions),
            # The departure time is calculated from the verified route
            # duration, so the combined answer is PARTIALLY_VERIFIED (§12).
            verification=Verification.PARTIALLY_VERIFIED,
        )


class DeskAvailabilityTool:
    name = "DeskAvailabilityTool"

    def __init__(self, desk_service: DeskService, employee_service: EmployeeService) -> None:
        self._desks = desk_service
        self._employees = employee_service

    def run(self, state: AgentState, params: ExtractedParams) -> ToolOutcome:
        started = time.perf_counter()
        my_booking = self._desks.my_booking(state.user_id, state.plan_date)

        # Determine the user's team for 'near my team' searches.
        near_team_filter: str | None = None
        if params.near_team:
            lookup = self._employees.lookup(state.user_id)
            if lookup.employee is not None:
                near_team_filter = lookup.employee.team

        search = self._desks.available_desks(
            on_date=state.plan_date,
            feature=params.desk_feature,
            near_team=near_team_filter,
        )

        booking_facts: dict[str, Any] | None = None
        if my_booking.booking is not None:
            b = my_booking.booking
            booking_facts = {
                "booking_id": b.id,
                "desk_id": b.desk_id,
                "start_time": b.start_time,
                "end_time": b.end_time,
            }

        available = [
            {"desk_id": d.id, "floor": d.floor, "zone": d.zone, "features": d.features}
            for d in search.desks[:5]
        ]
        facts = {
            "status": "ok",
            "has_booking_today": bool(booking_facts),
            "current_booking": booking_facts,
            "search_status": search.status,
            "available_desks": available,
            "availability_note": search.detail,
        }
        source = _to_source({"name": "Desk Database", "type": "database", "verification": "VERIFIED"})
        return ToolOutcome(
            tool_name=self.name,
            status="ok" if (booking_facts or available) else "none_found",
            facts=facts,
            sources=[source],
            assumptions=[],
        )


class MeetingLookupTool:
    name = "MeetingLookupTool"

    def __init__(self, meeting_service: MeetingService) -> None:
        self._meetings = meeting_service

    def run(self, state: AgentState, params: ExtractedParams) -> ToolOutcome:
        now = datetime.now() if state.plan_date == date.today() else None
        result = self._meetings.meetings_for_day(
            state.user_id,
            state.plan_date,
            after=params.after_time,
            before=params.before_time,
            now=now,
        )
        facts = {
            "status": "ok",
            "meeting_count": len(result.meetings),
            "meetings": [
                {
                    "title": m.title,
                    "start": m.start,
                    "end": m.end,
                    "location": m.location,
                }
                for m in result.meetings
            ],
            "next_meeting": (
                {"title": result.next_meeting.title, "start": result.next_meeting.start}
                if result.next_meeting
                else None
            ),
            "free_windows": result.free_windows[:6],
        }
        source = _to_source({"name": "Calendar", "type": "calendar", "verification": "VERIFIED"})
        return ToolOutcome(
            tool_name=self.name,
            status=result.status,
            facts=facts,
            sources=[source],
            assumptions=[],
        )


class TeamStatusTool:
    name = "TeamStatusTool"

    def __init__(self, employee_service: EmployeeService) -> None:
        self._employees = employee_service

    def run(self, state: AgentState, params: ExtractedParams) -> ToolOutcome:
        result = self._employees.colleagues_in_same_team(state.user_id, state.plan_date)
        if result.status == "not_found":
            return ToolOutcome(
                tool_name=self.name,
                status="not_found",
                facts={"status": "not_found", "detail": result.detail},
                sources=[],
                assumptions=[],
            )
        facts = {
            "status": "ok",
            "team": result.team,
            "office_location": result.office_location,
            "in_office": [
                {"employee_id": m.employee_id, "name": m.name, "role": m.role}
                for m in result.members_in_office
            ],
            "remote": [m.name for m in result.members_remote],
            "note": result.detail,
        }
        source = _to_source({"name": "Employee Directory", "type": "database", "verification": "VERIFIED"})
        return ToolOutcome(
            tool_name=self.name,
            status="ok",
            facts=facts,
            sources=[source],
            assumptions=[
                "Attendance reflects scheduled in-office days; calendar is not used."
            ],
        )


class KnowledgeSearchTool:
    name = "KnowledgeSearchTool"

    def __init__(self, retriever: Retriever) -> None:
        self._retriever = retriever

    def run(self, state: AgentState, params: ExtractedParams) -> ToolOutcome:
        retrieval = self._retriever.search(state.query, k=4)
        if retrieval.status != "ok":
            return ToolOutcome(
                tool_name=self.name,
                status=retrieval.status,
                facts={
                    "status": retrieval.status,
                    "detail": retrieval.detail
                    or "No relevant knowledge documents found.",
                },
                sources=[],
                assumptions=[],
            )
        chunks = [
            {
                "content": chunk.guarded_content,
                "source": chunk.source,
                "source_type": chunk.source_type,
                "score": chunk.score,
                "injection_risk": chunk.injection_risk,
                "updated_at": chunk.updated_at,
            }
            for chunk in retrieval.chunks
        ]
        sources = [
            _to_source(
                {
                    "name": f"Knowledge ({chunk.source})",
                    "type": "rag",
                    "verification":
                        "PARTIALLY_VERIFIED"
                        if not chunk.injection_risk and chunk.source_type == "company_document"
                        else ("UNKNOWN" if chunk.injection_risk else "VERIFIED"),
                    "detail": f"relevance={chunk.score}",
                }
            )
            for chunk in retrieval.chunks
        ]
        risky = any(c["injection_risk"] for c in chunks)
        return ToolOutcome(
            tool_name=self.name,
            status="ok",
            facts={"status": "ok", "documents": chunks},
            sources=sources,
            assumptions=(
                ["Some retrieved documents matched injection patterns and were flagged."]
                if risky
                else []
            ),
        )


TOOL_REGISTRY = {
    cls.name: cls
    for cls in (
        CommutePlannerTool,
        DeskAvailabilityTool,
        MeetingLookupTool,
        TeamStatusTool,
        KnowledgeSearchTool,
    )
}
