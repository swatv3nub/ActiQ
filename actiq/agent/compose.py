"""Answer composition (spec §12, §13, §16).

Two composers produce the final answer:

* ``LLMComposer`` — asks the configured provider to phrase the answer from
  tool facts; failures fall through to the template composer.
* ``TemplateComposer`` — deterministic fallback that renders facts directly.
  It is always safe: it can only restate what tools returned.

Confidence and aggregate verification are computed deterministically from
tool verification levels — never taken from the LLM.
"""

from __future__ import annotations

import logging
import time
from typing import Protocol

from pydantic import BaseModel

from actiq.agent.prompts import build_composer_messages
from actiq.agent.state import AgentState, Verification
from actiq.providers.llm import (
    LLMBadResponseError,
    LLMProvider,
    retry_transient,
)

logger = logging.getLogger(__name__)

VERIFICATION_ORDER = [
    Verification.VERIFIED,
    Verification.PARTIALLY_VERIFIED,
    Verification.INFERRED,
    Verification.UNKNOWN,
]

CONFIDENCE_BY_VERIFICATION = {
    Verification.VERIFIED: 0.95,
    Verification.PARTIALLY_VERIFIED: 0.85,
    Verification.INFERRED: 0.7,
    Verification.UNKNOWN: 0.4,
}


class ComposerAnswer(BaseModel):
    answer: str


def aggregate_verification(state: AgentState) -> Verification:
    """Worst-level-wins across tool outcome levels and sources (spec §12)."""
    levels = list(state.verification_levels)
    levels += [
        source.verification
        for source in state.sources
        if source.type != "rag" or source.verification != Verification.UNKNOWN
    ]
    if state.tool_calls and not levels:
        return Verification.UNKNOWN
    if not state.tool_calls:
        return Verification.UNKNOWN
    worst = max(
        VERIFICATION_ORDER.index(level) for level in levels
    ) if levels else VERIFICATION_ORDER.index(Verification.UNKNOWN)
    return VERIFICATION_ORDER[worst]


class Composer(Protocol):
    def compose(self, state: AgentState) -> str: ...


class LLMComposer:
    def __init__(self, provider: LLMProvider | None, max_retries: int = 1) -> None:
        self._provider = provider
        self._max_retries = max_retries
        self.last_latency_ms = 0.0
        self.used_fallback = False

    def compose(self, state: AgentState) -> str:
        self.used_fallback = False
        if self._provider is None:
            return TemplateComposer().compose(state)
        try:
            started = time.perf_counter()
            parsed, _response = retry_transient(
                lambda: self._provider.structured_output(
                    ComposerAnswer, build_composer_messages(state)
                ),
                max_retries=self._max_retries,
                what="llm compose",
            )
            self.last_latency_ms = (time.perf_counter() - started) * 1000.0
            answer = parsed.answer.strip()
            if not answer:
                raise LLMBadResponseError("empty answer")
            return answer
        except Exception as exc:  # noqa: BLE001 - composition must never fail hard
            logger.warning(
                "llm composition failed (%s); using deterministic composer",
                type(exc).__name__,
            )
            self.used_fallback = True
            return TemplateComposer().compose(state)


class TemplateComposer:
    """Deterministic fact-to-text rendering (no LLM)."""

    def compose(self, state: AgentState) -> str:
        parts: list[str] = []

        commute = state.facts.get("CommutePlannerTool")
        if isinstance(commute, dict):
            if commute.get("status") == "ok":
                parts.append(
                    f"Leave around {commute['recommended_departure']} to reach "
                    f"{commute.get('destination', 'the office')} by "
                    f"{commute.get('arrival_deadline')} "
                    f"(about {commute['duration_minutes']} min via "
                    f"{commute.get('travel_mode', 'driving')})."
                )
            else:
                parts.append(
                    "I couldn't verify a route right now, so I can't reliably "
                    "calculate your departure time."
                )

        meeting = state.facts.get("MeetingLookupTool")
        if isinstance(meeting, dict):
            meetings = meeting.get("meetings") or []
            if meetings:
                first = meetings[0]
                listing = ", ".join(
                    f"{m['title']} at {m['start']}" for m in meetings[:3]
                )
                parts.append(f"You have {len(meetings)} meeting(s): {listing}.")
            else:
                parts.append("You have no meetings scheduled that day.")

        desk = state.facts.get("DeskAvailabilityTool")
        if isinstance(desk, dict):
            booking = desk.get("current_booking")
            if booking:
                parts.append(
                    f"Desk {booking['desk_id']} is booked for you "
                    f"{booking['start_time']}-{booking['end_time']}."
                )
            available = desk.get("available_desks") or []
            if available and not booking:
                top = available[0]
                extra = (
                    f" in zone {top['zone']}, floor {top['floor']}"
                    if top.get("zone")
                    else ""
                )
                parts.append(f"Desk {top['desk_id']} is free{extra}.")
            elif available and booking:
                parts.append(
                    "Other desks are also free today if you want to switch."
                )
            elif desk.get("availability_note"):
                parts.append(desk["availability_note"])

        team = state.facts.get("TeamStatusTool")
        if isinstance(team, dict) and team.get("status") == "ok":
            members = team.get("in_office") or []
            names = ", ".join(m["name"] for m in members[:6]) or "nobody"
            parts.append(
                f"From team {team.get('team', '')} the following are in the "
                f"office: {names}."
            )
        elif isinstance(team, dict) and team.get("status") == "not_found":
            parts.append(str(team.get("detail", "Team information unavailable.")))

        knowledge = state.facts.get("KnowledgeSearchTool")
        if isinstance(knowledge, dict) and knowledge.get("status") == "ok":
            documents = knowledge.get("documents") or []
            if documents:
                snippet = documents[0]["content"]
                for marker in ("<knowledge_document>", "</knowledge_document>"):
                    snippet = snippet.replace(marker, "").strip()
                parts.append(f"From {documents[0]['source']}: {snippet[:400]}")

        general = state.facts.get("_general_note")
        if isinstance(general, str) and general:
            parts.append(general)

        if not parts:
            return (
                "I couldn't find relevant information for this request with the "
                "available data."
            )
        return " ".join(parts)
