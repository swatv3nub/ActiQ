"""Agent orchestrator (spec §10, §24 Phase 4).

Implements the specification workflow as an explicit deterministic pipeline:

    normalize -> classify intent -> select tools -> execute tools
              -> validate results -> compose answer -> attach metadata

The pipeline is provider-independent: it depends on ``LLMProvider`` only for
phrasing, and falls back to a deterministic composer when the LLM is absent
or fails. No chain-of-thought is exposed; only facts, sources and metadata.
"""

from __future__ import annotations

import logging
import time
from datetime import date
from typing import TYPE_CHECKING, Callable

from actiq.agent.compose import LLMComposer, aggregate_verification
from actiq.agent.intents import Intent, classify_intent, extract_params
from actiq.agent.state import AgentState, ToolCallRecord, Verification
from actiq.agent.tools import (
    CommutePlannerTool,
    DeskAvailabilityTool,
    KnowledgeSearchTool,
    MeetingLookupTool,
    TeamStatusTool,
)

if TYPE_CHECKING:  # pragma: no cover - type-only, avoids a runtime cycle
    from actiq.app_context import AppContext

logger = logging.getLogger(__name__)

DOMAIN_TO_TOOL = {
    "commute": "CommutePlannerTool",
    "desk": "DeskAvailabilityTool",
    "meeting": "MeetingLookupTool",
    "team": "TeamStatusTool",
    "knowledge": "KnowledgeSearchTool",
}

MAX_TOOLS_PER_REQUEST = 4


class Orchestrator:
    def __init__(self, context: "AppContext") -> None:
        self.ctx = context
        self._tool_instances: dict[str, Callable] = {}

    # --- tool wiring ---------------------------------------------------------

    def _get_tool(self, name: str):
        if name not in self._tool_instances:
            if name == CommutePlannerTool.name:
                self._tool_instances[name] = CommutePlannerTool(self.ctx.commute)
            elif name == DeskAvailabilityTool.name:
                self._tool_instances[name] = DeskAvailabilityTool(
                    self.ctx.desks, self.ctx.employees
                )
            elif name == MeetingLookupTool.name:
                self._tool_instances[name] = MeetingLookupTool(self.ctx.meetings)
            elif name == TeamStatusTool.name:
                self._tool_instances[name] = TeamStatusTool(self.ctx.employees)
            elif name == KnowledgeSearchTool.name:
                self._tool_instances[name] = KnowledgeSearchTool(self.ctx.retriever)
        return self._tool_instances[name]

    def _select_tools(self, state: AgentState) -> list[str]:
        selected: list[str] = []
        for domain in state.domains:
            tool_name = DOMAIN_TO_TOOL.get(domain)
            if tool_name and tool_name not in selected:
                selected.append(tool_name)
        return selected[:MAX_TOOLS_PER_REQUEST]

    # --- pipeline --------------------------------------------------------------

    def handle(
        self,
        *,
        user_id: str,
        query: str,
        session_id: str | None = None,
        plan_date: date | None = None,
    ) -> AgentState:
        started = time.perf_counter()
        plan_date = plan_date or date.today()

        # 1) Normalize + 2) classify (deterministic).
        params = extract_params(query, today=plan_date)
        intent, _domains = classify_intent(query)
        domains = params.domains_detected or [_intent_to_domain(intent)]

        state = AgentState(
            user_id=user_id,
            query=query,
            plan_date=params.target_date or plan_date,
            session_id=session_id,
            intent=intent,
            domains=domains,
            params=params,
        )

        try:
            # 3) Execute tools.
            tool_names = self._select_tools(state)
            if not tool_names:
                # GENERAL: attempt knowledge search so organisational
                # questions still get grounded answers.
                if self.ctx.retriever.is_ready:
                    tool_names = [KnowledgeSearchTool.name]
                else:
                    state.facts["_general_note"] = (
                        "Ask me about your commute, desk bookings, meetings, "
                        "team attendance or office policies."
                    )
            self._execute_tools(state, tool_names)

            # 4) Compose answer.
            composer = LLMComposer(
                provider=self.ctx.llm_provider,
                max_retries=self.ctx.settings.llm_max_retries,
            )
            state.answer = composer.compose(state)

            # 5) Attach metadata.
            state.verification = aggregate_verification(state)
            state.confidence = self._confidence(state)
        except Exception as exc:  # noqa: BLE001 - never leak internal errors
            logger.error("orchestration failure error=%s", type(exc).__name__)
            state.error = type(exc).__name__
            state.answer = (
                "Something went wrong while processing this request. Please try again."
            )
            state.verification = Verification.UNKNOWN
            state.confidence = 0.0

        state.total_latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

        # Session bookkeeping (digests only).
        if state.session_id:
            session = self.ctx.sessions.get_or_create(state.session_id, user_id)
            session.last_tool_results = state.tools_used
            session.append_message("user", query[:80])
            session.append_message("assistant", f"[{state.intent.value}] {state.answer[:60]}")

        return state

    def _execute_tools(self, state: AgentState, tool_names: list[str]) -> None:
        for tool_name in tool_names:
            tool = self._get_tool(tool_name)
            started = time.perf_counter()
            outcome = tool.run(state, state.params)
            latency_ms = (time.perf_counter() - started) * 1000.0
            state.tool_calls.append(
                ToolCallRecord(tool=tool_name, status=outcome.status, latency_ms=latency_ms)
            )
            state.facts[tool_name] = {
                **outcome.facts,
                "_status": outcome.status,
            }
            for source in outcome.sources:
                state.merge_source(source)
            if outcome.verification is not None:
                state.verification_levels.append(outcome.verification)
            for assumption in outcome.assumptions:
                if assumption not in state.assumptions:
                    state.assumptions.append(assumption)

    @staticmethod
    def _confidence(state: AgentState) -> float:
        from actiq.agent.compose import CONFIDENCE_BY_VERIFICATION

        base = CONFIDENCE_BY_VERIFICATION[state.verification]
        # Slight penalty per unavailable tool to reflect partial answers.
        unavailable = sum(1 for t in state.tool_calls if t.status in ("unavailable", "not_found"))
        return round(max(0.1, base - 0.05 * unavailable), 2)


def _intent_to_domain(intent: Intent) -> str:
    mapping = {
        Intent.COMMUTE: "commute",
        Intent.DESK: "desk",
        Intent.MEETING: "meeting",
        Intent.TEAM: "team",
        Intent.KNOWLEDGE: "knowledge",
    }
    return mapping.get(intent, "")
