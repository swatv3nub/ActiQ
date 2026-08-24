"""Agent state passed through the orchestrator pipeline (spec §10, §14).

Canonical source/verification models live here so the dependency graph stays
api -> agent -> services -> db/providers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum

from pydantic import BaseModel, Field

from actiq.agent.intents import ExtractedParams, Intent


class Verification(str, Enum):
    VERIFIED = "VERIFIED"
    PARTIALLY_VERIFIED = "PARTIALLY_VERIFIED"
    INFERRED = "INFERRED"
    UNKNOWN = "UNKNOWN"


class SourceInfo(BaseModel):
    name: str
    type: str = Field(description="e.g. database | external_api | rag | calendar")
    verification: Verification = Verification.UNKNOWN
    retrieved_at: str | None = None
    detail: str | None = None


@dataclass
class ToolCallRecord:
    tool: str
    status: str
    latency_ms: float = 0.0


@dataclass
class AgentState:
    user_id: str
    query: str
    plan_date: date
    session_id: str | None = None

    intent: Intent = Intent.GENERAL
    domains: list[str] = field(default_factory=list)
    params: ExtractedParams | None = None

    facts: dict = field(default_factory=dict)
    sources: list[SourceInfo] = field(default_factory=list)
    verification_levels: list[Verification] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    tool_calls: list[ToolCallRecord] = field(default_factory=list)

    answer: str = ""
    confidence: float = 0.0
    verification: Verification = Verification.UNKNOWN
    error: str | None = None
    total_latency_ms: float = 0.0

    def merge_source(self, source: SourceInfo) -> None:
        if source.name not in {s.name for s in self.sources}:
            self.sources.append(source)

    @property
    def tools_used(self) -> list[str]:
        return [record.tool for record in self.tool_calls]
