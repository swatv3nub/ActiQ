"""ActiQ API schemas (spec §13, §15).

Typed request/response contracts. The agent response carries structural
source/verification metadata — never string labels embedded in text.
"""

from typing import Any

from pydantic import BaseModel, Field

from actiq.agent.intents import Intent
from actiq.agent.state import SourceInfo, Verification

__all__ = [
    "AskRequest",
    "AskResponse",
    "BookingRequest",
    "BookingResponse",
    "ErrorResponse",
    "Intent",
    "SourceInfo",
    "Verification",
]


class AskRequest(BaseModel):
    user_id: str = Field(min_length=2, max_length=64, examples=["emp_001"])
    query: str = Field(min_length=1, max_length=2000, examples=[
        "When should I leave to reach the office by 9 AM?"
    ])
    session_id: str | None = Field(default=None, max_length=64)
    date: str | None = Field(
        default=None,
        description="Optional ISO date to plan for; defaults to today.",
        pattern=r"^\d{4}-\d{2}-\d{2}$",
    )


class AskResponse(BaseModel):
    answer: str
    intent: Intent
    sources: list[SourceInfo] = []
    assumptions: list[str] = []
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    verification: Verification = Verification.UNKNOWN
    tool_calls: list[str] = []
    request_id: str | None = None
    session_id: str | None = None


class BookingRequest(BaseModel):
    employee_id: str = Field(min_length=2, max_length=64)
    desk_id: str = Field(min_length=1, max_length=64)
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    start_time: str = Field(pattern=r"^\d{2}:\d{2}$", default="09:00")
    end_time: str = Field(pattern=r"^\d{2}:\d{2}$", default="18:00")


class BookingResponse(BaseModel):
    booking_id: str
    desk_id: str
    employee_id: str
    date: str
    start_time: str
    end_time: str
    status: str


class ErrorResponse(BaseModel):
    answer: str
    intent: Intent = Intent.GENERAL
    sources: list[SourceInfo] = []
    verification: Verification = Verification.UNKNOWN
    error_type: str | None = None
    detail: Any | None = None
