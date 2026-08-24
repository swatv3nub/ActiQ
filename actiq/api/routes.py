"""ActiQ API routes (spec §15, §16).

Endpoints:
    GET    /health
    POST   /ask
    POST   /bookings
    DELETE /bookings/{booking_id}
    GET    /bookings/{user_id}
    GET    /meetings/{user_id}
"""

from __future__ import annotations

from datetime import date, datetime

from fastapi import APIRouter, Depends, HTTPException, Query, status

from actiq.agent.graph import Orchestrator
from actiq.api.dependencies import get_context, require_api_key
from actiq.api.schemas import (
    AskRequest,
    AskResponse,
    BookingRequest,
    BookingResponse,
    Intent,
    SourceInfo,
    Verification,
)
from actiq.db.models import QueryLog
from actiq.observability import get_logger, request_id_var

router = APIRouter()
logger = get_logger("actiq.api")


def _ask_response_payload(state) -> dict:
    return {
        "answer": state.answer,
        "intent": state.intent,
        "sources": [s.model_dump() for s in state.sources],
        "assumptions": state.assumptions,
        "confidence": state.confidence,
        "verification": state.verification,
        "tool_calls": state.tools_used,
        "request_id": request_id_var.get(),
        "session_id": state.session_id,
    }


@router.get("/health")
def health(context=Depends(get_context)) -> dict:
    provider = context.llm_provider
    return {
        "status": "healthy",
        "llm_provider": provider.name if provider else "none (deterministic mode)",
        "model": provider.model if provider else None,
        "rag_ready": context.retriever.is_ready,
        "bookings_enabled": context.settings.bookings_enabled,
    }


@router.post("/ask", response_model=AskResponse, dependencies=[Depends(require_api_key)])
def ask(payload: AskRequest, context=Depends(get_context)) -> AskResponse:
    started = _now()
    plan_date = date.fromisoformat(payload.date) if payload.date else date.today()

    # Keep mock data fresh across day boundaries without a scheduler.
    try:
        context.seeder.ensure_seeded(plan_date)
    except Exception:  # noqa: BLE001 - seeding must not break serving
        logger.warning("seed refresh failed", exc_info=True)

    orchestrator = Orchestrator(context)
    state = orchestrator.handle(
        user_id=payload.user_id,
        query=payload.query,
        session_id=payload.session_id,
        plan_date=plan_date,
    )

    latency_ms = (_now() - started) * 1000.0
    _record_query_log(context, state, payload.user_id, latency_ms)

    if state.error:
        # Internal failure: honest 200-level answer with UNKNOWN verification.
        return AskResponse(**_ask_response_payload(state))
    return AskResponse(**_ask_response_payload(state))


@router.post(
    "/bookings",
    response_model=BookingResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_api_key)],
)
def create_booking(
    payload: BookingRequest,
    context=Depends(get_context),
) -> BookingResponse:
    if not context.settings.bookings_enabled:
        raise HTTPException(status_code=403, detail="Bookings are disabled.")
    result = context.desks.book(
        employee_id=payload.employee_id,
        desk_id=payload.desk_id,
        on_date=date.fromisoformat(payload.date),
        start_time=payload.start_time,
        end_time=payload.end_time,
    )
    if result.status == "conflict":
        raise HTTPException(status_code=409, detail=result.detail)
    if result.status == "invalid":
        raise HTTPException(status_code=422, detail=result.detail)
    if result.status in ("not_found",):
        raise HTTPException(status_code=404, detail=result.detail)
    if result.booking is None:
        raise HTTPException(status_code=500, detail="Booking failed; nothing persisted.")
    booking = result.booking
    logger.info(
        "booking_created user=%s desk=%s",
        payload.employee_id,
        payload.desk_id,
    )
    return BookingResponse(
        booking_id=booking.id,
        desk_id=booking.desk_id,
        employee_id=booking.employee_id,
        date=booking.date,
        start_time=booking.start_time,
        end_time=booking.end_time,
        status=booking.status,
    )


@router.delete("/bookings/{booking_id}", dependencies=[Depends(require_api_key)])
def cancel_booking(
    booking_id: str,
    user_id: str = Query(min_length=2),
    context=Depends(get_context),
) -> dict:
    result = context.desks.cancel(booking_id, requesting_employee_id=user_id)
    if result.status == "not_found":
        raise HTTPException(status_code=404, detail=result.detail)
    if result.status == "unavailable":
        # Owner-only cancellation enforced at the service boundary.
        raise HTTPException(status_code=403, detail=result.detail)
    return {"status": "cancelled", "booking_id": booking_id}


@router.get("/bookings/{user_id}", dependencies=[Depends(require_api_key)])
def list_bookings(
    user_id: str,
    on_date: str | None = Query(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    context=Depends(get_context),
) -> dict:
    target = date.fromisoformat(on_date) if on_date else date.today()
    rows = context.repo.list_bookings(employee_id=user_id, booking_date=target)
    return {
        "user_id": user_id,
        "date": target.isoformat(),
        "bookings": [
            {
                "booking_id": row.id,
                "desk_id": row.desk_id,
                "start_time": row.start_time,
                "end_time": row.end_time,
                "status": row.status,
            }
            for row in rows
            if row.status == "confirmed"
        ],
    }


@router.get("/meetings/{user_id}", dependencies=[Depends(require_api_key)])
def list_meetings(
    user_id: str,
    on_date: str | None = Query(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    context=Depends(get_context),
) -> dict:
    target = date.fromisoformat(on_date) if on_date else date.today()
    result = context.meetings.meetings_for_day(user_id, target)
    return {
        "user_id": user_id,
        "date": target.isoformat(),
        "meetings": [
            {
                "title": m.title,
                "start": m.start,
                "end": m.end,
                "location": m.location,
            }
            for m in result.meetings
        ],
        "free_windows": result.free_windows,
        "source": "Calendar",
        "verification": Verification.VERIFIED.value,
    }


# --- helpers -----------------------------------------------------------------


def _now() -> float:
    import time

    return time.perf_counter()


def _record_query_log(context, state, user_id: str, latency_ms: float) -> None:
    try:
        context.repo.record_query_log(
            QueryLog(
                request_id=request_id_var.get(),
                session_id=state.session_id,
                user_id=user_id,
                intent=state.intent.value,
                latency_ms=latency_ms,
                tools_used=state.tools_used,
                source_types=[s.type for s in state.sources],
                success=state.error is None,
                error_type=state.error,
            )
        )
    except Exception:  # noqa: BLE001 - observability must never break serving
        logger.warning("query log persistence failed", exc_info=True)
