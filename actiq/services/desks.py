"""Desk availability and booking service (spec §9.2).

All write operations are validated before execution; a booking is reported
as successful only after the database confirms persistence. Conflicting
bookings are rejected, never silently overwritten.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, time

from actiq.db.models import Desk, DeskBooking
from actiq.db.repository import Repository
from actiq.utils.timeutil import hhmm, minutes_between, parse_time_expression

logger = logging.getLogger(__name__)

DESK_DB_SOURCE = {
    "name": "Desk Database",
    "type": "database",
    "verification": "VERIFIED",
}

MAX_ADVANCE_DAYS = 14


class BookingValidationError(ValueError):
    """Raised when a booking request fails validation."""


class DeskConflictError(RuntimeError):
    """Raised when a desk is already booked for the requested window."""


@dataclass
class DeskInfo:
    id: str
    office_location: str
    floor: str
    zone: str
    features: list[str]
    near_team: str | None


@dataclass
class BookingInfo:
    id: str
    desk_id: str
    employee_id: str
    date: str
    start_time: str
    end_time: str
    status: str


@dataclass
class DeskSearchResult:
    status: str  # ok | none_available | unknown
    office_location: str | None = None
    desks: list[DeskInfo] = field(default_factory=list)
    detail: str | None = None
    sources: list[dict] = field(default_factory=list)


@dataclass
class BookingResult:
    status: str  # booked | conflict | invalid | not_found | cancelled | unavailable
    booking: BookingInfo | None = None
    conflicting_with: list[str] = field(default_factory=list)
    detail: str | None = None
    sources: list[dict] = field(default_factory=list)


def _to_desk_info(desk: Desk) -> DeskInfo:
    return DeskInfo(
        id=desk.id,
        office_location=desk.office_location,
        floor=desk.floor,
        zone=desk.zone,
        features=list(desk.features or []),
        near_team=desk.near_team,
    )


def _to_booking_info(booking: DeskBooking) -> BookingInfo:
    return BookingInfo(
        id=booking.id,
        desk_id=booking.desk_id,
        employee_id=booking.employee_id,
        date=booking.date.isoformat(),
        start_time=booking.start_time,
        end_time=booking.end_time,
        status=booking.status,
    )


def _validate_window(start_time: str, end_time: str) -> tuple[str, str]:
    start = parse_time_expression(start_time)
    end = parse_time_expression(end_time)
    if start is None or end is None:
        raise BookingValidationError("start_time/end_time must be HH:MM.")
    if minutes_between(start, end) <= 0:
        raise BookingValidationError("end_time must be after start_time.")
    return hhmm(start), hhmm(end)


class DeskService:
    def __init__(self, repo: Repository) -> None:
        self._repo = repo

    # --- reads ----------------------------------------------------------

    def available_desks(
        self,
        on_date: date,
        office_location: str | None = None,
        zone: str | None = None,
        feature: str | None = None,
        near_team: str | None = None,
    ) -> DeskSearchResult:
        desks = self._repo.list_desks(office_location=office_location, zone=zone)
        bookings = {
            b.desk_id
            for b in self._repo.list_bookings(booking_date=on_date)
            if b.status == "confirmed"
        }
        matched: list[DeskInfo] = []
        for desk in desks:
            if desk.id in bookings:
                continue
            if feature and feature not in (desk.features or []):
                continue
            if near_team and (desk.near_team or "") != near_team:
                continue
            matched.append(_to_desk_info(desk))
        if not desks:
            return DeskSearchResult(
                status="none_available",
                detail="No desks registered for this office.",
                sources=[dict(DESK_DB_SOURCE)],
            )
        return DeskSearchResult(
            status="ok" if matched else "none_available",
            office_location=office_location,
            desks=matched,
            detail=(
                f"{len(matched)} desk(s) free on {on_date.isoformat()}."
                if matched
                else f"All matching desks are booked on {on_date.isoformat()}."
            ),
            sources=[dict(DESK_DB_SOURCE)],
        )

    def my_booking(self, employee_id: str, on_date: date) -> BookingResult:
        rows = [
            b
            for b in self._repo.list_bookings(employee_id=employee_id, booking_date=on_date)
            if b.status == "confirmed"
        ]
        if not rows:
            return BookingResult(
                status="not_found",
                detail=f"No confirmed desk booking for {employee_id} on {on_date.isoformat()}.",
                sources=[dict(DESK_DB_SOURCE)],
            )
        return BookingResult(
            status="ok",
            booking=_to_booking_info(rows[0]),
            sources=[dict(DESK_DB_SOURCE)],
        )

    # --- writes ---------------------------------------------------------

    def book(
        self,
        employee_id: str,
        desk_id: str,
        on_date: date,
        start_time: str = "09:00",
        end_time: str = "18:00",
    ) -> BookingResult:
        try:
            start_hhmm, end_hhmm = _validate_window(start_time, end_time)
        except BookingValidationError as exc:
            return BookingResult(status="invalid", detail=str(exc))

        employee = self._repo.get_employee(employee_id)
        if employee is None:
            return BookingResult(
                status="invalid",
                detail=f"Unknown employee {employee_id!r}.",
            )
        desk = self._repo.get_desk(desk_id)
        if desk is None:
            return BookingResult(
                status="not_found",
                detail=f"Unknown desk {desk_id!r}.",
            )
        if on_date < date.today():
            return BookingResult(
                status="invalid",
                detail="Cannot book a desk in the past.",
            )
        if (on_date - date.today()).days > MAX_ADVANCE_DAYS:
            return BookingResult(
                status="invalid",
                detail=f"Bookings open at most {MAX_ADVANCE_DAYS} days in advance.",
            )

        conflicts = self._repo.overlapping_bookings(
            desk_id=desk_id,
            booking_date=on_date,
            start_time=start_hhmm,
            end_time=end_hhmm,
        )
        if conflicts:
            return BookingResult(
                status="conflict",
                conflicting_with=[c.id for c in conflicts],
                detail=(
                    f"Desk {desk_id} is already booked "
                    f"{conflicts[0].start_time}-{conflicts[0].end_time} on {on_date}."
                ),
                sources=[dict(DESK_DB_SOURCE)],
            )

        existing = [
            b
            for b in self._repo.list_bookings(employee_id=employee_id, booking_date=on_date)
            if b.status == "confirmed"
        ]
        if any(
            b.start_time < end_hhmm and b.end_time > start_hhmm for b in existing
        ):
            return BookingResult(
                status="conflict",
                conflicting_with=[b.id for b in existing],
                detail=(
                    f"{employee_id} already holds a booking that overlaps "
                    f"{start_hhmm}-{end_hhmm} on {on_date} (one booking per day)."
                ),
                sources=[dict(DESK_DB_SOURCE)],
            )

        booking = self._repo.create_booking(
            desk_id=desk_id,
            employee_id=employee_id,
            booking_date=on_date,
            start_time=start_hhmm,
            end_time=end_hhmm,
        )
        persisted = self._repo.get_booking(booking.id)
        if persisted is None or persisted.status != "confirmed":
            logger.error("booking %s did not persist", booking.id)
            return BookingResult(
                status="unavailable",
                detail="Booking could not be persisted; please retry.",
                sources=[dict(DESK_DB_SOURCE)],
            )
        return BookingResult(
            status="booked",
            booking=_to_booking_info(persisted),
            detail=f"Booking {persisted.id} confirmed for desk {desk_id}.",
            sources=[dict(DESK_DB_SOURCE)],
        )

    def cancel(self, booking_id: str, requesting_employee_id: str) -> BookingResult:
        booking = self._repo.get_booking(booking_id)
        if booking is None:
            return BookingResult(status="not_found", detail="No such booking.")
        if booking.employee_id != requesting_employee_id:
            # Authorization boundary: users may only cancel their own bookings.
            return BookingResult(
                status="unavailable",
                detail="Bookings can only be cancelled by their owner.",
            )
        cancelled = self._repo.cancel_booking(booking_id)
        if cancelled is None:
            return BookingResult(status="not_found", detail="No such booking.")
        return BookingResult(
            status="cancelled",
            booking=_to_booking_info(cancelled),
            detail=f"Booking {cancelled.id} cancelled.",
            sources=[dict(DESK_DB_SOURCE)],
        )
