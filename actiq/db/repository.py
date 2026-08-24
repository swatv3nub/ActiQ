"""Database access layer for ActiQ.

A thin repository over SQLAlchemy sessions. Services depend on this module
rather than on raw session management, keeping persistence swappable.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Iterable, Sequence

from sqlalchemy import create_engine, delete, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from actiq.db.models import (
    Base,
    Desk,
    DeskBooking,
    Employee,
    KnowledgeDocument,
    Meeting,
    QueryLog,
    SeedMeta,
)


def build_engine(database_url: str) -> Engine:
    """Create an engine; SQLite gets its standard thread-safety flag."""
    kwargs: dict = {"pool_pre_ping": True}
    if database_url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(database_url, **kwargs)


class Repository:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self._session_factory = sessionmaker(bind=engine, expire_on_commit=False)

    # --- schema / lifecycle -------------------------------------------------

    def create_all(self) -> None:
        Base.metadata.create_all(self.engine)

    def new_session(self) -> Session:
        return self._session_factory()

    # --- employees ----------------------------------------------------------

    def get_employee(self, employee_id: str) -> Employee | None:
        with self._session_factory() as session:
            return session.get(Employee, employee_id)

    def list_employees(
        self,
        team: str | None = None,
        office_location: str | None = None,
    ) -> Sequence[Employee]:
        stmt = select(Employee).order_by(Employee.id)
        if team:
            stmt = stmt.where(Employee.team == team)
        if office_location:
            stmt = stmt.where(Employee.office_location == office_location)
        with self._session_factory() as session:
            return session.scalars(stmt).all()

    # --- desks --------------------------------------------------------------

    def get_desk(self, desk_id: str) -> Desk | None:
        with self._session_factory() as session:
            return session.get(Desk, desk_id)

    def list_desks(
        self,
        office_location: str | None = None,
        zone: str | None = None,
    ) -> Sequence[Desk]:
        stmt = select(Desk).order_by(Desk.id)
        if office_location:
            stmt = stmt.where(Desk.office_location == office_location)
        if zone:
            stmt = stmt.where(Desk.zone == zone)
        with self._session_factory() as session:
            return session.scalars(stmt).all()

    # --- desk bookings ------------------------------------------------------

    @staticmethod
    def new_booking_id() -> str:
        return f"bk_{uuid.uuid4().hex[:12]}"

    def list_bookings(
        self,
        employee_id: str | None = None,
        desk_id: str | None = None,
        booking_date: date | None = None,
        status: str = "confirmed",
    ) -> Sequence[DeskBooking]:
        stmt = select(DeskBooking).order_by(DeskBooking.date, DeskBooking.start_time)
        if employee_id:
            stmt = stmt.where(DeskBooking.employee_id == employee_id)
        if desk_id:
            stmt = stmt.where(DeskBooking.desk_id == desk_id)
        if booking_date is not None:
            stmt = stmt.where(DeskBooking.date == booking_date)
        if status:
            stmt = stmt.where(DeskBooking.status == status)
        with self._session_factory() as session:
            return session.scalars(stmt).all()

    def overlapping_bookings(
        self,
        desk_id: str,
        booking_date: date,
        start_time: str,
        end_time: str,
        exclude_booking_ids: Iterable[str] = (),
    ) -> Sequence[DeskBooking]:
        """Confirmed bookings for one desk that overlap [start_time, end_time)."""
        excluded = set(exclude_booking_ids)
        stmt = (
            select(DeskBooking)
            .where(
                DeskBooking.desk_id == desk_id,
                DeskBooking.date == booking_date,
                DeskBooking.status == "confirmed",
                DeskBooking.start_time < end_time,
                DeskBooking.end_time > start_time,
            )
            .order_by(DeskBooking.start_time)
        )
        with self._session_factory() as session:
            rows = session.scalars(stmt).all()
        return [row for row in rows if row.id not in excluded]

    def create_booking(
        self,
        desk_id: str,
        employee_id: str,
        booking_date: date,
        start_time: str,
        end_time: str,
        status: str = "confirmed",
        booking_id: str | None = None,
    ) -> DeskBooking:
        booking = DeskBooking(
            id=booking_id or self.new_booking_id(),
            desk_id=desk_id,
            employee_id=employee_id,
            date=booking_date,
            start_time=start_time,
            end_time=end_time,
            status=status,
        )
        with self._session_factory() as session:
            session.add(booking)
            session.commit()
            session.refresh(booking)
            return booking

    def get_booking(self, booking_id: str) -> DeskBooking | None:
        with self._session_factory() as session:
            return session.get(DeskBooking, booking_id)

    def cancel_booking(self, booking_id: str) -> DeskBooking | None:
        with self._session_factory() as session:
            booking = session.get(DeskBooking, booking_id)
            if booking is None:
                return None
            booking.status = "cancelled"
            session.commit()
            session.refresh(booking)
            return booking

    def _bulk_replace(self, model, rows) -> None:
        with self._session_factory() as session:
            session.execute(delete(model))
            session.add_all(list(rows))
            session.commit()

    def replace_employees(self, employees: Iterable[Employee]) -> None:
        self._bulk_replace(Employee, employees)

    def replace_desks(self, desks: Iterable[Desk]) -> None:
        self._bulk_replace(Desk, desks)

    def replace_bookings(self, bookings: Iterable[DeskBooking]) -> None:
        """Bulk loader used by the seeder (mock data refresh)."""
        self._bulk_replace(DeskBooking, bookings)

    # --- meetings -----------------------------------------------------------

    def list_meetings_for_employee(
        self,
        employee_id: str,
        day_start: datetime,
        day_end: datetime,
    ) -> Sequence[Meeting]:
        stmt = (
            select(Meeting)
            .where(
                Meeting.start_time >= day_start,
                Meeting.start_time < day_end,
            )
            .order_by(Meeting.start_time)
        )
        with self._session_factory() as session:
            rows = session.scalars(stmt).all()
        return [
            row
            for row in rows
            if employee_id in row.attendee_ids or row.organizer_id == employee_id
        ]

    def replace_meetings(self, meetings: Iterable[Meeting]) -> None:
        self._bulk_replace(Meeting, meetings)

    def add_meeting(self, meeting: Meeting) -> Meeting:
        with self._session_factory() as session:
            session.add(meeting)
            session.commit()
            session.refresh(meeting)
            return meeting

    # --- knowledge documents ------------------------------------------------

    def list_knowledge_documents(self) -> Sequence[KnowledgeDocument]:
        with self._session_factory() as session:
            return session.scalars(select(KnowledgeDocument)).all()

    def upsert_knowledge_document(self, doc: KnowledgeDocument) -> None:
        with self._session_factory() as session:
            existing = session.get(KnowledgeDocument, doc.id)
            if existing:
                existing.content = doc.content
                existing.source = doc.source
                existing.source_type = doc.source_type
                existing.updated_at = doc.updated_at
                existing.doc_metadata = doc.doc_metadata
            else:
                session.add(doc)
            session.commit()

    # --- seed meta ----------------------------------------------------------

    def get_meta(self, key: str) -> str | None:
        with self._session_factory() as session:
            row = session.get(SeedMeta, key)
            return row.value if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._session_factory() as session:
            row = session.get(SeedMeta, key)
            if row:
                row.value = value
            else:
                session.add(SeedMeta(key=key, value=value))
            session.commit()

    # --- observability ------------------------------------------------------

    def record_query_log(self, entry: QueryLog) -> None:
        with self._session_factory() as session:
            session.add(entry)
            session.commit()
