"""Calendar provider abstraction.

Meeting data is authoritative for meeting times (spec §9.3). The default
implementation reads from the ActiQ database, which is seeded from the mock
calendar dataset; a real Google Calendar adapter can implement the same
protocol later without touching agent logic.
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from actiq.db.models import Meeting
from actiq.db.repository import Repository


class CalendarProvider(Protocol):
    def meetings_for_employee(
        self,
        employee_id: str,
        day_start: datetime,
        day_end: datetime,
    ) -> list[Meeting]: ...


class DbCalendarProvider:
    """Reads authoritative meeting rows from the database."""

    name = "db_calendar"

    def __init__(self, repo: Repository) -> None:
        self._repo = repo

    def meetings_for_employee(
        self,
        employee_id: str,
        day_start: datetime,
        day_end: datetime,
    ) -> list[Meeting]:
        return list(self._repo.list_meetings_for_employee(employee_id, day_start, day_end))


def build_calendar_provider(repo: Repository) -> CalendarProvider:
    return DbCalendarProvider(repo)
