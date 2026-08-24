"""Meeting lookup service (spec §9.3).

Calendar data (the meetings table, seeded from the mock calendar dataset)
is authoritative for meeting times.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, time

from actiq.db.models import Meeting
from actiq.providers.calendar import CalendarProvider
from actiq.utils.timeutil import hhmm

logger = logging.getLogger(__name__)

CALENDAR_SOURCE = {
    "name": "Calendar",
    "type": "calendar",
    "verification": "VERIFIED",
}


@dataclass
class MeetingInfo:
    id: str
    title: str
    start: str
    end: str
    location: str


@dataclass
class MeetingLookupResult:
    status: str  # ok | none | unknown
    meetings: list[MeetingInfo] = field(default_factory=list)
    next_meeting: MeetingInfo | None = None
    free_windows: list[str] = field(default_factory=list)
    detail: str | None = None
    sources: list[dict] = field(default_factory=list)


def _to_info(meeting: Meeting) -> MeetingInfo:
    return MeetingInfo(
        id=meeting.id,
        title=meeting.title,
        start=hhmm(meeting.start_time),
        end=hhmm(meeting.end_time),
        location=meeting.location,
    )


def compute_free_windows(
    meetings: list[Meeting],
    day_start: datetime,
    day_end: datetime,
) -> list[tuple[datetime, datetime]]:
    ordered = sorted(meetings, key=lambda m: m.start_time)
    windows: list[tuple[datetime, datetime]] = []
    cursor = day_start
    for meeting in ordered:
        if meeting.start_time > cursor:
            windows.append((cursor, meeting.start_time))
        cursor = max(cursor, meeting.end_time)
    if cursor < day_end:
        windows.append((cursor, day_end))
    return [
        (start, end)
        for start, end in windows
        if (end - start).total_seconds() >= 15 * 60  # ignore slivers <15min
    ]


class MeetingService:
    def __init__(self, calendar: CalendarProvider) -> None:
        self._calendar = calendar

    def _day_bounds(self, on_date: date) -> tuple[datetime, datetime]:
        return (
            datetime.combine(on_date, time.min),
            datetime.combine(on_date, time.max),
        )

    def meetings_for_day(
        self,
        employee_id: str,
        on_date: date,
        after: time | None = None,
        before: time | None = None,
        now: datetime | None = None,
    ) -> MeetingLookupResult:
        day_start, day_end = self._day_bounds(on_date)
        meetings = self._calendar.meetings_for_employee(employee_id, day_start, day_end)

        if after is not None:
            cutoff = datetime.combine(on_date, after)
            meetings = [m for m in meetings if m.end_time > cutoff]
        if before is not None:
            cutoff = datetime.combine(on_date, before)
            meetings = [m for m in meetings if m.start_time < cutoff]

        infos = [_to_info(m) for m in sorted(meetings, key=lambda m: m.start_time)]

        result = MeetingLookupResult(
            status="ok" if infos else "none",
            meetings=infos,
            detail=(
                f"{len(infos)} meeting(s) found."
                if infos
                else f"No meetings for {employee_id} on {on_date.isoformat()}."
            ),
            sources=[dict(CALENDAR_SOURCE)],
        )

        # Next meeting relative to 'now' (or start of day) within the window;
        # a meeting already underway is not 'next'.
        reference = now or datetime.combine(on_date, time.min)
        upcoming = [
            m
            for m in sorted(meetings, key=lambda m: m.start_time)
            if m.start_time > reference
        ]
        if upcoming and (
            now is None or upcoming[0].start_time.date() == on_date
        ):
            result.next_meeting = _to_info(upcoming[0])

        if meetings:
            windows = compute_free_windows(meetings, day_start, day_end)
            result.free_windows = [
                f"{hhmm(start)}-{hhmm(end)}" for start, end in windows
            ]
        return result

    def meeting_at_or_after(
        self, employee_id: str, on_date: date, after: time
    ) -> MeetingLookupResult:
        return self.meetings_for_day(employee_id, on_date, after=after)
