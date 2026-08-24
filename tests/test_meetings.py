"""Unit tests for the meeting lookup service (spec §9.3, §19)."""

from datetime import date, datetime, time

from actiq.services.meetings import compute_free_windows


def test_meetings_for_seeded_monday(meeting_service):
    monday = date(2026, 8, 24)
    result = meeting_service.meetings_for_day("emp_001", monday)
    assert result.status == "ok"
    assert [m.title for m in result.meetings] == [
        "Sprint Kickoff",
        "Design Review: Onboarding Flow",
    ]
    assert result.meetings[0].start == "09:30"
    assert result.sources[0]["name"] == "Calendar"


def test_no_meetings_for_other_employee(meeting_service):
    # emp_003 attends nothing on Friday per the mock calendar.
    result = meeting_service.meetings_for_day("emp_003", date(2026, 8, 28))
    assert result.status == "none"
    assert result.meetings == []


def test_filter_after_time(meeting_service):
    monday = date(2026, 8, 24)
    result = meeting_service.meetings_for_day(
        "emp_001", monday, after=time(12, 0)
    )
    assert result.status == "none"

    result = meeting_service.meetings_for_day("emp_001", monday, after=time(10, 0))
    assert [m.title for m in result.meetings] == ["Design Review: Onboarding Flow"]


def test_next_meeting_relative_to_now(meeting_service):
    monday = date(2026, 8, 24)
    now = datetime(2026, 8, 24, 9, 45)
    result = meeting_service.meetings_for_day("emp_001", monday, now=now)
    assert result.next_meeting is not None
    assert result.next_meeting.title == "Design Review: Onboarding Flow"
    assert result.next_meeting.start == "11:00"


def test_free_windows(meeting_service):
    monday = date(2026, 8, 24)
    result = meeting_service.meetings_for_day("emp_001", monday)
    assert result.free_windows
    # Free window between 10:00 (kickoff end) and 11:00 (design review start).
    assert any(w.startswith("10:00") for w in result.free_windows)


def test_compute_free_windows_directly():
    from actiq.db.models import Meeting

    day_start = datetime(2026, 1, 5, 9, 0)
    day_end = datetime(2026, 1, 5, 18, 0)
    m1 = Meeting(
        id="m1",
        title="a",
        start_time=datetime(2026, 1, 5, 10, 0),
        end_time=datetime(2026, 1, 5, 11, 0),
        location="x",
        organizer_id="e",
        attendee_ids=[],
    )
    m2 = Meeting(
        id="m2",
        title="b",
        start_time=datetime(2026, 1, 5, 13, 0),
        end_time=datetime(2026, 1, 5, 14, 0),
        location="x",
        organizer_id="e",
        attendee_ids=[],
    )
    windows = compute_free_windows([m1, m2], day_start, day_end)
    spans = [(w[0].strftime("%H:%M"), w[1].strftime("%H:%M")) for w in windows]
    assert ("09:00", "10:00") in spans
    assert ("11:00", "13:00") in spans
    assert ("14:00", "18:00") in spans
