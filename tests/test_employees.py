"""Unit tests for the employee/team service (spec §9.4, §19)."""

from datetime import date

from actiq.services.employees import WEEKDAY_KEYS


def test_lookup_returns_employee(employee_service):
    result = employee_service.lookup("emp_001")
    assert result.status == "ok"
    assert result.employee is not None
    assert result.employee.name == "Alex Sharma"
    assert result.employee.team == "Engineering"
    assert result.sources[0]["verification"] == "VERIFIED"


def test_lookup_unknown_user(employee_service):
    result = employee_service.lookup("nobody")
    assert result.status == "not_found"
    assert result.employee is None
    assert result.sources == []


def test_team_status_monday_schedule(employee_service):
    monday = date(2026, 8, 24)
    assert WEEKDAY_KEYS[monday.weekday()] == "mon"

    result = employee_service.team_status("Engineering", monday)
    assert result.status == "ok"
    in_office_ids = {m.employee_id for m in result.members_in_office}
    # emp_001 (mon) and emp_002 (mon) scheduled; emp_003 only tue/thu.
    assert in_office_ids == {"emp_001", "emp_002"}
    remote_ids = {m.employee_id for m in result.members_remote}
    assert remote_ids == {"emp_003"}


def test_team_status_unknown_team(employee_service):
    result = employee_service.team_status("Nonexistent", date(2026, 8, 24))
    assert result.status == "not_found"


def test_colleagues_scoped_to_own_team(employee_service):
    result = employee_service.colleagues_in_same_team("emp_001", date(2026, 8, 24))
    assert result.status == "ok"
    assert result.team == "Engineering"


def test_no_calendar_inference_for_attendance(employee_service):
    """Attendance comes from the directory schedule, never from meetings."""
    friday = date(2026, 8, 28)  # emp_001 is not scheduled on Fridays
    result = employee_service.colleagues_in_same_team("emp_001", friday)
    ids_in_office = {m.employee_id for m in result.members_in_office}
    assert "emp_001" not in ids_in_office
