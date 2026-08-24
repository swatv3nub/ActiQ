"""Employee/team service (spec §9.4).

Attendance is answered strictly from the dataset: an employee is in the
office on a given day iff that weekday is listed in their
``attendance_days``. Calendar data is *not* used to infer attendance.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date

from actiq.db.models import Employee
from actiq.db.repository import Repository

logger = logging.getLogger(__name__)

WEEKDAY_KEYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]

SOURCE = {
    "name": "Employee Directory",
    "type": "database",
    "verification": "VERIFIED",
}


@dataclass
class EmployeeInfo:
    id: str
    name: str
    email: str
    team: str
    role: str
    office_location: str
    home_location: str


@dataclass
class TeamMemberStatus:
    employee_id: str
    name: str
    role: str
    scheduled_in_office: bool


@dataclass
class EmployeeLookupResult:
    status: str  # ok | not_found
    employee: EmployeeInfo | None = None
    detail: str | None = None
    sources: list[dict] = field(default_factory=list)


@dataclass
class TeamStatusResult:
    status: str  # ok | not_found | unknown
    team: str | None = None
    office_location: str | None = None
    members_in_office: list[TeamMemberStatus] = field(default_factory=list)
    members_remote: list[TeamMemberStatus] = field(default_factory=list)
    detail: str | None = None
    sources: list[dict] = field(default_factory=list)


class EmployeeService:
    def __init__(self, repo: Repository) -> None:
        self._repo = repo

    def get_employee(self, employee_id: str) -> Employee | None:
        return self._repo.get_employee(employee_id)

    @staticmethod
    def to_info(employee: Employee) -> EmployeeInfo:
        return EmployeeInfo(
            id=employee.id,
            name=employee.name,
            email=employee.email,
            team=employee.team,
            role=employee.role,
            office_location=employee.office_location,
            home_location=employee.home_location,
        )

    def lookup(self, employee_id: str) -> EmployeeLookupResult:
        employee = self._repo.get_employee(employee_id)
        if employee is None:
            return EmployeeLookupResult(
                status="not_found",
                detail=f"No employee with id {employee_id!r}.",
                sources=[],
            )
        return EmployeeLookupResult(
            status="ok",
            employee=self.to_info(employee),
            sources=[dict(SOURCE)],
        )

    def team_status(self, team: str, on_date: date) -> TeamStatusResult:
        members = self._repo.list_employees(team=team)
        if not members:
            return TeamStatusResult(
                status="not_found",
                detail=f"No team named {team!r} exists in the directory.",
                sources=[],
            )
        day_key = WEEKDAY_KEYS[on_date.weekday()]
        result = TeamStatusResult(status="ok", team=team)
        for member in members:
            scheduled = day_key in (member.attendance_days or [])
            entry = TeamMemberStatus(
                employee_id=member.id,
                name=member.name,
                role=member.role,
                scheduled_in_office=scheduled,
            )
            if scheduled:
                result.members_in_office.append(entry)
            else:
                result.members_remote.append(entry)
            result.office_location = member.office_location
        result.sources = [dict(SOURCE)]
        result.detail = (
            "Scheduled attendance from the employee directory "
            f"({day_key}); calendar is not used to infer presence."
        )
        return result

    def colleagues_in_same_team(
        self, employee_id: str, on_date: date
    ) -> TeamStatusResult:
        """Team status scoped around one employee's own team."""
        employee = self._repo.get_employee(employee_id)
        if employee is None:
            return TeamStatusResult(
                status="not_found",
                detail=f"No employee with id {employee_id!r}.",
                sources=[],
            )
        return self.team_status(employee.team, on_date)
