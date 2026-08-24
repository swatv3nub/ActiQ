"""Shared pytest fixtures: an isolated in-memory-backed repository + services."""

from __future__ import annotations

from datetime import date

import pytest

from actiq.db.repository import Repository, build_engine
from actiq.db.seed import Seeder
from actiq.services.commute import CommuteService
from actiq.services.desks import DeskService
from actiq.services.employees import EmployeeService
from actiq.services.meetings import MeetingService


@pytest.fixture()
def repo(tmp_path):
    engine = build_engine(f"sqlite:///{tmp_path / 'test.db'}")
    repository = Repository(engine)
    repository.create_all()
    Seeder(repository).ensure_seeded(today=date(2026, 8, 24))  # a Monday
    return repository


@pytest.fixture()
def employee_service(repo):
    return EmployeeService(repo)


@pytest.fixture()
def desk_service(repo):
    return DeskService(repo)


@pytest.fixture()
def meeting_service(repo):
    from actiq.providers.calendar import DbCalendarProvider

    return MeetingService(DbCalendarProvider(repo))


@pytest.fixture()
def commute_service(repo, employee_service):
    # Force the deterministic mock maps provider in tests.
    from actiq.providers.maps import MockMapsProvider

    return CommuteService(employee_service, maps_provider=MockMapsProvider())
