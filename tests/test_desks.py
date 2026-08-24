"""Unit tests for desk availability and booking (spec §9.2, §19)."""

from datetime import date, timedelta


def test_available_desks_excludes_booked(repo, desk_service):
    seeded_day = date(2026, 8, 24)
    result = desk_service.available_desks(seeded_day, office_location="Bangalore")
    assert result.status == "ok"
    # D-101 is booked by the seeder for that day.
    ids = {d.id for d in result.desks}
    assert "D-101" not in ids
    assert "D-102" in ids
    assert result.sources[0]["verification"] == "VERIFIED"


def test_feature_filter(desk_service):
    monday = date(2026, 8, 24)
    result = desk_service.available_desks(monday, feature="standing_desk")
    assert [d.id for d in result.desks] == ["D-101"] or all(
        "standing_desk" in d.features for d in result.desks
    )


def test_booking_success_persists(desk_service):
    target = date.today() + timedelta(days=3)
    result = desk_service.book("emp_002", "D-102", target, "10:00", "17:00")
    assert result.status == "booked"
    assert result.booking is not None

    persisted = desk_service.my_booking("emp_002", target)
    assert persisted.status == "ok"
    assert persisted.booking.id == result.booking.id


def test_booking_conflict_same_desk(desk_service):
    target = date.today() + timedelta(days=3)
    first = desk_service.book("emp_003", "D-103", target, "09:00", "17:00")
    assert first.status == "booked"

    conflict = desk_service.book("emp_004", "D-103", target, "13:00", "18:00")
    assert conflict.status == "conflict"
    assert first.booking.id in conflict.conflicting_with


def test_one_booking_per_employee_per_day(desk_service):
    target = date.today() + timedelta(days=3)
    assert desk_service.book("emp_002", "D-102", target).status == "booked"
    overlap = desk_service.book("emp_002", "D-201", target, "12:00", "19:00")
    assert overlap.status == "conflict"


def test_booking_unknown_desk_or_user(desk_service):
    target = date.today() + timedelta(days=1)
    assert desk_service.book("emp_002", "NOPE", target).status == "not_found"
    assert desk_service.book("ghost", "D-102", target).status == "invalid"


def test_booking_past_date_rejected(desk_service):
    past = date.today() - timedelta(days=1)
    result = desk_service.book("emp_002", "D-102", past)
    assert result.status == "invalid"


def test_booking_window_validation(desk_service):
    target = date.today() + timedelta(days=1)
    bad = desk_service.book("emp_002", "D-102", target, "15:00", "09:00")
    assert bad.status == "invalid"


def test_cancel_own_booking_only(desk_service):
    target = date.today() + timedelta(days=2)
    mine = desk_service.book("emp_005", "D-202", target)
    assert mine.status == "booked"

    someone_else = desk_service.cancel(mine.booking.id, "emp_001")
    assert someone_else.status == "unavailable"

    owner = desk_service.cancel(mine.booking.id, "emp_005")
    assert owner.status == "cancelled"

    gone = desk_service.my_booking("emp_005", target)
    assert gone.status == "not_found"
