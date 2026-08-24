"""Time parsing/formatting helpers used across services and tools."""

from __future__ import annotations

import re
from datetime import datetime, time

HHMM = re.compile(r"^(\d{1,2}):(\d{2})$")


def parse_time_expression(text: str, *, default_hour: int | None = None) -> time | None:
    """Parse '9', '9 AM', '09:30', '17h', '10.15' style expressions.

    Returns None when nothing parseable is found so callers can treat it as
    a missing parameter instead of guessing.
    """
    text = text.strip().lower().replace(".", ":").replace("h", ":")
    match = HHMM.match(text)
    if match:
        return time(int(match.group(1)) % 24, int(match.group(2)))
    match = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?\b", text)
    if not match:
        if default_hour is not None:
            return time(default_hour, 0)
        return None
    hour = int(match.group(1))
    minute = int(match.group(2) or 0)
    meridiem = match.group(3)
    if meridiem:
        meridiem = meridiem.replace(".", "").strip()
        if meridiem == "pm" and hour != 12:
            hour += 12
        elif meridiem == "am" and hour == 12:
            hour = 0
    elif default_hour is not None and hour > 23:
        return None
    if hour > 23 or minute > 59:
        return None
    return time(hour % 24, minute)


def hhmm(value: datetime | time) -> str:
    """Format as 24-hour 'HH:MM'."""
    if isinstance(value, datetime):
        return value.strftime("%H:%M")
    return value.strftime("%H:%M")


def minutes_between(start: time, end: time) -> int:
    return (end.hour * 60 + end.minute) - (start.hour * 60 + start.minute)


def add_minutes(base: datetime, minutes: int) -> datetime:
    from datetime import timedelta

    return base + timedelta(minutes=minutes)


def subtract_minutes(base: datetime, minutes: int) -> datetime:
    return add_minutes(base, -minutes)


def weekday_key(day: str) -> str | None:
    """Map a weekday name/abbreviation to the mon..fri key set."""
    names = {
        "monday": "mon", "mon": "mon",
        "tuesday": "tue", "tue": "tue", "tues": "tue",
        "wednesday": "wed", "wed": "wed",
        "thursday": "thu", "thu": "thu", "thur": "thu", "thurs": "thu",
        "friday": "fri", "fri": "fri",
        "saturday": "sat", "sat": "sat",
        "sunday": "sun", "sun": "sun",
    }
    return names.get(day.strip().lower())
