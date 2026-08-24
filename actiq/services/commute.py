"""Commute planning service (spec §9.1).

Route durations come from a MapsProvider (live Google adapter when a key is
configured, deterministic mock dataset otherwise). When routing is
unavailable the service returns an explicit unavailable state — it never
invents traffic data.
"""

from __future__ import annotations

import logging
import os
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Any

from actiq.providers.maps import MapsProvider, RouteEstimate, build_maps_provider
from actiq.services.employees import EmployeeService
from actiq.utils.timeutil import hhmm, parse_time_expression, subtract_minutes

logger = logging.getLogger(__name__)

CITY_PATTERN = re.compile(
    r"^(bangalore|bengaluru|blr)\s*(office|campus)?\??$", re.IGNORECASE
)


def _normalize_place(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).strip()
    return re.sub(r"\s+", " ", value)


@dataclass
class CommutePlanResult:
    status: str  # ok | unavailable | invalid
    origin: str = ""
    destination: str = ""
    travel_mode: str = "driving"
    duration_minutes: int | None = None
    recommended_departure: str | None = None
    estimated_arrival: str | None = None
    arrival_deadline: str | None = None
    provider: str = ""
    verification: str = "UNKNOWN"
    detail: str | None = None
    assumptions: list[str] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)

    @property
    def available(self) -> bool:
        return self.status == "ok"


class CommuteService:
    def __init__(
        self,
        employees: EmployeeService,
        maps_provider: MapsProvider | None = None,
        maps_api_key_env: str = "GOOGLE_MAPS_API_KEY",
        default_office_city: str = "Bangalore",
    ) -> None:
        self._employees = employees
        if maps_provider is not None:
            self._maps: MapsProvider = maps_provider
        else:
            self._maps = build_maps_provider(os.environ.get(maps_api_key_env) or None)
        self.default_office_city = default_office_city

    def resolve_destination(
        self, employee_id: str, destination_text: str | None = None
    ) -> str | None:
        """Resolve 'the office' to the employee's office campus address."""
        employee = self._employees.get_employee(employee_id)
        office = (
            employee.office_location
            if employee is not None
            else self.default_office_city
        )
        if not destination_text:
            return f"Prestige Tech Park, {office}" if employee else None
        normalized = _normalize_place(destination_text)
        if CITY_PATTERN.match(normalized):
            return f"Prestige Tech Park, {office}"
        return normalized

    def plan_arrival(
        self,
        *,
        employee_id: str,
        on_date: date,
        arrive_by: time,
        origin_override: str | None = None,
        destination_override: str | None = None,
        travel_mode: str = "driving",
    ) -> CommutePlanResult:
        """Recommend a departure time that arrives by ``arrive_by``."""
        lookup = self._employees.lookup(employee_id)
        if lookup.status != "ok" or lookup.employee is None:
            return CommutePlanResult(
                status="invalid",
                detail=lookup.detail or f"Unknown employee {employee_id!r}.",
            )

        info = lookup.employee
        origin = origin_override or info.home_location
        destination = self.resolve_destination(employee_id, destination_override)
        if destination is None:
            destination = f"Prestige Tech Park, {info.office_location}"

        deadline_dt = datetime.combine(on_date, arrive_by)
        # Iteratively account for peak/typical switching around the departure.
        departure_dt = subtract_minutes(deadline_dt, 45)
        estimate: RouteEstimate | None = None
        for _ in range(4):
            estimate = self._maps.estimate(
                origin=origin,
                destination=destination,
                travel_mode=travel_mode,
                departure_time=departure_dt,
            )
            if not estimate.available or estimate.duration_minutes is None:
                break
            new_departure = subtract_minutes(deadline_dt, estimate.duration_minutes)
            if abs((new_departure - departure_dt).total_seconds()) < 60:
                departure_dt = new_departure
                break
            departure_dt = new_departure

        if estimate is None or not estimate.available or estimate.duration_minutes is None:
            logger.info(
                "commute unavailable user=%s provider=%s",
                employee_id,
                getattr(estimate, "provider", "?"),
            )
            return CommutePlanResult(
                status="unavailable",
                origin=origin,
                destination=destination,
                travel_mode=travel_mode,
                provider=getattr(estimate, "provider", ""),
                verification="UNKNOWN",
                detail=(
                    getattr(estimate, "detail", None)
                    or "Routing information is unavailable right now."
                ),
            )

        assert estimate.duration_minutes is not None
        final_departure = subtract_minutes(deadline_dt, estimate.duration_minutes)
        return CommutePlanResult(
            status="ok",
            origin=estimate.origin,
            destination=estimate.destination,
            travel_mode=travel_mode,
            duration_minutes=estimate.duration_minutes,
            recommended_departure=hhmm(final_departure),
            estimated_arrival=hhmm(final_departure + timedelta(minutes=estimate.duration_minutes)),
            arrival_deadline=hhmm(arrive_by),
            provider=estimate.provider,
            verification="PARTIALLY_VERIFIED",
            detail=estimate.detail,
            assumptions=[
                "Departure time is derived from the route duration estimate; "
                "buffer for parking/walking is not included."
            ],
            sources=list(estimate.sources),
        )

    def estimate_departure(
        self,
        *,
        employee_id: str,
        on_date: date,
        depart_at: time,
        destination_override: str | None = None,
        travel_mode: str = "driving",
    ) -> CommutePlanResult:
        """Estimate arrival for leaving at ``depart_at``."""
        result = self.plan_arrival(
            employee_id=employee_id,
            on_date=on_date,
            arrive_by=(datetime.combine(on_date, depart_at) + timedelta(hours=2)).time(),
            destination_override=destination_override,
            travel_mode=travel_mode,
        )
        if not result.available:
            return result
        depart_dt = datetime.combine(on_date, depart_at)
        estimate = self._maps.estimate(
            origin=result.origin,
            destination=result.destination,
            travel_mode=travel_mode,
            departure_time=depart_dt,
        )
        if not estimate.available or estimate.duration_minutes is None:
            return CommutePlanResult(
                status="unavailable",
                origin=result.origin,
                destination=result.destination,
                travel_mode=travel_mode,
                provider=estimate.provider,
                verification="UNKNOWN",
                detail=estimate.detail,
            )
        arrival = depart_dt + timedelta(minutes=estimate.duration_minutes)
        return CommutePlanResult(
            status="ok",
            origin=result.origin,
            destination=result.destination,
            travel_mode=travel_mode,
            duration_minutes=estimate.duration_minutes,
            recommended_departure=hhmm(depart_at),
            estimated_arrival=hhmm(arrival),
            provider=estimate.provider,
            verification="VERIFIED"
            if estimate.sources and estimate.sources[0].get("type") == "external_api"
            else "PARTIALLY_VERIFIED",
            detail=estimate.detail,
            assumptions=[],
            sources=list(estimate.sources),
        )

    def raw_estimate(
        self,
        *,
        origin: str,
        destination: str,
        departure_time: datetime,
        travel_mode: str = "driving",
    ) -> dict[str, Any]:
        estimate = self._maps.estimate(
            origin=origin,
            destination=destination,
            travel_mode=travel_mode,
            departure_time=departure_time,
        )
        return {
            "status": estimate.status,
            "duration_minutes": estimate.duration_minutes,
            "provider": estimate.provider,
            "verification": estimate.verification,
            "detail": estimate.detail,
            "sources": estimate.sources,
        }
