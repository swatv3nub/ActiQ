"""Maps/routing provider abstraction (spec §9.1, §16).

``MapsProvider`` is the common interface. Two implementations exist:

* ``MockMapsProvider`` — deterministic estimates from
  ``data/commute_routes.json``; results are labelled as mock data.
* ``GoogleMapsProvider`` — live Google Routes/Directions via REST when a key
  is configured; returns an explicit *unavailable* state on any failure and
  never fabricates traffic data.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol

import httpx

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@dataclass
class RouteEstimate:
    status: str  # ok | unavailable
    duration_minutes: int | None = None
    origin: str = ""
    destination: str = ""
    travel_mode: str = "driving"
    provider: str = "mock_maps"
    verification: str = "VERIFIED"
    detail: str | None = None
    sources: list[dict] = field(default_factory=list)

    @property
    def available(self) -> bool:
        return self.status == "ok"


def _sources(provider_name: str, source_type: str, verification: str) -> list[dict]:
    return [
        {
            "name": provider_name,
            "type": source_type,
            "verification": verification,
        }
    ]


class MapsProvider(Protocol):
    def estimate(
        self,
        *,
        origin: str,
        destination: str,
        travel_mode: str,
        departure_time: datetime,
    ) -> RouteEstimate: ...


class MockMapsProvider:
    """Deterministic route durations from the mock dataset.

    Peak hours (08:00-10:30 and 17:00-19:30) use ``peak_duration_minutes``,
    otherwise ``typical_duration_minutes``. This is mock data by definition;
    it is never presented as live traffic.
    """

    name = "mock_maps"

    def __init__(self, data_dir: Path | None = None) -> None:
        self._routes_path = (data_dir or DATA_DIR) / "commute_routes.json"

    def _load_routes(self) -> list[dict]:
        payload = json.loads(self._routes_path.read_text(encoding="utf-8"))
        return payload["routes"]

    def estimate(
        self,
        *,
        origin: str,
        destination: str,
        travel_mode: str,
        departure_time: datetime,
    ) -> RouteEstimate:
        mode = travel_mode.lower()
        hour = departure_time.hour + departure_time.minute / 60.0
        peak = 7.75 <= hour <= 10.5 or 17.0 <= hour <= 19.5

        for route in self._load_routes():
            if (
                route["origin"].lower() == origin.lower()
                and route["destination"].lower() == destination.lower()
                and route["travel_mode"].lower() == mode
            ):
                minutes = (
                    route["peak_duration_minutes"]
                    if peak
                    else route["typical_duration_minutes"]
                )
                return RouteEstimate(
                    status="ok",
                    duration_minutes=minutes,
                    origin=route["origin"],
                    destination=route["destination"],
                    travel_mode=mode,
                    provider=self.name,
                    verification="VERIFIED",
                    detail=(
                        "Mock dataset estimate "
                        f"({'peak' if peak else 'typical'} hours); not live traffic."
                    ),
                    sources=_sources("Commute Routes Dataset", "mock_database", "VERIFIED"),
                )

        # Also allow matching on the office location alone when the exact
        # destination string differs from the canonical campus address.
        for route in self._load_routes():
            if (
                destination.lower().startswith(route["office_location"].lower())
                and route["origin"].lower() == origin.lower()
                and route["travel_mode"].lower() == mode
            ):
                minutes = (
                    route["peak_duration_minutes"]
                    if peak
                    else route["typical_duration_minutes"]
                )
                return RouteEstimate(
                    status="ok",
                    duration_minutes=minutes,
                    origin=route["origin"],
                    destination=route["destination"],
                    travel_mode=mode,
                    provider=self.name,
                    verification="VERIFIED",
                    detail="Matched employee home-to-office mock route.",
                    sources=_sources("Commute Routes Dataset", "mock_database", "VERIFIED"),
                )

        return RouteEstimate(
            status="unavailable",
            provider=self.name,
            verification="UNKNOWN",
            detail=f"No mock route found for {origin!r} -> {destination!r} ({mode}).",
            sources=[],
        )


class GoogleMapsProvider:
    """Live routing via the Google Routes API (v2 computeRoutes)."""

    name = "google_maps"
    ENDPOINT = "https://routes.googleapis.com/directions/v2:computeRoutes"

    def __init__(
        self,
        api_key: str,
        timeout_seconds: float = 15.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("GoogleMapsProvider requires an API key.")
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._client = client

    def _post(self, url: str, json_body: dict, headers: dict) -> httpx.Response:
        if self._client is not None:
            return self._client.post(url, json=json_body, headers=headers)
        return httpx.post(
            url, json=json_body, headers=headers, timeout=self._timeout
        )

    def estimate(
        self,
        *,
        origin: str,
        destination: str,
        travel_mode: str,
        departure_time: datetime,
    ) -> RouteEstimate:
        headers = {
            "X-Goog-Api-Key": self._api_key,
            "Content-Type": "application/json",
            "X-Goog-FieldMask": "routes.duration,routes.distanceMeters",
        }
        mode = {"driving": "DRIVE", "transit": "TRANSIT"}.get(
            travel_mode.lower(), "DRIVE"
        )
        body = {
            "origin": {"address": origin},
            "destination": {"address": destination},
            "travelMode": mode,
            "departureTime": departure_time.astimezone().isoformat(),
        }
        try:
            response = self._post(self.ENDPOINT, body, headers)
            response.raise_for_status()
        except httpx.TimeoutException:
            logger.warning("google maps timeout")
            return self._unavailable("Routing API timed out.")
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            logger.warning("google maps http error status=%s", code)
            reason = "rate limited." if code == 429 else f"returned HTTP {code}."
            return self._unavailable(f"Routing API {reason}")
        except httpx.HTTPError:
            logger.warning("google maps connection error")
            return self._unavailable("Routing API is unreachable.")

        try:
            payload = response.json()
            seconds = int(payload["routes"][0]["duration"].rstrip("s"))
            return RouteEstimate(
                status="ok",
                duration_minutes=max(1, round(seconds / 60)),
                origin=origin,
                destination=destination,
                travel_mode=travel_mode.lower(),
                provider=self.name,
                verification="VERIFIED",
                detail=None,
                sources=_sources("Google Maps", "external_api", "VERIFIED"),
            )
        except (ValueError, KeyError, IndexError) as exc:
            logger.warning("google maps malformed response: %s", type(exc).__name__)
            return self._unavailable("Routing API returned an unexpected response.")

    def _unavailable(self, detail: str) -> RouteEstimate:
        return RouteEstimate(
            status="unavailable",
            provider=self.name,
            verification="UNKNOWN",
            detail=detail,
            sources=[],
        )


def build_maps_provider(api_key: str | None = None) -> MapsProvider:
    """Factory: live adapter when a key exists, otherwise the mock adapter."""
    if api_key:
        return GoogleMapsProvider(api_key)
    return MockMapsProvider()
