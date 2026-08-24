"""Unit tests for commute planning and the maps provider abstraction."""

from datetime import date, datetime, time

import httpx

from actiq.providers.maps import (
    GoogleMapsProvider,
    MockMapsProvider,
    build_maps_provider,
)

def test_mock_estimate_typical_hours():
    provider = MockMapsProvider()
    result = provider.estimate(
        origin="Indiranagar, Bangalore",
        destination="Prestige Tech Park, Bangalore",
        travel_mode="driving",
        departure_time=datetime(2026, 8, 24, 12, 0),
    )
    assert result.status == "ok"
    assert result.duration_minutes == 35
    assert result.verification == "VERIFIED"
    assert result.sources[0]["type"] == "mock_database"


def test_mock_estimate_peak_hours():
    provider = MockMapsProvider()
    result = provider.estimate(
        origin="Indiranagar, Bangalore",
        destination="Prestige Tech Park, Bangalore",
        travel_mode="driving",
        departure_time=datetime(2026, 8, 24, 8, 30),
    )
    assert result.status == "ok"
    assert result.duration_minutes == 50


def test_mock_unknown_route_unavailable():
    provider = MockMapsProvider()
    result = provider.estimate(
        origin="Nowhere",
        destination="Prestige Tech Park, Bangalore",
        travel_mode="driving",
        departure_time=datetime(2026, 8, 24, 9, 0),
    )
    assert result.status == "unavailable"
    assert result.duration_minutes is None


def test_factory_uses_live_provider_with_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_MAPS_API_KEY", "fake-key")
    provider = build_maps_provider("fake-key")
    assert isinstance(provider, GoogleMapsProvider)

    monkeypatch.delenv("GOOGLE_MAPS_API_KEY", raising=False)
    assert isinstance(build_maps_provider(None), MockMapsProvider)


class _FakeResponse:
    def __init__(self, payload=None, status=200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                "err", request=httpx.Request("POST", "x"), response=httpx.Response(self.status_code)
            )

    def json(self):
        return self._payload


def _client_returning(response: _FakeResponse) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if response.status_code >= 400:
            return httpx.Response(response.status_code)
        return httpx.Response(200, json=response._payload)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_google_provider_success():
    payload = {"routes": [{"duration": "1500s", "distanceMeters": 12000}]}
    provider = GoogleMapsProvider("k", client=_client_returning(_FakeResponse(payload)))
    result = provider.estimate(
        origin="A",
        destination="B",
        travel_mode="driving",
        departure_time=datetime(2026, 8, 24, 8, 0),
    )
    assert result.status == "ok"
    assert result.duration_minutes == 25  # 1500s -> 25min
    assert result.provider == "google_maps"
    assert result.sources[0]["name"] == "Google Maps"


def test_google_provider_timeout_returns_unavailable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timeout")

    provider = GoogleMapsProvider("k", client=httpx.Client(transport=httpx.MockTransport(handler)))
    result = provider.estimate(
        origin="A",
        destination="B",
        travel_mode="driving",
        departure_time=datetime(2026, 8, 24, 8, 0),
    )
    assert result.status == "unavailable"
    assert result.verification == "UNKNOWN"


def test_google_provider_rate_limit_message():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429)

    provider = GoogleMapsProvider("k", client=httpx.Client(transport=httpx.MockTransport(handler)))
    result = provider.estimate(
        origin="A",
        destination="B",
        travel_mode="driving",
        departure_time=datetime(2026, 8, 24, 8, 0),
    )
    assert result.status == "unavailable"
    assert "rate" in (result.detail or "").lower()


def test_google_provider_malformed_payload():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    provider = GoogleMapsProvider("k", client=httpx.Client(transport=httpx.MockTransport(handler)))
    result = provider.estimate(
        origin="A",
        destination="B",
        travel_mode="driving",
        departure_time=datetime(2026, 8, 24, 8, 0),
    )
    assert result.status == "unavailable"


def test_commute_plan_arrival(commute_service):
    monday = date(2026, 8, 24)
    result = commute_service.plan_arrival(
        employee_id="emp_001", on_date=monday, arrive_by=time(9, 0)
    )
    assert result.available
    # Peak duration is 50 minutes; must depart by 08:10.
    assert result.duration_minutes == 50
    assert result.recommended_departure == "08:10"
    assert result.arrival_deadline == "09:00"
    assert result.provider == "mock_maps"
    assert result.verification == "PARTIALLY_VERIFIED"
    assert result.sources[0]["type"] == "mock_database"


def test_commute_plan_unknown_employee(commute_service):
    result = commute_service.plan_arrival(
        employee_id="ghost", on_date=date(2026, 8, 24), arrive_by=time(9, 0)
    )
    assert result.status == "invalid"
    assert not result.available


def test_commute_plan_unavailable_route(commute_service):
    """Unknown destinations surface an explicit unavailable state."""
    result = commute_service.plan_arrival(
        employee_id="emp_001",
        on_date=date(2026, 8, 24),
        arrive_by=time(9, 0),
        destination_override="Outer Ring Road Mars Base",
    )
    assert result.status == "unavailable"
    assert result.verification == "UNKNOWN"


def test_commute_estimate_departure(commute_service):
    monday = date(2026, 8, 24)
    result = commute_service.estimate_departure(
        employee_id="emp_001", on_date=monday, depart_at=time(8, 10)
    )
    assert result.available
    assert result.recommended_departure == "08:10"
    assert result.estimated_arrival == "09:00"
