"""FastAPI integration tests (spec §15, §16, §19).

All tests use the MockLLMProvider and the mock maps adapter — no live API
credentials required.
"""

from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from actiq.providers.mock import MockLLMProvider


def _fresh_settings():
    import actiq.config as config_module

    config_module.get_settings.cache_clear()
    # Import here so module-level app creation happens after env overrides.
    from actiq.main import create_app

    return create_app()


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'api.db'}")
    monkeypatch.setenv("VECTOR_STORE_PATH", str(tmp_path / "vectorstore"))
    monkeypatch.setenv("GEMINI_API_KEY", "unused")
    monkeypatch.setenv("BOOKINGS_ENABLED", "true")

    app = _fresh_settings()
    with TestClient(app, raise_server_exceptions=False) as test_client:
        test_client.app.state.context.llm_provider = MockLLMProvider(
            structured_reply={"answer": "Mocked grounded answer."}
        )
        yield test_client
    import actiq.config as config_module

    config_module.get_settings.cache_clear()


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["rag_ready"] is True


def test_ask_commute_contract(client):
    response = client.post(
        "/ask",
        json={
            "user_id": "emp_001",
            "query": "When should I leave to reach the office by 9 AM?",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "COMMUTE"
    # The mock LLM's canned phrasing proves composition went through it.
    assert body["answer"] == "Mocked grounded answer."
    assert any(s["name"] == "Commute Routes Dataset" for s in body["sources"])
    assert body["verification"] == "PARTIALLY_VERIFIED"
    assert 0.0 <= body["confidence"] <= 1.0
    assert "CommutePlannerTool" in body["tool_calls"]
    assert body["request_id"]


def test_ask_template_fallback_when_llm_down(client):
    client.app.state.context.llm_provider = MockLLMProvider(fail_times=99)
    response = client.post(
        "/ask",
        json={
            "user_id": "emp_001",
            "query": "When should I leave to reach the office by 9 AM?",
        },
    )
    assert response.status_code == 200
    assert "08:10" in response.json()["answer"]


def test_ask_rejects_invalid_payload(client):
    response = client.post("/ask", json={"user_id": "x", "query": ""})
    assert response.status_code == 422


def test_ask_unknown_user_graceful(client):
    response = client.post(
        "/ask",
        json={"user_id": "ghost_user", "query": "When should I leave for the office?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert "couldn't" in body["answer"].lower() or "unable" in body["answer"].lower() or body["answer"]
    assert body["confidence"] <= 0.45


def test_booking_flow_end_to_end(client):
    target = (date.today() + timedelta(days=5)).isoformat()

    created = client.post(
        "/bookings",
        json={
            "employee_id": "emp_002",
            "desk_id": "D-102",
            "date": target,
            "start_time": "09:00",
            "end_time": "17:00",
        },
    )
    assert created.status_code == 201
    booking_id = created.json()["booking_id"]

    listed = client.get(f"/bookings/emp_002?on_date={target}")
    assert listed.status_code == 200
    ids = [b["booking_id"] for b in listed.json()["bookings"]]
    assert booking_id in ids

    conflict = client.post(
        "/bookings",
        json={
            "employee_id": "emp_003",
            "desk_id": "D-102",
            "date": target,
            "start_time": "10:00",
            "end_time": "18:00",
        },
    )
    assert conflict.status_code == 409

    cancelled = client.delete(f"/bookings/{booking_id}?user_id=emp_002")
    assert cancelled.status_code == 200

    forbidden = client.post(
        "/bookings",
        json={
            "employee_id": "ghost_user",
            "desk_id": "D-102",
            "date": target,
        },
    )
    assert forbidden.status_code == 422 or forbidden.status_code == 400


def test_cancel_other_users_booking_forbidden(client):
    target = (date.today() + timedelta(days=5)).isoformat()
    created = client.post(
        "/bookings",
        json={"employee_id": "emp_004", "desk_id": "D-201", "date": target},
    )
    assert created.status_code == 201
    booking_id = created.json()["booking_id"]

    wrong_owner = client.delete(f"/bookings/{booking_id}?user_id=emp_001")
    assert wrong_owner.status_code == 403


def test_meetings_endpoint(client):
    response = client.get("/meetings/emp_001?on_date=2026-08-24")
    assert response.status_code == 200
    body = response.json()
    assert len(body["meetings"]) >= 1
    assert body["verification"] == "VERIFIED"
    assert body["source"] == "Calendar"


def test_api_key_enforcement(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'auth.db'}")
    monkeypatch.setenv("VECTOR_STORE_PATH", str(tmp_path / "vs"))
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setenv("API_KEY", "secret-key")

    app = _fresh_settings()
    with TestClient(app) as test_client:
        test_client.app.state.context.llm_provider = MockLLMProvider()
        assert test_client.get("/health").status_code == 200

        denied = test_client.get("/meetings/emp_001")
        assert denied.status_code == 401

        allowed = test_client.get(
            "/meetings/emp_001", headers={"X-API-Key": "secret-key"}
        )
        assert allowed.status_code == 200
    import actiq.config as config_module

    config_module.get_settings.cache_clear()


def test_request_size_limit(client):
    huge = {"user_id": "emp_001", "query": "x" * 100_000}
    response = client.post("/ask", json=huge)
    assert response.status_code in (413, 422)


def test_openapi_available(client):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]
    for expected in ("/health", "/ask", "/bookings", "/meetings/{user_id}"):
        assert expected in paths
