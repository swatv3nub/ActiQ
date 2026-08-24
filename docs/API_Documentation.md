# ActiQ API Documentation

Interactive OpenAPI docs are served by FastAPI at `/docs` and `/openapi.json`.

## Endpoints

### GET /health
Unauthenticated liveness probe. Returns provider, model, RAG readiness and
booking switch.

```json
{"status": "healthy", "llm_provider": "gemini", "model": "gemini-2.5-flash",
 "rag_ready": true, "bookings_enabled": true}
```

### POST /ask
Natural-language workday questions. Body:

| Field | Type | Notes |
|---|---|---|
| `user_id` | string | required, 2–64 chars |
| `query` | string | required, ≤2000 chars |
| `session_id` | string? | optional conversation continuity |
| `date` | string? | optional ISO date (defaults to today) |

Response: `answer`, `intent`, `sources[]`, `assumptions[]`, `confidence`,
`verification`, `tool_calls[]`, `request_id`, `session_id`.
Verification levels: `VERIFIED`, `PARTIALLY_VERIFIED`, `INFERRED`, `UNKNOWN`.

Supported intents: `COMMUTE`, `DESK`, `MEETING`, `TEAM`, `KNOWLEDGE`,
`MIXED`, `GENERAL`.

### POST /bookings
Creates a desk booking after validation (employee, date window, advance
window, one-per-day). `201` with the persisted booking; `409` on conflict;
`422` invalid; `404` unknown desk.

### DELETE /bookings/{booking_id}?user_id=...
Owner-only cancellation (`403` otherwise), `404` if unknown.

### GET /bookings/{user_id}?on_date=YYYY-MM-DD
Confirmed bookings for that user/day (defaults to today).

### GET /meetings/{user_id}?on_date=YYYY-MM-DD
Meetings from authoritative calendar data plus free windows; source labelled
`Calendar` / `VERIFIED`.

## Authentication

Set `API_KEY` to require an `X-API-Key` header on every route except
`/health`. Booking mutations are additionally restricted to their owner at
the service layer. Without `API_KEY` the API runs in development mode.

## Errors

Validation failures return `422` with field details; unknown routes `404`;
oversized bodies `413`; unhandled errors return a safe `500` JSON envelope
with `verification: UNKNOWN` — errors are never converted into fabricated
answers.
