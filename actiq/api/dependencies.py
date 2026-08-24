"""API dependencies: auth-ready request handling (spec §17).

Authentication model (documented, minimal):
* When ``API_KEY`` is configured, all endpoints except ``/health`` require
  the ``X-API-Key`` header.
* User-level authorisation: booking mutations are restricted to the
  booking's owner inside the service layer; session data is scoped per user.
* When ``API_KEY`` is empty the API runs in development mode and accepts
  any caller; this mode must not be used in production deployments.
"""

from __future__ import annotations

from fastapi import Header, HTTPException, Request, status

from actiq.config import Settings, get_settings


def require_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    settings: Settings = get_settings()
    if not settings.api_key:
        return
    if x_api_key != settings.api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid X-API-Key header.",
        )


def get_context(request: Request):
    context = getattr(request.app.state, "context", None)
    if context is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Application is starting; try again shortly.",
        )
    return context
