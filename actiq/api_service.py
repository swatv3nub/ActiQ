"""Backwards-compatible entrypoint.

The FastAPI application now lives in :mod:`actiq.main`. This module keeps
``uvicorn actiq.api_service:app`` working.
"""

from actiq.main import app, create_app

__all__ = ["app", "create_app"]
