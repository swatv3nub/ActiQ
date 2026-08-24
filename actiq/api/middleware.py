"""API middleware: request IDs, body size limits, access logging (spec §17, §18)."""

from __future__ import annotations

import time

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from actiq.observability import get_logger, request_id_var

logger = get_logger("actiq.access")


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Attach a request id to every request and echo it in the response."""

    async def dispatch(self, request: Request, call_next) -> Response:
        import uuid

        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        token = request_id_var.set(request_id)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            request_id_var.reset(token)


class BodySizeLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, max_bytes: int) -> None:
        super().__init__(app)
        self._max_bytes = max_bytes

    async def dispatch(self, request: Request, call_next) -> Response:
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > self._max_bytes:
            return JSONResponse(
                status_code=413,
                content={"detail": "Request body too large."},
            )
        return await call_next(request)


class AccessLogMiddleware(BaseHTTPMiddleware):
    """Structured per-request log line without sensitive payloads (§18)."""

    async def dispatch(self, request: Request, call_next) -> Response:
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "request_failed method=%s path=%s",
                request.method,
                request.url.path,
            )
            raise
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        logger.info(
            "http_request method=%s path=%s status=%s latency_ms=%s",
            request.method,
            request.url.path,
            response.status_code,
            latency_ms,
        )
        return response
