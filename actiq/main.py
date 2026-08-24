"""ActiQ FastAPI application entrypoint (spec §15, §16).

Run locally:
    uvicorn actiq.main:app --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from actiq.api.middleware import (
    AccessLogMiddleware,
    BodySizeLimitMiddleware,
    RequestIDMiddleware,
)
from actiq.api.routes import router
from actiq.app_context import build_app_context
from actiq.config import get_settings
from actiq.observability import configure_logging, get_logger

logger = get_logger("actiq.main")

DESCRIPTION = """
ActiQ agent API — commute planning, desk booking, meetings, team presence and
organizational knowledge for hybrid work.

Select the LLM provider with `LLM_PROVIDER=gemini|groq` in the environment.
"""


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        context = build_app_context(settings)
        if not context.retriever.is_ready:
            from actiq.rag.ingest import RAGIngestor

            chunks = RAGIngestor(store=context.retriever.store, repo=context.repo).ingest()
            logger.info("knowledge index built chunks=%s", chunks)
        app.state.context = context
        logger.info(
            "actiq started provider=%s model=%s",
            context.llm_provider.name if context.llm_provider else "none",
            context.llm_provider.model if context.llm_provider else "-",
        )
        yield
        app.state.context = None

    app = FastAPI(
        title="ActiQ Agent",
        description=DESCRIPTION,
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        openapi_url="/openapi.json",
    )

    # Middleware order: outermost first — access log wraps everything.
    app.add_middleware(AccessLogMiddleware)
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_request_bytes)
    app.add_middleware(RequestIDMiddleware)

    app.include_router(router)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.error("unhandled_error type=%s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "answer": "An unexpected error occurred while handling this request.",
                "intent": "GENERAL",
                "sources": [],
                "verification": "UNKNOWN",
                "error_type": type(exc).__name__,
            },
        )

    return app


app = create_app()
