"""Common LLM provider interface (spec §6).

The agent depends only on ``LLMProvider``; concrete Gemini/Groq adapters live
in their own modules and are selected by the factory from configuration.
Provider-specific behavior must never leak into business logic.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel

logger = logging.getLogger(__name__)


@dataclass
class LLMMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    latency_ms: float = 0.0
    finish_reason: str | None = None
    raw: Any | None = field(default=None, repr=False)


class LLMError(RuntimeError):
    """Base class for provider errors (never returned to users verbatim)."""


class LLMAuthError(LLMError):
    """Missing/invalid credentials."""


class LLMTimeoutError(LLMError):
    """Provider did not answer within the configured timeout."""


class LLMAvailabilityError(LLMError):
    """Rate limit, outage or other transient provider failure."""


class LLMBadResponseError(LLMError):
    """Malformed/unexpected response payload."""


@runtime_checkable
class LLMProvider(Protocol):
    name: str
    model: str

    def invoke(self, messages: list[LLMMessage]) -> LLMResponse: ...

    def structured_output(
        self,
        schema: type[BaseModel],
        messages: list[LLMMessage],
    ) -> tuple[BaseModel, LLMResponse]:
        """Return a validated schema instance plus the raw response."""
        ...


def retry_transient(fn, *, max_retries: int, what: str):
    """Run fn() retrying only transient failures. Raises the last error."""
    attempts = max_retries + 1
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except (LLMTimeoutError, LLMAvailabilityError) as exc:
            last_error = exc
            logger.warning(
                "%s transient failure attempt=%s/%s error=%s",
                what,
                attempt + 1,
                attempts,
                type(exc).__name__,
            )
            if attempt < attempts - 1:
                time.sleep(0.4 * (attempt + 1))
    assert last_error is not None
    raise last_error
