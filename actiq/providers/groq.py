"""Groq adapter (groq SDK).

Implements the common ``LLMProvider`` interface with the same error/timeout
semantics as the Gemini adapter. Structured output uses JSON mode plus
Pydantic validation (Groq's OpenAI-compatible API does not accept arbitrary
JSON schemas for every model, so validation is enforced client-side).
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from pydantic import BaseModel, ValidationError

from actiq.config import Settings
from actiq.providers.llm import (
    LLMAuthError,
    LLMAvailabilityError,
    LLMBadResponseError,
    LLMMessage,
    LLMResponse,
    LLMTimeoutError,
)

logger = logging.getLogger(__name__)

PROVIDER_NAME = "groq"


class GroqProvider:
    name = PROVIDER_NAME

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._settings = settings
        self._model_name = settings.groq_model
        if client is not None:
            self._client = client  # Injected (tests); duck-typed Groq client.
        else:
            try:
                from groq import Groq as GroqSDK
            except ImportError as exc:  # pragma: no cover - dependency missing
                raise LLMAuthError("groq package is not installed.") from exc
            self._client = GroqSDK(
                api_key=settings.groq_api_key,
                timeout=settings.llm_timeout_seconds,
                max_retries=0,  # retries handled by our common layer
            )

    @property
    def model(self) -> str:
        return self._model_name

    # --- core ----------------------------------------------------------------

    def _chat(self, messages: list[dict], **kwargs) -> Any:
        started = time.perf_counter()
        try:
            response = self._client.chat.completions.create(
                model=self._model_name,
                messages=messages,
                temperature=kwargs.pop("temperature", self._settings.llm_temperature),
                max_tokens=kwargs.pop(
                    "max_tokens", self._settings.llm_max_output_tokens
                ),
                timeout=kwargs.pop("timeout", self._settings.llm_timeout_seconds),
                **kwargs,
            )
        except Exception as exc:
            raise self._convert_error(exc) from exc
        latency_ms = (time.perf_counter() - started) * 1000.0
        return response, latency_ms

    def invoke(self, messages: list[LLMMessage]) -> LLMResponse:
        response, latency_ms = self._chat(self._to_openai(messages))
        text = self._extract_text(response)
        finish = getattr(getattr(response, "choices", [None])[0], "finish_reason", None)
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self._model_name,
            latency_ms=latency_ms,
            finish_reason=finish,
            raw=response,
        )

    def structured_output(
        self, schema: type[BaseModel], messages: list[LLMMessage]
    ) -> tuple[BaseModel, LLMResponse]:
        schema_hint = json.dumps(schema.model_json_schema(), separators=(",", ":"))
        openai_messages = self._to_openai(messages)
        # Reinforce the contract next to the data; system prompt already sets it.
        openai_messages.append(
            {
                "role": "user",
                "content": (
                    "Respond with a single JSON object that validates against "
                    f"this JSON Schema:\n{schema_hint}"
                ),
            }
        )
        response, latency_ms = self._chat(openai_messages, response_format={"type": "json_object"})
        text = self._extract_text(response)
        try:
            parsed = schema.model_validate_json(text)
        except ValidationError as exc:
            raise LLMBadResponseError(
                f"Groq output did not match schema {schema.__name__}."
            ) from exc
        except ValueError as exc:
            raise LLMBadResponseError("Groq returned invalid JSON.") from exc
        return parsed, LLMResponse(
            text=text,
            provider=self.name,
            model=self._model_name,
            latency_ms=latency_ms,
            raw=response,
        )

    # --- helpers --------------------------------------------------------------

    @staticmethod
    def _to_openai(messages: list[LLMMessage]) -> list[dict]:
        return [{"role": m.role, "content": m.content} for m in messages]

    @staticmethod
    def _extract_text(response: Any) -> str:
        try:
            choice = response.choices[0]
            content = choice.message.content
            return content or ""
        except (AttributeError, IndexError, TypeError) as exc:
            raise LLMBadResponseError("Groq returned no usable text.") from exc

    @staticmethod
    def _convert_error(exc: Exception) -> LLMError:
        type_name = type(exc).__name__.lower()
        message = str(exc).lower()
        status = getattr(exc, "status_code", None)
        if status in (401, 403):
            return LLMAuthError("Groq rejected the credentials.")
        if status == 429:
            return LLMAvailabilityError("Groq rate limit reached.")
        if "timeout" in message or type_name in ("apitimeouterror", "timeouterror"):
            return LLMTimeoutError("Groq timed out.")
        if "connection" in type_name or "apiconnectionerror" in type_name:
            return LLMAvailabilityError("Groq is unreachable.")
        return LLMAvailabilityError(f"Groq call failed ({type(exc).__name__}).")
