"""Google Gemini adapter (google-genai SDK).

Implements the common ``LLMProvider`` interface. All SDK-specific behavior —
request construction, JSON schema enforcement, error/timeout conversion — is
contained here.
"""

from __future__ import annotations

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

PROVIDER_NAME = "gemini"


def _roles_to_contents(messages: list[LLMMessage]) -> tuple[str | None, list[dict]]:
    """Split messages into (system_instruction, contents)."""
    system_parts = [m.content for m in messages if m.role == "system"]
    contents: list[dict] = []
    for message in messages:
        if message.role == "system":
            continue
        role = "model" if message.role == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": message.content}]})
    return ("\n\n".join(system_parts) or None), contents


class GeminiProvider:
    name = PROVIDER_NAME

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._settings = settings
        self._model_name = settings.gemini_model
        self._timeout_ms = int(settings.llm_timeout_seconds * 1000)
        if client is not None:
            # Injected client (tests); must duck-type google.genai.Client.
            self._client = client
        else:
            try:
                from google import genai as google_genai
            except ImportError as exc:  # pragma: no cover - dependency missing
                raise LLMAuthError(
                    "google-genai package is not installed."
                ) from exc
            self._client = google_genai.Client(api_key=settings.gemini_api_key)

    @property
    def model(self) -> str:
        return self._model_name

    # --- core ---------------------------------------------------------------

    def _generate(self, messages: list[LLMMessage], config: dict) -> Any:
        started = time.perf_counter()
        try:
            response = self._client.models.generate_content(
                model=self._model_name,
                contents=config.pop("contents"),
                config=config,
            )
        except Exception as exc:  # SDK raises many exception types
            raise self._convert_error(exc) from exc
        latency_ms = (time.perf_counter() - started) * 1000.0
        return response, latency_ms

    def invoke(self, messages: list[LLMMessage]) -> LLMResponse:
        system_instruction, contents = _roles_to_contents(messages)
        config: dict[str, Any] = {
            "contents": contents,
            "temperature": self._settings.llm_temperature,
            "max_output_tokens": self._settings.llm_max_output_tokens,
            "http_options": {"timeout": self._timeout_ms},
        }
        if system_instruction:
            config["system_instruction"] = system_instruction

        response, latency_ms = self._generate(messages, config)
        text = self._extract_text(response)
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self._model_name,
            latency_ms=latency_ms,
            raw=response,
        )

    def structured_output(
        self, schema: type[BaseModel], messages: list[LLMMessage]
    ) -> tuple[BaseModel, LLMResponse]:
        system_instruction, contents = _roles_to_contents(messages)
        config: dict[str, Any] = {
            "contents": contents,
            "temperature": self._settings.llm_temperature,
            "max_output_tokens": self._settings.llm_max_output_tokens,
            "http_options": {"timeout": self._timeout_ms},
            "response_mime_type": "application/json",
        }
        json_schema = self._schema_for(schema)
        if json_schema is not None:
            config["response_schema"] = json_schema
        if system_instruction:
            config["system_instruction"] = system_instruction

        response, latency_ms = self._generate(messages, config)
        text = self._extract_text(response)
        try:
            parsed = schema.model_validate_json(_strip_code_fence(text))
        except ValidationError as exc:
            raise LLMBadResponseError(
                f"Gemini output did not match schema {schema.__name__}."
            ) from exc
        except ValueError as exc:
            raise LLMBadResponseError("Gemini returned invalid JSON.") from exc
        return parsed, LLMResponse(
            text=text,
            provider=self.name,
            model=self._model_name,
            latency_ms=latency_ms,
            raw=response,
        )

    # --- helpers -------------------------------------------------------------

    @staticmethod
    def _extract_text(response: Any) -> str:
        try:
            return response.text or ""
        except (AttributeError, ValueError) as exc:
            raise LLMBadResponseError("Gemini returned no usable text.") from exc

    def _schema_for(self, schema: type[BaseModel]) -> Any:
        """Build a Gemini response schema; fall back to prompt-only JSON."""
        try:
            from google.genai import types as genai_types

            return genai_types.Schema.from_json(schema.model_json_schema())
        except Exception:  # noqa: BLE001 - schema conversion is best-effort
            logger.debug("gemini schema conversion failed; using JSON mode only")
            return None

    def _convert_error(self, exc: Exception) -> LLMError:
        type_name = type(exc).__name__.lower()
        message = str(exc).lower()
        if "api_key" in message or "unauthenticated" in message or "permission" in message:
            return LLMAuthError("Gemini rejected the credentials.")
        if "deadline" in message or type_name in ("deadlineexceedederror", "timeouterror"):
            return LLMTimeoutError("Gemini timed out.")
        if any(
            token in message
            for token in ("429", "resource_exhausted", "rate", "unavailable", "503")
        ):
            return LLMAvailabilityError("Gemini is temporarily unavailable.")
        return LLMAvailabilityError(f"Gemini call failed ({type(exc).__name__}).")


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        first_newline = stripped.find("\n")
        if first_newline != -1:
            stripped = stripped[first_newline + 1 :]
        if stripped.rstrip().endswith("```"):
            stripped = stripped.rstrip()[:-3]
    return stripped.strip()
