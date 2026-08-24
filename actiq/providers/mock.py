"""Mock LLM provider used in tests and offline mode.

Implements the exact same interface as Gemini/Groq providers. In offline
mode (no API key configured) the application can run fully without any LLM
because answer composition has a deterministic template fallback.
"""

from __future__ import annotations

import json

from pydantic import BaseModel, ValidationError

from actiq.providers.llm import LLMBadResponseError, LLMMessage, LLMResponse


class MockLLMProvider:
    name = "mock"

    def __init__(
        self,
        reply: str | None = None,
        structured_reply: dict | str | None = None,
        fail_times: int = 0,
    ) -> None:
        self.model = "mock-model"
        self._reply = reply
        self._structured_reply = structured_reply
        self.calls: list[list[LLMMessage]] = []
        self.structured_calls: list[type[BaseModel]] = []
        self._remaining_failures = fail_times

    def _maybe_fail(self) -> None:
        if self._remaining_failures > 0:
            self._remaining_failures -= 1
            from actiq.providers.llm import LLMAvailabilityError

            raise LLMAvailabilityError("mock provider induced failure")

    def invoke(self, messages: list[LLMMessage]) -> LLMResponse:
        self.calls.append(list(messages))
        self._maybe_fail()
        text = self._reply if self._reply is not None else "Mock answer."
        return LLMResponse(text=text, provider=self.name, model=self.model)

    def structured_output(
        self, schema: type[BaseModel], messages: list[LLMMessage]
    ) -> tuple[BaseModel, LLMResponse]:
        self.calls.append(list(messages))
        self.structured_calls.append(schema)
        self._maybe_fail()
        payload = self._structured_reply
        if payload is None:
            # Echo a minimal valid instance using schema defaults where possible.
            payload = {"answer": "Mock structured answer."}
        raw = json.dumps(payload) if isinstance(payload, dict) else payload
        try:
            parsed = schema.model_validate_json(raw)
        except ValidationError as exc:
            raise LLMBadResponseError("mock structured reply invalid") from exc
        return parsed, LLMResponse(
            text=raw, provider=self.name, model=self.model
        )
