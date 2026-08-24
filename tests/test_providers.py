"""Provider adapter tests (spec §6).

Both Gemini and Groq adapters are tested against mocked SDK clients and must
conform to the common LLM interface: request construction, structured output,
error conversion, timeout handling.
"""

import pytest
from pydantic import BaseModel

from actiq.config import Settings
from actiq.providers.gemini import GeminiProvider
from actiq.providers.groq import GroqProvider
from actiq.providers.llm import (
    LLMAuthError,
    LLMAvailabilityError,
    LLMMessage,
    LLMTimeoutError,
)
from actiq.providers.mock import MockLLMProvider


class SampleSchema(BaseModel):
    answer: str


def _settings(provider: str) -> Settings:
    return Settings(
        llm_provider=provider,
        gemini_api_key="g-key" if provider == "gemini" else "",
        groq_api_key="q-key" if provider == "groq" else "",
    )


# --- shared contract ---------------------------------------------------------


@pytest.mark.parametrize("provider_cls,provider_name", [
    (GeminiProvider, "gemini"),
    (GroqProvider, "groq"),
])
class TestCommonInterface:
    def test_has_required_capabilities(self, provider_cls, provider_name):
        provider = self._build(provider_cls, provider_name)
        assert hasattr(provider, "invoke")
        assert hasattr(provider, "structured_output")
        assert provider.name == provider_name

    def test_invoke_returns_response(self, provider_cls, provider_name):
        provider = self._build(provider_cls, provider_name)
        response = provider.invoke([LLMMessage(role="user", content="hi")])
        assert response.provider == provider_name
        assert isinstance(response.text, str)

    def test_structured_output_validates(self, provider_cls, provider_name):
        provider = self._build(provider_cls, provider_name)
        parsed, response = provider.structured_output(
            SampleSchema, [LLMMessage(role="user", content="hi")]
        )
        assert isinstance(parsed, SampleSchema)
        assert parsed.answer
        assert response.provider == provider_name

    def test_timeout_converted(self, provider_cls, provider_name):
        provider = self._build(provider_cls, provider_name, fail_mode="timeout")
        with pytest.raises(LLMTimeoutError):
            provider.invoke([LLMMessage(role="user", content="hi")])

    def test_availability_error_converted(self, provider_cls, provider_name):
        provider = self._build(provider_cls, provider_name, fail_mode="rate_limit")
        with pytest.raises(LLMAvailabilityError):
            provider.invoke([LLMMessage(role="user", content="hi")])

    def test_auth_error_converted(self, provider_cls, provider_name):
        provider = self._build(provider_cls, provider_name, fail_mode="auth")
        with pytest.raises(LLMAuthError):
            provider.invoke([LLMMessage(role="user", content="hi")])

    # -- helpers ------------------------------------------------------------

    def _build(self, provider_cls, provider_name, fail_mode=None):
        if provider_cls is GeminiProvider:
            client = _FakeGeminiClient(fail_mode=fail_mode)
            return GeminiProvider(_settings("gemini"), client=client)
        client = _FakeGroqClient(fail_mode=fail_mode)
        return GroqProvider(_settings("groq"), client=client)


# --- fake SDK surfaces --------------------------------------------------------


class _FakeGeminiResponse:
    def __init__(self, text):
        self.text = text


class _GeminiModelsAPI:
    def __init__(self, fail_mode=None):
        self.fail_mode = fail_mode
        self.last_config = None
        self.last_contents = None

    def generate_content(self, *, model, contents, config):
        self.last_config = config
        self.last_contents = contents
        if self.fail_mode == "timeout":
            raise TimeoutError("deadline exceeded")
        if self.fail_mode == "rate_limit":
            raise RuntimeError("429 resource_exhausted")
        if self.fail_mode == "auth":
            raise RuntimeError("API key not valid unauthenticated")
        wants_json = getattr(config, "response_mime_type", None) or (
            isinstance(config, dict) and config.get("response_mime_type")
        )
        if wants_json:
            return _FakeGeminiResponse('{"answer": "gemini says hi"}')
        return _FakeGeminiResponse("gemini plain reply")


class _FakeGeminiClient:
    def __init__(self, fail_mode=None):
        self.models = _GeminiModelsAPI(fail_mode)


class _FakeGroqCompletions:
    def __init__(self, fail_mode=None):
        self.fail_mode = fail_mode
        self.last_kwargs = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        if self.fail_mode == "timeout":
            raise TimeoutError("Request timed out: deadline exceeded")
        if self.fail_mode == "rate_limit":
            error = RuntimeError("429 too many requests")
            error.status_code = 429
            raise error
        if self.fail_mode == "auth":
            error = RuntimeError("invalid api key")
            error.status_code = 401
            raise error

        class _Message:
            content = '{"answer": "groq says hi"}' if kwargs.get(
                "response_format"
            ) else "groq plain reply"

        class _Choice:
            message = _Message()
            finish_reason = "stop"

        class _Response:
            choices = [_Choice()]

        return _Response()


class _FakeGroqChat:
    def __init__(self, fail_mode=None):
        self.completions = _FakeGroqCompletions(fail_mode)


class _FakeGroqClient:
    def __init__(self, fail_mode=None):
        self.chat = _FakeGroqChat(fail_mode)


# --- request-construction specifics --------------------------------------------


def test_gemini_system_instruction_and_schema_requested():
    client = _FakeGeminiClient()
    provider = GeminiProvider(_settings("gemini"), client=client)
    messages = [LLMMessage(role="system", content="sys"), LLMMessage(role="user", content="u")]
    provider.invoke(messages)
    config = client.models.last_config
    assert config["system_instruction"] == "sys"
    assert config["temperature"] == _settings("gemini").llm_temperature

    provider.structured_output(SampleSchema, messages)
    json_config = client.models.last_config
    assert json_config.get("response_mime_type") == "application/json"


def test_groq_sends_model_and_messages():
    client = _FakeGroqClient()
    provider = GroqProvider(_settings("groq"), client=client)
    provider.invoke([LLMMessage(role="user", content="hello")])
    kwargs = client.chat.completions.last_kwargs
    assert kwargs["model"] == _settings("groq").groq_model
    assert kwargs["messages"][0]["role"] == "user"

    provider.structured_output(SampleSchema, [LLMMessage(role="user", content="x")])
    structured_kwargs = client.chat.completions.last_kwargs
    assert structured_kwargs["response_format"] == {"type": "json_object"}
    assert "JSON Schema" in structured_kwargs["messages"][-1]["content"]


# --- mock provider / factory ----------------------------------------------------


def test_mock_provider_structured_roundtrip():
    mock = MockLLMProvider(structured_reply={"answer": "mocked"})
    parsed, response = mock.structured_output(
        SampleSchema, [LLMMessage(role="user", content="?")]
    )
    assert parsed.answer == "mocked"
    assert response.provider == "mock"


def test_factory_selects_provider_from_settings(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k1")
    from actiq.providers.factory import build_llm_provider

    provider = build_llm_provider(Settings(llm_provider="gemini", gemini_api_key="k1"))
    assert provider.name == "gemini"

    provider = build_llm_provider(Settings(llm_provider="groq", groq_api_key="k2"))
    assert provider.name == "groq"


def test_factory_rejects_unknown_provider():
    from actiq.providers.factory import build_llm_provider
    from actiq.providers.llm import LLMError

    with pytest.raises(LLMError):
        build_llm_provider(Settings(llm_provider="gemini", gemini_api_key="k"), "bogus")
