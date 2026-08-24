"""Factory for LLM providers (spec §6 provider selection).

Selection is configuration-driven; unsupported values fail fast with a clear
configuration error. An explicit ``provider`` argument exists for tests and
the opt-in fallback path.
"""

from __future__ import annotations

import logging

from actiq.config import Settings
from actiq.providers.llm import LLMAuthError, LLMProvider, retry_transient

logger = logging.getLogger(__name__)


def build_llm_provider(settings: Settings, provider: str | None = None) -> LLMProvider:
    selected = (provider or settings.llm_provider).lower()
    if selected == "gemini":
        from actiq.providers.gemini import GeminiProvider

        return GeminiProvider(settings)
    if selected == "groq":
        from actiq.providers.groq import GroqProvider

        return GroqProvider(settings)
    raise LLMAuthError(
        f"Unsupported LLM_PROVIDER {selected!r}. Supported values: gemini, groq."
    )


def build_primary_and_fallback(
    settings: Settings,
) -> tuple[LLMProvider | None, LLMProvider | None]:
    """Return (primary, fallback|None). Never raises for missing SDKs at import.

    Raises only on genuine misconfiguration (unknown provider name).
    """
    try:
        primary: LLMProvider | None = build_llm_provider(settings)
    except Exception as exc:
        logger.error("primary LLM provider failed to initialise: %s", type(exc).__name__)
        raise
    fallback: LLMProvider | None = None
    if settings.llm_fallback_enabled and settings.llm_fallback_provider:
        try:
            fallback = build_llm_provider(settings, settings.llm_fallback_provider)
            logger.info(
                "LLM fallback enabled via provider=%s", settings.llm_fallback_provider
            )
        except Exception as exc:  # noqa: BLE001 - fallback must not kill startup
            logger.warning(
                "LLM fallback provider unavailable: %s", type(exc).__name__
            )
    return primary, fallback


__all__ = [
    "build_llm_provider",
    "build_primary_and_fallback",
    "retry_transient",
]
