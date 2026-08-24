"""ActiQ configuration.

All runtime configuration is loaded from environment variables (optionally via
a local ``.env`` file). The active LLM provider is selected with
``LLM_PROVIDER``; only that provider's credentials are required.

The agent and services must depend on this module (or on the provider
interfaces) rather than on a concrete vendor SDK.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigError(RuntimeError):
    """Raised when configuration is invalid or incomplete."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "config.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM provider selection ---
    llm_provider: Literal["gemini", "groq"] = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    llm_fallback_enabled: bool = False
    llm_fallback_provider: Literal["gemini", "groq"] | None = None

    # --- LLM behavior ---
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_output_tokens: int = Field(default=1024, gt=0)
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_max_retries: int = Field(default=1, ge=0, le=5)

    # --- External APIs ---
    google_maps_api_key: str = ""

    # --- Persistence ---
    database_url: str = "sqlite:///./actiq.db"
    vector_store_path: str = "./data/vectorstore"

    # --- RAG ---
    rag_top_k: int = Field(default=4, gt=0)

    # --- Service settings ---
    log_level: str = "INFO"
    api_key: str = ""
    max_request_bytes: int = Field(default=65536, gt=0)
    session_ttl_minutes: int = Field(default=120, gt=0)
    bookings_enabled: bool = True

    @model_validator(mode="after")
    def _validate_provider_credentials(self) -> "Settings":
        """Fail fast if the selected provider has no API key (spec §6).

        Only the *selected* provider's key is required; both keys never are.
        """
        if self.llm_provider == "gemini" and not self.gemini_api_key.strip():
            raise ConfigError(
                "LLM_PROVIDER is 'gemini' but GEMINI_API_KEY is not set. "
                "Set GEMINI_API_KEY in .env or switch LLM_PROVIDER to 'groq'."
            )
        if self.llm_provider == "groq" and not self.groq_api_key.strip():
            raise ConfigError(
                "LLM_PROVIDER is 'groq' but GROQ_API_KEY is not set. "
                "Set GROQ_API_KEY in .env or switch LLM_PROVIDER to 'gemini'."
            )
        if self.llm_fallback_enabled:
            if not self.llm_fallback_provider:
                raise ConfigError(
                    "LLM_FALLBACK_ENABLED is true but LLM_FALLBACK_PROVIDER "
                    "is not set."
                )
            if self.llm_fallback_provider == self.llm_provider:
                raise ConfigError(
                    "LLM_FALLBACK_PROVIDER must differ from LLM_PROVIDER."
                )
        return self

    @property
    def active_model(self) -> str:
        return self.gemini_model if self.llm_provider == "gemini" else self.groq_model

    @property
    def active_api_key(self) -> str:
        return (
            self.gemini_api_key if self.llm_provider == "gemini" else self.groq_api_key
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings."""
    return Settings()
