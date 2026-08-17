from __future__ import annotations

from abc import ABC, abstractmethod
from functools import lru_cache

from app.config import get_settings


class LLMClient(ABC):
    """Abstraction for language model providers."""

    @abstractmethod
    async def generate(self, prompt: str) -> str:
        """Generate a completion for the given prompt."""


class MockLLMClient(LLMClient):
    """Demo client that works without credentials."""

    async def generate(self, prompt: str) -> str:
        return (
            "This is a mock LLM response for local development. "
            "Configure an LLM provider via environment variables to enable real generation.\n\n"
            f"Received prompt length: {len(prompt)} characters."
        )


class OpenAICompatibleLLMClient(LLMClient):
    """
    Minimal stub for an OpenAI-compatible HTTP API.

    Candidates should complete request handling, error handling, and timeouts.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "",
        timeout_seconds: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/") if base_url else "https://api.openai.com/v1"
        self.timeout_seconds = timeout_seconds

    async def generate(self, prompt: str) -> str:
        # TODO: Implement LLM-backed response generation against an OpenAI-compatible API
        raise NotImplementedError(
            "OpenAI-compatible LLM client is not implemented yet. "
            "Use LLM_PROVIDER=mock or implement generate()."
        )


@lru_cache
def get_llm_client() -> LLMClient:
    settings = get_settings()
    provider = (settings.llm_provider or "mock").strip().lower()

    if provider in {"", "mock", "demo"}:
        return MockLLMClient()

    if provider in {"openai", "openai_compatible", "compatible"}:
        if not settings.llm_api_key:
            # Fall back to mock when credentials are missing so local demos still work.
            return MockLLMClient()
        return OpenAICompatibleLLMClient(
            api_key=settings.llm_api_key,
            model=settings.llm_model or "gpt-4o-mini",
            base_url=settings.llm_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
        )

    # Unknown provider: prefer a working demo over a hard failure at startup.
    return MockLLMClient()
