"""Language model providers.

The abstraction was already here; this fills in the real implementation and
removes the silent mock fallback. The original `get_llm_client()` returned a
`MockLLMClient` whenever `llm_api_key` was empty *even with*
`LLM_PROVIDER=openai`, which would have shipped "This is a mock LLM response"
to real users with no error anywhere.
"""

from __future__ import annotations

import asyncio
import logging
import re
from abc import ABC, abstractmethod
from functools import lru_cache

import httpx

from app.config import get_settings
from app.services.retry import DEFAULT_BASE_SECONDS, backoff_seconds

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Raised when a provider cannot be reached or returns an error."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMConfigurationError(RuntimeError):
    """Raised at startup when a provider is selected but not usable."""


class LLMClient(ABC):
    """Abstraction for language model providers."""

    @abstractmethod
    async def generate(self, messages: list[dict[str, str]]) -> str:
        """Generate a completion for a provider-agnostic message list."""


class MockLLMClient(LLMClient):
    """
    Offline client used by tests and keyless local runs.

    It echoes the first context passage and emits a `[1]` citation so the
    citation mapper, the grounded flag, and the frontend rendering are all
    genuinely exercised without a key. A client that returned inert prose would
    let a broken citation pipeline pass every test.
    """

    _CONTEXT_ENTRY = re.compile(r"^\[(\d+)\]\s*(?P<label>.+)$", re.MULTILINE)

    async def generate(self, messages: list[dict[str, str]]) -> str:
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        question = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"), ""
        )

        entries = self._CONTEXT_ENTRY.findall(system)
        if not entries:
            return (
                f"[mock] No TRA document matched \"{question}\". "
                "Configure LLM_PROVIDER and an API key for real generation."
            )

        label = entries[0][1].strip()
        return (
            f"[mock] Based on the knowledge base, the most relevant passage for "
            f"\"{question}\" is {label} [1]. Configure LLM_PROVIDER and an API key "
            "for real generation."
        )


class OpenAICompatibleLLMClient(LLMClient):
    """Chat-completions client for OpenAI and OpenAI-compatible gateways."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "",
        timeout_seconds: float = 30.0,
        max_retries: int = 1,
        max_output_tokens: int = 700,
        temperature: float = 0.2,
        retry_base_seconds: float = DEFAULT_BASE_SECONDS,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise LLMConfigurationError("OpenAICompatibleLLMClient requires an API key")

        self.api_key = api_key
        self.model = model
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.retry_base_seconds = retry_base_seconds
        self._transport = transport

    async def generate(self, messages: list[dict[str, str]]) -> str:
        if not messages:
            raise LLMError("Cannot generate from an empty message list")

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        last_error: LLMError | None = None

        async with httpx.AsyncClient(
            timeout=self.timeout_seconds, transport=self._transport
        ) as client:
            for attempt in range(self.max_retries + 1):
                try:
                    response = await client.post(
                        f"{self.base_url}/chat/completions", json=payload, headers=headers
                    )
                except httpx.TimeoutException as exc:
                    last_error = LLMError(f"LLM request timed out: {exc}")
                except httpx.HTTPError as exc:
                    last_error = LLMError(f"LLM request failed: {exc}")
                else:
                    if response.status_code < 300:
                        return self._parse(response.json())

                    # A 4xx other than rate limiting is a bad request or bad
                    # credentials; retrying spends money to fail again.
                    if response.status_code < 500 and response.status_code != 429:
                        raise LLMError(
                            f"LLM provider returned {response.status_code}",
                            status_code=response.status_code,
                        )
                    last_error = LLMError(
                        f"LLM provider returned {response.status_code}",
                        status_code=response.status_code,
                    )

                if attempt < self.max_retries:
                    await asyncio.sleep(
                        backoff_seconds(attempt, self.retry_base_seconds)
                    )

        raise last_error or LLMError("LLM request failed")

    def _parse(self, body: dict) -> str:
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected LLM response shape: {exc}") from exc

        if not isinstance(content, str) or not content.strip():
            raise LLMError("LLM returned an empty completion")
        return content.strip()


@lru_cache
def get_llm_client() -> LLMClient:
    settings = get_settings()
    provider = (settings.llm_provider or "mock").strip().lower()

    if provider in {"", "mock", "demo"}:
        return MockLLMClient()

    if provider in {"openai", "openai_compatible", "compatible"}:
        if not settings.llm_api_key:
            # Deliberately not a silent fallback to mock: shipping placeholder
            # prose to real users is a worse failure than refusing to start.
            raise LLMConfigurationError(
                f"LLM_PROVIDER={settings.llm_provider} requires an API key. "
                "Set OPENAI_API_KEY (or LLM_API_KEY) in backend/.env, or use "
                "LLM_PROVIDER=mock for a keyless demo."
            )
        return OpenAICompatibleLLMClient(
            api_key=settings.llm_api_key,
            model=settings.llm_model or "gpt-4o-mini",
            base_url=settings.llm_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            max_output_tokens=settings.llm_max_output_tokens,
            temperature=settings.llm_temperature,
            retry_base_seconds=settings.retry_base_seconds,
        )

    raise LLMConfigurationError(
        f"Unknown LLM_PROVIDER {settings.llm_provider!r}. Use 'mock' or 'openai'."
    )
