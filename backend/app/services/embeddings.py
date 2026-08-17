"""Embedding providers.

Mirrors the `LLMClient` abstraction already in the codebase: an ABC, a real
HTTP implementation, and a deterministic offline stand-in. The stand-in is not
decoration — it lets the whole retrieval path be unit-tested without a key, a
network, or a bill.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
from abc import ABC, abstractmethod
from functools import lru_cache

import httpx

from app.config import get_settings
from app.services.retry import DEFAULT_BASE_SECONDS, backoff_seconds

logger = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    """Raised when an embedding provider cannot be reached or returns an error."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def l2_normalize(vector: list[float]) -> list[float]:
    """Scale a vector to unit length so cosine similarity reduces to a dot product."""
    magnitude = math.sqrt(sum(component * component for component in vector))
    if magnitude == 0.0:
        return vector
    return [component / magnitude for component in vector]


class Embedder(ABC):
    """Turns text into unit-length vectors."""

    model_id: str
    dimensions: int

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts, preserving input order."""

    async def embed_one(self, text: str) -> list[float]:
        vectors = await self.embed([text])
        return vectors[0]


class HashingEmbedder(Embedder):
    """
    Deterministic offline embedder. **Test double only — never a production path.**

    Hashes tokens into a fixed-width bag of features. It is semantically blind
    (it cannot match "settle" to "compromise"), so it must not stand in for a
    real provider at runtime: doing so would produce confident answers grounded
    in near-random chunks. Its purpose is to give the vector-store and retrieval
    layers the same shape of input the real provider produces, so those layers
    are genuinely exercised without a network or a key.
    """

    model_id = "hashing-256"
    dimensions = 256

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions
        self.model_id = f"hashing-{dimensions}"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        from app.services.text import tokenize

        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for token in tokenize(text):
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "big") % self.dimensions
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vector[index] += sign
            vectors.append(l2_normalize(vector))
        return vectors


class OpenAIEmbedder(Embedder):
    """OpenAI-compatible `/embeddings` client."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = "",
        timeout_seconds: float = 30.0,
        batch_size: int = 64,
        max_retries: int = 3,
        retry_base_seconds: float = DEFAULT_BASE_SECONDS,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("OpenAIEmbedder requires an API key")

        self.api_key = api_key
        self.model_id = model
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.batch_size = max(1, batch_size)
        self.max_retries = max(0, max_retries)
        self.retry_base_seconds = retry_base_seconds
        self._transport = transport
        # Filled in from the first successful response rather than hardcoded, so
        # switching models does not require a code change.
        self.dimensions = 0

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        vectors: list[list[float]] = []
        async with httpx.AsyncClient(
            timeout=self.timeout_seconds, transport=self._transport
        ) as client:
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                vectors.extend(await self._embed_batch(client, batch))
        return vectors

    async def _embed_batch(
        self, client: httpx.AsyncClient, batch: list[str]
    ) -> list[list[float]]:
        payload = {"model": self.model_id, "input": batch}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                response = await client.post(
                    f"{self.base_url}/embeddings", json=payload, headers=headers
                )
            except httpx.TimeoutException as exc:
                last_error = EmbeddingError(f"Embedding request timed out: {exc}")
            except httpx.HTTPError as exc:
                last_error = EmbeddingError(f"Embedding request failed: {exc}")
            else:
                if response.status_code < 300:
                    return self._parse(response.json(), expected=len(batch))

                # 4xx is a bad request or a bad key; retrying cannot help.
                if response.status_code < 500 and response.status_code != 429:
                    raise EmbeddingError(
                        f"Embedding provider returned {response.status_code}",
                        status_code=response.status_code,
                    )
                last_error = EmbeddingError(
                    f"Embedding provider returned {response.status_code}",
                    status_code=response.status_code,
                )

            if attempt < self.max_retries:
                await asyncio.sleep(backoff_seconds(attempt, self.retry_base_seconds))

        raise last_error or EmbeddingError("Embedding request failed")

    def _parse(self, body: dict, *, expected: int) -> list[list[float]]:
        try:
            entries = sorted(body["data"], key=lambda item: item["index"])
            vectors = [list(entry["embedding"]) for entry in entries]
        except (KeyError, TypeError) as exc:
            raise EmbeddingError(f"Unexpected embedding response shape: {exc}") from exc

        if len(vectors) != expected:
            raise EmbeddingError(
                f"Embedding provider returned {len(vectors)} vectors for {expected} inputs"
            )

        if vectors and not self.dimensions:
            self.dimensions = len(vectors[0])
        return [l2_normalize(vector) for vector in vectors]


class EmbeddingProviderNotConfiguredError(RuntimeError):
    """Raised at startup when no embedding provider is configured."""


@lru_cache
def get_embedder() -> Embedder:
    """
    Build the configured embedder.

    Fails loudly when no provider is configured. Retrieval is the only thing
    grounding this assistant's answers, so a missing provider is a startup
    error, not something to paper over with a semantically blind stand-in.
    """
    settings = get_settings()

    if not settings.has_embedding_credentials:
        raise EmbeddingProviderNotConfiguredError(
            "No embedding provider is configured. Set LLM_PROVIDER=openai (or "
            "EMBEDDING_PROVIDER) together with OPENAI_API_KEY in backend/.env. "
            "The assistant cannot ground answers without embeddings."
        )

    return OpenAIEmbedder(
        api_key=settings.embedding_api_key,
        model=settings.embedding_model,
        base_url=settings.embedding_base_url,
        timeout_seconds=settings.embedding_timeout_seconds,
        batch_size=settings.embedding_batch_size,
        max_retries=settings.embedding_max_retries,
        retry_base_seconds=settings.retry_base_seconds,
    )
