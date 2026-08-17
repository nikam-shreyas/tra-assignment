"""In-memory vector store with a disk-backed cache.

45 chunks x 1536 dimensions is ~69k multiply-adds per query, which plain Python
answers in well under a millisecond. A vector database would add infrastructure
without buying anything at this size; the interface below is narrow enough that
swapping one in later touches only this file.

Vectors are stored pre-normalised, so cosine similarity is a plain dot product.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

CACHE_VERSION = 1


@dataclass(frozen=True)
class VectorMatch:
    key: str
    score: float


class InMemoryVectorStore:
    """Flat cosine-similarity index over unit-length vectors."""

    def __init__(self) -> None:
        self._keys: list[str] = []
        self._vectors: list[list[float]] = []
        self._dimensions: int | None = None

    def __len__(self) -> int:
        return len(self._keys)

    @property
    def dimensions(self) -> int | None:
        return self._dimensions

    def add(self, key: str, vector: list[float]) -> None:
        if self._dimensions is None:
            self._dimensions = len(vector)
        elif len(vector) != self._dimensions:
            raise ValueError(
                f"Vector for {key!r} has {len(vector)} dimensions, expected {self._dimensions}"
            )
        self._keys.append(key)
        self._vectors.append(vector)

    def add_many(self, items: dict[str, list[float]]) -> None:
        for key, vector in items.items():
            self.add(key, vector)

    def search(self, query: list[float], top_k: int) -> list[VectorMatch]:
        """Return the `top_k` closest entries, best first."""
        if top_k <= 0 or not self._keys:
            return []
        if self._dimensions is not None and len(query) != self._dimensions:
            raise ValueError(
                f"Query has {len(query)} dimensions, index has {self._dimensions}"
            )

        matches = [
            VectorMatch(key=key, score=_dot(query, vector))
            for key, vector in zip(self._keys, self._vectors)
        ]
        # Ties break on key so results are stable across runs and processes.
        matches.sort(key=lambda match: (-match.score, match.key))
        return matches[:top_k]

    def to_dict(self) -> dict[str, list[float]]:
        return dict(zip(self._keys, self._vectors))


def _dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def fingerprint(model_id: str, items: dict[str, str]) -> str:
    """
    Identity of a specific corpus embedded by a specific model.

    Any edit to a document, any added or removed chunk, or any model change
    produces a different fingerprint, which invalidates the cache automatically.
    """
    digest = hashlib.sha256()
    digest.update(f"v{CACHE_VERSION}\x00{model_id}\x00".encode("utf-8"))
    for key in sorted(items):
        digest.update(key.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(items[key].encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def load_cache(path: Path, expected_fingerprint: str) -> dict[str, list[float]] | None:
    """Return cached vectors when they match the corpus, otherwise None."""
    if not path.exists():
        return None

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        # A corrupt cache must never take the app down — re-embedding is a
        # recoverable cost, a crash on startup is not.
        logger.warning("Ignoring unreadable embedding cache at %s: %s", path, exc)
        return None

    if payload.get("fingerprint") != expected_fingerprint:
        logger.info("Embedding cache is stale; documents or model changed.")
        return None

    vectors = payload.get("vectors")
    if not isinstance(vectors, dict) or not vectors:
        logger.warning("Embedding cache at %s has no usable vectors.", path)
        return None

    return {key: list(value) for key, value in vectors.items()}


def save_cache(
    path: Path, *, model_id: str, expected_fingerprint: str, vectors: dict[str, list[float]]
) -> None:
    """Persist vectors so a restart neither re-embeds nor re-bills."""
    payload = {
        "version": CACHE_VERSION,
        "model": model_id,
        "fingerprint": expected_fingerprint,
        "vectors": vectors,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write-then-rename so an interrupted write cannot leave a half-file that
        # later reads as valid JSON.
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload), encoding="utf-8")
        temporary.replace(path)
    except OSError as exc:
        logger.warning("Could not write embedding cache to %s: %s", path, exc)
