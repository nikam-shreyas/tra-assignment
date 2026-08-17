"""Dense retrieval over the local Markdown knowledge base.

Documents are chunked on `##` headings, embedded once, and searched by cosine
similarity. There is deliberately no keyword scoring path: a TF-IDF
implementation was built first and measured against the same query set, and it
could not separate in-scope from out-of-scope questions at all (a junk query
scored 0.884 while a legitimate one scored 0.127). Embeddings separate the two
sets with a clear margin, which is what makes the scope gate in api/chat.py a
defensible control rather than a guess.

An embedding provider is therefore required to run the app. `get_embedder()`
fails loudly when one is not configured rather than quietly degrading, because a
silently degraded retriever produces confident, ungrounded answers.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.config import get_settings
from app.services.chunking import Chunk, Document, chunk_document, load_document
from app.services.embeddings import Embedder, EmbeddingError, get_embedder
from app.services.text import tokenize
from app.services.vectorstore import (
    InMemoryVectorStore,
    fingerprint,
    load_cache,
    save_cache,
)

logger = logging.getLogger(__name__)


class EmptyKnowledgeBaseError(RuntimeError):
    """Raised when the configured documents directory yields no chunks."""


class RetrievalUnavailableError(RuntimeError):
    """Raised when the knowledge base cannot be searched at all."""


@dataclass(frozen=True)
class RetrievalResult:
    chunk: Chunk
    score: float

    @property
    def document_id(self) -> str:
        return self.chunk.doc_id


class KnowledgeBase:
    """Loads and chunks the Markdown corpus. Backend-agnostic."""

    def __init__(self, documents_dir: str | Path) -> None:
        self.documents_dir = Path(documents_dir)
        self._documents: list[Document] = []
        self._chunks: list[Chunk] = []
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return

        if not self.documents_dir.exists():
            raise EmptyKnowledgeBaseError(
                f"Knowledge base directory does not exist: {self.documents_dir}"
            )

        documents: list[Document] = []
        chunks: list[Chunk] = []
        for path in sorted(self.documents_dir.glob("*.md")):
            document = load_document(path)
            documents.append(document)
            chunks.extend(chunk_document(document))

        if not chunks:
            raise EmptyKnowledgeBaseError(
                f"No knowledge-base chunks loaded from {self.documents_dir}. "
                "The assistant cannot ground any answer without documents."
            )

        self._documents = documents
        self._chunks = chunks
        self._loaded = True
        logger.info(
            "Loaded %d chunks from %d documents (%s)",
            len(chunks),
            len(documents),
            self.documents_dir,
        )

    @property
    def documents(self) -> list[Document]:
        self.load()
        return self._documents

    @property
    def chunks(self) -> list[Chunk]:
        self.load()
        return self._chunks


class Retriever:
    """Cosine-similarity search over chunk embeddings."""

    def __init__(
        self,
        knowledge_base: KnowledgeBase,
        embedder: Embedder,
        cache_path: Path | None = None,
    ) -> None:
        self._kb = knowledge_base
        self._embedder = embedder
        self._cache_path = cache_path
        self._store = InMemoryVectorStore()
        self._by_id: dict[str, Chunk] = {}
        self._ready = False
        self._lock = asyncio.Lock()

    @property
    def documents(self) -> list[Document]:
        return self._kb.documents

    @property
    def chunks(self) -> list[Chunk]:
        return self._kb.chunks

    @property
    def is_ready(self) -> bool:
        return self._ready

    async def ensure_ready(self) -> None:
        """Build or restore the vector index. Safe to await concurrently."""
        if self._ready:
            return

        async with self._lock:
            if self._ready:
                return

            chunks = self._kb.chunks
            self._by_id = {chunk.id: chunk for chunk in chunks}
            texts = {chunk.id: _embedding_text(chunk) for chunk in chunks}
            expected = fingerprint(self._embedder.model_id, texts)

            if self._cache_path is not None:
                cached = load_cache(self._cache_path, expected)
                if cached is not None and set(cached) == set(texts):
                    self._store.add_many(cached)
                    self._ready = True
                    logger.info("Restored %d cached embeddings (no API calls).", len(cached))
                    return

            ordered_ids = list(texts)
            try:
                vectors = await self._embedder.embed([texts[cid] for cid in ordered_ids])
            except EmbeddingError as exc:
                raise RetrievalUnavailableError(
                    f"Could not embed the knowledge base: {exc}"
                ) from exc

            built = dict(zip(ordered_ids, vectors))
            self._store.add_many(built)
            if self._cache_path is not None:
                save_cache(
                    self._cache_path,
                    model_id=self._embedder.model_id,
                    expected_fingerprint=expected,
                    vectors=built,
                )
            self._ready = True
            logger.info("Embedded %d chunks with %s.", len(built), self._embedder.model_id)

    async def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """
        Return the closest chunks to `query`, best first.

        An empty, whitespace-only, or stopword-only query returns nothing.
        Embedding such a query would still yield a nearest neighbour with a
        plausible-looking score, so the guard has to happen before the vector
        search rather than after it.
        """
        await self.ensure_ready()

        if top_k <= 0 or not tokenize(query):
            return []

        try:
            query_vector = await self._embedder.embed_one(query)
        except EmbeddingError as exc:
            raise RetrievalUnavailableError(f"Could not embed the query: {exc}") from exc

        matches = self._store.search(query_vector, top_k)
        return [
            RetrievalResult(chunk=self._by_id[match.key], score=match.score)
            for match in matches
            if match.key in self._by_id
        ]


def _embedding_text(chunk: Chunk) -> str:
    """What actually gets embedded: title and heading give the body its context."""
    return f"{chunk.doc_title}\n{chunk.heading}\n\n{chunk.text}"


@lru_cache
def get_knowledge_base() -> KnowledgeBase:
    knowledge_base = KnowledgeBase(get_settings().documents_path)
    knowledge_base.load()
    return knowledge_base


@lru_cache
def get_retriever() -> Retriever:
    settings = get_settings()
    return Retriever(
        knowledge_base=get_knowledge_base(),
        embedder=get_embedder(),
        cache_path=settings.embedding_cache_file,
    )
