"""T3 — dense retrieval.

Split into two layers:

* Offline tests use `HashingEmbedder`, run with no network and no key, and cover
  the mechanics: ordering, guards, caching, top_k handling, error propagation.
* The calibration tests hit the real provider and are skipped unless credentials
  are present. They are what stop the relevance thresholds from drifting.
"""

from __future__ import annotations

import json

import pytest

from app.config import Settings, get_settings
from app.services.embeddings import (
    EmbeddingError,
    Embedder,
    HashingEmbedder,
    get_embedder,
)
from app.services.retrieval import (
    EmptyKnowledgeBaseError,
    KnowledgeBase,
    Retriever,
    RetrievalUnavailableError,
)
from tests.fixtures.scope_queries import EMPTY_SIGNAL, IN_SCOPE, OUT_OF_SCOPE

# pytest.ini sets asyncio_mode = auto, so async tests need no marker and sync
# tests in this module must not inherit one.
LIVE = get_settings().has_embedding_credentials
requires_live = pytest.mark.skipif(
    not LIVE, reason="no embedding credentials configured"
)


@pytest.fixture
def knowledge_base():
    return KnowledgeBase(get_settings().documents_path)


@pytest.fixture
def offline_retriever(knowledge_base):
    """Retriever backed by the deterministic offline embedder, no disk cache."""
    return Retriever(knowledge_base, HashingEmbedder(), cache_path=None)


class ExplodingEmbedder(Embedder):
    model_id = "exploding"
    dimensions = 8

    async def embed(self, texts):
        raise EmbeddingError("provider is down")


class CountingEmbedder(HashingEmbedder):
    """Hashing embedder that records how many batches it was asked to embed."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    async def embed(self, texts):
        self.calls += 1
        return await super().embed(texts)


class TestKnowledgeBase:
    def test_loads_the_packaged_corpus(self, knowledge_base):
        assert len(knowledge_base.documents) == 6
        assert len(knowledge_base.chunks) > 20

    def test_missing_directory_raises(self, tmp_path):
        with pytest.raises(EmptyKnowledgeBaseError):
            KnowledgeBase(tmp_path / "does-not-exist").load()

    def test_empty_directory_raises(self, tmp_path):
        # The original code returned an empty list here and started cleanly,
        # so the app answered every question with no sources and no warning.
        with pytest.raises(EmptyKnowledgeBaseError):
            KnowledgeBase(tmp_path).load()

    def test_load_is_idempotent(self, knowledge_base):
        knowledge_base.load()
        first = knowledge_base.chunks
        knowledge_base.load()
        assert knowledge_base.chunks is first


class TestRetrieveMechanics:
    async def test_returns_requested_number_of_results(self, offline_retriever):
        assert len(await offline_retriever.retrieve("payment plan", top_k=3)) == 3

    async def test_results_are_ordered_by_descending_score(self, offline_retriever):
        results = await offline_retriever.retrieve("payment plan", top_k=5)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    @pytest.mark.parametrize("query", EMPTY_SIGNAL)
    async def test_signalless_queries_return_nothing(self, offline_retriever, query):
        # Embedding these would still return a nearest neighbour with a
        # plausible score, which would let junk through the scope gate.
        assert await offline_retriever.retrieve(query, top_k=4) == []

    async def test_top_k_zero_and_negative_return_nothing(self, offline_retriever):
        assert await offline_retriever.retrieve("payment plan", top_k=0) == []
        assert await offline_retriever.retrieve("payment plan", top_k=-1) == []

    async def test_top_k_larger_than_corpus_is_clamped(self, offline_retriever):
        results = await offline_retriever.retrieve("payment plan", top_k=10_000)
        assert len(results) == len(offline_retriever.chunks)

    async def test_results_are_deterministic(self, offline_retriever):
        first = await offline_retriever.retrieve("payment plan", top_k=4)
        second = await offline_retriever.retrieve("payment plan", top_k=4)
        assert [r.chunk.id for r in first] == [r.chunk.id for r in second]

    async def test_every_result_maps_to_a_real_chunk(self, offline_retriever):
        known = {c.id for c in offline_retriever.chunks}
        for result in await offline_retriever.retrieve("penalties", top_k=4):
            assert result.chunk.id in known
            assert result.document_id == result.chunk.doc_id

    async def test_concurrent_first_use_builds_the_index_once(self, knowledge_base):
        import asyncio

        embedder = CountingEmbedder()
        retriever = Retriever(knowledge_base, embedder, cache_path=None)
        await asyncio.gather(*(retriever.retrieve("payment plan", 2) for _ in range(5)))
        # One batched call to index the corpus, plus one per query.
        assert embedder.calls == 6


class TestFailureHandling:
    async def test_index_build_failure_raises_retrieval_unavailable(self, knowledge_base):
        retriever = Retriever(knowledge_base, ExplodingEmbedder(), cache_path=None)
        with pytest.raises(RetrievalUnavailableError):
            await retriever.retrieve("payment plan", 4)

    async def test_missing_provider_fails_loudly_rather_than_degrading(self, monkeypatch):
        from app.services.embeddings import EmbeddingProviderNotConfiguredError

        monkeypatch.setattr(
            "app.services.embeddings.get_settings",
            lambda: Settings(llm_provider="mock", llm_api_key="", embedding_api_key=""),
        )
        get_embedder.cache_clear()
        with pytest.raises(EmbeddingProviderNotConfiguredError):
            get_embedder()
        get_embedder.cache_clear()


class TestEmbeddingCache:
    async def test_second_build_reuses_the_cache(self, knowledge_base, tmp_path):
        cache = tmp_path / "embeddings.json"

        first = CountingEmbedder()
        await Retriever(knowledge_base, first, cache_path=cache).ensure_ready()
        assert first.calls == 1
        assert cache.exists()

        second = CountingEmbedder()
        await Retriever(knowledge_base, second, cache_path=cache).ensure_ready()
        assert second.calls == 0, "cached vectors should avoid re-embedding"

    async def test_changed_corpus_invalidates_the_cache(self, knowledge_base, tmp_path):
        cache = tmp_path / "embeddings.json"
        await Retriever(knowledge_base, HashingEmbedder(), cache_path=cache).ensure_ready()

        payload = json.loads(cache.read_text())
        payload["fingerprint"] = "stale"
        cache.write_text(json.dumps(payload))

        embedder = CountingEmbedder()
        await Retriever(knowledge_base, embedder, cache_path=cache).ensure_ready()
        assert embedder.calls == 1, "a stale fingerprint must force a rebuild"

    async def test_corrupt_cache_does_not_crash_startup(self, knowledge_base, tmp_path):
        cache = tmp_path / "embeddings.json"
        cache.write_text("{not valid json")

        embedder = CountingEmbedder()
        await Retriever(knowledge_base, embedder, cache_path=cache).ensure_ready()
        assert embedder.calls == 1

    async def test_unwritable_cache_location_is_not_fatal(self, knowledge_base, tmp_path):
        blocker = tmp_path / "blocker"
        blocker.write_text("i am a file, not a directory")
        retriever = Retriever(knowledge_base, HashingEmbedder(), cache_path=blocker / "x.json")
        await retriever.ensure_ready()
        assert retriever.is_ready


@requires_live
class TestLiveCalibration:
    """Guards the relevance thresholds against silent drift.

    These are the tests that justify the numbers in config.py. If a document is
    edited or the embedding model changes, they fail here rather than in
    production as a mysteriously permissive scope gate.
    """

    @pytest.fixture
    async def live_retriever(self):
        from app.services.retrieval import get_retriever

        retriever = get_retriever()
        await retriever.ensure_ready()
        return retriever

    @pytest.mark.parametrize("query,expected_doc", IN_SCOPE, ids=lambda v: str(v)[:40])
    async def test_in_scope_query_retrieves_the_right_document(
        self, live_retriever, query, expected_doc
    ):
        results = await live_retriever.retrieve(query, get_settings().retrieval_top_k)
        retrieved = {r.document_id for r in results}
        # Top-k membership, not top-1: all k chunks are passed to the model, so
        # membership is what actually determines whether grounding is possible.
        assert expected_doc in retrieved, f"{expected_doc} missing from {retrieved}"

    @pytest.mark.parametrize("query,_", IN_SCOPE, ids=lambda v: str(v)[:40])
    async def test_in_scope_query_clears_the_refuse_floor(self, live_retriever, query, _):
        results = await live_retriever.retrieve(query, 1)
        assert results[0].score >= get_settings().retrieval_refuse_score

    @pytest.mark.parametrize("query", OUT_OF_SCOPE, ids=lambda v: str(v)[:40])
    async def test_out_of_scope_query_falls_below_the_refuse_floor(
        self, live_retriever, query
    ):
        results = await live_retriever.retrieve(query, 1)
        best = results[0].score if results else 0.0
        assert best < get_settings().retrieval_refuse_score

    async def test_calibration_sets_are_separated_with_margin(self, live_retriever):
        async def best(query: str) -> float:
            results = await live_retriever.retrieve(query, 1)
            return results[0].score if results else 0.0

        in_scores = [await best(q) for q, _ in IN_SCOPE]
        out_scores = [await best(q) for q in OUT_OF_SCOPE]

        assert min(in_scores) > max(out_scores), (
            f"scope sets overlap: min in-scope {min(in_scores):.3f} "
            f"<= max out-of-scope {max(out_scores):.3f}"
        )
        settings = get_settings()
        assert max(out_scores) < settings.retrieval_refuse_score
        assert min(in_scores) > settings.retrieval_grounded_score
