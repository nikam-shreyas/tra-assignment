"""T5 — the session HTTP surface.

Scope is deliberately narrow: `POST /api/session`, and the *authentication*
behaviour of `/api/chat`. The chat pipeline itself belongs to test_chat.py.

Every test runs fully offline. `get_retriever` and `get_llm_client` are replaced
*as they are imported into `app.api.chat`* (both factories are `@lru_cache`d, so
patching them at their definition site would let a previously cached real client
through). backend/.env carries a live OpenAI key: a stray network call would
spend real money and still report a pass.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from app.deps import SESSION_ID_HEADER, SESSION_KEY_HEADER
from app.main import app
from app.services.chunking import Chunk
from app.services.llm import LLMClient
from app.services.retrieval import RetrievalResult
from app.services.sessions import (
    InMemorySessionStore,
    get_session_store,
    reset_session_store,
)

# pytest.ini sets asyncio_mode = auto. TestClient is synchronous, so the tests
# below must not carry an asyncio marker.

client = TestClient(app)

QUESTION = "How do IRS payment plans work?"


@pytest.fixture(autouse=True)
def reset_store_singleton():
    """conftest clears the lru_caches; the session store is a separate singleton."""
    reset_session_store()
    yield
    reset_session_store()


# ------------------------------------------------------------------- fakes


def make_chunk(suffix: str = "core-idea") -> Chunk:
    return Chunk(
        id=f"payment-plans#{suffix}",
        doc_id="payment-plans",
        doc_title="IRS Payment Plans",
        heading="Core idea",
        text="An installment agreement lets a taxpayer pay a balance over time.",
    )


class FakeRetriever:
    """Retriever stand-in returning results with scores the test chooses."""

    def __init__(self, results: list[RetrievalResult]):
        self._results = results
        self.calls: list[tuple[str, int]] = []

    async def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        self.calls.append((query, top_k))
        return self._results


class SpyLLM(LLMClient):
    """LLM stand-in that records every invocation. Never touches the network."""

    def __init__(self, completion: str = "Answer from passage [1]."):
        self.completion = completion
        self.calls: list[list[dict[str, str]]] = []

    async def generate(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        return self.completion

    def transcript(self, index: int = -1) -> str:
        """Everything the model was shown on one call, flattened."""
        assert self.calls, "LLM was never called"
        return "\n".join(m["content"] for m in self.calls[index])


@pytest.fixture
def wire(monkeypatch):
    """Install a fake retriever + spy LLM into the endpoint's namespace."""

    def _wire(*, scores: list[float] | None = None, completion: str = "Answer from passage [1]."):
        results = [
            RetrievalResult(chunk=make_chunk(f"section-{i}"), score=score)
            for i, score in enumerate(scores if scores is not None else [0.61])
        ]
        retriever = FakeRetriever(results)
        llm = SpyLLM(completion)
        monkeypatch.setattr("app.api.chat.get_retriever", lambda: retriever)
        monkeypatch.setattr("app.api.chat.get_llm_client", lambda: llm)
        return retriever, llm

    return _wire


# ------------------------------------------------------------------ helpers


def mint() -> dict[str, str]:
    """Create a session and return the headers that authenticate it."""
    response = client.post("/api/session")
    assert response.status_code == 201
    payload = response.json()
    return {
        SESSION_ID_HEADER: payload["session_id"],
        SESSION_KEY_HEADER: payload["session_key"],
    }


def ask(headers: dict[str, str] | None, message: str = QUESTION):
    return client.post("/api/chat", json={"message": message}, headers=headers or {})


def body_signature(response) -> str:
    """Canonical form of a response body, for byte-exact comparison."""
    return json.dumps(response.json(), sort_keys=True, separators=(",", ":"))


# ------------------------------------------------------- POST /api/session


class TestCreateSession:
    def test_returns_201_with_credentials(self):
        response = client.post("/api/session")
        assert response.status_code == 201
        payload = response.json()
        assert set(payload) == {"session_id", "session_key", "expires_at"}
        assert payload["session_id"]
        assert len(payload["session_key"]) >= 32

    def test_two_calls_return_different_credentials(self):
        first = client.post("/api/session").json()
        second = client.post("/api/session").json()
        assert first["session_id"] != second["session_id"]
        assert first["session_key"] != second["session_key"]

    def test_expires_at_parses_and_is_in_the_future(self):
        payload = client.post("/api/session").json()
        expires_at = datetime.fromisoformat(payload["expires_at"])
        assert expires_at.tzinfo is not None, "an expiry without a zone is ambiguous"
        now = datetime.now(timezone.utc)
        assert expires_at > now
        # Idle TTL is 3600s; the response must reflect that window, not the cap.
        assert expires_at <= now + timedelta(seconds=3600 + 5)

    def test_the_raw_key_is_never_stored(self):
        payload = client.post("/api/session").json()
        session = get_session_store()._sessions[payload["session_id"]]
        assert payload["session_key"] not in vars(session).values()


# --------------------------------------------------------- /api/chat auth


class TestChatRequiresASession:
    def test_no_headers_is_401(self, wire):
        wire()
        assert ask(None).status_code == 401

    def test_wrong_key_is_401(self, wire):
        wire()
        headers = mint()
        headers[SESSION_KEY_HEADER] = "not-the-key"
        assert ask(headers).status_code == 401

    def test_unknown_but_well_formed_id_is_401(self, wire):
        wire()
        real = mint()
        headers = {
            SESSION_ID_HEADER: "qBGjK1t8vQ2rXpLmN0sYdw",  # same shape, never issued
            SESSION_KEY_HEADER: real[SESSION_KEY_HEADER],
        }
        assert ask(headers).status_code == 401

    @pytest.mark.parametrize("drop", [SESSION_ID_HEADER, SESSION_KEY_HEADER])
    def test_only_one_header_is_401(self, wire, drop):
        wire()
        headers = mint()
        headers.pop(drop)
        assert ask(headers).status_code == 401

    def test_missing_headers_are_401_not_422(self, wire):
        """422 would itself leak that the headers were absent rather than wrong."""
        wire()
        response = ask(None)
        assert response.status_code == 401
        assert response.status_code != 422

    def test_the_llm_is_never_reached_without_a_session(self, wire):
        _, llm = wire()
        assert ask(None).status_code == 401
        assert llm.calls == [], "an unauthenticated request must not spend tokens"

    def test_every_failure_mode_returns_a_byte_identical_body(self, wire):
        """Non-enumerability at the HTTP boundary.

        Missing headers, a wrong key, an unknown id and an expired session must
        be indistinguishable: same status, same body, same headers. Any variation
        turns /api/chat into an oracle for which session ids are live.
        """
        wire()
        valid = mint()

        no_headers = ask(None)
        wrong_key = ask({**valid, SESSION_KEY_HEADER: "not-the-key"})
        unknown_id = ask({**valid, SESSION_ID_HEADER: "qBGjK1t8vQ2rXpLmN0sYdw"})
        one_header = ask({SESSION_ID_HEADER: valid[SESSION_ID_HEADER]})

        responses = [no_headers, wrong_key, unknown_id, one_header]
        assert [r.status_code for r in responses] == [401, 401, 401, 401]

        signatures = {body_signature(r) for r in responses}
        assert len(signatures) == 1, f"401 bodies differ between failure modes: {signatures}"

        for response in responses:
            assert response.headers.get("X-Session-Error") == "session_invalid"

        # Nothing in the body may name the failure mode or echo the credentials.
        #
        # Note: the shared message is "Session invalid or expired. Start a new
        # session." The word "expired" is intentionally NOT in the forbidden
        # list below — it appears identically in all four bodies, so it conveys
        # nothing about which check failed. What must be absent are the words
        # that would *discriminate* between the modes, and the credentials.
        body = no_headers.text.lower()
        for leak in ("unknown", "missing", "not found", "no such", "wrong key", "header"):
            assert leak not in body, f"401 body names the failure mode: {leak!r}"
        assert valid[SESSION_ID_HEADER] not in wrong_key.text
        assert valid[SESSION_KEY_HEADER] not in wrong_key.text


# --------------------------------------------------------------- happy path


class TestAuthenticatedChat:
    def test_valid_session_can_chat(self, wire):
        _, llm = wire(scores=[0.61])
        response = ask(mint())
        assert response.status_code == 200
        payload = response.json()
        assert set(payload) == {"answer", "sources", "grounded"}
        assert payload["grounded"] is True
        assert len(llm.calls) == 1

    def test_history_accumulates_across_turns_on_one_session(self, wire):
        _, llm = wire(scores=[0.61])
        headers = mint()
        ask(headers, "First question about penalties?")
        ask(headers, "Second question about penalties?")

        assert "First question about penalties?" in llm.transcript(-1)
        history = get_session_store().history(headers[SESSION_ID_HEADER])
        assert [t.question for t in history] == [
            "First question about penalties?",
            "Second question about penalties?",
        ]

    def test_an_expired_session_is_401_mid_conversation(self, wire, monkeypatch):
        """Expiry is driven by the store's injected clock, never by sleeping."""
        wire(scores=[0.61])

        now = {"t": datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)}
        store = InMemorySessionStore(
            ttl_seconds=100, absolute_max_seconds=1000, now=lambda: now["t"]
        )
        monkeypatch.setattr("app.services.sessions._store", store)

        headers = mint()
        assert ask(headers).status_code == 200

        now["t"] += timedelta(seconds=101)
        assert ask(headers).status_code == 401
        # ...and the lapsed session is gone, not merely rejected.
        assert headers[SESSION_ID_HEADER] not in store._sessions

    def test_sessions_cannot_read_each_others_history(self, wire):
        """The isolation guarantee, end to end over HTTP."""
        _, llm = wire(scores=[0.61])
        alice = mint()
        bob = mint()

        ask(alice, "Alice asks about liens?")
        ask(bob, "Bob asks about levies?")
        bob_transcript = llm.transcript(-1)

        ask(alice, "Alice asks a follow up?")
        alice_transcript = llm.transcript(-1)

        assert "Alice asks about liens?" not in bob_transcript
        assert "Alice asks about liens?" in alice_transcript
        assert "Bob asks about levies?" not in alice_transcript

        alice_history = get_session_store().history(alice[SESSION_ID_HEADER])
        bob_history = get_session_store().history(bob[SESSION_ID_HEADER])
        assert [t.question for t in alice_history] == [
            "Alice asks about liens?",
            "Alice asks a follow up?",
        ]
        assert [t.question for t in bob_history] == ["Bob asks about levies?"]

    def test_alices_key_does_not_unlock_bobs_session(self, wire):
        wire(scores=[0.61])
        alice = mint()
        bob = mint()
        crossed = {
            SESSION_ID_HEADER: bob[SESSION_ID_HEADER],
            SESSION_KEY_HEADER: alice[SESSION_KEY_HEADER],
        }
        assert ask(crossed).status_code == 401

    def test_no_real_provider_client_is_ever_constructed(self, wire, monkeypatch):
        import app.services.embeddings as embeddings
        import app.services.llm as llm_module

        def explode(*args, **kwargs):  # pragma: no cover - only runs on failure
            raise AssertionError("a real provider client was constructed")

        monkeypatch.setattr(embeddings, "get_embedder", explode)
        monkeypatch.setattr(llm_module, "OpenAICompatibleLLMClient", explode)

        wire(scores=[0.61])
        assert client.post("/api/session").status_code == 201
        assert ask(mint()).status_code == 200
