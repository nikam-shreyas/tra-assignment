"""T4 — the session store.

Every test here is offline by construction: `InMemorySessionStore` talks to
nothing but its own dict and the clock it is handed. Nothing in this module
imports a retriever, an embedder or an LLM client, so there is no path to the
live key in backend/.env.

Expiry is tested by injecting a clock, never by sleeping. `time.sleep` in a test
suite is both slow and a lie — it proves the wall clock moved, not that the
store's own notion of "now" is what drives the decision.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from app.config import get_settings
from app.services.prompt import Turn
from app.services.sessions import (
    InMemorySessionStore,
    Session,
    SessionInvalid,
    get_session_store,
    hash_key,
    reset_session_store,
)

# pytest.ini sets asyncio_mode = auto, so async tests need no marker and the
# synchronous tests in this module must not inherit one.

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


class FakeClock:
    """Injectable `now()`. Time only moves when a test says so."""

    def __init__(self, start: datetime = T0) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> datetime:
        self.now += timedelta(seconds=seconds)
        return self.now


@pytest.fixture(autouse=True)
def reset_store_singleton():
    """The store is a module-level singleton; conftest only clears lru_caches."""
    reset_session_store()
    yield
    reset_session_store()


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def store(clock):
    """Short, explicit windows so expiry arithmetic in the tests stays readable."""
    return InMemorySessionStore(
        ttl_seconds=100,
        absolute_max_seconds=1000,
        max_sessions=50,
        max_turns=4,
        now=clock,
    )


# --------------------------------------------------------------- creation


class TestCreation:
    def test_ids_and_keys_are_unique_across_many_creations(self, store):
        ids, keys = set(), set()
        for _ in range(100):
            session, raw_key = store.create()
            ids.add(session.id)
            keys.add(raw_key)
        assert len(ids) == 100, "session ids collided"
        assert len(keys) == 100, "session keys collided"

    def test_raw_key_is_not_recoverable_from_the_stored_session(self, store):
        session, raw_key = store.create()
        for name, value in vars(session).items():
            assert value != raw_key, f"Session.{name} holds the raw key verbatim"
        assert session.key_hash != raw_key

    def test_key_hash_is_the_sha256_of_the_raw_key(self, store):
        session, raw_key = store.create()
        assert session.key_hash == hash_key(raw_key)

    def test_key_is_long_enough_to_be_unguessable(self, store):
        _, raw_key = store.create()
        assert len(raw_key) >= 32

    def test_created_and_last_seen_come_from_the_injected_clock(self, store, clock):
        clock.advance(500)
        session, _ = store.create()
        assert session.created_at == clock.now
        assert session.last_seen_at == clock.now


# --------------------------------------------------------- authentication


class TestAuthentication:
    def test_correct_credentials_return_the_same_session(self, store):
        created, raw_key = store.create()
        assert store.authenticate(created.id, raw_key) is created

    def test_wrong_key_is_rejected(self, store):
        session, _ = store.create()
        with pytest.raises(SessionInvalid):
            store.authenticate(session.id, "not-the-key")

    def test_unknown_id_fails_identically_to_a_wrong_key(self, store):
        """Non-enumerability: the two failures must be indistinguishable."""
        session, _ = store.create()

        with pytest.raises(SessionInvalid) as wrong_key:
            store.authenticate(session.id, "not-the-key")
        with pytest.raises(SessionInvalid) as unknown_id:
            store.authenticate("no-such-session-id", "not-the-key")

        assert type(unknown_id.value) is type(wrong_key.value)
        assert str(unknown_id.value) == str(wrong_key.value)

    @pytest.mark.parametrize(
        "session_id,raw_key",
        [
            ("", "key"),
            (None, "key"),
            ("id", ""),
            ("id", None),
            (None, None),
            ("", ""),
        ],
        ids=["empty-id", "none-id", "empty-key", "none-key", "both-none", "both-empty"],
    )
    def test_empty_credentials_raise_rather_than_crash(self, store, session_id, raw_key):
        store.create()  # a live session exists, so this is not a vacuous store
        with pytest.raises(SessionInvalid):
            store.authenticate(session_id, raw_key)

    def test_successful_auth_advances_last_seen(self, store, clock):
        session, raw_key = store.create()
        clock.advance(30)
        store.authenticate(session.id, raw_key)
        assert session.last_seen_at == clock.now

    def test_failed_auth_does_not_advance_last_seen(self, store, clock):
        """A wrong key must not be able to keep a session alive."""
        session, _ = store.create()
        original = session.last_seen_at
        clock.advance(30)
        with pytest.raises(SessionInvalid):
            store.authenticate(session.id, "wrong")
        assert session.last_seen_at == original


# ------------------------------------------------------------------ expiry


class TestExpiry:
    def test_idle_session_expires_after_the_ttl(self, store, clock):
        session, raw_key = store.create()
        clock.advance(store.ttl_seconds)
        with pytest.raises(SessionInvalid):
            store.authenticate(session.id, raw_key)

    def test_just_inside_the_ttl_still_authenticates(self, store, clock):
        session, raw_key = store.create()
        clock.advance(store.ttl_seconds - 1)
        assert store.authenticate(session.id, raw_key) is session

    def test_sliding_window_keeps_an_active_session_alive(self, store, clock):
        """Repeated activity carries a session far past its original deadline."""
        session, raw_key = store.create()
        original_deadline = store.expires_at(session)

        for _ in range(12):
            clock.advance(store.ttl_seconds // 2)
            store.authenticate(session.id, raw_key)

        assert clock.now > original_deadline + timedelta(seconds=3 * store.ttl_seconds)
        assert store.authenticate(session.id, raw_key) is session

    def test_absolute_cap_kills_a_continuously_active_session(self, store, clock):
        """Activity slides the idle window but never moves the hard deadline."""
        session, raw_key = store.create()
        elapsed = 0
        step = store.ttl_seconds // 2
        while elapsed + step < store.absolute_max_seconds:
            clock.advance(step)
            elapsed += step
            store.authenticate(session.id, raw_key)

        # Recent activity, but past the hard cap.
        clock.advance(store.absolute_max_seconds - elapsed)
        assert session.last_seen_at > clock.now - timedelta(seconds=store.ttl_seconds)
        with pytest.raises(SessionInvalid):
            store.authenticate(session.id, raw_key)

    def test_expired_session_is_dropped_from_the_store(self, store, clock):
        session, raw_key = store.create()
        before = len(store)
        clock.advance(store.ttl_seconds)
        with pytest.raises(SessionInvalid):
            store.authenticate(session.id, raw_key)
        assert len(store) == before - 1

    def test_expires_at_is_the_earlier_of_the_two_deadlines(self, store, clock):
        session, raw_key = store.create()

        # Fresh session: the idle window bites first.
        assert store.expires_at(session) == session.created_at + timedelta(
            seconds=store.ttl_seconds
        )

        # Late in the session's life the absolute cap becomes the earlier one.
        # Stay inside the idle window the whole way there, so the session is
        # genuinely alive when the hard deadline takes over.
        target = store.absolute_max_seconds - 10
        while clock.now < session.created_at + timedelta(seconds=target):
            clock.advance(min(store.ttl_seconds - 1, target))
            store.authenticate(session.id, raw_key)
        assert store.expires_at(session) == session.created_at + timedelta(
            seconds=store.absolute_max_seconds
        )

        # Stated as the invariant itself, independent of which branch was taken.
        assert store.expires_at(session) == min(
            session.last_seen_at + timedelta(seconds=store.ttl_seconds),
            session.created_at + timedelta(seconds=store.absolute_max_seconds),
        )

    def test_purge_expired_removes_only_expired_entries(self, store, clock):
        stale, _ = store.create()
        clock.advance(store.ttl_seconds - 10)
        fresh, fresh_key = store.create()

        clock.advance(20)  # stale is now past its idle deadline, fresh is not
        assert store.purge_expired() == 1
        assert len(store) == 1
        assert store.authenticate(fresh.id, fresh_key) is fresh
        assert stale.id not in store._sessions

    def test_purge_expired_returns_zero_when_nothing_has_lapsed(self, store):
        store.create()
        store.create()
        assert store.purge_expired() == 0
        assert len(store) == 2


# ----------------------------------------------------------------- history


class TestHistory:
    def test_append_records_the_exchange(self, store):
        session, _ = store.create()
        store.append(session.id, "How do payment plans work?", "They let you pay over time.")

        history = store.history(session.id)
        assert history == [
            Turn(question="How do payment plans work?", answer="They let you pay over time.")
        ]

    def test_append_trims_to_max_turns_keeping_the_most_recent(self, store):
        session, _ = store.create()
        for i in range(store.max_turns + 3):
            store.append(session.id, f"q{i}", f"a{i}")

        history = store.history(session.id)
        assert len(history) == store.max_turns
        assert [t.question for t in history] == [
            f"q{i}" for i in range(3, store.max_turns + 3)
        ]
        assert "q0" not in {t.question for t in history}

    def test_append_on_an_unknown_session_is_a_no_op(self, store):
        store.append("no-such-session", "q", "a")  # must not raise
        assert store.history("no-such-session") == []

    def test_history_returns_a_copy(self, store):
        session, _ = store.create()
        store.append(session.id, "q", "a")

        history = store.history(session.id)
        history.append(Turn(question="injected", answer="injected"))
        history.clear()

        assert [t.question for t in store.history(session.id)] == ["q"]

    def test_history_of_an_unknown_session_is_empty(self, store):
        assert store.history("nope") == []

    def test_two_sessions_keep_separate_histories(self, store):
        """The headline isolation property: no session sees another's turns."""
        alice, alice_key = store.create()
        bob, bob_key = store.create()

        store.append(alice.id, "alice-q1", "alice-a1")
        store.append(bob.id, "bob-q1", "bob-a1")
        store.append(alice.id, "alice-q2", "alice-a2")

        alice_history = store.history(alice.id)
        bob_history = store.history(bob.id)

        assert [t.question for t in alice_history] == ["alice-q1", "alice-q2"]
        assert [t.question for t in bob_history] == ["bob-q1"]

        alice_text = " ".join(t.question + t.answer for t in alice_history)
        bob_text = " ".join(t.question + t.answer for t in bob_history)
        assert "bob" not in alice_text
        assert "alice" not in bob_text

        # And the same holds through the authenticated read path.
        assert store.authenticate(alice.id, alice_key).turns == alice_history
        assert store.authenticate(bob.id, bob_key).turns == bob_history

    def test_a_session_key_does_not_unlock_another_session(self, store):
        alice, alice_key = store.create()
        bob, _ = store.create()
        with pytest.raises(SessionInvalid):
            store.authenticate(bob.id, alice_key)


# ---------------------------------------------------------------- capacity


class TestCapacity:
    def test_overflow_evicts_the_oldest_and_keeps_the_newest(self, clock):
        store = InMemorySessionStore(
            ttl_seconds=100, absolute_max_seconds=1000, max_sessions=3, now=clock
        )
        sessions = []
        for _ in range(4):
            session, raw_key = store.create()
            sessions.append((session, raw_key))
            clock.advance(1)

        assert len(store) == 3
        oldest, oldest_key = sessions[0]
        with pytest.raises(SessionInvalid):
            store.authenticate(oldest.id, oldest_key)

        newest, newest_key = sessions[-1]
        assert store.authenticate(newest.id, newest_key) is newest

    def test_recent_activity_protects_a_session_from_a_flood(self, clock):
        """`authenticate` moves a session to the end, so eviction is LRU.

        Documented intent in `_evict_overflow`: "an active session survives a
        flood". That only holds because a successful auth re-orders the map, so
        "oldest" means least-recently-used, not first-created.
        """
        store = InMemorySessionStore(
            ttl_seconds=100, absolute_max_seconds=1000, max_sessions=3, now=clock
        )
        first, first_key = store.create()
        second, second_key = store.create()
        store.create()

        clock.advance(1)
        store.authenticate(first.id, first_key)  # first is now the most recent

        clock.advance(1)
        store.create()  # overflow: evicts the least-recently-used, i.e. `second`

        assert len(store) == 3
        assert store.authenticate(first.id, first_key) is first
        with pytest.raises(SessionInvalid):
            store.authenticate(second.id, second_key)

    def test_locks_do_not_outlive_the_sessions_they_guard(self, clock):
        store = InMemorySessionStore(
            ttl_seconds=100, absolute_max_seconds=1000, max_sessions=3, now=clock
        )
        for _ in range(25):
            session, _ = store.create()
            store.lock_for(session.id)
            clock.advance(1)

        assert len(store) == 3
        assert len(store._locks) <= store.max_sessions, "evicted sessions leaked locks"
        assert set(store._locks) <= set(store._sessions)

    def test_expiring_a_session_also_drops_its_lock(self, store, clock):
        session, raw_key = store.create()
        store.lock_for(session.id)
        clock.advance(store.ttl_seconds)
        with pytest.raises(SessionInvalid):
            store.authenticate(session.id, raw_key)
        assert session.id not in store._locks


# ------------------------------------------------------------- concurrency


class TestConcurrency:
    def test_lock_is_stable_per_session_and_distinct_across_sessions(self, store):
        a, _ = store.create()
        b, _ = store.create()

        assert store.lock_for(a.id) is store.lock_for(a.id)
        assert store.lock_for(a.id) is not store.lock_for(b.id)

    async def test_concurrent_appends_are_ordered_and_none_are_lost(self, clock):
        store = InMemorySessionStore(
            ttl_seconds=100, absolute_max_seconds=1000, max_turns=50, now=clock
        )
        session, _ = store.create()
        lock = store.lock_for(session.id)

        async def turn(index: int) -> None:
            async with lock:
                # Yield inside the critical section: without the lock this is
                # exactly where two requests would interleave.
                await asyncio.sleep(0)
                store.append(session.id, f"q{index}", f"a{index}")

        await asyncio.gather(*(turn(i) for i in range(20)))

        history = store.history(session.id)
        assert len(history) == 20, "an append was lost"
        assert [t.question for t in history] == [f"q{i}" for i in range(20)]

    async def test_concurrent_sessions_do_not_share_a_lock(self, store):
        a, _ = store.create()
        b, _ = store.create()

        async def hold(session_id: str) -> None:
            async with store.lock_for(session_id):
                await asyncio.sleep(0)
                store.append(session_id, session_id, "answer")

        await asyncio.gather(hold(a.id), hold(b.id), hold(a.id), hold(b.id))

        assert [t.question for t in store.history(a.id)] == [a.id, a.id]
        assert [t.question for t in store.history(b.id)] == [b.id, b.id]


# ---------------------------------------------------------------- singleton


class TestSingletonAndDefaults:
    def test_get_session_store_is_a_singleton_until_reset(self):
        first = get_session_store()
        assert get_session_store() is first
        reset_session_store()
        assert get_session_store() is not first

    def test_reset_drops_every_session(self):
        store = get_session_store()
        store.create()
        assert len(store) == 1
        reset_session_store()
        assert len(get_session_store()) == 0

    def test_defaults_come_from_settings(self):
        settings = get_settings()
        store = InMemorySessionStore()
        assert store.ttl_seconds == settings.session_ttl_seconds == 3600
        assert store.absolute_max_seconds == settings.session_absolute_max_seconds == 28800
        assert store.max_sessions == settings.session_store_max
        assert store.max_turns == settings.max_turns

    def test_session_expires_at_matches_the_store_helper(self):
        session = Session(
            id="x", key_hash="y", created_at=T0, last_seen_at=T0 + timedelta(seconds=5)
        )
        assert session.expires_at(100, 1000) == T0 + timedelta(seconds=105)
        assert session.expires_at(10_000, 1000) == T0 + timedelta(seconds=1000)
