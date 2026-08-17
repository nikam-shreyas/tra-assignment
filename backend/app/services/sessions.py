"""Session storage and identification.

There is no user account in this system, so a "session" is the only thing
separating one person's conversation from another's. Two properties matter:

* **Isolation.** Holding a session id must not be enough to read a conversation;
  the caller must also present the matching key.
* **Non-enumerability.** An unknown id, a wrong key, and an expired session all
  fail identically — same exception, same message, same timing profile. Any
  difference between them lets an attacker probe for live session ids.

This is deliberately *not* authentication. It identifies a conversation, not a
person, and it assumes TLS in transit. See README for the limits.

The store is process-local. Under `uvicorn --workers 2` a request lands on
whichever worker the balancer picks, so sessions would fail roughly half the
time — the app must run single-worker until this is backed by Redis. The
`SessionStore` protocol exists to make that swap a one-file change.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import secrets
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable, Protocol

from app.config import get_settings
from app.services.prompt import Turn

logger = logging.getLogger(__name__)

SESSION_ID_BYTES = 16
SESSION_KEY_BYTES = 32

# Compared against when the session id is unknown, so the wrong-id and wrong-key
# paths do the same work and take the same time.
_DUMMY_HASH = hashlib.sha256(b"dummy-session-key-for-constant-time-compare").hexdigest()


class SessionInvalid(Exception):
    """
    Raised for every authentication failure.

    Intentionally undifferentiated: unknown id, wrong key, and expired session
    must be indistinguishable to the caller.
    """


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


@dataclass
class Session:
    id: str
    key_hash: str
    created_at: datetime
    last_seen_at: datetime
    turns: list[Turn] = field(default_factory=list)
    # Lifetime count, distinct from `len(turns)`: history is trimmed to the
    # prompt window, so the list length stops being a usable quota measure.
    total_turns: int = 0

    def expires_at(self, ttl_seconds: int, absolute_max_seconds: int) -> datetime:
        """Whichever comes first: the idle window or the absolute cap."""
        idle_deadline = self.last_seen_at + timedelta(seconds=ttl_seconds)
        hard_deadline = self.created_at + timedelta(seconds=absolute_max_seconds)
        return min(idle_deadline, hard_deadline)


class SessionStore(Protocol):
    """Narrow interface so an out-of-process store can be dropped in later."""

    def create(self) -> tuple[Session, str]: ...

    def authenticate(self, session_id: str, raw_key: str) -> Session: ...

    def append(self, session_id: str, question: str, answer: str) -> None: ...

    def lock_for(self, session_id: str) -> asyncio.Lock: ...


class InMemorySessionStore:
    """Process-local session store with sliding idle expiry and an absolute cap."""

    def __init__(
        self,
        ttl_seconds: int | None = None,
        absolute_max_seconds: int | None = None,
        max_sessions: int | None = None,
        max_turns: int | None = None,
        max_total_turns: int | None = None,
        now: Callable[[], datetime] = _utcnow,
    ) -> None:
        settings = get_settings()
        self.ttl_seconds = ttl_seconds if ttl_seconds is not None else settings.session_ttl_seconds
        self.absolute_max_seconds = (
            absolute_max_seconds
            if absolute_max_seconds is not None
            else settings.session_absolute_max_seconds
        )
        self.max_sessions = (
            max_sessions if max_sessions is not None else settings.session_store_max
        )
        self.max_turns = max_turns if max_turns is not None else settings.max_turns
        self.max_total_turns = (
            max_total_turns
            if max_total_turns is not None
            else settings.session_max_total_turns
        )
        # Injected so expiry can be tested without sleeping.
        self._now = now

        # Ordered by insertion so the oldest session is cheap to evict.
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._locks: dict[str, asyncio.Lock] = {}

    def __len__(self) -> int:
        return len(self._sessions)

    # ------------------------------------------------------------- lifecycle

    def create(self) -> tuple[Session, str]:
        """
        Mint a session. The raw key is returned exactly once and never stored.

        Callers must hand it straight to the client; there is no way to recover
        it afterwards, by design.
        """
        self.purge_expired()

        raw_key = secrets.token_urlsafe(SESSION_KEY_BYTES)
        now = self._now()
        session = Session(
            id=secrets.token_urlsafe(SESSION_ID_BYTES),
            key_hash=hash_key(raw_key),
            created_at=now,
            last_seen_at=now,
        )

        self._sessions[session.id] = session
        self._evict_overflow()
        return session, raw_key

    def authenticate(self, session_id: str, raw_key: str) -> Session:
        """Return the session, or raise `SessionInvalid` for any failure."""
        session = self._sessions.get(session_id or "")

        # Always run the comparison, even when the id is unknown, so the two
        # paths take the same time and the id cannot be probed for existence.
        expected = session.key_hash if session is not None else _DUMMY_HASH
        matches = secrets.compare_digest(expected, hash_key(raw_key or ""))

        if session is None or not matches:
            raise SessionInvalid("Session invalid or expired")

        if self._is_expired(session):
            self._drop(session_id)
            raise SessionInvalid("Session invalid or expired")

        # Sliding window: only a *successful* authentication extends the session,
        # so failed attempts cannot keep one alive.
        session.last_seen_at = self._now()
        self._sessions.move_to_end(session_id)
        return session

    def append(self, session_id: str, question: str, answer: str) -> None:
        """Record a completed exchange, trimming to the most recent turns."""
        session = self._sessions.get(session_id)
        if session is None:
            return

        session.turns.append(Turn(question=question, answer=answer))
        session.total_turns += 1
        if len(session.turns) > self.max_turns:
            session.turns = session.turns[-self.max_turns :]

    def turns_remaining(self, session_id: str) -> int:
        """Exchanges left before the session's lifetime cap is reached."""
        session = self._sessions.get(session_id)
        if session is None:
            return 0
        return max(0, self.max_total_turns - session.total_turns)

    def is_exhausted(self, session_id: str) -> bool:
        return self.turns_remaining(session_id) <= 0

    def history(self, session_id: str) -> list[Turn]:
        session = self._sessions.get(session_id)
        return list(session.turns) if session else []

    def expires_at(self, session: Session) -> datetime:
        return session.expires_at(self.ttl_seconds, self.absolute_max_seconds)

    # ---------------------------------------------------------- concurrency

    def lock_for(self, session_id: str) -> asyncio.Lock:
        """
        Per-session lock.

        The model call sits between "read history" and "append turn". Without
        this, two concurrent requests on one session interleave and the recorded
        conversation no longer matches what either caller saw.
        """
        lock = self._locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[session_id] = lock
        return lock

    # -------------------------------------------------------------- expiry

    def _is_expired(self, session: Session) -> bool:
        return self._now() >= self.expires_at(session)

    def purge_expired(self) -> int:
        expired = [sid for sid, s in self._sessions.items() if self._is_expired(s)]
        for session_id in expired:
            self._drop(session_id)
        if expired:
            logger.info("Purged %d expired session(s)", len(expired))
        return len(expired)

    def _evict_overflow(self) -> None:
        """Bound memory. Oldest-first, so an active session survives a flood."""
        while len(self._sessions) > self.max_sessions:
            oldest_id, _ = self._sessions.popitem(last=False)
            self._locks.pop(oldest_id, None)
            logger.warning("Session store full; evicted %s", oldest_id[:8])

    def _drop(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        self._locks.pop(session_id, None)


_store: InMemorySessionStore | None = None


def get_session_store() -> InMemorySessionStore:
    """Module-level singleton.

    Not `@lru_cache`d: the tests reset it explicitly, and a cached factory that
    silently survives a settings change is exactly the pollution the conftest
    fixture exists to prevent.
    """
    global _store
    if _store is None:
        _store = InMemorySessionStore()
    return _store


def reset_session_store() -> None:
    """Drop all sessions. Used by tests and at startup."""
    global _store
    _store = None
