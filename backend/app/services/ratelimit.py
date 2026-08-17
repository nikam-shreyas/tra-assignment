"""In-memory sliding-window rate limiting.

Session minting is unauthenticated, so without this an attacker can loop
`POST /api/session` and mint sessions without bound — each one a fresh budget of
model calls. Per-session limits cannot help when sessions themselves are free,
so the session *creation* limit has to key on something the caller cannot mint,
which here means the client IP.

Limitations worth knowing before relying on this:

* **Process-local.** Like the session store, counters live in this process. Run
  more than one worker and the effective limit multiplies by the worker count.
* **IP is a weak key.** Users behind one NAT share a bucket; an attacker with a
  pool of addresses gets one bucket each. This raises the cost of abuse, it does
  not prevent it. Per-IP limiting at the edge (or a WAF) is the real control.
* **Trusting `X-Forwarded-For` is opt-in.** When the app is exposed directly,
  that header is caller-controlled and trusting it would let anyone forge a
  fresh bucket per request. See `client_key`.
"""

from __future__ import annotations

import logging
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Callable

from fastapi import Request

logger = logging.getLogger(__name__)


def _monotonic() -> float:
    import time

    return time.monotonic()


@dataclass(frozen=True)
class RateLimitVerdict:
    allowed: bool
    retry_after_seconds: int = 0


class SlidingWindowRateLimiter:
    """
    Fixed request count per rolling window, keyed by an arbitrary string.

    A sliding window rather than a fixed bucket: a fixed bucket lets a caller
    fire the whole allowance at the end of one window and again at the start of
    the next, briefly doubling the intended rate.
    """

    def __init__(
        self,
        limit: int,
        window_seconds: float,
        max_keys: int = 10_000,
        now: Callable[[], float] = _monotonic,
    ) -> None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        self.limit = limit
        self.window_seconds = window_seconds
        self.max_keys = max_keys
        self._now = now
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()

    def check(self, key: str) -> RateLimitVerdict:
        """Record an attempt and report whether it is permitted."""
        now = self._now()
        cutoff = now - self.window_seconds

        hits = self._hits.get(key)
        if hits is None:
            hits = deque()
            self._hits[key] = hits

        while hits and hits[0] <= cutoff:
            hits.popleft()

        if len(hits) >= self.limit:
            # Not recorded: a rejected attempt must not extend the window, or a
            # caller who keeps hammering could never recover.
            retry_after = max(1, int(hits[0] + self.window_seconds - now) + 1)
            self._hits.move_to_end(key)
            return RateLimitVerdict(allowed=False, retry_after_seconds=retry_after)

        hits.append(now)
        self._hits.move_to_end(key)
        self._evict()
        return RateLimitVerdict(allowed=True)

    def reset(self, key: str | None = None) -> None:
        if key is None:
            self._hits.clear()
        else:
            self._hits.pop(key, None)

    def _evict(self) -> None:
        """Bound memory. Least-recently-used keys go first."""
        while len(self._hits) > self.max_keys:
            evicted, _ = self._hits.popitem(last=False)
            logger.debug("Rate-limit table full; evicted key %s", evicted)


def client_key(request: Request, trust_forwarded_for: bool = False) -> str:
    """
    Identify the caller for rate-limiting purposes.

    `X-Forwarded-For` is only consulted when explicitly trusted. Behind a proxy
    the socket address is the proxy's, so the header is the only useful signal —
    but when the app is reachable directly the header is attacker-controlled,
    and honouring it by default would hand out a fresh bucket per request and
    silently disable the limit.
    """
    if trust_forwarded_for:
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            return forwarded.split(",")[0].strip()

    return request.client.host if request.client else "unknown"


_session_limiter: SlidingWindowRateLimiter | None = None


def get_session_rate_limiter() -> SlidingWindowRateLimiter:
    from app.config import get_settings

    global _session_limiter
    if _session_limiter is None:
        settings = get_settings()
        _session_limiter = SlidingWindowRateLimiter(
            limit=settings.session_rate_limit_per_minute,
            window_seconds=60.0,
        )
    return _session_limiter


def reset_session_rate_limiter() -> None:
    """Drop all counters. Used by tests."""
    global _session_limiter
    _session_limiter = None
