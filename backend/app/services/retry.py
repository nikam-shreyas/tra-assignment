"""Shared retry policy for outbound provider calls.

Both the LLM and the embedding client talk to the same class of flaky HTTP
service, so the backoff schedule lives in one place rather than being copied
(and then drifting) between them.
"""

from __future__ import annotations

DEFAULT_BASE_SECONDS = 0.5
DEFAULT_MAX_SECONDS = 8.0


def backoff_seconds(
    attempt: int,
    base_seconds: float = DEFAULT_BASE_SECONDS,
    max_seconds: float = DEFAULT_MAX_SECONDS,
) -> float:
    """
    Exponential backoff for a zero-indexed attempt number.

    With the defaults: 0.5s, 1.0s, 2.0s, 4.0s … capped at 8s.

    Deliberately deterministic, with no random jitter. Jitter is the right
    choice for a fleet of clients hammering a recovering provider — it stops
    them retrying in lockstep — but it also makes the schedule untestable
    without freezing the RNG. At this scale (one process, one user at a time)
    there is no herd to disperse, so the schedule stays assertable. Revisit if
    this ever runs multi-instance.
    """
    if attempt < 0:
        raise ValueError("attempt must be zero or greater")
    return min(base_seconds * (2.0**attempt), max_seconds)
