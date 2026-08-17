"""Shared test fixtures.

The application caches its settings and services with `@lru_cache`. Without an
explicit reset between tests, a module that overrides an environment variable
leaks its configuration into every test that runs after it, which shows up as a
suite that passes or fails depending on collection order.
"""

from __future__ import annotations

import pytest

from app.config import get_settings
from app.services.retrieval import get_retriever
from app.services.ratelimit import reset_session_rate_limiter
from app.services.sessions import reset_session_store


@pytest.fixture(autouse=True)
def reset_caches():
    """Clear cached settings and services before and after every test."""
    get_settings.cache_clear()
    get_retriever.cache_clear()
    # The session store is a module-level singleton holding live sessions and
    # per-session locks; leaking either across tests makes isolation and
    # concurrency assertions depend on collection order.
    reset_session_store()
    # Rate-limit counters are process-global; leaking them across tests makes a
    # suite that passes alone fail when run after another module.
    reset_session_rate_limiter()
    yield
    get_settings.cache_clear()
    get_retriever.cache_clear()
    reset_session_store()
    # Rate-limit counters are process-global; leaking them across tests makes a
    # suite that passes alone fail when run after another module.
    reset_session_rate_limiter()


@pytest.fixture
def retriever():
    """Retriever backed by the real packaged knowledge base."""
    return get_retriever()
