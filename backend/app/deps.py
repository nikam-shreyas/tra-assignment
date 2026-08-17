"""Shared FastAPI dependencies."""

from __future__ import annotations

from fastapi import Header, HTTPException

from app.services.sessions import Session, SessionInvalid, get_session_store

SESSION_ID_HEADER = "X-Session-Id"
SESSION_KEY_HEADER = "X-Session-Key"

# One body for every failure mode. Missing headers, unknown id, wrong key and
# expired session are indistinguishable to the caller by design — anything else
# lets a client probe for live session ids.
_INVALID_SESSION_DETAIL = "Session invalid or expired. Start a new session."
_INVALID_SESSION_CODE = "session_invalid"


def session_error() -> HTTPException:
    return HTTPException(
        status_code=401,
        detail=_INVALID_SESSION_DETAIL,
        headers={"X-Session-Error": _INVALID_SESSION_CODE},
    )


async def require_session(
    x_session_id: str | None = Header(default=None),
    x_session_key: str | None = Header(default=None),
) -> Session:
    """
    Resolve the session headers, or fail with a uniform 401.

    Missing headers deliberately return 401 rather than 422: a 422 would tell a
    caller that the headers were absent as opposed to wrong, which is the same
    information leak in a different coat.
    """
    if not x_session_id or not x_session_key:
        raise session_error()

    try:
        return get_session_store().authenticate(x_session_id, x_session_key)
    except SessionInvalid as exc:
        raise session_error() from exc
