"""Session lifecycle endpoint."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.config import get_settings
from app.services.ratelimit import client_key, get_session_rate_limiter
from app.services.sessions import get_session_store

router = APIRouter(prefix="/api", tags=["session"])


class SessionCreatedResponse(BaseModel):
    session_id: str = Field(..., description="Send back as the X-Session-Id header")
    session_key: str = Field(
        ...,
        description=(
            "Send back as the X-Session-Key header. Returned once and never "
            "again — only a hash of it is stored."
        ),
    )
    expires_at: datetime = Field(
        ..., description="When the session lapses if left idle (UTC)"
    )


@router.post("/session", response_model=SessionCreatedResponse, status_code=201)
async def create_session(request: Request) -> SessionCreatedResponse:
    """Mint a conversation session and return its credentials."""
    settings = get_settings()
    verdict = get_session_rate_limiter().check(
        client_key(request, settings.trust_forwarded_for)
    )
    if not verdict.allowed:
        # This endpoint is unauthenticated, so it is the one place an attacker
        # can mint unlimited model budget. The limit is the control.
        raise HTTPException(
            status_code=429,
            detail=(
                "Too many sessions started from this address. "
                "Please wait a moment and try again."
            ),
            headers={"Retry-After": str(verdict.retry_after_seconds)},
        )

    store = get_session_store()
    session, raw_key = store.create()
    return SessionCreatedResponse(
        session_id=session.id,
        session_key=raw_key,
        expires_at=store.expires_at(session),
    )
