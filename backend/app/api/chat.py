"""Chat endpoint.

Stage order is the cost and safety control, not an implementation detail:

    sanitize -> retrieve -> SCOPE GATE -> build prompt -> LLM -> map citations

The scope gate sits *before* the model. An off-topic question returns a
deterministic refusal without spending a token, which is both the cost guarantee
and the part of the safety story that is testable without a provider.
"""

from __future__ import annotations

import logging

import asyncio

from fastapi import APIRouter, Depends, HTTPException

from app.config import Settings, get_settings
from app.deps import require_session
from app.models.chat import ChatRequest, ChatResponse, Source
from app.services.citations import map_citations
from app.services.llm import LLMError, get_llm_client
from app.services.prompt import PromptMode, build_messages, refusal_message
from app.services.retrieval import RetrievalUnavailableError, get_retriever
from app.services.sessions import Session, SessionStore, get_session_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    session: Session = Depends(require_session),
) -> ChatResponse:
    """Answer a tax-resolution question, grounded in the knowledge base."""
    settings = get_settings()
    message = request.message  # already sanitised and length-checked by the model
    store = get_session_store()

    # Lifetime turn cap. Checked before the lock so an exhausted session fails
    # immediately rather than queueing behind an in-flight request.
    if store.is_exhausted(session.id):
        raise HTTPException(
            status_code=429,
            detail=(
                f"This conversation has reached its limit of "
                f"{store.max_total_turns} messages. Start a new session to continue."
            ),
        )

    # Serialise requests within one session. The model call sits between reading
    # history and appending the turn, so concurrent requests on the same session
    # would otherwise interleave and corrupt the recorded conversation.
    lock = store.lock_for(session.id)
    try:
        await asyncio.wait_for(
            lock.acquire(), timeout=settings.session_lock_timeout_seconds
        )
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=429,
            detail="Another question is still being answered on this session.",
        ) from None

    try:
        return await _answer(message, session, store, settings)
    finally:
        lock.release()


async def _answer(
    message: str,
    session: Session,
    store: SessionStore,
    settings: Settings,
) -> ChatResponse:
    """The pipeline itself, run while holding the session lock."""
    retriever = get_retriever()
    try:
        results = await retriever.retrieve(message, settings.retrieval_top_k)
    except RetrievalUnavailableError as exc:
        # Retrieval is the only thing grounding an answer. Without it, generating
        # anyway would produce a confident, unsourced answer about someone's
        # taxes, so refuse the request instead.
        logger.error("Retrieval unavailable: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="The knowledge base is temporarily unavailable. Please try again shortly.",
        ) from exc

    best_score = results[0].score if results else 0.0

    # --- scope gate -------------------------------------------------------
    if best_score < settings.retrieval_refuse_score:
        logger.info("Refused out-of-scope question (best score %.3f)", best_score)
        refusal = refusal_message()
        # Recorded like any other turn: the exchange happened, and hiding it
        # would make a follow-up such as "why not?" read as a non sequitur.
        store.append(session.id, message, refusal)
        return ChatResponse(answer=refusal, sources=[], grounded=False)

    if best_score >= settings.retrieval_grounded_score:
        mode = PromptMode.GROUNDED
        chunks = [result.chunk for result in results]
    else:
        # Weak match: the question looks tax-related but nothing in the corpus
        # covers it well. Let the model answer from general public knowledge,
        # with no context to cite, so it cannot attribute a claim to TRA.
        mode = PromptMode.GENERAL
        chunks = []

    messages = build_messages(
        question=message,
        chunks=chunks,
        history=store.history(session.id),
        mode=mode,
        max_turns=settings.max_turns,
    )

    llm = get_llm_client()
    try:
        completion = await llm.generate(messages)
    except LLMError as exc:
        # The turn is deliberately not recorded: a failed exchange must not
        # enter history, or the next request replays a question with no answer.
        logger.error("LLM generation failed: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="The assistant is temporarily unavailable. Please try again shortly.",
        ) from exc

    result = map_citations(completion, chunks)
    store.append(session.id, message, result.answer)
    return ChatResponse(
        answer=result.answer,
        sources=[Source(**vars(source)) for source in result.sources],
        grounded=result.grounded,
    )
