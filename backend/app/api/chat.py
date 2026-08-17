from fastapi import APIRouter, HTTPException

from app.models.chat import ChatRequest, ChatResponse
from app.services.llm import get_llm_client
from app.services.retrieval import get_retriever

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Accept a user question and return an assistant answer with optional sources.

    The current implementation is a placeholder. Wire retrieval + LLM generation
    here (or in a dedicated service layer) as part of the interview task.
    """
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Message must not be empty")

    # Services are available but not yet used for a real answer.
    _retriever = get_retriever()
    _llm = get_llm_client()

    # TODO: Implement LLM-backed response generation
    # TODO: Attach relevant sources from the knowledge base

    return ChatResponse(
        answer="The AI assistant has not been implemented yet.",
        sources=[],
    )
