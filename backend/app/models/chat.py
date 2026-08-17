from pydantic import BaseModel, Field, field_validator

from app.config import get_settings
from app.services.text import sanitize_user_text


class ChatRequest(BaseModel):
    message: str = Field(..., description="User question about tax resolution")

    @field_validator("message")
    @classmethod
    def clean_and_require_content(cls, value: str) -> str:
        """
        Sanitise before validating, so the length check sees what the model will.

        Validating first would let a message of 2000 zero-width characters pass
        as "long enough" and then arrive empty at the prompt builder.
        """
        cleaned = sanitize_user_text(value)
        if not cleaned:
            raise ValueError("Message must not be empty")

        limit = get_settings().max_message_chars
        if len(cleaned) > limit:
            raise ValueError(f"Message must be {limit} characters or fewer")
        return cleaned


class Source(BaseModel):
    id: str = Field(..., description="Chunk id, e.g. payment-plans#core-idea")
    doc_id: str = Field(..., description="Knowledge-base document id")
    title: str = Field(..., description="Document title")
    heading: str = Field(..., description="Section heading within the document")
    snippet: str = Field("", description="Short excerpt of the cited passage")


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source] = Field(default_factory=list)
    grounded: bool = Field(
        False,
        description=(
            "True when the answer cites TRA knowledge-base passages. False for "
            "general tax knowledge and for refusals, which carry no citations."
        ),
    )
