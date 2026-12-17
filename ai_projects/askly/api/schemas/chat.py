from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChatMessage(ChatSchema):
    """One user or assistant message included as conversation context."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)

    @field_validator("content")
    @classmethod
    def content_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Message content cannot be blank.")
        return value


class ChatRequest(ChatSchema):
    """A new user message and the recent history needed to interpret it."""

    conversation_id: str | None = Field(default=None, min_length=1, max_length=128)
    message: str = Field(
        min_length=1,
        max_length=4000,
        description="The latest user message.",
    )
    history: list[ChatMessage] = Field(
        default_factory=list,
        description="Recent user and assistant messages, excluding the new message.",
    )

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Message cannot be blank.")
        return value


class SourceCitation(ChatSchema):
    """A policy source that supports some or all of an answer."""

    document: str = Field(min_length=1)
    section: str | None = None
    page: int | None = Field(default=None, ge=1)
    excerpt: str | None = None


class ChatResponse(ChatSchema):
    """The validated answer returned by the chat API."""

    conversation_id: str = Field(min_length=1, max_length=128)
    status: Literal["answered", "insufficient_context"]
    answer: str = Field(min_length=1)
    sources: list[SourceCitation] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)