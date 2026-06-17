"""Request/response models for the API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    files: list[str] = Field(description="Names of files that were ingested.")
    chunks_added: int = Field(description="Number of chunks added to the index.")


class ChatRequest(BaseModel):
    session_id: str = Field(description="Identifier grouping a conversation's turns.")
    message: str = Field(min_length=1, description="The user's question.")


class Source(BaseModel):
    source: str = Field(description="Originating file name.")
    page: int | None = Field(default=None, description="Page number, if available.")


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]


class ChatTurn(BaseModel):
    role: str  # "human" | "ai"
    content: str


class HistoryResponse(BaseModel):
    session_id: str
    turns: list[ChatTurn]


class HealthResponse(BaseModel):
    status: str
    llm_provider: str
    embedding_provider: str
    indexed_chunks: int
