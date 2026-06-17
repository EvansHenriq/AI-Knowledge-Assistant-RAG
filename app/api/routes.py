"""HTTP routes — thin glue between requests and the core RAG modules."""
from __future__ import annotations

import os

from fastapi import APIRouter, File, HTTPException, UploadFile
from langchain_core.messages import AIMessage, HumanMessage

from app.config import get_settings
from app.core.ingestion import ingest_file
from app.core.memory import clear_history, get_history
from app.core.rag import answer_question
from app.core.vectorstore import document_count
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    ChatTurn,
    HealthResponse,
    HistoryResponse,
    IngestResponse,
)

router = APIRouter(prefix="/api")


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
        indexed_chunks=document_count(settings),
    )


@router.post("/ingest", response_model=IngestResponse)
async def ingest(files: list[UploadFile] = File(...)) -> IngestResponse:
    settings = get_settings()
    os.makedirs(settings.upload_dir, exist_ok=True)

    ingested: list[str] = []
    total_chunks = 0
    for upload in files:
        dest = os.path.join(settings.upload_dir, os.path.basename(upload.filename))
        with open(dest, "wb") as fh:
            fh.write(await upload.read())
        try:
            total_chunks += ingest_file(dest, display_name=upload.filename, settings=settings)
            ingested.append(upload.filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return IngestResponse(files=ingested, chunks_added=total_chunks)


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    answer, sources = answer_question(request.session_id, request.message)
    return ChatResponse(answer=answer, sources=sources)


@router.get("/sessions/{session_id}/history", response_model=HistoryResponse)
def history(session_id: str) -> HistoryResponse:
    msgs = get_history(session_id).messages
    turns = [
        ChatTurn(
            role="human" if isinstance(m, HumanMessage) else "ai",
            content=m.content if isinstance(m, (HumanMessage, AIMessage)) else str(m.content),
        )
        for m in msgs
    ]
    return HistoryResponse(session_id=session_id, turns=turns)


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str) -> dict[str, bool]:
    return {"cleared": clear_history(session_id)}
