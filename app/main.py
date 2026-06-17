"""FastAPI application entry point."""
from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.api.routes import router

_UI_FILE = os.path.join(os.path.dirname(__file__), "ui", "index.html")

app = FastAPI(
    title="AI Knowledge Assistant (RAG)",
    description="Ask questions over your own documents using Retrieval-Augmented Generation.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    """Serve the minimal chat + upload UI."""
    return FileResponse(_UI_FILE)
