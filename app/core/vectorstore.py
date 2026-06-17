"""Persistent Chroma vector store wrapper.

Holds a single shared collection on disk so indexed documents survive restarts.
The store is built lazily and cached; embeddings can be injected for testing.
"""
from __future__ import annotations

import os

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from app.config import Settings, get_settings
from app.core.providers import get_embeddings

_store: Chroma | None = None


def get_vectorstore(
    settings: Settings | None = None,
    embeddings: Embeddings | None = None,
) -> Chroma:
    """Return a cached persistent Chroma store, creating it on first use."""
    global _store
    if _store is not None:
        return _store

    settings = settings or get_settings()
    os.makedirs(settings.chroma_dir, exist_ok=True)
    _store = Chroma(
        collection_name=settings.collection_name,
        embedding_function=embeddings or get_embeddings(settings),
        persist_directory=settings.chroma_dir,
    )
    return _store


def reset_vectorstore() -> None:
    """Drop the cached store handle (used by tests to rebind embeddings/dir)."""
    global _store
    _store = None


def document_count(settings: Settings | None = None) -> int:
    """Return the number of indexed chunks in the collection."""
    store = get_vectorstore(settings)
    return store._collection.count()
