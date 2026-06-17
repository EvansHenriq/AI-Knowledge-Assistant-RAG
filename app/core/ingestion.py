"""Document ingestion: load -> split -> upsert into the vector store.

Supports PDF, plain text, and Markdown. Each chunk keeps ``source`` (file name)
and ``page`` metadata so answers can cite where they came from.
"""
from __future__ import annotations

import os

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores.utils import filter_complex_metadata
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings, get_settings
from app.core.vectorstore import get_vectorstore

_TEXT_SUFFIXES = {".txt", ".md", ".markdown"}


def _load_file(path: str) -> list[Document]:
    """Load a single file into LangChain documents based on its extension."""
    suffix = os.path.splitext(path)[1].lower()
    if suffix == ".pdf":
        return PyPDFLoader(path).load()
    if suffix in _TEXT_SUFFIXES:
        return TextLoader(path, encoding="utf-8").load()
    raise ValueError(f"Unsupported file type: {suffix or path}")


def _normalize_metadata(docs: list[Document], display_name: str) -> None:
    """Set a clean ``source`` (file name); leave loader-provided ``page`` intact."""
    for doc in docs:
        doc.metadata["source"] = display_name


def ingest_file(
    path: str,
    display_name: str | None = None,
    settings: Settings | None = None,
) -> int:
    """Ingest one file and return the number of chunks added to the index."""
    settings = settings or get_settings()
    display_name = display_name or os.path.basename(path)

    docs = _load_file(path)
    _normalize_metadata(docs, display_name)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = splitter.split_documents(docs)
    if not chunks:
        return 0

    # Drop null/complex metadata values (e.g. PDF fields, absent page) that the
    # vector store rejects, keeping only str/int/float/bool.
    chunks = filter_complex_metadata(chunks)
    get_vectorstore(settings).add_documents(chunks)
    return len(chunks)
