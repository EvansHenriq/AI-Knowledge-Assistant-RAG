"""Ingestion: files are loaded, split, and indexed with source metadata."""
from __future__ import annotations

import pytest

from app.core.ingestion import ingest_file
from app.core.vectorstore import document_count, get_vectorstore


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_ingest_text_adds_chunks_with_metadata(tmp_path):
    path = _write(tmp_path / "notes.txt", "RAG combines retrieval with generation. " * 200)

    added = ingest_file(path, display_name="notes.txt")

    assert added > 0
    assert document_count() == added

    docs = get_vectorstore().similarity_search("retrieval", k=1)
    assert docs[0].metadata["source"] == "notes.txt"


def test_ingest_markdown(tmp_path):
    path = _write(tmp_path / "guide.md", "# Title\n\nSome markdown content about vectors.")

    added = ingest_file(path, display_name="guide.md")

    assert added >= 1


def test_unsupported_type_raises(tmp_path):
    path = _write(tmp_path / "data.csv", "a,b,c")

    with pytest.raises(ValueError):
        ingest_file(path)
