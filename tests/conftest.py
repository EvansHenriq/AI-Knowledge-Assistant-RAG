"""Shared test fixtures — run the whole stack offline with fakes.

Each test gets a fresh temp Chroma directory, deterministic fake embeddings,
and a fake chat model, so no provider, API key, or network is required.
"""
from __future__ import annotations

import pytest
from langchain_core.embeddings.fake import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

import app.config as config_module
import app.core.memory as memory
import app.core.rag as rag
import app.core.vectorstore as vectorstore
from app.config import Settings

FAKE_ANSWER = "GROUNDED_ANSWER"


@pytest.fixture(autouse=True)
def app_env(tmp_path, monkeypatch):
    """Point the app at a temp index and swap in fake LLM + embeddings."""
    settings = Settings(
        chroma_dir=str(tmp_path / "chroma"),
        upload_dir=str(tmp_path / "uploads"),
        llm_provider="ollama",
        embedding_provider="sentence_transformers",
    )
    monkeypatch.setattr(config_module, "_settings", settings)

    fake_embeddings = DeterministicFakeEmbedding(size=64)
    monkeypatch.setattr(vectorstore, "get_embeddings", lambda *a, **k: fake_embeddings)
    monkeypatch.setattr(
        rag, "get_llm", lambda *a, **k: FakeListChatModel(responses=[FAKE_ANSWER])
    )

    vectorstore.reset_vectorstore()
    rag.reset_chain()
    memory._histories.clear()
    yield settings
    vectorstore.reset_vectorstore()
    rag.reset_chain()
    memory._histories.clear()
