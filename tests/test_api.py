"""API: health, ingest -> chat -> history end-to-end via TestClient."""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from tests.conftest import FAKE_ANSWER

client = TestClient(app)


def test_health_reports_providers():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["llm_provider"] == "ollama"
    assert body["indexed_chunks"] == 0


def test_ingest_then_chat_then_history():
    # Ingest a document
    files = {"files": ("doc.txt", b"Vector databases store embeddings for retrieval. " * 40, "text/plain")}
    r = client.post("/api/ingest", files=files)
    assert r.status_code == 200
    assert r.json()["chunks_added"] > 0

    # Ask a question
    r = client.post("/api/chat", json={"session_id": "api-1", "message": "What do vector databases store?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == FAKE_ANSWER
    assert body["sources"][0]["source"] == "doc.txt"

    # History reflects the turn
    r = client.get("/api/sessions/api-1/history")
    turns = r.json()["turns"]
    assert [t["role"] for t in turns] == ["human", "ai"]

    # Clearing the session works
    r = client.delete("/api/sessions/api-1")
    assert r.json()["cleared"] is True


def test_serves_ui():
    r = client.get("/")
    assert r.status_code == 200
    assert "AI Knowledge Assistant" in r.text
