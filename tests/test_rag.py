"""Conversational RAG: grounded answer, cited sources, session memory reuse."""
from __future__ import annotations

from app.core.ingestion import ingest_file
from app.core.memory import get_history
from app.core.rag import answer_question
from tests.conftest import FAKE_ANSWER


def _seed(tmp_path):
    path = tmp_path / "kb.txt"
    path.write_text("Chroma is a vector database used for semantic search. " * 50, encoding="utf-8")
    ingest_file(str(path), display_name="kb.txt")


def test_answer_is_grounded_and_cites_sources(tmp_path):
    _seed(tmp_path)

    answer, sources = answer_question("s1", "What is Chroma?")

    assert answer == FAKE_ANSWER
    assert sources, "expected at least one cited source"
    assert sources[0].source == "kb.txt"


def test_followup_reuses_session_history(tmp_path):
    _seed(tmp_path)

    answer_question("s2", "What is Chroma?")
    answer_question("s2", "What is it used for?")

    # 2 turns -> 2 human + 2 ai messages retained for the session
    assert len(get_history("s2").messages) == 4

    # A different session starts empty
    assert get_history("other").messages == []
