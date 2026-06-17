"""In-memory per-session conversational history.

A process-local dict of ``session_id -> ChatMessageHistory``. History is held in
memory only and resets when the process restarts (intentional for the demo).
"""
from __future__ import annotations

from langchain_community.chat_message_histories import ChatMessageHistory

_histories: dict[str, ChatMessageHistory] = {}


def get_history(session_id: str) -> ChatMessageHistory:
    """Return the history for a session, creating an empty one if needed."""
    if session_id not in _histories:
        _histories[session_id] = ChatMessageHistory()
    return _histories[session_id]


def clear_history(session_id: str) -> bool:
    """Forget a session. Returns True if a session existed."""
    return _histories.pop(session_id, None) is not None
