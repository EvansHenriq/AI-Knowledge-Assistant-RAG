"""Conversational Retrieval-Augmented Generation chain.

Composition (standard LangChain conversational RAG):
  history-aware retriever  ->  stuff-documents answer chain  ->  retrieval chain,
wrapped with per-session message history.

The history-aware retriever reformulates follow-up questions using prior turns
(so "what about its pricing?" resolves correctly). The answer prompt grounds the
model in retrieved context and tells it to say when the answer isn't present.
"""
from __future__ import annotations

from langchain.chains import (
    create_history_aware_retriever,
    create_retrieval_chain,
)
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable
from langchain_core.runnables.history import RunnableWithMessageHistory

from app.config import Settings, get_settings
from app.core.memory import get_history
from app.core.providers import get_llm
from app.core.vectorstore import get_vectorstore
from app.models.schemas import Source

_CONTEXTUALIZE_PROMPT = (
    "Given the conversation history and the latest user question, rewrite the "
    "question as a standalone question that can be understood without the history. "
    "Do NOT answer it — only reformulate it if needed, otherwise return it as is."
)

_ANSWER_PROMPT = (
    "You are a knowledge assistant. Answer the question using ONLY the context below. "
    "If the answer is not contained in the context, say you don't know based on the "
    "provided documents. Be concise and cite specifics when helpful.\n\n"
    "Context:\n{context}"
)

_chain: RunnableWithMessageHistory | None = None


def build_conversational_rag(
    llm: BaseChatModel, retriever: BaseRetriever
) -> RunnableWithMessageHistory:
    """Assemble the conversational RAG runnable from an LLM and a retriever."""
    contextualize_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", _CONTEXTUALIZE_PROMPT),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_prompt
    )

    answer_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", _ANSWER_PROMPT),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    answer_chain = create_stuff_documents_chain(llm, answer_prompt)

    rag_chain: Runnable = create_retrieval_chain(history_aware_retriever, answer_chain)

    return RunnableWithMessageHistory(
        rag_chain,
        get_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )


def get_chain(settings: Settings | None = None) -> RunnableWithMessageHistory:
    """Return a cached conversational RAG chain built from configured providers."""
    global _chain
    if _chain is None:
        settings = settings or get_settings()
        retriever = get_vectorstore(settings).as_retriever(
            search_kwargs={"k": settings.retrieval_k}
        )
        _chain = build_conversational_rag(get_llm(settings), retriever)
    return _chain


def reset_chain() -> None:
    """Drop the cached chain (used by tests)."""
    global _chain
    _chain = None


def _dedupe_sources(docs: list[Document]) -> list[Source]:
    """Collapse retrieved chunks into unique (source, page) citations."""
    seen: set[tuple[str, int | None]] = set()
    sources: list[Source] = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        key = (source, page)
        if key not in seen:
            seen.add(key)
            sources.append(Source(source=source, page=page))
    return sources


def answer_question(
    session_id: str, message: str, settings: Settings | None = None
) -> tuple[str, list[Source]]:
    """Run the RAG chain for one turn and return (answer, sources)."""
    chain = get_chain(settings)
    result = chain.invoke(
        {"input": message},
        config={"configurable": {"session_id": session_id}},
    )
    return result["answer"], _dedupe_sources(result.get("context", []))
