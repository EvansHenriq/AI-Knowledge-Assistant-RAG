"""Provider factory.

Constructs LangChain LLM and embedding objects from configuration so the rest of
the application never references a concrete provider. The LLM provider and the
embedding provider are chosen independently — Anthropic has no embeddings endpoint,
so a Claude LLM is paired with local (or OpenAI) embeddings.
"""
from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from app.config import Settings, get_settings


def get_llm(settings: Settings | None = None) -> BaseChatModel:
    """Build the chat LLM for the configured ``LLM_PROVIDER``."""
    settings = settings or get_settings()
    provider = settings.llm_provider.lower()

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.ollama_llm_model,
            base_url=settings.ollama_base_url,
            temperature=0,
        )
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.openai_llm_model,
            api_key=settings.openai_api_key,
            temperature=0,
        )
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=settings.anthropic_llm_model,
            api_key=settings.anthropic_api_key,
        )

    raise ValueError(
        f"Unknown LLM_PROVIDER '{settings.llm_provider}'. "
        "Expected one of: ollama, openai, anthropic."
    )


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    """Build the embeddings model for the configured ``EMBEDDING_PROVIDER``."""
    settings = settings or get_settings()
    provider = settings.embedding_provider.lower()

    if provider == "sentence_transformers":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name=settings.embed_model_name)
    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            model=settings.ollama_embed_model,
            base_url=settings.ollama_base_url,
        )
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=settings.openai_embed_model,
            api_key=settings.openai_api_key,
        )

    raise ValueError(
        f"Unknown EMBEDDING_PROVIDER '{settings.embedding_provider}'. "
        "Expected one of: sentence_transformers, ollama, openai."
    )
