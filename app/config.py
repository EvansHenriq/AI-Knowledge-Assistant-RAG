"""Application settings loaded from environment / .env file."""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration. Values come from environment variables or a .env file."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- Provider selection ---
    llm_provider: str = "ollama"  # ollama | openai | anthropic
    embedding_provider: str = "sentence_transformers"  # sentence_transformers | ollama | openai

    # --- Ollama (local default) ---
    ollama_base_url: str = "http://localhost:11434"
    ollama_llm_model: str = "llama3.2"
    ollama_embed_model: str = "nomic-embed-text"

    # --- OpenAI ---
    openai_api_key: str = ""
    openai_llm_model: str = "gpt-4o-mini"
    openai_embed_model: str = "text-embedding-3-small"

    # --- Anthropic (Claude) — no embeddings endpoint, LLM only ---
    anthropic_api_key: str = ""
    anthropic_llm_model: str = "claude-opus-4-8"

    # --- Local embeddings ---
    embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- Vector store / retrieval ---
    chroma_dir: str = "./data/chroma"
    upload_dir: str = "./data/uploads"
    collection_name: str = "knowledge_base"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    retrieval_k: int = 4


_settings: Settings | None = None


def get_settings() -> Settings:
    """Return a cached Settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
