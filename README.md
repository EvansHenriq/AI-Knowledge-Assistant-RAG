# AI Knowledge Assistant (RAG)

An AI-powered assistant that answers questions over **your own documents** using
**Retrieval-Augmented Generation**. Upload PDFs / text / Markdown, and the assistant
retrieves the most relevant passages and generates grounded, **source-cited** answers
with conversational memory.

Runs **free and offline by default** (Ollama), and swaps to **OpenAI** or **Claude**
with a single environment variable.

## Features

- 📥 **Document ingestion & indexing** — PDF, TXT, Markdown
- 🔎 **Semantic search** with vector embeddings (ChromaDB)
- 💬 **Conversational memory** — follow-up questions resolve against prior turns
- 📚 **Source citations** — every answer shows which file/page it came from
- 🔌 **Pluggable providers** — Ollama (local) · OpenAI · Claude, chosen via `.env`
- ⚡ **FastAPI backend** with OpenAPI docs + a minimal web UI
- 🐳 **Dockerized** (app + Ollama via Docker Compose)

## Architecture

```
Upload ─▶ Ingestion (load · split · embed) ─▶ ChromaDB (persistent vectors)
                                                     │
Question ─▶ history-aware retriever ─▶ top-k context ─▶ LLM ─▶ grounded answer + sources
                  ▲                                              │
                  └────────────── per-session memory ◀───────────┘
```

| Layer | Tech |
|---|---|
| API | FastAPI |
| Orchestration | LangChain |
| Vector store | ChromaDB (persistent) |
| LLM | Ollama · OpenAI · Claude (configurable) |
| Embeddings | sentence-transformers (local, default) · Ollama · OpenAI |

> **Why embeddings are configured separately from the LLM:** Anthropic has no
> embeddings endpoint, so `EMBEDDING_PROVIDER` is independent of `LLM_PROVIDER`.
> You can run "Claude for answers + local embeddings for retrieval."

## Quick start — Docker (recommended)

```bash
cp .env.example .env
docker compose up --build
# one-time: pull the default local models into the Ollama container
docker compose exec ollama ollama pull llama3.2
docker compose exec ollama ollama pull nomic-embed-text
```

Open **http://localhost:8000**, upload a document, and ask away.
API docs: **http://localhost:8000/docs**.

## Quick start — local Python

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload
```

Default embeddings (`sentence-transformers/all-MiniLM-L6-v2`) download once on first
use. For the default `ollama` LLM, have [Ollama](https://ollama.com) running and the
models pulled (`ollama pull llama3.2`).

## Choosing a provider

Edit `.env`:

```ini
# Claude for answers, local embeddings for retrieval
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
EMBEDDING_PROVIDER=sentence_transformers

# Or fully OpenAI
LLM_PROVIDER=openai
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=sk-...
```

`GET /api/health` reports the active providers and how many chunks are indexed.

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/ingest` | Upload & index one or more files (multipart `files`) |
| `POST` | `/api/chat` | `{session_id, message}` → `{answer, sources[]}` |
| `GET` | `/api/sessions/{id}/history` | Conversation history for a session |
| `DELETE` | `/api/sessions/{id}` | Clear a session's memory |
| `GET` | `/api/health` | Status + active providers + indexed chunk count |
| `GET` | `/` | Minimal chat + upload UI |

## Tests

The suite runs **fully offline** — fake LLM and deterministic fake embeddings, no
provider or network needed:

```bash
pip install -r requirements.txt
pytest
```

## Project layout

```
app/
  main.py            FastAPI app
  config.py          Settings from .env
  models/schemas.py  Request/response models
  core/
    providers.py     LLM + embedding factory
    vectorstore.py   Persistent Chroma wrapper
    ingestion.py     Load · split · index
    rag.py           Conversational RAG chain
    memory.py        Per-session history
  api/routes.py      Endpoints
  ui/index.html      Web UI
tests/               Offline pytest suite
docker/Dockerfile
docker-compose.yml
```

## Next steps (out of scope for this demo)

Auth & rate limiting · streamed token responses · per-user document collections ·
DB-backed persistent chat history · retrieval reranking.
