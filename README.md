# SourceQA

A personal RAG project for answering questions about Markdown documents with source references. Built from an educational exercise using Qdrant, LangGraph, and a shared runtime for FastAPI, CLI, and Streamlit.

## What it does

- Indexes Markdown and retrieves context with metadata filters.
- Prepares answers through a supervisor, researcher, writer, and optional reviewer.
- Returns source references and an `ok`, `clarify`, or `refuse` outcome.
- Includes a small evaluation dataset and optional LangSmith tracing.

## Run locally

Requires Python 3.11+ and Docker with Compose. Run commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
cp .env.example .env

docker compose up -d qdrant
sourceqa ingest
sourceqa chat-demo --question "How should API keys be stored?"
```

Wait for Qdrant to accept connections before indexing. The default configuration uses hash embeddings and extractive answers, so no external model credentials are needed.

Start the API:

```bash
make run-api
```

```bash
curl -sS http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "session_id": "demo",
    "message": "How should API keys be stored?",
    "filters": {"topic": "security"}
  }'
```

The response contains `answer`, `citations`, `status`, and `trace_id`.

| Endpoint | Purpose |
| --- | --- |
| `POST /chat` | Answer a question; optional filters match metadata fields |
| `GET /healthz` | Process liveness |
| `GET /readyz` | Qdrant connectivity; does not check whether documents are indexed |

See [Swagger UI](http://127.0.0.1:8000/docs) for the request schema. Filters across fields use AND; lists match any value.

For a container-only run: `docker compose up -d --build`, then `docker compose exec app sourceqa ingest` once Qdrant is ready.

## Web interface

```bash
python -m pip install -e ".[dev,ui]"
make run-ui
```

Streamlit only needs Qdrant.

## Configuration

Defaults live in [service_config.py](src/sourceqa/service_config.py). Export process environment variables to override them. The application reads only credentials from `.env`.

| Setting | Default | Purpose |
| --- | --- | --- |
| `GRAPH_MODE` | `core` | `core` or `full`; full adds reranking and review |
| `LLM_MODEL` | `offline-rule-based` | Extractive generation or a configured chat model |
| `LLM_BASE_URL` | Unset | OpenAI-compatible endpoint |
| `EMBEDDING_MODEL` | `hash://v1` | Hash vectors or a provider embedding model |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant endpoint |
| `LANGSMITH_TRACING` | `false` | Optional tracing |

To connect a chat model, set `LLM_API_KEY` in `.env`, then export the endpoint and model identifier supplied by your provider:

```bash
export LLM_BASE_URL="https://your-provider.example/v1"
export LLM_MODEL="your-chat-model"
GRAPH_MODE=full sourceqa chat-demo --question "How should API keys be stored?"
```

Replace the placeholders with your provider's values. Chat and embeddings share one endpoint and key; keep hash embeddings for chat-only endpoints. Rebuild the index after changing embeddings and restart the API or UI after changing settings. Container overrides must be passed through the service environment.

## Add documents

The starter corpus in `src/sourceqa/data/starter_corpus/` and the evaluation dataset are bundled with the package, including wheel and Docker installs. For your own documents, set `CORPUS_PATH` to a directory of `.md` files. Include YAML front matter:

```markdown
---
doc_id: access-mfa
title: Multi-factor authentication
doc_type: faq
topic: access
updated_at: "2026-03-11"
source: internal://faq/access/mfa
---
# Multi-factor authentication

Use an authenticator app or hardware security key.
```

Use unique document IDs and lowercase topic and document-type values.

```bash
sourceqa reindex
```

Reindexing replaces the collection. Plain `ingest` can leave stale chunks after document changes.

For deployment documents, use `topic=deployments` through the API or leave the UI topic filter empty; its selector currently uses `deploy`.

## Tests and evaluation

```bash
make lint
make test
sourceqa eval --output-path reports/eval_report.json
```

Tests run offline with in-memory stores. [CI](.github/workflows/ci.yml) checks lint and tests on Python 3.12, installing the built wheel and running tests outside the repository to verify bundled data. See [evaluation](docs/evaluation.md) for the 32-case dataset and results, or [architecture](docs/architecture.md) for the graph and tradeoffs.

## Limitations

Hash embeddings, keyword grounding, and source references do not guarantee factual accuracy. Full mode uses lexical reranking, with no separate sparse index; offline review is a pass-through. Some response labels remain in Russian. There is no conversation memory, authentication, or rate limiting.
