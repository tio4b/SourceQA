# Architecture

The API, CLI, and UI share `AgentRuntime`, which assembles embeddings, Qdrant, retrieval, model calls, and the LangGraph workflow.

## Ingestion

The loader validates Markdown front matter and splits document bodies into overlapping chunks: 500 characters with 80-character overlap by default. Each chunk retains metadata and receives a stable `<doc_id>::chunk-<index>` identity.

Qdrant stores vectors with cosine distance. Upserts do not remove stale chunks; `reindex` recreates the collection. Use the same embeddings for indexing and queries.

## Answer flow

The runtime checks the collection, creates a request UUID, and runs the graph.

```mermaid
flowchart TD
    Supervisor["Supervisor"] --> Research["Research"]
    Research --> Writer["Writer"]
    Writer --> Mode{"Graph mode"}
    Mode -->|core| Guardrails["Guardrails"]
    Mode -->|full| Reviewer["Reviewer"]
    Reviewer --> Guardrails
    Guardrails --> Response["Response"]
```

These are fixed execution sequences. Nodes skip their main work when the current route does not apply.

| Stage | Behavior |
| --- | --- |
| Supervisor | Choose research, clarification, or refusal using heuristics and, when needed, a chat-model route |
| Research | Retrieve context, check keyword grounding, and select source references |
| Writer | Generate from retrieved context, or extract sentences in offline mode |
| Reviewer | Revise the draft in full mode; pass through when no chat model is active |
| Guardrails | Return the final outcome and append deduplicated references |

The result contains `answer`, `citations`, `status`, and `trace_id`. The UUID is separate from LangSmith run IDs. `session_id` does not enable conversation memory.

## Retrieval and graph modes

Core retrieval queries Qdrant with metadata filters and ranks by lexical overlap, then vector score. Hash mode also scans filtered payloads for lexical candidates, so its cost grows with collection size. Full mode adds rank-based lexical reranking.

| Behavior | Core | Full |
| --- | --- | --- |
| Candidate limit | `top_k` | `top_k + 1` |
| Additional reranking wrapper | No | Yes |
| Answer-review node | No | Yes |

There is no separate sparse index or learned reranker. Grounding uses keyword overlap. Up to three references are returned as `doc_id · title · section`; section labels come from document metadata or its first heading.

## Model integration

`ModelGateway` uses `ChatOpenAI` when a chat model and key are configured; otherwise it extracts sentences from context. Chat and embedding clients share one endpoint and key.

The reviewer checks the draft against up to three chunks. Offline review leaves it unchanged. Neither review nor source references guarantee factual accuracy.

## Practical boundaries

Restart the API or UI after configuration changes. Readiness checks only Qdrant connectivity. Index rebuilds are not atomic, and the workflow has no autonomous planning or persistent sessions.
