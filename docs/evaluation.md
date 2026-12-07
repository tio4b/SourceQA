# Evaluation

The JSONL dataset in `src/sourceqa/eval/dataset.jsonl` contains 32 cases: 24 answerable questions, four ambiguous questions, and four out-of-scope questions.

## Run

Index the configured corpus, then evaluate it:

```bash
sourceqa ingest
sourceqa eval --output-path reports/eval_report.json
```

The report contains a summary and per-example results. Inspect scores directly: failed cases do not cause a nonzero CLI exit code.

## Dataset format

Each non-empty line is a JSON object:

```json
{
  "question_id": "security-01",
  "question": "How should API keys be stored?",
  "expected_status": "ok",
  "expected_doc_ids": ["faq-security-api-keys"],
  "filters": {"topic": "security"}
}
```

`expected_doc_ids` and `filters` are optional. Set `EVAL_DATASET_PATH` to use another dataset.

## Metrics

| Field | Definition |
| --- | --- |
| `pass_rate` | Passing cases divided by all cases |
| `status_accuracy` | Fraction with the expected status |
| `citation_accuracy` | Fraction passing the citation check |

A case passes when status and citation checks both pass. Citation checks accept any expected document-ID substring and are skipped for clarification/refusal or empty expected IDs. A refusal on an answerable question still fails the status check.

These metrics check response contracts, not factual accuracy, completeness, or retrieval recall.

## Offline baseline

With the bundled corpus, `hash://v1` embeddings at 48 dimensions, `TOP_K=4`, and `offline-rule-based` generation:

| Graph | Passing cases |
| --- | --- |
| `core` | 32 / 32 |
| `full` | 32 / 32 |

Offline review is a pass-through. These results do not establish improvements in live-model answers.

To compare live configurations, keep the corpus and questions fixed and write separate reports:

```bash
GRAPH_MODE=core sourceqa eval --output-path reports/core.json
GRAPH_MODE=full sourceqa eval --output-path reports/full.json
```

Record model and retrieval settings alongside reports; they are not saved automatically.

## Optional tracing

Set `LANGSMITH_API_KEY` in `.env`, then enable instrumentation:

```bash
LANGSMITH_TRACING=true LANGSMITH_PROJECT=sourceqa-demo \
  sourceqa chat-demo --question "How should API keys be stored?"
```

Find ingestion and answer traces in the configured project. The response UUID is not a LangSmith run ID. Traces may contain questions, context, and answers.
