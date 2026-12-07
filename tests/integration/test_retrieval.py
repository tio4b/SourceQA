from pathlib import Path

from sourceqa.config import Settings
from sourceqa.runtime import create_runtime


def test_retrieval_finds_rollback_source_with_topic_filter() -> None:
    root = Path(__file__).resolve().parents[2]
    settings = Settings(
        qdrant_url=":memory:",
        corpus_path=root / "data" / "starter_corpus",
        graph_mode="core",
        llm_model="offline-rule-based",
    )
    runtime = create_runtime(settings=settings)
    runtime.ingest(recreate_collection=True)

    chunks = runtime.retriever.retrieve(
        "When should I start a deployment rollback?",
        filters={"topic": "deployments"},
    )

    assert chunks
    assert any("runbook-deploy-rollback" in chunk.citation for chunk in chunks)
