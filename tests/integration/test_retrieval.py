from sourceqa.config import Settings
from sourceqa.runtime import create_runtime


def test_retrieval_finds_rollback_source_with_topic_filter() -> None:
    settings = Settings(
        qdrant_url=":memory:",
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
