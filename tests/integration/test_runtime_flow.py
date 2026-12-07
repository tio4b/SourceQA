from pathlib import Path

from sourceqa.config import Settings
from sourceqa.runtime import create_runtime


def test_runtime_ingest_and_answer() -> None:
    settings = Settings(
        qdrant_url=":memory:",
        corpus_path=Path(__file__).resolve().parents[2] / "data" / "starter_corpus",
        graph_mode="core",
        llm_model="offline-rule-based",
    )
    runtime = create_runtime(settings=settings)
    ingest_result = runtime.ingest(recreate_collection=True)
    assert ingest_result["documents"] >= 10

    response = runtime.answer(
        session_id="integration-test",
        message="When should I start a deployment rollback?",
        filters={"topic": "deployments"},
    )
    assert response["status"] == "ok"
    assert any("runbook-deploy-rollback" in citation for citation in response["citations"])
    assert "Источники:" in response["answer"]


def test_runtime_clarifies_ambiguous_question() -> None:
    settings = Settings(
        qdrant_url=":memory:",
        corpus_path=Path(__file__).resolve().parents[2] / "data" / "starter_corpus",
        graph_mode="core",
        llm_model="offline-rule-based",
    )
    runtime = create_runtime(settings=settings)
    runtime.ingest(recreate_collection=True)

    response = runtime.answer(
        session_id="integration-clarify",
        message="How does that integration work?",
        filters=None,
    )
    assert response["status"] == "clarify"
    assert response["citations"] == []


def test_runtime_answer_uses_grounded_fact_in_offline_mode() -> None:
    settings = Settings(
        qdrant_url=":memory:",
        corpus_path=Path(__file__).resolve().parents[2] / "data" / "starter_corpus",
        graph_mode="core",
        llm_model="offline-rule-based",
    )
    runtime = create_runtime(settings=settings)
    runtime.ingest(recreate_collection=True)

    response = runtime.answer(
        session_id="integration-fact",
        message="How should API keys be stored?",
        filters=None,
    )
    assert response["status"] == "ok"
    assert "approved secrets manager" in response["answer"]
    assert all("faq-security-api-keys" in citation for citation in response["citations"])


def test_runtime_prefers_relevant_sentence_within_document() -> None:
    settings = Settings(
        qdrant_url=":memory:",
        corpus_path=Path(__file__).resolve().parents[2] / "data" / "starter_corpus",
        graph_mode="core",
        llm_model="offline-rule-based",
    )
    runtime = create_runtime(settings=settings)
    runtime.ingest(recreate_collection=True)

    response = runtime.answer(
        session_id="integration-release-notes",
        message="When do legacy webhook tokens stop working?",
        filters=None,
    )
    assert response["status"] == "ok"
    assert "June 30, 2026" in response["answer"]
    expected_citation = (
        "release-note-integrations-march-2026 · "
        "March 2026 integrations release notes · "
        "March 2026 integrations release notes"
    )
    assert response["citations"][0] == expected_citation


def test_runtime_uses_heading_context_for_sentence_selection() -> None:
    settings = Settings(
        qdrant_url=":memory:",
        corpus_path=Path(__file__).resolve().parents[2] / "data" / "starter_corpus",
        graph_mode="core",
        llm_model="offline-rule-based",
    )
    runtime = create_runtime(settings=settings)
    runtime.ingest(recreate_collection=True)

    response = runtime.answer(
        session_id="integration-maintenance-window",
        message="What is the standard maintenance window?",
        filters=None,
    )
    assert response["status"] == "ok"
    assert "02:00 and 04:00 UTC" in response["answer"]
    expected_citation = (
        "policy-deployments-maintenance-window · "
        "Maintenance window policy · "
        "Maintenance window policy"
    )
    assert response["citations"] == [
        expected_citation
    ]


def test_reindex_path_can_recreate_collection_twice() -> None:
    settings = Settings(
        qdrant_url=":memory:",
        corpus_path=Path(__file__).resolve().parents[2] / "data" / "starter_corpus",
        graph_mode="core",
        llm_model="offline-rule-based",
    )
    runtime = create_runtime(settings=settings)
    first = runtime.ingest(recreate_collection=True)
    second = runtime.ingest(recreate_collection=True)
    assert first["collection_size"] >= 10
    assert second["collection_size"] == first["collection_size"]
