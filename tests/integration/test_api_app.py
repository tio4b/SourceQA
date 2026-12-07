from pathlib import Path

from fastapi.testclient import TestClient

from sourceqa.api.app import app, get_runtime
from sourceqa.config import Settings
from sourceqa.runtime import create_runtime


def test_chat_endpoint_returns_grounded_answer() -> None:
    settings = Settings(
        qdrant_url=":memory:",
        corpus_path=Path(__file__).resolve().parents[2] / "data" / "starter_corpus",
        graph_mode="core",
        llm_model="offline-rule-based",
    )
    runtime = create_runtime(settings=settings)
    runtime.ingest(recreate_collection=True)
    app.dependency_overrides = {}
    get_runtime.cache_clear()

    from sourceqa.api import app as app_module

    app_module.get_runtime = lambda: runtime  # type: ignore[assignment]

    client = TestClient(app)
    response = client.post(
        "/chat",
        json={"session_id": "api-test", "message": "How should API keys be stored?"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert any("faq-security-api-keys" in citation for citation in data["citations"])


def test_chat_endpoint_returns_503_when_index_is_missing() -> None:
    settings = Settings(
        qdrant_url=":memory:",
        corpus_path=Path(__file__).resolve().parents[2] / "data" / "starter_corpus",
        graph_mode="core",
        llm_model="offline-rule-based",
    )
    runtime = create_runtime(settings=settings)
    app.dependency_overrides = {}
    get_runtime.cache_clear()

    from sourceqa.api import app as app_module

    app_module.get_runtime = lambda: runtime  # type: ignore[assignment]

    client = TestClient(app)
    response = client.post(
        "/chat",
        json={"session_id": "api-missing-index", "message": "How should API keys be stored?"},
    )
    assert response.status_code == 503
    assert "Run `sourceqa ingest`" in response.json()["detail"]
