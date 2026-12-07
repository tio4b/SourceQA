import os

from sourceqa.config import Settings, load_settings
from sourceqa.runtime import create_runtime


def test_settings_uses_together_api_key_as_fallback(monkeypatch) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("TOGETHER_API_KEY", "together-key")

    settings = load_settings(env_file=None)

    assert settings.llm_api_key == "together-key"


def test_settings_prefers_llm_api_key_over_together_api_key(monkeypatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "llm-key")
    monkeypatch.setenv("TOGETHER_API_KEY", "together-key")

    settings = load_settings(env_file=None)

    assert settings.llm_api_key == "llm-key"


def test_env_file_does_not_override_public_service_config(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("GRAPH_MODE", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "LLM_API_KEY=file-key",
                "LLM_MODEL=not-from-env-file",
                "GRAPH_MODE=full",
            ]
        ),
        encoding="utf-8",
    )

    settings = load_settings(env_file=env_file)

    assert settings.llm_api_key == "file-key"
    assert settings.llm_model == "offline-rule-based"
    assert settings.graph_mode == "core"


def test_process_environment_can_override_public_config(monkeypatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "Qwen/Qwen3.5-9B")
    monkeypatch.setenv("GRAPH_MODE", "full")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")

    settings = load_settings(env_file=None)

    assert settings.llm_model == "Qwen/Qwen3.5-9B"
    assert settings.graph_mode == "full"
    assert settings.langsmith_tracing is True


def test_process_environment_can_override_data_paths(tmp_path, monkeypatch) -> None:
    corpus = tmp_path / "corpus"
    dataset = tmp_path / "evaluation.jsonl"
    monkeypatch.setenv("CORPUS_PATH", str(corpus))
    monkeypatch.setenv("EVAL_DATASET_PATH", str(dataset))

    settings = load_settings(env_file=None)

    assert settings.corpus_path == corpus
    assert settings.eval_dataset_path == dataset


def test_create_runtime_exports_langsmith_environment() -> None:
    original_env = {
        "LANGSMITH_API_KEY": os.environ.get("LANGSMITH_API_KEY"),
        "LANGSMITH_TRACING": os.environ.get("LANGSMITH_TRACING"),
        "LANGCHAIN_TRACING_V2": os.environ.get("LANGCHAIN_TRACING_V2"),
        "LANGSMITH_PROJECT": os.environ.get("LANGSMITH_PROJECT"),
    }
    settings = Settings(
        qdrant_url=":memory:",
        graph_mode="core",
        llm_model="offline-rule-based",
        langsmith_api_key="test-key",
        langsmith_tracing=True,
        langsmith_project="test-project",
    )
    try:
        create_runtime(settings=settings)

        assert os.environ["LANGSMITH_API_KEY"] == "test-key"
        assert os.environ["LANGSMITH_TRACING"] == "true"
        assert os.environ["LANGCHAIN_TRACING_V2"] == "true"
        assert os.environ["LANGSMITH_PROJECT"] == "test-project"
    finally:
        for key, value in original_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
