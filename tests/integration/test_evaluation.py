from sourceqa.config import Settings
from sourceqa.eval.runner import run_evaluation
from sourceqa.runtime import create_runtime


def test_evaluation_runs_bundled_dataset() -> None:
    settings = Settings(
        qdrant_url=":memory:",
        graph_mode="core",
        llm_model="offline-rule-based",
    )
    runtime = create_runtime(settings=settings)
    runtime.ingest(recreate_collection=True)

    report = run_evaluation(runtime=runtime, dataset_path=settings.eval_dataset_path)

    assert report["summary"]["total"] == 32
    assert "pass_rate" in report["summary"]
