from pathlib import Path

from sourceqa.config import Settings
from sourceqa.eval.runner import run_evaluation
from sourceqa.runtime import create_runtime


def test_evaluation_runs_bundled_dataset() -> None:
    root = Path(__file__).resolve().parents[2]
    settings = Settings(
        qdrant_url=":memory:",
        corpus_path=root / "data" / "starter_corpus",
        graph_mode="core",
        llm_model="offline-rule-based",
        eval_dataset_path=root / "src" / "sourceqa" / "eval" / "dataset.jsonl",
    )
    runtime = create_runtime(settings=settings)
    runtime.ingest(recreate_collection=True)

    report = run_evaluation(runtime=runtime, dataset_path=settings.eval_dataset_path)

    assert report["summary"]["total"] >= 30
    assert "pass_rate" in report["summary"]
