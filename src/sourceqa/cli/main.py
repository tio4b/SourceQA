from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from sourceqa.config import get_settings
from sourceqa.eval.runner import run_evaluation
from sourceqa.runtime import create_runtime

app = typer.Typer(help="SourceQA CLI.")


@app.command()
def ingest(
    recreate: Annotated[
        bool,
        typer.Option(
            help="Recreate the Qdrant collection before indexing.",
        ),
    ] = False,
) -> None:
    runtime = create_runtime(get_settings())
    result = runtime.ingest(recreate_collection=recreate)
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


@app.command()
def reindex() -> None:
    runtime = create_runtime(get_settings())
    result = runtime.ingest(recreate_collection=True)
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


@app.command("chat-demo")
def chat_demo(
    question: Annotated[str, typer.Option("--question")] = "How do I enable MFA?",
) -> None:
    runtime = create_runtime(get_settings())
    try:
        result = runtime.answer(session_id="cli-demo", message=question, filters=None)
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


@app.command()
def eval(
    output_path: Annotated[
        Path,
        typer.Option(help="Where to save eval."),
    ] = Path("reports/eval_report.json"),
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    runtime = create_runtime(get_settings())
    try:
        report = run_evaluation(runtime=runtime, dataset_path=get_settings().eval_dataset_path)
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    typer.echo(json.dumps(report["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    app()
