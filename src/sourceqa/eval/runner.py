from __future__ import annotations

import json
from pathlib import Path

from sourceqa.eval.metrics import score_example, summarize


def run_evaluation(*, runtime, dataset_path: Path) -> dict:
    examples = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    results = []
    scores = []
    for example in examples:
        result = runtime.answer(
            session_id=f"eval-{example['question_id']}",
            message=example["question"],
            filters=example.get("filters"),
        )
        score = score_example(example, result)
        scores.append(score)
        results.append({"example": example, "result": result, "score": score})
    return {"summary": summarize(scores), "results": results}
