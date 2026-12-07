from __future__ import annotations


def score_example(example: dict, result: dict) -> dict:
    expected_status = example["expected_status"]
    actual_status = result["status"]
    status_ok = expected_status == actual_status

    expected_doc_ids = set(example.get("expected_doc_ids", []))
    actual_citations = " ".join(result.get("citations", []))
    citations_ok = (
        not expected_doc_ids
        or any(doc_id in actual_citations for doc_id in expected_doc_ids)
        or actual_status in {"clarify", "refuse"}
    )

    return {
        "question_id": example["question_id"],
        "status_ok": status_ok,
        "citations_ok": citations_ok,
        "passed": status_ok and citations_ok,
    }


def summarize(scores: list[dict]) -> dict:
    total = len(scores)
    passed = sum(score["passed"] for score in scores)
    status_ok = sum(score["status_ok"] for score in scores)
    citations_ok = sum(score["citations_ok"] for score in scores)
    return {
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 3) if total else 0.0,
        "status_accuracy": round(status_ok / total, 3) if total else 0.0,
        "citation_accuracy": round(citations_ok / total, 3) if total else 0.0,
    }
