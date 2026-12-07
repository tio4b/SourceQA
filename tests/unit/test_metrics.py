from sourceqa.eval.metrics import score_example, summarize


def test_score_and_summary() -> None:
    example = {
        "question_id": "q01",
        "expected_status": "ok",
        "expected_doc_ids": ["faq-access-mfa"],
    }
    result = {
        "status": "ok",
        "citations": [
            "faq-access-mfa · Multi-factor authentication FAQ · "
            "Multi-factor authentication FAQ"
        ],
    }
    score = score_example(example, result)
    assert score["passed"] is True
    summary = summarize([score])
    assert summary["pass_rate"] == 1.0
