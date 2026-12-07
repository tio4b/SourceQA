from sourceqa.agents.guardrails import is_insufficient_answer
from sourceqa.agents.model_gateway import ModelGateway, _parse_route_response
from sourceqa.config import Settings


def test_internal_questions_route_to_research_before_llm(monkeypatch) -> None:
    gateway = ModelGateway(settings=Settings(llm_model="offline-rule-based"))
    gateway._chat_model = object()
    monkeypatch.setattr(gateway, "_invoke", lambda *_args: "clarify")

    assert (
        gateway.route("How long can sandbox access be approved without extra security review?")
        == "research"
    )
    assert gateway.route("What is the standard maintenance window?") == "research"
    assert gateway.route("What is severity 2 in the security incident runbook?") == "research"


def test_reviewer_commentary_falls_back_to_draft(monkeypatch) -> None:
    gateway = ModelGateway(settings=Settings(llm_model="offline-rule-based"))
    gateway._chat_model = object()
    monkeypatch.setattr(
        gateway,
        "_invoke",
        lambda *_args: (
            "The draft answer is acceptable. References: "
            "https://example.com/security-guidance"
        ),
    )

    draft = "API keys must be stored in the approved secrets manager."
    assert gateway.review_answer("How should API keys be stored?", draft, []) == draft


def test_route_parser_accepts_strict_and_labeled_routes() -> None:
    assert _parse_route_response("research") == "research"
    assert _parse_route_response("route: refuse") == "refuse"
    assert _parse_route_response("clarify\nThe question is too broad.") == "clarify"
    assert _parse_route_response("I would ask a follow-up question.") == ""


def test_insufficient_context_answer_is_detected() -> None:
    assert is_insufficient_answer(
        "I do not have enough grounded context to answer this question."
    )
    assert not is_insufficient_answer("API keys must be stored in the approved secrets manager.")
