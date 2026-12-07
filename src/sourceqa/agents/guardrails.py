from __future__ import annotations


def build_refusal_message() -> str:
    return (
        "I cannot answer this from the current knowledge base. "
        "Please narrow the request or add the relevant source material."
    )


def build_clarification_message() -> str:
    return "Please уточни вопрос: не хватает контекста, чтобы выбрать правильный документ или тему."


def is_insufficient_answer(answer: str) -> bool:
    normalized = answer.strip().lower()
    return "i do not have enough grounded context to answer this question" in normalized


def ensure_citations(answer: str, citations: list[str]) -> str:
    if not citations:
        return build_refusal_message()
    unique_citations = list(dict.fromkeys(citations))
    lines = [answer.strip(), "", "Источники:"]
    lines.extend(f"- {citation}" for citation in unique_citations)
    return "\n".join(lines)
