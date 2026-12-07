from __future__ import annotations

import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from openai import OpenAIError

from sourceqa.agents.prompts import REVIEWER_PROMPT, SUPERVISOR_PROMPT, WRITER_PROMPT
from sourceqa.retrieval.retriever import RetrievedChunk, extract_keywords


class ModelGateway:
    def __init__(self, *, settings) -> None:
        self.settings = settings
        self._chat_model = None
        if settings.llm_model != "offline-rule-based" and settings.llm_api_key:
            self._chat_model = ChatOpenAI(
                model=settings.llm_model,
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
                temperature=0,
            )

    def _invoke(self, system_prompt: str, user_prompt: str) -> str:
        if not self._chat_model:
            return ""
        try:
            response = self._chat_model.invoke(
                [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            )
        except OpenAIError as exc:
            status_code = getattr(exc, "status_code", None)
            body = getattr(exc, "body", None)
            error_type = None
            if isinstance(body, dict):
                error = body.get("error", {})
                if isinstance(error, dict):
                    error_type = error.get("type")
            details = ["LLM provider request failed"]
            if status_code:
                details.append(f"status={status_code}")
            if error_type:
                details.append(f"type={error_type}")
            details.append(str(exc))
            raise RuntimeError(". ".join(details)) from exc
        return str(response.content)

    def route(self, question: str) -> str:
        normalized = re.sub(r"\s+", " ", question.strip().lower())
        if len(normalized.split()) < 4 or normalized in {"help", "подскажи", "что с этим"}:
            return "clarify"
        if _is_ambiguous_question(normalized):
            return "clarify"
        if any(token in normalized for token in ["weather", "bitcoin", "football", "recipe"]):
            return "refuse"
        if _looks_like_internal_question(normalized):
            return "research"
        if self._chat_model:
            response = self._invoke(SUPERVISOR_PROMPT, _build_supervisor_prompt(question))
            route = _parse_route_response(response)
            if route:
                return route
        return "research"

    def draft_answer(self, question: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return "I do not have enough grounded context to answer this question."
        if self._chat_model:
            context = _format_retrieved_context(chunks)
            prompt = f"Question: {question}\n\nContext:\n{context}"
            return self._invoke(WRITER_PROMPT, prompt)
        primary_doc_id = chunks[0].metadata.get("doc_id")
        selected_chunks = [
            chunk for chunk in chunks if chunk.metadata.get("doc_id") == primary_doc_id
        ] or chunks[:1]
        query_terms = extract_keywords(question)
        candidates: list[tuple[int, str, int]] = []
        for chunk in selected_chunks[:2]:
            content_blocks: list[tuple[str, str]] = []
            heading_context = ""
            for line in chunk.text.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith("#"):
                    heading_context = stripped.lstrip("#").strip()
                    continue
                stripped = re.sub(r"^\d+\.\s+", "", stripped)
                content_blocks.append((heading_context, stripped))
            sentence_index = 0
            for heading, block in content_blocks:
                sentences = [
                    sentence.strip()
                    for sentence in re.split(r"(?<=[.!?])\s+", block)
                    if sentence.strip()
                ]
                for sentence in sentences:
                    haystack = f"{heading} {sentence}".lower()
                    overlap = sum(term in haystack for term in query_terms)
                    candidates.append((overlap, sentence, sentence_index))
                    sentence_index += 1
        candidates.sort(key=lambda item: (-item[0], item[2], -len(item[1])))
        snippets = []
        for overlap, sentence, _ in candidates:
            if overlap <= 0 and snippets:
                continue
            if sentence not in snippets and len(sentence) >= 24:
                snippets.append(sentence)
            if len(snippets) == 2:
                break
        if not snippets:
            snippets = [selected_chunks[0].text.strip()]
        return "На основе базы знаний: " + " ".join(snippets)

    def review_answer(self, question: str, draft_answer: str, chunks: list[RetrievedChunk]) -> str:
        if not self._chat_model:
            return draft_answer
        context = _format_retrieved_context(chunks[:3])
        prompt = f"Question: {question}\n\nDraft:\n{draft_answer}\n\nContext:\n{context}"
        reviewed_answer = self._invoke(REVIEWER_PROMPT, prompt)
        if not reviewed_answer.strip() or _looks_like_review_commentary(reviewed_answer):
            return draft_answer
        return reviewed_answer


def _build_supervisor_prompt(question: str) -> str:
    return f"""User question:
{question}

Return one route token only."""


def _parse_route_response(response: str) -> str:
    normalized = re.sub(r"\s+", " ", response.strip().lower())
    if normalized in {"clarify", "research", "refuse"}:
        return normalized
    route_match = re.search(r"\broute\s*[:=-]\s*(clarify|research|refuse)\b", normalized)
    if route_match:
        return route_match.group(1)
    first_token = re.match(r"^(clarify|research|refuse)\b", normalized)
    return first_token.group(1) if first_token else ""


def _format_retrieved_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for index, chunk in enumerate(chunks, start=1):
        metadata = chunk.metadata
        blocks.append(
            "\n".join(
                [
                    f"[{index}]",
                    f"citation: {chunk.citation}",
                    f"doc_id: {metadata.get('doc_id', 'unknown')}",
                    f"title: {metadata.get('title', 'Untitled')}",
                    f"doc_type: {metadata.get('doc_type', 'unknown')}",
                    f"topic: {metadata.get('topic', 'unknown')}",
                    f"updated_at: {metadata.get('updated_at', 'unknown')}",
                    "text:",
                    chunk.text,
                ]
            )
        )
    return "\n\n".join(blocks)


def _looks_like_review_commentary(answer: str) -> bool:
    normalized = re.sub(r"\s+", " ", answer.strip().lower())
    review_markers = (
        "draft answer is",
        "draft is",
        "revised answer could",
        "the revised answer",
        "review:",
        "references:",
        "http://",
        "https://",
    )
    return any(marker in normalized for marker in review_markers)


def _is_ambiguous_question(normalized_question: str) -> bool:
    ambiguous_patterns = (
        r"\bwhat about\b",
        r"\bcan you clarify\b",
        r"\bhow does that\b",
        r"\bhelp me with this\b",
        r"\bthis [a-z-]+ thing\b",
        r"\bthe [a-z-]+ process\b",
    )
    return any(re.search(pattern, normalized_question) for pattern in ambiguous_patterns)


def _looks_like_internal_question(normalized_question: str) -> bool:
    internal_terms = {
        "access",
        "api",
        "approval",
        "approved",
        "billing",
        "customer",
        "deployment",
        "deployments",
        "incident",
        "integration",
        "invoice",
        "invoices",
        "keys",
        "maintenance",
        "authentication",
        "factor",
        "mfa",
        "multi",
        "preview",
        "rollback",
        "sandbox",
        "security",
        "severity",
        "slack",
        "token",
        "tokens",
        "usage",
        "webhook",
    }
    question_terms = set(re.findall(r"[a-zA-Zа-яА-Я0-9]{3,}", normalized_question))
    return bool(question_terms & internal_terms)
