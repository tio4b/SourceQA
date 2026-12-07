from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from sourceqa.retrieval.filters import build_payload_filter


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    score: float
    metadata: dict[str, Any]
    citation: str


STOPWORDS = {
    "about",
    "after",
    "before",
    "being",
    "does",
    "from",
    "give",
    "have",
    "help",
    "into",
    "more",
    "only",
    "policy",
    "process",
    "question",
    "recipe",
    "system",
    "that",
    "their",
    "them",
    "this",
    "what",
    "when",
    "where",
    "which",
    "with",
    "would",
    "your",
    "tell",
    "guide",
    "runbook",
    "faq",
}


def format_citation(metadata: dict[str, Any]) -> str:
    return (
        f"{metadata.get('doc_id', 'unknown')} · "
        f"{metadata.get('title', 'Untitled')} · "
        f"{metadata.get('section', 'Overview')}"
    )


def extract_keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Zа-яА-Я0-9]{4,}", text.lower())
    return {token for token in tokens if token not in STOPWORDS}


def is_grounded_match(query: str, chunks: list[RetrievedChunk]) -> bool:
    query_terms = extract_keywords(query)
    if not query_terms:
        return False
    combined_text = " ".join(
        " ".join(
            [
                chunk.text,
                chunk.metadata.get("title", ""),
                chunk.metadata.get("topic", ""),
                chunk.metadata.get("doc_type", ""),
            ]
        ).lower()
        for chunk in chunks
    )
    matched_terms = {term for term in query_terms if term in combined_text}
    coverage = len(matched_terms) / len(query_terms)
    return coverage >= 0.5 or len(matched_terms) >= 2


def lexical_overlap(query: str, chunk: RetrievedChunk) -> int:
    query_terms = extract_keywords(query)
    haystack = " ".join(
        [
            chunk.text,
            chunk.metadata.get("title", ""),
            chunk.metadata.get("topic", ""),
            chunk.metadata.get("doc_type", ""),
        ]
    ).lower()
    return sum(term in haystack for term in query_terms)


def supporting_citations(
    query: str,
    chunks: list[RetrievedChunk],
    *,
    max_items: int = 3,
) -> list[str]:
    if not chunks:
        return []
    primary_doc_id = chunks[0].metadata.get("doc_id")
    scored = [(lexical_overlap(query, chunk), chunk) for chunk in chunks]
    positive = [
        chunk.citation
        for overlap, chunk in scored
        if overlap > 0 and (chunk.metadata.get("doc_id") == primary_doc_id or overlap >= 2)
    ]
    ordered = list(dict.fromkeys(positive))
    return ordered[:max_items]


def payload_to_chunk(
    payload: dict[str, Any],
    *,
    score: float = 0.0,
    chunk_id: str | None = None,
) -> RetrievedChunk:
    resolved_chunk_id = chunk_id or str(payload.get("chunk_id", "unknown"))
    return RetrievedChunk(
        chunk_id=resolved_chunk_id,
        text=str(payload.get("text", "")),
        score=score,
        metadata=payload,
        citation=format_citation(payload),
    )


class Retriever:
    def __init__(self, *, store, embeddings, default_top_k: int = 4) -> None:
        self.store = store
        self.embeddings = embeddings
        self.default_top_k = default_top_k

    def retrieve(
        self,
        query: str,
        *,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        limit = top_k or self.default_top_k
        payload_filter = build_payload_filter(filters)
        query_vector = self.embeddings.embed_query(query)
        results = self.store.search(
            query_vector=query_vector,
            payload_filter=payload_filter,
            limit=limit,
        )
        chunks: list[RetrievedChunk] = []
        for hit in results:
            payload = dict(hit.payload or {})
            chunk = payload_to_chunk(
                payload,
                score=float(hit.score),
                chunk_id=str(payload.get("chunk_id", hit.id)),
            )
            chunks.append(chunk)
        if getattr(self.embeddings, "backend_name", "") == "hash":
            lexical_candidates = []
            for record in self.store.fetch_all(payload_filter=payload_filter):
                payload = dict(record.payload or {})
                chunk = payload_to_chunk(
                    payload,
                    score=0.0,
                    chunk_id=str(payload.get("chunk_id", record.id)),
                )
                overlap = lexical_overlap(query, chunk)
                if overlap > 0:
                    lexical_candidates.append((overlap, chunk))
            lexical_candidates.sort(key=lambda item: (item[0], item[1].score), reverse=True)
            seen = {chunk.chunk_id for chunk in chunks}
            for _, chunk in lexical_candidates:
                if chunk.chunk_id not in seen:
                    chunks.append(chunk)
                    seen.add(chunk.chunk_id)
        ranked = sorted(
            chunks,
            key=lambda chunk: (lexical_overlap(query, chunk), chunk.score),
            reverse=True,
        )
        if getattr(self.embeddings, "backend_name", "") == "hash" and ranked:
            top_overlap = lexical_overlap(query, ranked[0])
            primary_doc_id = ranked[0].metadata.get("doc_id")
            if top_overlap > 0:
                ranked = [
                    chunk
                    for chunk in ranked
                    if lexical_overlap(query, chunk) > 0
                    and (
                        chunk.metadata.get("doc_id") == primary_doc_id
                        or lexical_overlap(query, chunk) >= max(2, top_overlap)
                    )
                ]
        return ranked[:limit]
