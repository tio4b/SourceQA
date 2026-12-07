from __future__ import annotations

from collections import defaultdict
from typing import Any

from sourceqa.retrieval.retriever import RetrievedChunk, Retriever


class HybridRetriever:
    def __init__(self, *, dense_retriever: Retriever) -> None:
        self.dense_retriever = dense_retriever

    def retrieve(
        self,
        query: str,
        *,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        dense_results = self.dense_retriever.retrieve(query, filters=filters, top_k=top_k or 6)
        query_terms = {term.lower() for term in query.split() if len(term) > 2}
        reranked: dict[str, tuple[RetrievedChunk, float]] = defaultdict(tuple)
        for rank, chunk in enumerate(dense_results, start=1):
            lexical_bonus = sum(term in chunk.text.lower() for term in query_terms)
            score = (1.0 / rank) + lexical_bonus * 0.2
            reranked[chunk.chunk_id] = (chunk, score)
        ordered = sorted(reranked.values(), key=lambda item: item[1], reverse=True)
        return [chunk for chunk, _ in ordered[: top_k or self.dense_retriever.default_top_k]]
