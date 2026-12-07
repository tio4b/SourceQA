from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from sourceqa.retrieval.retriever import RetrievedChunk, Retriever


def build_retrieval_tool(retriever: Retriever):
    @tool("retrieve_knowledge")
    def retrieve_knowledge(
        query: str,
        topic: str | None = None,
        doc_type: str | None = None,
    ) -> str:
        """Вернуть подтвержденные chunks внутренней базы знаний с filters.

        Используй этот инструмент только для вопросов по внутренней базе знаний.
        Передавай `topic` или `doc_type`, когда пользователь явно называет
        область или тип источника.
        """
        filters: dict[str, Any] = {}
        if topic:
            filters["topic"] = topic
        if doc_type:
            filters["doc_type"] = doc_type
        chunks = retriever.retrieve(query, filters=filters or None)
        return format_context(chunks)

    return retrieve_knowledge


def format_context(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(f"{chunk.citation}\n{chunk.text}" for chunk in chunks)
