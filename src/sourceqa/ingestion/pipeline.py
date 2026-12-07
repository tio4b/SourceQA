from __future__ import annotations

from pathlib import Path

from sourceqa.ingestion.chunking import chunk_documents
from sourceqa.ingestion.loader import load_markdown_documents
from sourceqa.ingestion.metadata import normalize_metadata


def run_ingestion(
    *,
    corpus_path: Path,
    store,
    embeddings,
    chunk_size: int,
    chunk_overlap: int,
    recreate_collection: bool = False,
) -> dict[str, int]:
    documents = [normalize_metadata(document) for document in load_markdown_documents(corpus_path)]
    chunks = chunk_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    vectors = embeddings.embed_documents([chunk.page_content for chunk in chunks])
    resolved_size = len(vectors[0]) if vectors else getattr(embeddings, "embedding_size", None)
    store.ensure_collection(recreate=recreate_collection, vector_size=resolved_size)
    store.upsert_documents(chunks=chunks, vectors=vectors)
    return {
        "documents": len(documents),
        "chunks": len(chunks),
        "collection_size": store.count(),
    }
