from __future__ import annotations

from langchain_core.documents import Document

REQUIRED_FIELDS = ("doc_id", "title", "doc_type", "topic", "updated_at", "source")


def normalize_metadata(document: Document) -> Document:
    metadata = dict(document.metadata)
    for field in REQUIRED_FIELDS:
        if not metadata.get(field):
            raise ValueError(f"Missing required metadata field: {field}")
    metadata["doc_type"] = str(metadata["doc_type"]).lower()
    metadata["topic"] = str(metadata["topic"]).lower()
    metadata["source"] = str(metadata["source"])
    return Document(page_content=document.page_content, metadata=metadata)
