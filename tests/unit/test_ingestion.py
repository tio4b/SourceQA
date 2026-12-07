from pathlib import Path

from sourceqa.ingestion.chunking import chunk_documents
from sourceqa.ingestion.loader import load_markdown_documents
from sourceqa.ingestion.metadata import normalize_metadata


def corpus_path() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "starter_corpus"


def test_loader_reads_markdown_corpus() -> None:
    documents = load_markdown_documents(corpus_path())
    assert len(documents) >= 10
    assert any(document.metadata["doc_id"] == "faq-access-mfa" for document in documents)


def test_chunk_documents_assigns_chunk_ids() -> None:
    documents = [
        normalize_metadata(document)
        for document in load_markdown_documents(corpus_path())
    ]
    chunks = chunk_documents(documents, chunk_size=180, chunk_overlap=20)
    assert chunks
    assert chunks[0].metadata["chunk_id"].startswith(chunks[0].metadata["doc_id"])
    assert "section" in chunks[0].metadata
    assert chunks[0].metadata["section"] == "Multi-factor authentication FAQ"
