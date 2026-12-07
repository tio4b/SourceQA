from sourceqa.config import Settings
from sourceqa.ingestion.chunking import chunk_documents
from sourceqa.ingestion.loader import load_markdown_documents
from sourceqa.ingestion.metadata import normalize_metadata


def test_loader_reads_markdown_corpus() -> None:
    documents = load_markdown_documents(Settings().corpus_path)
    assert len(documents) >= 10
    assert any(document.metadata["doc_id"] == "faq-access-mfa" for document in documents)


def test_chunk_documents_assigns_chunk_ids() -> None:
    documents = [
        normalize_metadata(document)
        for document in load_markdown_documents(Settings().corpus_path)
    ]
    chunks = chunk_documents(documents, chunk_size=180, chunk_overlap=20)
    assert chunks
    assert chunks[0].metadata["chunk_id"].startswith(chunks[0].metadata["doc_id"])
    assert "section" in chunks[0].metadata
    assert chunks[0].metadata["section"] == "Multi-factor authentication FAQ"
