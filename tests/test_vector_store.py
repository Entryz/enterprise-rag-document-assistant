from pathlib import Path

from app.models.schemas import DocumentChunk, DocumentInfo
from app.retrieval.vector_store import ChromaVectorStore


def _make_doc_info(doc_id: str, filename: str, content_hash: str) -> DocumentInfo:
    return DocumentInfo(
        document_id=doc_id,
        filename=filename,
        content_hash=content_hash,
        page_count=2,
        chunk_count=2,
        file_size_bytes=1234,
        uploaded_at="2026-12-27T10:00:00+00:00",
    )


def test_vector_store_persists_searches_and_deletes(tmp_path: Path):
    persist_dir = tmp_path / "chroma"
    store = ChromaVectorStore(persist_dir=persist_dir, collection_name="test_docs")

    doc_info = _make_doc_info("doc1", "policy.pdf", "hash123")
    chunks = [
        DocumentChunk(
            chunk_id="doc1_p1_c0",
            document_id="doc1",
            filename="policy.pdf",
            page_number=1,
            chunk_index=0,
            text="Annual leave entitlement is 20 days.",
        ),
        DocumentChunk(
            chunk_id="doc1_p2_c1",
            document_id="doc1",
            filename="policy.pdf",
            page_number=2,
            chunk_index=1,
            text="VPN access requires multi-factor authentication.",
        ),
    ]
    embeddings = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ]

    store.add_chunks(chunks, embeddings, doc_info)
    assert store.count_chunks() == 2

    # Verify persistence by opening a fresh client pointing to the same directory.
    reopened = ChromaVectorStore(persist_dir=persist_dir, collection_name="test_docs")
    assert reopened.count_chunks() == 2
    assert reopened.find_document_by_hash("hash123") is not None
    assert reopened.find_document_by_hash("missing") is None

    docs = reopened.list_documents()
    assert len(docs) == 1
    assert docs[0].document_id == "doc1"

    results = reopened.similarity_search([0.99, 0.01, 0.0, 0.0], top_k=2)
    assert len(results) == 2
    assert results[0].page_number == 1
    assert results[0].similarity_score > results[1].similarity_score
    assert results[0].similarity_score > 0.9

    deleted = reopened.delete_document("doc1")
    assert deleted == 2
    assert reopened.count_chunks() == 0
    assert reopened.list_documents() == []
