from pathlib import Path

from fastapi.testclient import TestClient

from app.api.dependencies import (
    get_embedding_client,
    get_ingestion_service,
    get_llm_client,
    get_rag_service,
    get_vector_store,
)
from app.main import app
from app.models.schemas import SourceCitation
from app.retrieval.vector_store import ChromaVectorStore
from app.services.chunking_service import ChunkingService
from app.services.ingestion_service import IngestionService
from app.services.rag_service import NO_CONTEXT_MESSAGE, RAGService


class FakeEmbeddingClient:
    """Deterministic bag-of-keywords embedding client for fast API tests."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)

    @staticmethod
    def _encode(text: str) -> list[float]:
        lower = text.lower()
        return [
            1.0 if any(k in lower for k in ("leave", "annual", "days")) else 0.0,
            1.0 if any(k in lower for k in ("remote", "manager", "hours")) else 0.0,
            1.0 if any(k in lower for k in ("planet", "mars", "rocket")) else 0.0,
        ]


class FakeLLMClient:
    def list_available_models(self) -> tuple[bool, set[str]]:
        return True, {"qwen3:4b-instruct", "nomic-embed-text:latest"}

    def generate_grounded_answer(self, question: str, sources: list[SourceCitation]) -> str:
        first = sources[0]
        return f"Based on {first.filename} (p. {first.page_number}): {first.excerpt[:80]}"


def _build_test_client(tmp_path: Path) -> TestClient:
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="api_test")
    embed_client = FakeEmbeddingClient()
    llm_client = FakeLLMClient()
    chunking = ChunkingService(chunk_size=500, chunk_overlap=50)
    ingestion = IngestionService(
        upload_dir=tmp_path / "uploads",
        max_file_size_bytes=5 * 1024 * 1024,
        chunking_service=chunking,
        embedding_client=embed_client,  # type: ignore[arg-type]
        vector_store=store,
    )
    rag = RAGService(
        embedding_client=embed_client,  # type: ignore[arg-type]
        vector_store=store,
        llm_client=llm_client,  # type: ignore[arg-type]
        default_top_k=3,
        min_similarity_score=0.5,
    )

    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_embedding_client] = lambda: embed_client
    app.dependency_overrides[get_llm_client] = lambda: llm_client
    app.dependency_overrides[get_ingestion_service] = lambda: ingestion
    app.dependency_overrides[get_rag_service] = lambda: rag
    return TestClient(app)


def test_full_api_lifecycle(tmp_path: Path, sample_pdf_bytes: bytes, blank_pdf_bytes: bytes):
    client = _build_test_client(tmp_path)
    try:
        # 1. Health & Swagger docs
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert client.get("/openapi.json").status_code == 200

        # 2. Invalid file uploads
        bad_ext = client.post(
            "/documents/upload",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert bad_ext.status_code == 400

        blank_upload = client.post(
            "/documents/upload",
            files={"file": ("blank.pdf", blank_pdf_bytes, "application/pdf")},
        )
        assert blank_upload.status_code == 400

        # 3. Valid upload
        upload = client.post(
            "/documents/upload",
            files={"file": ("hr_policy.pdf", sample_pdf_bytes, "application/pdf")},
        )
        assert upload.status_code == 201
        doc_id = upload.json()["document"]["document_id"]
        assert upload.json()["document"]["page_count"] == 2

        # 4. Duplicate upload blocked
        dup = client.post(
            "/documents/upload",
            files={"file": ("hr_policy_copy.pdf", sample_pdf_bytes, "application/pdf")},
        )
        assert dup.status_code == 409

        # 5. List documents
        listed = client.get("/documents")
        assert listed.status_code == 200
        assert listed.json()["total"] == 1
        assert listed.json()["documents"][0]["document_id"] == doc_id

        # 6. Grounded chat question
        chat_ok = client.post("/chat", json={"question": "How many annual leave days?"})
        assert chat_ok.status_code == 200
        body = chat_ok.json()
        assert body["grounded"] is True
        assert body["sources"][0]["filename"] == "hr_policy.pdf"
        assert body["sources"][0]["page_number"] == 1
        assert body["diagnostics"]["chunks_passed_threshold"] >= 1

        # 7. Missing-context question
        chat_missing = client.post("/chat", json={"question": "When is the Mars rocket launch?"})
        assert chat_missing.status_code == 200
        missing_body = chat_missing.json()
        assert missing_body["grounded"] is False
        assert missing_body["answer"] == NO_CONTEXT_MESSAGE
        assert missing_body["sources"] == []

        # 8. Delete document & confirm 404 on repeat
        deleted = client.delete(f"/documents/{doc_id}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted_chunks"] >= 2

        delete_again = client.delete(f"/documents/{doc_id}")
        assert delete_again.status_code == 404
        assert client.get("/documents").json()["total"] == 0
    finally:
        app.dependency_overrides.clear()
