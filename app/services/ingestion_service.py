import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.core.logging import get_logger
from app.embeddings.ollama_embeddings import OllamaEmbeddingClient
from app.models.schemas import DocumentInfo
from app.retrieval.vector_store import ChromaVectorStore
from app.services.chunking_service import ChunkingService
from app.services.pdf_service import (
    compute_sha256,
    extract_pages,
    sanitize_filename,
    validate_pdf_upload,
)

logger = get_logger(__name__)


class DuplicateDocumentError(ValueError):
    """Raised when a PDF with the exact same content hash is already indexed."""

    def __init__(self, existing: DocumentInfo) -> None:
        self.existing = existing
        super().__init__(
            f"Duplicate document: '{existing.filename}' is already indexed "
            f"(document_id={existing.document_id})."
        )


class IngestionService:
    """Orchestrates the RAG write pipeline: validate -> dedup -> extract -> chunk -> embed -> store."""

    def __init__(
        self,
        upload_dir: Path,
        max_file_size_bytes: int,
        chunking_service: ChunkingService,
        embedding_client: OllamaEmbeddingClient,
        vector_store: ChromaVectorStore,
    ) -> None:
        self.upload_dir = Path(upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.max_file_size_bytes = max_file_size_bytes
        self.chunking_service = chunking_service
        self.embedding_client = embedding_client
        self.vector_store = vector_store

    def ingest_pdf(self, filename: str, content: bytes) -> DocumentInfo:
        """Validate, extract, chunk, embed, and persist a single PDF document."""
        safe_name = sanitize_filename(filename)
        validate_pdf_upload(safe_name, content, self.max_file_size_bytes)

        content_hash = compute_sha256(content)
        existing = self.vector_store.find_document_by_hash(content_hash)
        if existing is not None:
            logger.info("Duplicate upload skipped for '%s' (hash=%s)", safe_name, content_hash[:12])
            raise DuplicateDocumentError(existing)

        pages = extract_pages(content, safe_name)
        document_id = uuid.uuid4().hex[:12]

        chunks = self.chunking_service.chunk_pages(
            document_id=document_id,
            filename=safe_name,
            pages=pages,
        )
        if not chunks:
            raise ValueError(f"Could not produce any chunks from '{safe_name}'.")

        embeddings = self.embedding_client.embed_documents([c.text for c in chunks])

        document_info = DocumentInfo(
            document_id=document_id,
            filename=safe_name,
            content_hash=content_hash,
            page_count=len(pages),
            chunk_count=len(chunks),
            file_size_bytes=len(content),
            uploaded_at=datetime.now(timezone.utc).isoformat(),
        )

        # Save original PDF locally (gitignored) and store vectors persistently.
        stored_path = self.upload_dir / f"{document_id}_{safe_name}"
        stored_path.write_bytes(content)

        try:
            self.vector_store.add_chunks(chunks, embeddings, document_info)
        except Exception:
            # Roll back saved file if vector indexing fails.
            stored_path.unlink(missing_ok=True)
            raise

        return document_info

    def delete_document_file(self, document_id: str) -> None:
        """Remove stored local PDF matching document_id if present."""
        for path in self.upload_dir.glob(f"{document_id}_*"):
            path.unlink(missing_ok=True)
