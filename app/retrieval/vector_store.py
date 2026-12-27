from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.logging import get_logger
from app.models.schemas import DocumentChunk, DocumentInfo, SourceCitation

logger = get_logger(__name__)


class VectorStoreError(RuntimeError):
    """Raised when ChromaDB persistence or query operations fail."""


class ChromaVectorStore:
    """Persistent ChromaDB repository for document chunks and cosine similarity search.

    Uses cosine distance (hnsw:space = 'cosine').
    Chroma returns distance = 1 - cosine_similarity, which we convert back to
    a bounded similarity score in [0.0, 1.0] for diagnostics and thresholding.

    Comparable to a dedicated Repository class in Laravel wrapping a search index.
    """

    def __init__(self, persist_dir: Path, collection_name: str) -> None:
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        try:
            self._client = chromadb.PersistentClient(
                path=str(self.persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            logger.exception("Failed to initialize ChromaDB at '%s'", self.persist_dir)
            raise VectorStoreError(f"Could not initialize ChromaDB: {exc}") from exc

    def count_chunks(self) -> int:
        """Return total number of indexed chunks in the collection."""
        return self._collection.count()

    def find_document_by_hash(self, content_hash: str) -> DocumentInfo | None:
        """Return existing DocumentInfo if a document with this SHA-256 hash is indexed."""
        result = self._collection.get(
            where={"content_hash": content_hash},
            include=["metadatas"],
            limit=1,
        )
        metadatas = result.get("metadatas") or []
        if not metadatas:
            return None
        return self._metadata_to_document_info(metadatas[0])

    def add_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
        document_info: DocumentInfo,
    ) -> None:
        """Persist chunk texts, embeddings, and rich metadata into ChromaDB."""
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")
        if not chunks:
            return

        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas = [
            {
                "document_id": document_info.document_id,
                "filename": document_info.filename,
                "content_hash": document_info.content_hash,
                "page_count": document_info.page_count,
                "chunk_count": document_info.chunk_count,
                "file_size_bytes": document_info.file_size_bytes,
                "uploaded_at": document_info.uploaded_at,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
            }
            for chunk in chunks
        ]

        try:
            self._collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )
        except Exception as exc:
            logger.exception("Failed to store chunks for document '%s'", document_info.document_id)
            raise VectorStoreError(f"Failed to persist chunks in ChromaDB: {exc}") from exc

        logger.info(
            "Stored %d chunks for document '%s' (%s)",
            len(chunks),
            document_info.filename,
            document_info.document_id,
        )

    def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int,
    ) -> list[SourceCitation]:
        """Retrieve top-k chunks ordered by highest cosine similarity score."""
        total = self.count_chunks()
        if total == 0:
            return []

        effective_k = min(top_k, total)
        try:
            result = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=effective_k,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.exception("ChromaDB similarity search failed")
            raise VectorStoreError(f"Similarity search failed: {exc}") from exc

        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        citations: list[SourceCitation] = []
        for doc_text, meta, distance in zip(documents, metadatas, distances):
            # Chroma cosine distance = 1 - cosine_similarity
            similarity = round(max(0.0, min(1.0, 1.0 - float(distance))), 4)
            citations.append(
                SourceCitation(
                    document_id=str(meta["document_id"]),
                    filename=str(meta["filename"]),
                    page_number=int(meta["page_number"]),
                    chunk_index=int(meta["chunk_index"]),
                    similarity_score=similarity,
                    excerpt=str(doc_text),
                )
            )

        citations.sort(key=lambda c: c.similarity_score, reverse=True)
        return citations

    def list_documents(self) -> list[DocumentInfo]:
        """Return unique indexed documents sorted by newest upload first."""
        result = self._collection.get(include=["metadatas"])
        metadatas = result.get("metadatas") or []

        by_id: dict[str, DocumentInfo] = {}
        for meta in metadatas:
            doc_id = str(meta.get("document_id", ""))
            if doc_id and doc_id not in by_id:
                by_id[doc_id] = self._metadata_to_document_info(meta)

        return sorted(by_id.values(), key=lambda d: d.uploaded_at, reverse=True)

    def delete_document(self, document_id: str) -> int:
        """Delete all chunks belonging to a document ID and return deleted count."""
        existing = self._collection.get(
            where={"document_id": document_id},
            include=[],
        )
        ids = existing.get("ids") or []
        if not ids:
            return 0

        self._collection.delete(ids=ids)
        logger.info("Deleted %d chunks for document_id '%s'", len(ids), document_id)
        return len(ids)

    @staticmethod
    def _metadata_to_document_info(meta: dict) -> DocumentInfo:
        return DocumentInfo(
            document_id=str(meta["document_id"]),
            filename=str(meta["filename"]),
            content_hash=str(meta["content_hash"]),
            page_count=int(meta["page_count"]),
            chunk_count=int(meta["chunk_count"]),
            file_size_bytes=int(meta["file_size_bytes"]),
            uploaded_at=str(meta["uploaded_at"]),
        )
