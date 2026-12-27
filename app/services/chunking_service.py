from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.logging import get_logger
from app.models.schemas import DocumentChunk, ExtractedPage

logger = get_logger(__name__)


class ChunkingService:
    """Splits extracted PDF pages into overlapping chunks with page metadata."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk_pages(
        self,
        document_id: str,
        filename: str,
        pages: list[ExtractedPage],
    ) -> list[DocumentChunk]:
        """Split each page independently so every chunk preserves exact page numbers."""
        chunks: list[DocumentChunk] = []
        global_index = 0

        for page in pages:
            page_splits = self._splitter.split_text(page.text)
            for text in page_splits:
                cleaned = text.strip()
                if not cleaned:
                    continue
                chunk_id = f"{document_id}_p{page.page_number}_c{global_index}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        document_id=document_id,
                        filename=filename,
                        page_number=page.page_number,
                        chunk_index=global_index,
                        text=cleaned,
                    )
                )
                global_index += 1

        logger.info(
            "Generated %d chunks for '%s' (chunk_size=%d, overlap=%d)",
            len(chunks),
            filename,
            self.chunk_size,
            self.chunk_overlap,
        )
        return chunks
