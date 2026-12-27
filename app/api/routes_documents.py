from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.api.dependencies import get_ingestion_service, get_vector_store
from app.core.logging import get_logger
from app.embeddings.ollama_embeddings import EmbeddingError
from app.models.schemas import (
    DeleteDocumentResponse,
    DocumentListResponse,
    DocumentUploadResponse,
)
from app.retrieval.vector_store import ChromaVectorStore, VectorStoreError
from app.services.ingestion_service import DuplicateDocumentError, IngestionService
from app.services.pdf_service import (
    EmptyDocumentError,
    InvalidDocumentError,
    PDFExtractionError,
)

logger = get_logger(__name__)
router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and index a PDF document",
)
async def upload_document(
    file: UploadFile = File(...),
    ingestion_service: IngestionService = Depends(get_ingestion_service),
) -> DocumentUploadResponse:
    """Validate, extract text, chunk, embed via Ollama, and persist a PDF in ChromaDB."""
    content = await file.read()
    filename = file.filename or "document.pdf"

    try:
        doc_info = ingestion_service.ingest_pdf(filename=filename, content=content)
    except DuplicateDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except (InvalidDocumentError, EmptyDocumentError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except PDFExtractionError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (EmbeddingError, VectorStoreError) as exc:
        logger.exception("Downstream error during PDF ingestion")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return DocumentUploadResponse(
        message="Document uploaded and indexed successfully.",
        document=doc_info,
    )


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List indexed documents",
)
def list_documents(
    vector_store: ChromaVectorStore = Depends(get_vector_store),
) -> DocumentListResponse:
    """Return all unique PDF documents currently stored in the vector database."""
    try:
        documents = vector_store.list_documents()
    except VectorStoreError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    return DocumentListResponse(total=len(documents), documents=documents)


@router.delete(
    "/{document_id}",
    response_model=DeleteDocumentResponse,
    summary="Delete an indexed document and all its vectors",
)
def delete_document(
    document_id: str,
    vector_store: ChromaVectorStore = Depends(get_vector_store),
    ingestion_service: IngestionService = Depends(get_ingestion_service),
) -> DeleteDocumentResponse:
    """Remove all chunks for document_id from ChromaDB and delete its stored PDF file."""
    try:
        deleted_chunks = vector_store.delete_document(document_id)
    except VectorStoreError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    if deleted_chunks == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' was not found.",
        )

    ingestion_service.delete_document_file(document_id)
    return DeleteDocumentResponse(
        message="Document deleted successfully.",
        document_id=document_id,
        deleted_chunks=deleted_chunks,
    )
