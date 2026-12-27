from pydantic import BaseModel, Field


class ExtractedPage(BaseModel):
    """Plain text extracted from a single PDF page."""

    page_number: int = Field(..., ge=1)
    text: str


class DocumentChunk(BaseModel):
    """A single chunk ready for embedding and vector indexing."""

    chunk_id: str
    document_id: str
    filename: str
    page_number: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    text: str


class DocumentInfo(BaseModel):
    """Metadata describing an indexed document (similar to an API Resource)."""

    document_id: str
    filename: str
    content_hash: str
    page_count: int = Field(..., ge=1)
    chunk_count: int = Field(..., ge=1)
    file_size_bytes: int = Field(..., ge=1)
    uploaded_at: str


class DocumentUploadResponse(BaseModel):
    message: str
    document: DocumentInfo


class DocumentListResponse(BaseModel):
    total: int
    documents: list[DocumentInfo]


class DeleteDocumentResponse(BaseModel):
    message: str
    document_id: str
    deleted_chunks: int


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class SourceCitation(BaseModel):
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    similarity_score: float
    excerpt: str


class RetrievalDiagnostics(BaseModel):
    top_k_requested: int
    chunks_retrieved: int
    chunks_passed_threshold: int
    min_similarity_score: float
    max_similarity_score: float | None = None


class ChatResponse(BaseModel):
    question: str
    answer: str
    grounded: bool
    sources: list[SourceCitation]
    diagnostics: RetrievalDiagnostics


class HealthResponse(BaseModel):
    status: str
    app_name: str
    ollama_reachable: bool
    chat_model: str
    chat_model_available: bool
    embed_model: str
    embed_model_available: bool
    vector_store_ready: bool
    indexed_documents: int
    indexed_chunks: int
