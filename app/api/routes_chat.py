from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import get_rag_service
from app.core.logging import get_logger
from app.embeddings.ollama_embeddings import EmbeddingError
from app.models.schemas import ChatRequest, ChatResponse
from app.retrieval.vector_store import VectorStoreError
from app.services.llm_service import LLMGenerationError
from app.services.rag_service import RAGService

logger = get_logger(__name__)
router = APIRouter(tags=["Chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Ask a question grounded in uploaded documents",
)
def chat(
    payload: ChatRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> ChatResponse:
    """Embed question, run cosine similarity search, and generate a grounded answer."""
    question = payload.question.strip()
    if len(question) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question must contain at least 2 non-whitespace characters.",
        )

    try:
        return rag_service.answer_question(question=question, top_k=payload.top_k)
    except (EmbeddingError, LLMGenerationError, VectorStoreError) as exc:
        logger.exception("Error while answering chat query")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
