from app.core.logging import get_logger
from app.embeddings.ollama_embeddings import OllamaEmbeddingClient
from app.models.schemas import ChatResponse, RetrievalDiagnostics
from app.retrieval.vector_store import ChromaVectorStore
from app.services.llm_service import OllamaLLMClient

logger = get_logger(__name__)

NO_CONTEXT_MESSAGE = (
    "I could not find relevant information in the uploaded documents to answer this question."
)


class RAGService:
    """Orchestrates the RAG read pipeline: embed query -> retrieve -> threshold -> generate."""

    def __init__(
        self,
        embedding_client: OllamaEmbeddingClient,
        vector_store: ChromaVectorStore,
        llm_client: OllamaLLMClient,
        default_top_k: int = 5,
        min_similarity_score: float = 0.35,
    ) -> None:
        self.embedding_client = embedding_client
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.default_top_k = default_top_k
        self.min_similarity_score = min_similarity_score

    def answer_question(self, question: str, top_k: int | None = None) -> ChatResponse:
        """Retrieve relevant chunks and generate a grounded answer (or refuse safely)."""
        requested_k = top_k or self.default_top_k
        query_vector = self.embedding_client.embed_query(question)
        retrieved = self.vector_store.similarity_search(query_vector, top_k=requested_k)

        max_score = max((c.similarity_score for c in retrieved), default=None)
        relevant = [c for c in retrieved if c.similarity_score >= self.min_similarity_score]

        diagnostics = RetrievalDiagnostics(
            top_k_requested=requested_k,
            chunks_retrieved=len(retrieved),
            chunks_passed_threshold=len(relevant),
            min_similarity_score=self.min_similarity_score,
            max_similarity_score=max_score,
        )

        # Hallucination guard: never ask the LLM to guess when no chunk passes threshold.
        if not relevant:
            logger.info(
                "No chunks passed similarity threshold %.2f (max_score=%s)",
                self.min_similarity_score,
                max_score,
            )
            return ChatResponse(
                question=question,
                answer=NO_CONTEXT_MESSAGE,
                grounded=False,
                sources=[],
                diagnostics=diagnostics,
            )

        answer = self.llm_client.generate_grounded_answer(question, relevant)
        answer_refused = "could not find this information in the uploaded documents" in answer.lower()
        logger.info(
            "Answered question using %d/%d retrieved chunks (max_score=%s, grounded=%s)",
            len(relevant),
            len(retrieved),
            max_score,
            not answer_refused,
        )
        return ChatResponse(
            question=question,
            answer=answer,
            grounded=not answer_refused,
            sources=relevant,
            diagnostics=diagnostics,
        )
