from functools import lru_cache

from app.core.config import get_settings
from app.embeddings.ollama_embeddings import OllamaEmbeddingClient
from app.retrieval.vector_store import ChromaVectorStore
from app.services.chunking_service import ChunkingService
from app.services.ingestion_service import IngestionService
from app.services.llm_service import OllamaLLMClient
from app.services.rag_service import RAGService


@lru_cache
def get_vector_store() -> ChromaVectorStore:
    settings = get_settings()
    return ChromaVectorStore(
        persist_dir=settings.chroma_path,
        collection_name=settings.chroma_collection_name,
    )


@lru_cache
def get_embedding_client() -> OllamaEmbeddingClient:
    settings = get_settings()
    return OllamaEmbeddingClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_embed_model,
        timeout_seconds=settings.ollama_timeout_seconds,
    )


@lru_cache
def get_llm_client() -> OllamaLLMClient:
    settings = get_settings()
    return OllamaLLMClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_chat_model,
        timeout_seconds=settings.ollama_timeout_seconds,
    )


@lru_cache
def get_chunking_service() -> ChunkingService:
    settings = get_settings()
    return ChunkingService(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )


@lru_cache
def get_ingestion_service() -> IngestionService:
    settings = get_settings()
    return IngestionService(
        upload_dir=settings.upload_path,
        max_file_size_bytes=settings.max_file_size_bytes,
        chunking_service=get_chunking_service(),
        embedding_client=get_embedding_client(),
        vector_store=get_vector_store(),
    )


@lru_cache
def get_rag_service() -> RAGService:
    settings = get_settings()
    return RAGService(
        embedding_client=get_embedding_client(),
        vector_store=get_vector_store(),
        llm_client=get_llm_client(),
        default_top_k=settings.top_k,
        min_similarity_score=settings.min_similarity_score,
    )
