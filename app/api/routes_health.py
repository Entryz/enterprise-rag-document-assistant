from fastapi import APIRouter, Depends

from app.api.dependencies import get_llm_client, get_vector_store
from app.core.config import Settings, get_settings
from app.models.schemas import HealthResponse
from app.retrieval.vector_store import ChromaVectorStore
from app.services.llm_service import OllamaLLMClient

router = APIRouter(tags=["Health"])


def _model_is_available(target: str, available_models: set[str]) -> bool:
    if target in available_models:
        return True
    base = target.split(":")[0]
    return any(name == target or name.startswith(f"{base}:") for name in available_models)


@router.get("/health", response_model=HealthResponse, summary="Service health check")
def health_check(
    settings: Settings = Depends(get_settings),
    llm_client: OllamaLLMClient = Depends(get_llm_client),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
) -> HealthResponse:
    """Inspect Ollama reachability, pulled models, and ChromaDB readiness."""
    ollama_reachable, available_models = llm_client.list_available_models()
    chat_ok = _model_is_available(settings.ollama_chat_model, available_models)
    embed_ok = _model_is_available(settings.ollama_embed_model, available_models)

    vector_store_ready = True
    doc_count = 0
    chunk_count = 0
    try:
        chunk_count = vector_store.count_chunks()
        doc_count = len(vector_store.list_documents())
    except Exception:
        vector_store_ready = False

    overall = "ok" if (ollama_reachable and chat_ok and embed_ok and vector_store_ready) else "degraded"
    return HealthResponse(
        status=overall,
        app_name=settings.app_name,
        ollama_reachable=ollama_reachable,
        chat_model=settings.ollama_chat_model,
        chat_model_available=chat_ok,
        embed_model=settings.ollama_embed_model,
        embed_model_available=embed_ok,
        vector_store_ready=vector_store_ready,
        indexed_documents=doc_count,
        indexed_chunks=chunk_count,
    )
