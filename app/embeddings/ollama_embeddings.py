import httpx

from app.core.logging import get_logger

logger = get_logger(__name__)


class EmbeddingError(RuntimeError):
    """Raised when Ollama fails to generate embeddings."""


class OllamaEmbeddingClient:
    """Client for generating vector embeddings via a local Ollama server.

    Supports batching via Ollama's /api/embed endpoint.
    Automatically applies Nomic task prefixes when using nomic-embed-text,
    which improves retrieval accuracy for asymmetric search (short query vs. passage).
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._use_nomic_prefixes = model.lower().startswith("nomic-embed-text")

    def _prepare_texts(self, texts: list[str], is_query: bool) -> list[str]:
        if not self._use_nomic_prefixes:
            return texts
        prefix = "search_query: " if is_query else "search_document: "
        return [f"{prefix}{text}" for text in texts]

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Generate embeddings for document chunks in batches."""
        if not texts:
            return []

        prepared = self._prepare_texts(texts, is_query=False)
        all_embeddings: list[list[float]] = []

        for start in range(0, len(prepared), batch_size):
            batch = prepared[start : start + batch_size]
            batch_vectors = self._request_embeddings(batch)
            all_embeddings.extend(batch_vectors)

        logger.info(
            "Generated %d document embeddings using model '%s'",
            len(all_embeddings),
            self.model,
        )
        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding vector for a user question."""
        prepared = self._prepare_texts([query], is_query=True)
        vectors = self._request_embeddings(prepared)
        if not vectors:
            raise EmbeddingError("Ollama returned an empty embedding list for query.")
        return vectors[0]

    def _request_embeddings(self, inputs: list[str]) -> list[list[float]]:
        url = f"{self.base_url}/api/embed"
        payload = {"model": self.model, "input": inputs}

        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPError as exc:
            logger.exception("Ollama embedding request failed")
            raise EmbeddingError(f"Failed to generate embeddings from Ollama: {exc}") from exc

        embeddings = data.get("embeddings")
        if not embeddings or len(embeddings) != len(inputs):
            raise EmbeddingError(
                f"Expected {len(inputs)} embeddings from Ollama, received {len(embeddings or [])}."
            )
        return embeddings
