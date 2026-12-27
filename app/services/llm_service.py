import httpx

from app.core.logging import get_logger
from app.models.schemas import SourceCitation

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are a precise Enterprise Document Assistant.
Answer the user's question ONLY using the provided context excerpts below.

Strict rules:
1. Do NOT use outside knowledge, assumptions, or speculation.
2. If the provided context does not contain enough information to answer the question, respond clearly: "I could not find this information in the uploaded documents."
3. Cite source filenames and page numbers inline when stating facts, e.g., (policy.pdf, p. 3).
4. Keep the answer concise, accurate, and directly grounded in the excerpts."""


class LLMGenerationError(RuntimeError):
    """Raised when Ollama fails to generate a chat completion."""


def build_grounded_prompt(question: str, sources: list[SourceCitation]) -> str:
    """Assemble numbered source excerpts with filename and page references."""
    context_blocks = [
        f"[Source {idx}: {src.filename}, Page {src.page_number}]\n{src.excerpt}"
        for idx, src in enumerate(sources, start=1)
    ]
    joined_context = "\n\n---\n\n".join(context_blocks)
    return f"Context:\n{joined_context}\n\nQuestion: {question}\n\nAnswer:"


class OllamaLLMClient:
    """Client for grounded chat generation and health checks via local Ollama."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    def generate_grounded_answer(
        self,
        question: str,
        sources: list[SourceCitation],
    ) -> str:
        """Send retrieved document context and question to Ollama chat model."""
        user_prompt = build_grounded_prompt(question, sources)
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }

        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPError as exc:
            logger.exception("Ollama chat generation failed")
            raise LLMGenerationError(f"Failed to generate answer from Ollama: {exc}") from exc

        message = data.get("message", {})
        content = (message.get("content") or "").strip()
        if not content:
            raise LLMGenerationError("Ollama returned an empty response.")
        return content

    def list_available_models(self) -> tuple[bool, set[str]]:
        """Check whether Ollama is reachable and return pulled model names."""
        url = f"{self.base_url}/api/tags"
        try:
            with httpx.Client(timeout=5.0) as client:
                response = client.get(url)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPError:
            return False, set()

        models = {
            item.get("name", "")
            for item in data.get("models", [])
            if item.get("name")
        }
        return True, models
