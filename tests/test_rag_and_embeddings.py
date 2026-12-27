from unittest.mock import MagicMock, patch

import pytest

from app.embeddings.ollama_embeddings import EmbeddingError, OllamaEmbeddingClient
from app.models.schemas import SourceCitation
from app.services.llm_service import build_grounded_prompt
from app.services.rag_service import NO_CONTEXT_MESSAGE, RAGService


def test_embedding_client_applies_nomic_prefixes_and_batches():
    client = OllamaEmbeddingClient(
        base_url="http://localhost:11434",
        model="nomic-embed-text:latest",
    )

    mock_response = MagicMock()
    mock_response.json.return_value = {"embeddings": [[0.1, 0.2], [0.3, 0.4]]}
    mock_response.raise_for_status.return_value = None

    with patch("app.embeddings.ollama_embeddings.httpx.Client") as mock_http:
        mock_http.return_value.__enter__.return_value.post.return_value = mock_response
        vectors = client.embed_documents(["alpha", "beta"], batch_size=10)
        assert vectors == [[0.1, 0.2], [0.3, 0.4]]
        sent_payload = mock_http.return_value.__enter__.return_value.post.call_args.kwargs["json"]
        assert sent_payload["input"] == ["search_document: alpha", "search_document: beta"]


def test_embedding_client_query_prefix():
    client = OllamaEmbeddingClient(
        base_url="http://localhost:11434",
        model="nomic-embed-text:latest",
    )

    mock_response = MagicMock()
    mock_response.json.return_value = {"embeddings": [[0.5, 0.6]]}
    mock_response.raise_for_status.return_value = None

    with patch("app.embeddings.ollama_embeddings.httpx.Client") as mock_http:
        mock_http.return_value.__enter__.return_value.post.return_value = mock_response
        vector = client.embed_query("How many leave days?")
        assert vector == [0.5, 0.6]
        sent_payload = mock_http.return_value.__enter__.return_value.post.call_args.kwargs["json"]
        assert sent_payload["input"] == ["search_query: How many leave days?"]


def test_embedding_client_raises_on_count_mismatch():
    client = OllamaEmbeddingClient(base_url="http://localhost:11434", model="nomic-embed-text")
    mock_response = MagicMock()
    mock_response.json.return_value = {"embeddings": [[0.1, 0.2]]}
    mock_response.raise_for_status.return_value = None

    with patch("app.embeddings.ollama_embeddings.httpx.Client") as mock_http:
        mock_http.return_value.__enter__.return_value.post.return_value = mock_response
        with pytest.raises(EmbeddingError):
            client.embed_documents(["one", "two"])


def test_build_grounded_prompt_includes_filenames_and_pages():
    sources = [
        SourceCitation(
            document_id="d1",
            filename="policy.pdf",
            page_number=3,
            chunk_index=4,
            similarity_score=0.88,
            excerpt="Annual leave is 20 days.",
        )
    ]
    prompt = build_grounded_prompt("How much leave?", sources)
    assert "policy.pdf" in prompt
    assert "Page 3" in prompt
    assert "Annual leave is 20 days." in prompt


def test_rag_service_refuses_when_below_threshold():
    embed_client = MagicMock()
    embed_client.embed_query.return_value = [1.0, 0.0]

    vector_store = MagicMock()
    vector_store.similarity_search.return_value = [
        SourceCitation(
            document_id="d1",
            filename="policy.pdf",
            page_number=1,
            chunk_index=0,
            similarity_score=0.12,
            excerpt="Unrelated text.",
        )
    ]

    llm_client = MagicMock()

    rag = RAGService(
        embedding_client=embed_client,
        vector_store=vector_store,
        llm_client=llm_client,
        default_top_k=5,
        min_similarity_score=0.35,
    )
    response = rag.answer_question("What is the Mars landing date?")
    assert response.grounded is False
    assert response.answer == NO_CONTEXT_MESSAGE
    assert response.sources == []
    assert response.diagnostics.chunks_retrieved == 1
    assert response.diagnostics.chunks_passed_threshold == 0
    assert response.diagnostics.max_similarity_score == 0.12
    llm_client.generate_grounded_answer.assert_not_called()


def test_rag_service_generates_grounded_answer():
    embed_client = MagicMock()
    embed_client.embed_query.return_value = [1.0, 0.0]

    top_source = SourceCitation(
        document_id="d1",
        filename="policy.pdf",
        page_number=1,
        chunk_index=0,
        similarity_score=0.91,
        excerpt="Full-time employees get 20 paid leave days.",
    )
    vector_store = MagicMock()
    vector_store.similarity_search.return_value = [top_source]

    llm_client = MagicMock()
    llm_client.generate_grounded_answer.return_value = "You receive 20 paid leave days (policy.pdf, p. 1)."

    rag = RAGService(
        embedding_client=embed_client,
        vector_store=vector_store,
        llm_client=llm_client,
        default_top_k=5,
        min_similarity_score=0.35,
    )
    response = rag.answer_question("How many leave days do I get?")
    assert response.grounded is True
    assert "20 paid leave days" in response.answer
    assert len(response.sources) == 1
    assert response.diagnostics.chunks_passed_threshold == 1
    llm_client.generate_grounded_answer.assert_called_once()


def test_rag_service_marks_ungrounded_when_llm_refuses():
    embed_client = MagicMock()
    embed_client.embed_query.return_value = [1.0, 0.0]

    borderline_source = SourceCitation(
        document_id="d1",
        filename="policy.pdf",
        page_number=1,
        chunk_index=0,
        similarity_score=0.58,
        excerpt="Office hours are 9 AM to 6 PM.",
    )
    vector_store = MagicMock()
    vector_store.similarity_search.return_value = [borderline_source]

    llm_client = MagicMock()
    llm_client.generate_grounded_answer.return_value = (
        "I could not find this information in the uploaded documents."
    )

    rag = RAGService(
        embedding_client=embed_client,
        vector_store=vector_store,
        llm_client=llm_client,
        default_top_k=5,
        min_similarity_score=0.55,
    )
    response = rag.answer_question("What is the office parking fee?")
    assert response.grounded is False
    assert response.diagnostics.chunks_passed_threshold == 1
    llm_client.generate_grounded_answer.assert_called_once()
