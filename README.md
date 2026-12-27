# Enterprise RAG Document Assistant

A modular, locally running **Retrieval-Augmented Generation (RAG)** API and UI built with **FastAPI**, **Ollama**, **nomic-embed-text**, **PyMuPDF**, **ChromaDB**, and **Streamlit**.

Upload PDF documents, index them persistently with vector embeddings, and ask natural-language questions that return **grounded answers with document names, page numbers, and cosine similarity diagnostics** — refusing to hallucinate when no relevant context exists.

---

## Architecture

```mermaid
flowchart LR
    subgraph Write["Ingestion Pipeline (POST /documents/upload)"]
        A["PDF Upload"] --> B["Validate & SHA-256 Dedup"]
        B --> C["PyMuPDF Page Extraction"]
        C --> D["Recursive Text Chunking<br/>(size + overlap + page metadata)"]
        D --> E["Ollama nomic-embed-text<br/>(search_document: prefix)"]
        E --> F[("ChromaDB<br/>Persistent HNSW Cosine Index")]
    end

    subgraph Read["Query Pipeline (POST /chat)"]
        Q["User Question"] --> QE["Ollama nomic-embed-text<br/>(search_query: prefix)"]
        QE --> R["Top-K Cosine Similarity Search"]
        F --> R
        R --> T{"Score >= Threshold?"}
        T -- "No" --> NF["Safe Refusal Response<br/>(no LLM call)"]
        T -- "Yes" --> P["Grounded Prompt + Citations"]
        P --> L["Ollama qwen3:4b-instruct"]
        L --> ANS["Answer + Sources + Diagnostics"]
    end
```

### Project Structure

```text
enterprise-rag-document-assistant/
├── app/
│   ├── main.py                  # FastAPI bootstrap, lifespan, middleware, Swagger
│   ├── core/
│   │   ├── config.py            # Pydantic BaseSettings (.env config)
│   │   └── logging.py           # Structured application logging
│   ├── models/
│   │   └── schemas.py           # Request/response DTOs
│   ├── api/
│   │   ├── dependencies.py      # DI service container (singletons)
│   │   ├── routes_health.py     # GET /health
│   │   ├── routes_documents.py  # POST /documents/upload, GET /documents, DELETE /documents/{id}
│   │   └── routes_chat.py       # POST /chat
│   ├── embeddings/
│   │   └── ollama_embeddings.py # Batched Ollama /api/embed client
│   ├── retrieval/
│   │   └── vector_store.py      # Persistent ChromaDB cosine repository
│   └── services/
│       ├── pdf_service.py       # Validation, magic bytes, SHA-256, PyMuPDF
│       ├── chunking_service.py  # Page-aware RecursiveCharacterTextSplitter
│       ├── llm_service.py       # Ollama /api/chat + grounded prompt builder
│       ├── ingestion_service.py # Write-path orchestrator (with rollback on failure)
│       └── rag_service.py       # Read-path orchestrator + hallucination guard
├── tests/                       # Unit & API integration tests (pytest)
├── data/                        # Local PDFs & ChromaDB persistence (gitignored)
├── streamlit_app.py             # Streamlit frontend UI
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

### Backend / Laravel to GenAI Mapping

| GenAI / FastAPI Concept | Laravel Equivalent |
| --- | --- |
| `app/core/config.py` (`BaseSettings`) | `config/*.php` backed by `.env` |
| `app/models/schemas.py` (`Pydantic`) | `FormRequest` validation + API Resources |
| `app/api/dependencies.py` (`Depends`) | Service Container / `AppServiceProvider` |
| `ChromaVectorStore` | Repository wrapping Elasticsearch / Meilisearch |
| `IngestionService` | Upload controller + indexing job |
| `RAGService` | Read service assembling context before calling LLM |

---

## Core RAG Concepts Explained

- **Embeddings:** `nomic-embed-text` turns text into a fixed-length numeric vector capturing semantic meaning. Texts with similar meaning land close together in vector space, even if they use different words (e.g., *"annual vacation"* ≈ *"paid leave"*).
- **Task prefixes:** Nomic embeddings perform best on asymmetric search when documents use `search_document: ` and questions use `search_query: `.
- **Cosine similarity:** Measures the angle between two vectors (`1.0` = identical direction, `0.0` = orthogonal/unrelated). ChromaDB stores cosine distance (`1 - cosine_similarity`), which this app converts back to a `[0.0, 1.0]` similarity score.
- **Chunking & overlap:** Splitting page-by-page preserves accurate page citations. Overlap (default `150` chars) prevents splitting important sentences across chunk boundaries.
- **Hallucination reduction:**
  1. Only retrieved chunks scoring `>= MIN_SIMILARITY_SCORE` (default `0.55`, calibrated against real `nomic-embed-text` scores where unrelated queries average `~0.41` and relevant queries score `~0.85+`) enter the prompt.
  2. If zero chunks qualify, `/chat` returns a safe refusal **without invoking the LLM**.
  3. System prompt strictly forbids outside knowledge and requires inline `(filename, p. X)` citations.

---

## Prerequisites

- Python `3.11+` (tested locally on Windows)
- [Ollama](https://ollama.com/) running locally with:
  ```powershell
  ollama pull nomic-embed-text
  ollama pull qwen3:4b-instruct
  ```

---

## Setup & Run (Windows PowerShell)

1. **Create and activate virtual environment**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure environment variables**
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` to tune `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `MIN_SIMILARITY_SCORE`, `MAX_FILE_SIZE_MB`, or Ollama model names.

3. **Start the FastAPI backend**
   ```powershell
   uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
   ```
   - Swagger UI: `http://127.0.0.1:8000/docs`
   - OpenAPI JSON: `http://127.0.0.1:8000/openapi.json`

4. **Start the Streamlit UI (in a second terminal)**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   streamlit run streamlit_app.py
   ```

---

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Ollama connectivity, model availability, vector DB stats |
| `POST` | `/documents/upload` | Upload & index a PDF (rejects invalid, empty, oversized, duplicate) |
| `GET` | `/documents` | List all indexed documents with metadata |
| `DELETE` | `/documents/{document_id}` | Delete all vectors and stored PDF for a document |
| `POST` | `/chat` | Ask a grounded question with source citations & similarity scores |

### Example Requests

```powershell
# Health check
curl.exe http://127.0.0.1:8000/health

# Upload a PDF
curl.exe -X POST http://127.0.0.1:8000/documents/upload `
  -F "file=@sample_policy.pdf"

# List documents
curl.exe http://127.0.0.1:8000/documents

# Ask a question
curl.exe -X POST http://127.0.0.1:8000/chat `
  -H "Content-Type: application/json" `
  -d "{\"question\": \"How many paid leave days do employees get?\", \"top_k\": 5}"

# Delete a document
curl.exe -X DELETE http://127.0.0.1:8000/documents/<document_id>
```

---

## Running Tests

```powershell
pytest -v
```

Test coverage includes:
- PDF upload validation (extension, empty file, magic bytes, file size limit)
- Filename sanitization and SHA-256 deduplication
- PyMuPDF extraction, blank PDF rejection, corrupted PDF handling
- Chunking metadata preservation and overlap validation
- ChromaDB persistence across restarts, cosine similarity ranking, listing, and deletion
- Ollama embedding task prefixes, batching, and error handling
- Grounded prompt construction and hallucination-guard threshold refusal
- Full FastAPI endpoint lifecycle and Swagger schema generation

---

## Screenshots

- `[Placeholder: docs/screenshots/swagger_ui.png]` — FastAPI Swagger documentation
- `[Placeholder: docs/screenshots/streamlit_upload.png]` — PDF upload and indexed document sidebar
- `[Placeholder: docs/screenshots/streamlit_chat.png]` — Grounded chat answer with page citations and similarity diagnostics

---

## Limitations & Future Improvements

- **No OCR for scanned PDFs:** Image-only PDFs return a `400` error explaining no selectable text was found. Adding Tesseract/Docling OCR is a natural next step.
- **No hybrid search / reranking yet:** Currently pure dense vector search. Combining BM25 keyword search + cross-encoder reranking improves exact ID/acronym recall.
- **Single-tenant, no authentication:** Add JWT/API-key middleware and per-tenant metadata filters before exposing beyond localhost.
- **Synchronous ingestion:** Large multi-hundred-page PDFs block the upload request. Offloading ingestion to a background worker (Celery/Redis or RQ) makes production ingestion non-blocking.
- **Local small LLM limits:** `qwen3:4b-instruct` runs fast locally but may struggle with complex multi-hop numerical reasoning compared to larger models.
