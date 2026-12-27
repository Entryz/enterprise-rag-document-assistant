import pytest

from app.models.schemas import ExtractedPage
from app.services.chunking_service import ChunkingService
from app.services.pdf_service import (
    EmptyDocumentError,
    InvalidDocumentError,
    PDFExtractionError,
    compute_sha256,
    extract_pages,
    sanitize_filename,
    validate_pdf_upload,
)


def test_sanitize_filename_removes_traversal_and_special_chars():
    assert sanitize_filename("../../secret/policy@2026!.pdf") == "policy_2026_.pdf"
    assert sanitize_filename("HR Handbook (v2).pdf") == "HR Handbook (v2).pdf"


def test_validate_pdf_upload_accepts_valid_pdf(sample_pdf_bytes: bytes):
    validate_pdf_upload("policy.pdf", sample_pdf_bytes, max_size_bytes=5 * 1024 * 1024)


@pytest.mark.parametrize(
    "filename,content,max_bytes",
    [
        ("notes.txt", b"%PDF-1.4 fake", 1024 * 1024),
        ("empty.pdf", b"", 1024 * 1024),
        ("fake.pdf", b"not a real pdf file", 1024 * 1024),
        ("large.pdf", b"%PDF-" + b"a" * 2048, 1024),
    ],
)
def test_validate_pdf_upload_rejects_invalid_files(filename: str, content: bytes, max_bytes: int):
    with pytest.raises(InvalidDocumentError):
        validate_pdf_upload(filename, content, max_size_bytes=max_bytes)


def test_extract_pages_returns_normalized_page_texts(sample_pdf_bytes: bytes):
    pages = extract_pages(sample_pdf_bytes, "policy.pdf")
    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert "20 days" in pages[0].text
    assert pages[1].page_number == 2
    assert "Remote Work Policy" in pages[1].text


def test_extract_pages_rejects_blank_pdf(blank_pdf_bytes: bytes):
    with pytest.raises(EmptyDocumentError):
        extract_pages(blank_pdf_bytes, "blank.pdf")


def test_extract_pages_rejects_corrupted_pdf():
    with pytest.raises(PDFExtractionError):
        extract_pages(b"%PDF-1.4 corrupted bytes", "broken.pdf")


def test_compute_sha256_is_deterministic():
    assert compute_sha256(b"hello") == compute_sha256(b"hello")
    assert compute_sha256(b"hello") != compute_sha256(b"world")


def test_chunking_service_preserves_page_metadata_and_overlap():
    service = ChunkingService(chunk_size=120, chunk_overlap=30)
    pages = [
        ExtractedPage(
            page_number=1,
            text="Sentence one about leave policy. " * 10,
        ),
        ExtractedPage(
            page_number=2,
            text="Sentence two about remote work guidelines. " * 5,
        ),
    ]
    chunks = service.chunk_pages(document_id="doc123", filename="guide.pdf", pages=pages)
    assert len(chunks) >= 4
    assert chunks[0].page_number == 1
    assert chunks[-1].page_number == 2
    assert all(c.document_id == "doc123" and c.filename == "guide.pdf" for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_chunking_service_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        ChunkingService(chunk_size=100, chunk_overlap=100)
