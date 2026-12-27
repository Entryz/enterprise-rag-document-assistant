import hashlib
import re
from pathlib import Path

import pymupdf  # PyMuPDF

from app.core.logging import get_logger
from app.models.schemas import ExtractedPage

logger = get_logger(__name__)

PDF_MAGIC_BYTES = b"%PDF-"


class InvalidDocumentError(ValueError):
    """Raised when an uploaded file fails format, extension, or size validation."""


class EmptyDocumentError(ValueError):
    """Raised when a PDF contains no extractable text (e.g., blank or scanned)."""


class PDFExtractionError(RuntimeError):
    """Raised when PyMuPDF cannot parse a PDF file."""


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    base_name = Path(filename).name.strip()
    cleaned = re.sub(r"[^\w.\- ()]", "_", base_name)
    return cleaned or "document.pdf"


def compute_sha256(content: bytes) -> str:
    """Compute SHA-256 hex digest to detect duplicate PDF uploads."""
    return hashlib.sha256(content).hexdigest()


def validate_pdf_upload(filename: str, content: bytes, max_size_bytes: int) -> None:
    """Validate uploaded PDF extension, non-emptiness, file size, and magic header."""
    if not filename or not filename.lower().endswith(".pdf"):
        raise InvalidDocumentError("Only .pdf files are supported.")

    if not content:
        raise InvalidDocumentError("Uploaded file is empty.")

    if len(content) > max_size_bytes:
        max_mb = max_size_bytes // (1024 * 1024)
        raise InvalidDocumentError(
            f"File exceeds the maximum allowed size of {max_mb} MB."
        )

    if not content.startswith(PDF_MAGIC_BYTES):
        raise InvalidDocumentError(
            "Invalid PDF file header. The file does not appear to be a real PDF."
        )


def _normalize_text(raw_text: str) -> str:
    """Collapse noisy line breaks and repeated spaces while keeping paragraphs."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(content: bytes, filename: str) -> list[ExtractedPage]:
    """Extract normalized non-empty text per page from PDF bytes using PyMuPDF."""
    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:
        logger.exception("Failed to open PDF '%s'", filename)
        raise PDFExtractionError(f"Could not read PDF '{filename}': {exc}") from exc

    try:
        if doc.needs_pass:
            raise PDFExtractionError(
                f"PDF '{filename}' is password-protected and cannot be processed."
            )

        if len(doc) == 0:
            raise EmptyDocumentError(f"PDF '{filename}' contains no pages.")

        pages: list[ExtractedPage] = []
        for idx in range(len(doc)):
            page = doc[idx]
            cleaned = _normalize_text(page.get_text("text"))
            if cleaned:
                pages.append(ExtractedPage(page_number=idx + 1, text=cleaned))

        if not pages:
            raise EmptyDocumentError(
                f"PDF '{filename}' contains no extractable text "
                "(it may be blank or scanned as images without OCR)."
            )

        logger.info(
            "Extracted text from %d/%d pages in '%s'",
            len(pages),
            len(doc),
            filename,
        )
        return pages
    finally:
        doc.close()
