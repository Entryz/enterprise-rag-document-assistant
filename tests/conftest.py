import pymupdf
import pytest


def make_pdf_bytes(pages: list[str]) -> bytes:
    """Create a real in-memory PDF with the provided page texts using PyMuPDF."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(72, 72, 520, 720), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.fixture
def sample_pdf_bytes() -> bytes:
    return make_pdf_bytes(
        [
            "Employee Leave Policy: Full-time employees receive 20 days of paid annual leave per year. "
            "Unused leave up to 5 days can be carried forward to the next calendar year.",
            "Remote Work Policy: Employees may work remotely up to 2 days per week with manager approval. "
            "Core collaboration hours are 10:00 AM to 4:00 PM local time.",
        ]
    )


@pytest.fixture
def blank_pdf_bytes() -> bytes:
    return make_pdf_bytes([""])
