"""PDF parsing and text chunking for the ingestion pipeline."""

import io

from pydantic import BaseModel
from pypdf import PdfReader


class Chunk(BaseModel):
    """One embeddable piece of a document, with citation metadata."""

    chunk_index: int
    page: int
    content: str


def extract_pages(pdf_bytes: bytes) -> list[str]:
    """Extract plain text from each page of a PDF, in page order."""
    if not pdf_bytes:
        raise ValueError("Empty PDF data")

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages = [((page.extract_text() or "").strip()) for page in reader.pages]
    except Exception as exc:
        raise ValueError("Invalid or unreadable PDF") from exc
    return pages


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Split text into overlapping chunks, snapping boundaries to whitespace."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(start + chunk_size, length)

        if end < length:
            space = cleaned.rfind(" ", start, end)
            if space > start:
                end = space

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= length:
            break
        start = max(end - overlap, start + 1)

    return chunks


def parse_document(
    pdf_bytes: bytes,
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[Chunk]:
    """Extract pages and split them into globally indexed, page-tagged chunks."""
    pages = extract_pages(pdf_bytes)

    chunks: list[Chunk] = []
    for page_number, page_text in enumerate(pages, start=1):
        for piece in chunk_text(page_text, chunk_size=chunk_size, overlap=overlap):
            chunks.append(
                Chunk(
                    chunk_index=len(chunks),
                    page=page_number,
                    content=piece,
                )
            )
    return chunks
