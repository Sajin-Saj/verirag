"""Ingestion pipeline: PDF bytes -> parsed chunks -> embeddings -> Postgres."""

import asyncio

import numpy as np
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.ingestion.embeddings import embed_texts
from app.ingestion.parser import parse_document


def vector_literal(vec: list[float] | tuple[float, ...] | np.ndarray) -> str:
    """Format a vector as pgvector's text literal: '[0.1,0.2,...]'.

    Accepts a 1-D list/tuple/array or a single-row (1, dim) array.
    Raises ValueError for anything that could not be stored as vector(dim).
    """
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            arr = np.asarray(vec, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("Vector must contain only numbers") from exc

    # A batch of exactly one row is a common shape from embed_texts(["..."]) -> (1, 384).
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]

    if arr.ndim != 1:
        raise ValueError(
            f"Expected a 1-D vector or a single-row (1, dim) array, got shape {arr.shape}"
        )

    expected_dim = get_settings().embedding_dim
    if arr.size != expected_dim:
        raise ValueError(f"Expected {expected_dim} dimensions, got {arr.size}")

    if not np.all(np.isfinite(arr)):
        raise ValueError("Vector must contain only finite numbers (no NaN, inf, None, overflow)")

    return "[" + ",".join(str(float(x)) for x in arr) + "]"


async def ingest_document(
    session: AsyncSession,
    pdf_bytes: bytes,
    *,
    title: str,
    source: str,
    access_role: str = "public",
) -> int:
    """Parse, embed and store one PDF in a single transaction. Returns the document id."""
    title = title.strip()
    source = source.strip()
    access_role = access_role.strip() or "public"
    if not title:
        raise ValueError("title must not be empty")
    if not source:
        raise ValueError("source must not be empty")

    # CPU/GPU-bound work runs in a worker thread so the event loop stays responsive.
    chunks = await asyncio.to_thread(parse_document, pdf_bytes)
    if not chunks:
        raise ValueError("No extractable text found in PDF")

    vectors = await asyncio.to_thread(embed_texts, [chunk.content for chunk in chunks])

    rows = [
        {
            "chunk_index": chunk.chunk_index,
            "page": chunk.page,
            "content": chunk.content,
            "embedding": vector_literal(vectors[i]),
            "access_role": access_role,
        }
        for i, chunk in enumerate(chunks)
    ]

    async with session.begin():
        document_id = (
            await session.execute(
                text(
                    "INSERT INTO documents (title, source, access_role) "
                    "VALUES (:title, :source, :access_role) RETURNING id"
                ),
                {"title": title, "source": source, "access_role": access_role},
            )
        ).scalar_one()

        for row in rows:
            row["document_id"] = document_id

        await session.execute(
            text(
                "INSERT INTO chunks (document_id, chunk_index, page, content, embedding, access_role) "
                "VALUES (:document_id, :chunk_index, :page, :content, "
                "CAST(:embedding AS vector), :access_role)"
            ),
            rows,
        )

    return int(document_id)
