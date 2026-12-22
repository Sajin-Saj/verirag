"""Hybrid retrieval: dense (pgvector) + keyword (tsvector) fused with RRF, RBAC-filtered."""

import asyncio
import re
from collections.abc import Iterable

from pydantic import BaseModel
from sqlalchemy import bindparam, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.ingestion.embeddings import embed_query
from app.ingestion.pipeline import vector_literal


class RetrievedChunk(BaseModel):
    """One candidate chunk returned by retrieval (before or after reranking)."""

    chunk_id: int
    document_id: int
    title: str
    source: str
    page: int
    chunk_index: int
    content: str
    access_role: str
    dense_score: float | None = None
    keyword_score: float | None = None
    dense_rank: int | None = None
    keyword_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None


def normalize_roles(roles: str | Iterable[str]) -> list[str]:
    """Normalize a single role or an iterable of roles into a clean list."""
    if isinstance(roles, str):
        roles = [roles]
    cleaned = [r.strip() for r in roles if r and r.strip()]
    # Deduplicate while preserving deterministic order.
    return sorted(set(cleaned))


_DENSE_SQL = text(
    """
    SELECT
        c.id AS chunk_id,
        c.document_id,
        d.title,
        d.source,
        c.page,
        c.chunk_index,
        c.content,
        c.access_role,
        1 - (c.embedding <=> CAST(:qvec AS vector)) AS dense_score
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE c.access_role IN :roles
    ORDER BY c.embedding <=> CAST(:qvec AS vector)
    LIMIT :k
    """
).bindparams(bindparam("roles", expanding=True))


_KEYWORD_SQL = text(
    """
    SELECT
        c.id AS chunk_id,
        c.document_id,
        d.title,
        d.source,
        c.page,
        c.chunk_index,
        c.content,
        c.access_role,
        ts_rank_cd(c.tsv, websearch_to_tsquery('english', :query)) AS keyword_score
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE c.access_role IN :roles
      AND c.tsv @@ websearch_to_tsquery('english', :query)
    ORDER BY keyword_score DESC, c.id
    LIMIT :k
    """
).bindparams(bindparam("roles", expanding=True))


async def search_dense(
    session: AsyncSession,
    query_vector: list[float],
    roles: str | Iterable[str],
    k: int | None = None,
) -> list[RetrievedChunk]:
    """Vector search by cosine distance over HNSW index, filtered by RBAC roles."""
    allowed = normalize_roles(roles)
    if not allowed:
        return []
    k = k or get_settings().retrieval_k

    rows = (
        await session.execute(
            _DENSE_SQL,
            {"qvec": vector_literal(query_vector), "roles": allowed, "k": k},
        )
    ).mappings().all()

    return [
        RetrievedChunk(**row, dense_rank=rank)
        for rank, row in enumerate(rows, start=1)
    ]


async def search_keyword(
    session: AsyncSession,
    query: str,
    roles: str | Iterable[str],
    k: int | None = None,
) -> list[RetrievedChunk]:
    """PostgreSQL full-text search (tsvector/ts_rank_cd), filtered by RBAC roles."""
    allowed = normalize_roles(roles)
    if not allowed or not query.strip():
        return []
    k = k or get_settings().retrieval_k

    rows = (
        await session.execute(
            _KEYWORD_SQL,
            {"query": query, "roles": allowed, "k": k},
        )
    ).mappings().all()

    if not rows:
        # Natural-language questions rarely match with AND semantics
        # ("how many days of annual leave do I get?" requires every word).
        # Fall back to OR-ing the terms; ts_rank_cd still favours chunks that
        # match the most terms.
        terms = re.findall(r"[A-Za-z0-9_]+", query)[:24]
        if len(terms) > 1:
            rows = (
                await session.execute(
                    _KEYWORD_SQL,
                    {"query": " OR ".join(terms), "roles": allowed, "k": k},
                )
            ).mappings().all()

    return [
        RetrievedChunk(**row, keyword_rank=rank)
        for rank, row in enumerate(rows, start=1)
    ]


def rrf_fuse(
    dense: list[RetrievedChunk],
    keyword: list[RetrievedChunk],
    *,
    k: int = 60,
    limit: int | None = None,
) -> list[RetrievedChunk]:
    """Reciprocal Rank Fusion: score = sum(1 / (k + rank)) across ranked lists."""
    if k <= 0:
        raise ValueError("RRF k must be positive")

    merged: dict[int, RetrievedChunk] = {}

    for rank, chunk in enumerate(dense, start=1):
        merged[chunk.chunk_id] = chunk.model_copy(
            update={
                "dense_rank": rank,
                "dense_score": chunk.dense_score,
                "rrf_score": 1.0 / (k + rank),
            }
        )

    for rank, chunk in enumerate(keyword, start=1):
        contribution = 1.0 / (k + rank)
        existing = merged.get(chunk.chunk_id)
        if existing is not None:
            merged[chunk.chunk_id] = existing.model_copy(
                update={
                    "keyword_rank": rank,
                    "keyword_score": chunk.keyword_score,
                    "rrf_score": existing.rrf_score + contribution,
                }
            )
        else:
            merged[chunk.chunk_id] = chunk.model_copy(
                update={"keyword_rank": rank, "rrf_score": contribution}
            )

    fused = sorted(merged.values(), key=lambda c: (-c.rrf_score, c.chunk_id))
    return fused[:limit] if limit is not None else fused


async def hybrid_search(
    session: AsyncSession,
    query: str,
    roles: str | Iterable[str],
    *,
    per_arm_k: int | None = None,
    limit: int | None = None,
) -> list[RetrievedChunk]:
    """Run dense + keyword arms in parallel, fuse with RRF, return candidates."""
    query = query.strip()
    allowed = normalize_roles(roles)
    if not query or not allowed:
        return []

    settings = get_settings()
    per_arm_k = per_arm_k or settings.retrieval_k

    query_vector = await asyncio.to_thread(embed_query, query)
    # One AsyncSession cannot run concurrent statements, so the arms run sequentially.
    dense = await search_dense(session, query_vector, allowed, k=per_arm_k)
    keyword = await search_keyword(session, query, allowed, k=per_arm_k)
    return rrf_fuse(dense, keyword, k=settings.rrf_k, limit=limit or per_arm_k * 2)
