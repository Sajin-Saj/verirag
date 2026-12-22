"""FastMCP server exposing the VeriRAG knowledge base to external agents.

Run with stdio (default, e.g. Claude Desktop):
    python -m app.mcp_server.server

Or streamable HTTP:
    MCP_TRANSPORT=http python -m app.mcp_server.server
"""

import asyncio
import os

from fastmcp import FastMCP
from pydantic import BaseModel

from app.agents.graph import answer_question
from app.config import get_settings
from app.db.session import SessionLocal, engine
from app.llm import LLMNotConfiguredError
from app.retrieval.hybrid import hybrid_search
from app.retrieval.reranker import rerank

mcp = FastMCP(
    "VeriRAG",
    version="0.1.0",
    instructions=(
        "Tools over the VeriRAG internal knowledge base. Results are hybrid "
        "vector + keyword retrieval fused with RRF, reranked by a cross-encoder "
        "and filtered by the caller's access_role."
    ),
)


class SearchHit(BaseModel):
    chunk_id: int
    document_id: int
    title: str
    source: str
    page: int
    chunk_index: int
    content: str
    rerank_score: float | None = None
    rrf_score: float = 0.0


@mcp.tool(name="verirag_search_v1", version="1")
async def verirag_search(
    query: str,
    access_role: str = "public",
    top_k: int = 5,
) -> list[SearchHit]:
    """Hybrid search (pgvector + keyword + RRF) with cross-encoder reranking.

    Args:
        query: Natural-language search query.
        access_role: RBAC role of the caller, e.g. "public" or "hr".
        top_k: Number of top results to return (1-20).
    """
    settings = get_settings()
    top_k = max(1, min(int(top_k), 20))
    async with SessionLocal() as session:
        candidates = await hybrid_search(
            session,
            query,
            access_role,
            per_arm_k=max(settings.retrieval_k, top_k),
            limit=settings.retrieval_k * 2,
        )

    if candidates:
        candidates = await asyncio.to_thread(rerank, query, candidates, top_k)
    else:
        candidates = []

    return [
        SearchHit(
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            title=c.title,
            source=c.source,
            page=c.page,
            chunk_index=c.chunk_index,
            content=c.content,
            rerank_score=c.rerank_score,
            rrf_score=c.rrf_score,
        )
        for c in candidates
    ]


@mcp.tool(name="verirag_ask_v1", version="1")
async def verirag_ask(
    question: str,
    access_role: str = "public",
) -> dict:
    """Ask a grounded question answered by the VeriRAG LangGraph agent.

    Args:
        question: The user's question.
        access_role: RBAC role of the caller, e.g. "public" or "hr".
    """
    async with SessionLocal() as session:
        try:
            result = await answer_question(session, question, access_role)
        except LLMNotConfiguredError as exc:
            raise RuntimeError(str(exc)) from exc
    return result.model_dump()


if __name__ == "__main__":
    transport = os.getenv("MCP_TRANSPORT", "stdio").strip() or "stdio"
    try:
        mcp.run(transport=transport)
    finally:
        engine.dispose()
