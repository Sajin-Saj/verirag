"""FastAPI entrypoint: document ingestion, search, ask, and health endpoints."""

import asyncio
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.graph import AgentResult, Citation, answer_question
from app.cache import cache_lookup, cache_store, close_redis, get_redis
from app.config import get_settings
from app.db.session import engine, get_session
from app.ingestion.pipeline import ingest_document
from app.llm import LLMNotConfiguredError
from app.retrieval.hybrid import RetrievedChunk, hybrid_search
from app.retrieval.reranker import rerank

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await close_redis()
    await engine.dispose()


app = FastAPI(
    title="VeriRAG",
    version="0.1.0",
    description="Self-hosted, evaluated Hybrid-RAG and Agent Engine",
    lifespan=lifespan,
)


# ----------------------------- schemas -----------------------------


class IngestResponse(BaseModel):
    document_id: int
    title: str
    source: str
    access_role: str
    chunks: int


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)
    access_role: str = Field(default="public", min_length=1, max_length=64)
    rerank_results: bool = True


class SearchResponse(BaseModel):
    query: str
    access_role: str
    results: list[RetrievedChunk]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    access_role: str = Field(default="public", min_length=1, max_length=64)
    use_cache: bool = True


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation] = []
    cached: bool = False
    blocked: bool = False
    insufficient_context: bool = False
    rewritten_query: str | None = None
    grade_reason: str | None = None


class DocumentInfo(BaseModel):
    id: int
    title: str
    source: str
    access_role: str
    chunks: int
    created_at: str


# ----------------------------- routes -----------------------------


@app.get("/")
async def root() -> dict:
    return {"name": "VeriRAG", "version": app.version, "docs": "/docs"}


@app.get("/health")
async def health():
    db_ok = False
    redis_ok = False
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False
    try:
        redis_ok = bool(await get_redis().ping())
    except Exception:
        redis_ok = False

    status = "ok" if (db_ok and redis_ok) else ("degraded" if db_ok else "unhealthy")
    return {"status": status, "database": db_ok, "redis": redis_ok}


@app.post("/ingest", response_model=IngestResponse)
async def ingest_route(
    file: UploadFile = File(..., description="PDF file to ingest"),
    title: str | None = Form(default=None),
    source: str | None = Form(default=None),
    access_role: str = Form(default="public"),
    session: AsyncSession = Depends(get_session),
) -> IngestResponse:
    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(pdf_bytes) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum size of {settings.max_upload_bytes} bytes",
        )

    filename = file.filename or "upload.pdf"
    final_title = (title or filename).strip() or filename
    final_source = (source or filename).strip() or filename
    final_role = access_role.strip() or "public"

    try:
        document_id = await ingest_document(
            session,
            pdf_bytes,
            title=final_title,
            source=final_source,
            access_role=final_role,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    chunk_count = (
        await session.execute(
            text("SELECT count(*) FROM chunks WHERE document_id = :id"),
            {"id": document_id},
        )
    ).scalar_one()

    return IngestResponse(
        document_id=document_id,
        title=final_title,
        source=final_source,
        access_role=final_role,
        chunks=int(chunk_count),
    )


@app.post("/search", response_model=SearchResponse)
async def search_route(
    request: SearchRequest,
    session: AsyncSession = Depends(get_session),
) -> SearchResponse:
    candidates = await hybrid_search(
        session,
        request.query,
        request.access_role,
        per_arm_k=max(settings.retrieval_k, request.top_k),
        limit=settings.retrieval_k * 2,
    )
    if request.rerank_results and candidates:
        results = await asyncio.to_thread(rerank, request.query, candidates, request.top_k)
    else:
        results = candidates[: request.top_k]

    return SearchResponse(
        query=request.query,
        access_role=request.access_role,
        results=results,
    )


@app.post("/ask", response_model=AskResponse)
async def ask_route(
    request: AskRequest,
    session: AsyncSession = Depends(get_session),
) -> AskResponse:
    if request.use_cache:
        cached = await cache_lookup(request.question, request.access_role)
        if cached is not None:
            return AskResponse(
                question=request.question,
                answer=cached["answer"],
                citations=cached.get("citations", []),
                cached=True,
            )

    try:
        result: AgentResult = await answer_question(
            session, request.question, request.access_role
        )
    except LLMNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if request.use_cache and not result.blocked and not result.insufficient_context:
        await cache_store(
            request.question,
            request.access_role,
            result.answer,
            result.citations,
        )

    return AskResponse(
        question=request.question,
        answer=result.answer,
        citations=result.citations,
        cached=False,
        blocked=result.blocked,
        insufficient_context=result.insufficient_context,
        rewritten_query=result.rewritten_query,
        grade_reason=result.grade_reason,
    )


@app.get("/documents", response_model=list[DocumentInfo])
async def list_documents(
    access_role: str = Query(default="public", min_length=1, max_length=64),
    session: AsyncSession = Depends(get_session),
) -> list[DocumentInfo]:
    rows = (
        await session.execute(
            text(
                "SELECT d.id, d.title, d.source, d.access_role, d.created_at, "
                "       count(c.id) AS chunks "
                "FROM documents d LEFT JOIN chunks c ON c.document_id = d.id "
                "WHERE d.access_role = :role "
                "GROUP BY d.id ORDER BY d.id"
            ),
            {"role": access_role},
        )
    ).mappings().all()
    return [
        DocumentInfo(
            id=row["id"],
            title=row["title"],
            source=row["source"],
            access_role=row["access_role"],
            chunks=int(row["chunks"]),
            created_at=row["created_at"].isoformat(),
        )
        for row in rows
    ]
