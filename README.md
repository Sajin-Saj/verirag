# VeriRAG

> **A self-hosted, evaluated Hybrid-RAG and Agent Engine.**

[![CI](https://github.com/Sajin-Saj/verirag/actions/workflows/ci.yml/badge.svg)](https://github.com/Sajin-Saj/verirag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Most RAG demos chop up a PDF, toss it into a vector database, and hope the LLM doesn't hallucinate. **VeriRAG** is a production-style, open-source AI backend that combines:

- **Hybrid search + RBAC** — dense vector search (`pgvector` + HNSW index) and PostgreSQL full-text keyword search (`tsvector` / `ts_rank_cd`), merged with **Reciprocal Rank Fusion (RRF)** and filtered by `access_role` inside SQL.
- **PyTorch embedding & reranking** — local `sentence-transformers` embedder (`BAAI/bge-small-en-v1.5`) and a **Cross-Encoder reranker** (`cross-encoder/ms-marco-MiniLM-L-6-v2`), CUDA-accelerated when available with automatic CPU fallback.
- **Stateful LangGraph agent** — query guardrails & rewrite → hybrid retrieval → rerank → relevance grading → grounded generation with inline citations (or a graceful "not enough information" fallback).
- **MCP server (FastMCP)** — exposes the knowledge base as versioned Model Context Protocol tools (`verirag_search_v1`, `verirag_ask_v1`) for external AI assistants.
- **Evaluations & observability** — golden dataset + **LLM-as-a-Judge** metrics (faithfulness, answer relevance, hallucination rate, retrieval hit rate) with CI pass/fail gates, plus optional **Langfuse** tracing.
- **Production-style backend** — async **FastAPI**, **Pydantic** schemas, **Redis** semantic caching (isolated per access role), prompt-injection guardrails, Docker Compose.

---

## Architecture

```text
PDF upload / Existing documents
          │
          ▼  (write path)
  pypdf → overlapping chunks → PyTorch embedder → PostgreSQL (pgvector + tsvector + RBAC)

User / External Agent (MCP / REST)
          │
          ▼  (read path)
   FastAPI / FastMCP Server
          │
          ▼
  LangGraph State Machine
   ├── 1. Guardrails + Query Rewrite
   ├── 2. Hybrid Retrieval (pgvector HNSW + tsvector + RRF, RBAC-filtered)
   ├── 3. PyTorch Cross-Encoder Reranker
   ├── 4. Relevance Grader
   └── 5. Grounded Generation (inline citations, graceful fallback)
          │
          ▼
  Redis semantic cache  +  Langfuse tracing & LLM-as-a-Judge evals
```

---

## Tech stack

| Layer | Technology |
| :--- | :--- |
| API & backend | FastAPI (async), Uvicorn, Pydantic v2 |
| Vector DB & search | PostgreSQL 16 + `pgvector` (HNSW) + `tsvector` full-text search |
| Cache | Redis 7 |
| ML / deep learning | PyTorch, `sentence-transformers`, Hugging Face models |
| Orchestration | LangGraph, LangChain (`langchain-openai`), FastMCP |
| LLM serving | Any OpenAI-compatible hosted API (Groq, OpenAI, OpenRouter, …) or local vLLM/Ollama via `LLM_BASE_URL` |
| Evals & tracing | Golden dataset, LLM-as-a-Judge, optional Langfuse |
| Deployment | Docker Compose, GitHub Actions CI |

---

## Project structure

```text
verirag/
├── docker-compose.yml        # PostgreSQL (pgvector), Redis 7, FastAPI API
├── Dockerfile
├── pyproject.toml
├── .env.example              # Environment template
├── app/
│   ├── main.py               # FastAPI entrypoint & REST routes
│   ├── config.py             # Pydantic settings (.env)
│   ├── llm.py                # Hosted LLM client + JSON structured-output helper
│   ├── cache.py              # Redis semantic cache (per-role buckets)
│   ├── tracing.py            # Optional Langfuse spans/scores
│   ├── db/
│   │   ├── session.py        # Async SQLAlchemy engine & session
│   │   └── init.sql          # pgvector + HNSW + tsvector + RBAC schema
│   ├── ingestion/
│   │   ├── parser.py         # PDF parsing (pypdf) & overlapping chunking
│   │   ├── embeddings.py     # PyTorch / sentence-transformers embedder
│   │   └── pipeline.py       # Parse + embed + atomic insert
│   ├── retrieval/
│   │   ├── hybrid.py         # Dense + keyword + RRF fusion + RBAC filter
│   │   └── reranker.py       # PyTorch Cross-Encoder reranker
│   ├── agents/
│   │   ├── graph.py          # LangGraph state machine + citations
│   │   └── guardrails.py     # Prompt-injection detection & context sanitization
│   └── mcp_server/
│       └── server.py         # FastMCP versioned tools
├── evals/
│   ├── eval_rag.py           # Golden dataset runner + LLM-as-a-Judge gates
│   └── golden_dataset.json
├── scripts/
│   ├── seed.py               # Sample public + HR PDFs for local demos
│   └── pdf_utils.py          # In-memory PDF builder (ReportLab)
├── tests/                    # pytest unit tests
└── .github/workflows/ci.yml  # Tests + offline/online eval gates
```

---

## Quickstart (Docker)

**Requirements:** Docker Desktop (with Compose), an LLM API key (e.g. [Groq](https://console.groq.com/keys)), and internet access on first run to download the two Hugging Face models (~200 MB). A GPU is optional — CPU works automatically.

```bash
git clone https://github.com/Sajin-Saj/verirag.git
cd verirag

cp .env.example .env          # PowerShell: Copy-Item .env.example .env
```

Edit `.env` and add your key. Example for **Groq**:

```env
LLM_PROVIDER=openai
LLM_API_KEY=gsk_your_key_here
LLM_MODEL=openai/gpt-oss-120b
LLM_BASE_URL=https://api.groq.com/openai/v1
```

For **OpenAI**, leave `LLM_BASE_URL` empty and set `LLM_MODEL=gpt-4o-mini`. Any OpenAI-compatible endpoint works the same way.

```bash
docker compose up --build -d
docker compose ps             # wait until all three services are healthy
```

Once running:

- **Swagger UI:** http://localhost:8000/docs
- **Health check:** http://localhost:8000/health
- **PostgreSQL (pgvector):** `localhost:55433` (user/password/db: `verirag`)
- **Redis:** `localhost:6380`

> Host ports `55433` and `6380` are used instead of default `5432` / `6379` so VeriRAG does not clash with a locally installed PostgreSQL/Redis or with Windows/Hyper-V excluded port ranges. Container ports stay standard (`5432`, `6379`); change the mappings in `docker-compose.yml` and `DATABASE_URL`/`REDIS_URL` in `.env` if you prefer others.

### Load the sample knowledge base

```bash
docker compose exec api python -m scripts.seed --reset
```

This ingests a public **Employee Handbook** and a restricted **HR Compensation Review** (`access_role=hr`) so you can try RBAC immediately.

### No API key? Offline mode

```bash
LLM_PROVIDER=mock docker compose up -d api
```

(`$env:LLM_PROVIDER='mock'; docker compose up -d api` in PowerShell.) The agent uses deterministic extractive generation and a rerank-score grader instead of a hosted LLM — great for tests and offline demos.

---

## API usage

Interactive docs: **http://localhost:8000/docs**

```bash
# Upload a PDF
curl -X POST http://localhost:8000/ingest \
  -F "file=@my_document.pdf" \
  -F "title=My Document" \
  -F "access_role=public"

# Hybrid search (reranked)
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "How many days of annual leave do I get?", "access_role": "public", "top_k": 5}'

# Grounded answer with citations (cached in Redis semantically)
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How many days of annual leave do I get?", "access_role": "public"}'

# List documents visible to a role
curl "http://localhost:8000/documents?access_role=hr"
```

`POST /ask` returns `answer`, inline `citations` (title, source, page, chunk index), plus `cached`, `blocked` (guardrail), `insufficient_context`, `rewritten_query`, and `grade_reason`.

---

## MCP server

Expose the knowledge base to external agents (Claude Desktop, IDE agents, custom MCP clients):

```bash
# stdio transport (default; for desktop MCP clients)
python -m app.mcp_server.server

# streamable HTTP
MCP_TRANSPORT=http python -m app.mcp_server.server
```

Tools (versioned with FastMCP):

| Tool | Description |
|---|---|
| `verirag_search_v1(query, access_role="public", top_k=5)` | Hybrid search + RRF + Cross-Encoder rerank |
| `verirag_ask_v1(question, access_role="public")` | Full LangGraph agent answer with citations |

Example Claude Desktop configuration (adjust paths to your checkout/venv):

```json
{
  "mcpServers": {
    "verirag": {
      "command": "D:\\path\\to\\verirag\\.venv\\Scripts\\python.exe",
      "args": ["-m", "app.mcp_server.server"],
      "cwd": "D:\\path\\to\\verirag"
    }
  }
}
```

The server reads `.env` from the working directory, so your LLM/DB/Redis settings apply automatically.

---

## Running locally without Docker (for development)

```bash
# 1. Start only Postgres + Redis in Docker
docker compose up -d postgres redis

# 2. Python environment
python -m venv .venv
# Windows: .venv\Scripts\activate        macOS/Linux: source .venv/bin/activate

# GPU users: install the CUDA PyTorch wheel matching your driver, e.g. cu130:
pip install torch --index-url https://download.pytorch.org/whl/cu130

pip install -e ".[dev]"
Copy-Item .env.example .env   # then add your API key

# 3. Run the API with hot reload
uvicorn app.main:app --reload --port 8000
```

---

## Evaluations & CI gates

`evals/eval_rag.py` runs a golden dataset in-process against Postgres + the agent and computes:

- **Retrieval**: retrieval hit rate, source hit rate, answer keyword hit rate, citation rate
- **Refusal**: refusal accuracy on unanswerable / unauthorized (RBAC) questions
- **LLM-as-a-Judge**: faithfulness, answer relevance, hallucination rate

```bash
# Full evaluation with LLM judge (uses .env LLM settings)
python -m evals.eval_rag

# Offline deterministic checks (no API key)
LLM_PROVIDER=mock python -m evals.eval_rag
```

Exits non-zero when a gate fails. Tunable flags: `--min-retrieval-hit`, `--min-answer-hit`, `--min-refusal-accuracy`, `--min-faithfulness`, `--min-relevance`, `--max-hallucination`.

`pytest -q` runs the unit test suite.

GitHub Actions (`.github/workflows/ci.yml`) runs unit tests, seeds the sample knowledge base, and runs the offline evaluation gate on every push/PR. If a repository secret named `LLM_API_KEY` is configured, it also runs the online LLM-as-a-Judge gate.

---

## Configuration

All settings are environment variables (see `.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `postgresql+asyncpg://verirag:verirag@localhost:55433/verirag` | PostgreSQL + pgvector (host dev port `55433`) |
| `REDIS_URL` | `redis://localhost:6380/0` | Redis semantic cache (host dev port `6380`) |
| `EMBEDDING_MODEL` / `EMBEDDING_DIM` | `BAAI/bge-small-en-v1.5` / `384` | Local embedder (must match `vector(384)` schema) |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local Cross-Encoder reranker |
| `DEVICE` | `cuda` | `cuda` with automatic CPU fallback |
| `LLM_PROVIDER` | `openai` | `openai` (any OpenAI-compatible API) or `mock` |
| `LLM_API_KEY` / `LLM_MODEL` / `LLM_BASE_URL` | — / `gpt-4o-mini` / empty | Hosted LLM settings (Groq: base `https://api.groq.com/openai/v1`, model `openai/gpt-oss-120b`) |
| `RETRIEVAL_K`, `RERANK_K`, `RRF_K`, `RERANK_THRESHOLD` | `20`, `6`, `60`, `-3.0` | Hybrid retrieval / fusion / rerank tuning |
| `CACHE_ENABLED`, `CACHE_SIMILARITY_THRESHOLD`, `CACHE_TTL_SECONDS` | `true`, `0.95`, `3600` | Redis semantic cache |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` | empty | Optional Langfuse tracing |

---

## Security & limitations (read before exposing publicly)

- **RBAC is retrieval filtering, not authentication.** `access_role` is accepted from the request (`/ask`, `/search`, `/ingest`, MCP tools) to demonstrate role-filtered retrieval and cache isolation. Anyone who can reach the API can claim any role. Put a real authentication layer (JWT/session/API gateway) in front and derive roles from the authenticated user before internet-facing use.
- **Default database credentials** (`verirag` / `verirag`) are for local development only.
- **No rate limiting, CORS policy, or malware scanning** is configured out of the box.
- **Schema management**: `app/db/init.sql` runs only when the Postgres data volume is empty. Schema changes during development require `docker compose down -v` (or an external migration tool such as Alembic).
- **Model downloads**: first run needs internet access to Hugging Face. The embedding model must produce vectors matching `EMBEDDING_DIM` (384).
- **LLM usage costs**: the self-hosted software is free; each deployment uses its own LLM API key (or a local OpenAI-compatible server via `LLM_BASE_URL`).

---

## License

MIT — see [LICENSE](LICENSE).

Built with [FastAPI](https://fastapi.tiangolo.com/), [pgvector](https://github.com/pgvector/pgvector), [PyTorch](https://pytorch.org/), [sentence-transformers](https://www.sbert.net/), [LangGraph](https://langchain-ai.github.io/langgraph/), and [FastMCP](https://gofastmcp.com/).
