# VeriRAG

> **A self-hosted, evaluated Hybrid-RAG and Agent Engine.**

Most RAG demos chop up a PDF, toss it into a vector database, and hope the LLM doesn't hallucinate. **VeriRAG** is designed as a production-grade, open-source AI system that combines **hybrid retrieval**, **PyTorch-powered reranking**, **stateful LangGraph agents**, **MCP tool exposure**, and **automated LLM-as-a-Judge evaluations**—all deployable with a single `docker-compose up`.

---

## ✨ Key Features

- **Hybrid Search + RBAC (`pgvector` + BM25)**
  Combines dense vector cosine similarity (HNSW index) with PostgreSQL full-text keyword search (`tsvector` / `ts_rank_cd`) using **Reciprocal Rank Fusion (RRF)**, filtered by `access_role` so users only retrieve documents they are authorized to see.
- **PyTorch Embedding & Reranking Layer**
  Uses local `sentence-transformers` models (CUDA-accelerated when available) for embeddings and a **PyTorch Cross-Encoder reranker** to measurably improve top-$k$ retrieval precision.
- **Stateful Agentic Workflows (LangGraph)**
  Orchestrates a multi-step state machine: query rewriting $\rightarrow$ hybrid retrieval $\rightarrow$ relevance grading $\rightarrow$ grounded generation with inline source citations (with graceful fallback when context is insufficient).
- **MCP Server Integration (FastMCP)**
  Exposes the VeriRAG knowledge base as a versioned **Model Context Protocol (MCP)** tool so external AI assistants and custom agents can query your documents directly.
- **Evaluations & Observability**
  Includes an automated evaluation harness using **golden datasets** and **LLM-as-a-Judge** metrics (faithfulness, relevance, hallucination rate) alongside **Langfuse** tracing for latency and cost visibility.
- **Production-Ready Backend**
  Built with async **FastAPI**, **Pydantic** structured outputs, **Redis** (for semantic caching), and **Docker Compose**.

---

## 🏗️ Architecture

```text
User / External Agent (MCP)
          │
          ▼
   FastAPI / FastMCP Server
          │
          ▼
  LangGraph State Machine
   ├── 1. Query Rewrite & Guardrails
   ├── 2. Hybrid Retrieval (pgvector HNSW + PostgreSQL tsvector + RRF)
   ├── 3. PyTorch Cross-Encoder Reranker
   ├── 4. Relevance Grader
   └── 5. Grounded Generation (with inline citations)
          │
          ▼
  Langfuse Tracing & LLM-as-a-Judge Evals
```

---

## 🛠️ Tech Stack

| Layer | Technology |
| :--- | :--- |
| **API & Backend** | FastAPI (async Python), Pydantic |
| **Vector DB & Search** | PostgreSQL 16 + `pgvector` (HNSW) + `tsvector` |
| **Caching** | Redis 7 |
| **ML / Deep Learning** | PyTorch, `sentence-transformers`, Hugging Face (`PEFT`/LoRA optional) |
| **Orchestration** | LangChain, LangGraph, FastMCP |
| **LLM Serving** | Ollama / vLLM (plus OpenAI/API fallback) |
| **Evals & Tracing** | Langfuse, LLM-as-a-Judge / Ragas |
| **Deployment** | Docker Compose, GitHub Actions |

---

## 📁 Project Structure

```text
verirag/
├── docker-compose.yml       # PostgreSQL (pgvector), Redis, and FastAPI
├── .env.example             # Environment variable template
├── pyproject.toml           # Python dependencies
├── Dockerfile
├── app/
│   ├── main.py              # FastAPI entrypoint & REST routes
│   ├── config.py            # Settings (DB URL, LLM keys, model names)
│   ├── db/
│   │   ├── session.py       # Async SQLAlchemy engine & session
│   │   └── init.sql         # pgvector + HNSW + tsvector + RBAC schema
│   ├── ingestion/
│   │   ├── parser.py        # PDF/Document chunking & metadata tagging
│   │   └── embeddings.py    # PyTorch / sentence-transformers wrapper
│   ├── retrieval/
│   │   ├── hybrid.py        # BM25 + pgvector cosine + RRF fusion
│   │   └── reranker.py      # PyTorch Cross-Encoder reranker
│   ├── agents/
│   │   └── graph.py         # LangGraph state machine
│   └── mcp_server/
│       └── server.py        # FastMCP tool exposure
└── evals/
    └── eval_rag.py          # Golden dataset + LLM-as-a-Judge runner
```

---

## 🚀 Quickstart

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/verirag.git
cd verirag
```

### 2. Configure environment variables
```bash
cp .env.example .env
```
Update `.env` with your PostgreSQL credentials, LLM provider settings (local Ollama URL or API key), and optional Langfuse keys.

### 3. Start the stack
```bash
docker-compose up --build
```
Once running:
- **API Docs (Swagger UI):** `http://localhost:8000/docs`
- **PostgreSQL (`pgvector`):** `localhost:55433` (mapped to container port `5432`)
- **Redis:** `localhost:6380` (mapped to container port `6379`)

> Host ports `55433` / `6380` avoid clashes with a native PostgreSQL/Redis install. See the root `README.md` for full setup, Groq/OpenAI configuration, MCP usage, and evaluation commands.

---

## 📊 Roadmap

- [x] **Phase 1:** Core architecture, `pgvector` + HNSW + `tsvector` schema, PyTorch embedder, and RRF hybrid search.
- [x] **Phase 1.5:** Complete PDF ingestion pipeline (`parser.py`, `pipeline.py`) and FastAPI upload/search/ask endpoints (`main.py`).
- [x] **Phase 2:** PyTorch Cross-Encoder reranker (`reranker.py`). Optional LoRA fine-tuning notebook is not included.
- [x] **Phase 3:** LangGraph agent workflow (`graph.py`) and FastMCP server (`server.py`).
- [x] **Phase 4:** Langfuse tracing, prompt-injection guardrails, Redis semantic caching, and CI evaluation gates (`eval_rag.py`).

---

## 🤝 Contributing

Contributions are welcome! Feel free to open an issue or submit a pull request for bug fixes, new document parsers, reranker benchmarks, or evaluation datasets.

## 📄 License

This project is licensed under the [MIT License](LICENSE).