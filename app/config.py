"""Central configuration for VeriRAG.

Every module reads settings from here, so this is the root of the dependency tree.
Values come from environment variables, falling back to the `.env` file, then to
the defaults below.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Database (PostgreSQL + pgvector) ---
    database_url: str = "postgresql+asyncpg://verirag:verirag@localhost:55433/verirag"

    # --- Cache ---
    redis_url: str = "redis://localhost:6380/0"

    # --- Local PyTorch models ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    device: str = "cuda"

    # --- Hosted LLM (OpenAI-compatible) ---
    # Providers: "openai" (hosted API) or "mock" (offline deterministic, for tests).
    llm_provider: str = "openai"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str | None = None
    llm_temperature: float = 0.0

    # --- Retrieval ---
    retrieval_k: int = 20          # candidates fetched by each hybrid arm
    rerank_k: int = 6              # top chunks kept after reranking
    rrf_k: int = 60                # Reciprocal Rank Fusion constant
    # Cross-encoder logit threshold. ms-marco logits separate clearly on this
    # corpus: relevant questions score > -2, unrelated ones ~ -11.
    rerank_threshold: float = -3.0
    max_upload_bytes: int = 20 * 1024 * 1024

    # --- Semantic cache ---
    cache_enabled: bool = True
    cache_similarity_threshold: float = 0.95
    cache_ttl_seconds: int = 3600

    # --- Langfuse (tracing, optional) ---
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"


@lru_cache
def get_settings() -> Settings:
    """Return the same validated Settings instance on every call."""
    return Settings()
