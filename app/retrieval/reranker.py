"""PyTorch Cross-Encoder reranker over retrieval candidates."""

from functools import lru_cache

import torch
from sentence_transformers import CrossEncoder

from app.config import get_settings
from app.retrieval.hybrid import RetrievedChunk


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    """Load the cross-encoder once per process on the configured device."""
    settings = get_settings()
    device = settings.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    return CrossEncoder(settings.reranker_model, device=device)


def rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Score (query, chunk) pairs with the cross-encoder and keep the best top_k."""
    if not chunks:
        return []
    settings = get_settings()
    top_k = top_k or settings.rerank_k

    model = get_reranker()
    pairs = [(query, chunk.content) for chunk in chunks]
    scores = model.predict(pairs, show_progress_bar=False)

    rescored = [
        chunk.model_copy(update={"rerank_score": float(score)})
        for chunk, score in zip(chunks, scores, strict=True)
    ]
    rescored.sort(key=lambda c: (-(c.rerank_score or 0.0), c.chunk_id))
    return rescored[:top_k]
