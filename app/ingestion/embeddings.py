"""Text -> embedding vectors via PyTorch / sentence-transformers.

The SAME embedding model must be used for ingestion and for queries,
so this module is the single shared wrapper around it.
"""

from functools import lru_cache

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from app.config import get_settings

# BGE v1.5 models are trained so that SHORT QUERIES carry this instruction,
# while stored passages (documents) do not. It improves query->passage retrieval.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    """Load the embedding model once per process and put it on the configured device."""
    settings = get_settings()

    device = settings.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    model = SentenceTransformer(settings.embedding_model, device=device)

    actual_dim = model.get_embedding_dimension()
    if actual_dim != settings.embedding_dim:
        raise ValueError(
            f"Model {settings.embedding_model!r} produces {actual_dim}-dim vectors, "
            f"but EMBEDDING_DIM is {settings.embedding_dim}."
        )

    return model


def embed_texts(texts: list[str]) -> np.ndarray:
    """Encode a batch of texts into L2-normalized float32 vectors of shape (N, dim)."""
    if not texts:
        return np.empty((0, get_settings().embedding_dim), dtype=np.float32)

    model = get_embedder()
    vectors = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def embed_query(text: str) -> list[float]:
    """Encode a single question into one plain 384-float list (no instruction on docs)."""
    instructed = f"{QUERY_INSTRUCTION}{text}"
    vectors = embed_texts([instructed])
    return vectors[0].tolist()
