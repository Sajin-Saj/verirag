"""Redis-backed semantic cache for /ask, partitioned by access role."""

import asyncio
import hashlib
import json
import time
from collections.abc import Iterable

import numpy as np
import redis.asyncio as aioredis

from app.config import get_settings
from app.ingestion.embeddings import embed_query

_client: aioredis.Redis | None = None


def get_redis() -> aioredis.Redis:
    global _client
    if _client is None:
        _client = aioredis.from_url(get_settings().redis_url, decode_responses=True)
    return _client


async def close_redis() -> None:
    global _client
    if _client is not None:
        try:
            await _client.aclose()
        finally:
            _client = None


def _normalize(roles: str | Iterable[str]) -> list[str]:
    if isinstance(roles, str):
        roles = [roles]
    return sorted({r.strip() for r in roles if r and r.strip()})


def _bucket_key(roles: str | Iterable[str]) -> str:
    """One Redis hash per role set so cached answers never leak across RBAC roles."""
    joined = "|".join(_normalize(roles))
    digest = hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]
    return f"verirag:semcache:{digest}"


async def cache_lookup(
    question: str,
    roles: str | Iterable[str],
    *,
    threshold: float | None = None,
) -> dict | None:
    """Return the closest unexpired cached entry above threshold, or None."""
    settings = get_settings()
    if not settings.cache_enabled or not question.strip():
        return None
    threshold = settings.cache_similarity_threshold if threshold is None else threshold

    try:
        client = get_redis()
        bucket = _bucket_key(roles)
        entries = await client.hgetall(bucket)
        if not entries:
            return None

        q_vec = np.asarray(
            await asyncio.to_thread(embed_query, question), dtype=np.float32
        )
        now = time.time()
        best_entry: dict | None = None
        best_similarity = -1.0
        stale_ids: list[str] = []

        for entry_id, raw in entries.items():
            try:
                entry = json.loads(raw)
                vec = np.asarray(entry["embedding"], dtype=np.float32)
            except (ValueError, KeyError, TypeError):
                stale_ids.append(entry_id)
                continue

            if now - float(entry.get("created_at", 0)) > settings.cache_ttl_seconds:
                stale_ids.append(entry_id)
                continue
            if vec.shape != q_vec.shape:
                stale_ids.append(entry_id)
                continue

            similarity = float(np.dot(q_vec, vec))  # vectors are unit length
            if similarity > best_similarity:
                best_similarity = similarity
                best_entry = entry

        if stale_ids:
            await client.hdel(bucket, *stale_ids)

        if best_entry is not None and best_similarity >= threshold:
            return {**best_entry, "similarity": best_similarity}
        return None
    except Exception:
        # Cache failures must never break the request path.
        return None


async def cache_store(
    question: str,
    roles: str | Iterable[str],
    answer: str,
    citations: list,
) -> None:
    """Store an answer keyed by the embedding of its question and role bucket."""
    settings = get_settings()
    if not settings.cache_enabled or not question.strip():
        return

    try:
        client = get_redis()
        bucket = _bucket_key(roles)
        q_vec = await asyncio.to_thread(embed_query, question)
        entry = {
            "question": question,
            "embedding": [float(x) for x in q_vec],
            "answer": answer,
            "citations": [
                c.model_dump() if hasattr(c, "model_dump") else dict(c) for c in citations
            ],
            "created_at": time.time(),
        }
        entry_id = hashlib.sha256(question.strip().lower().encode("utf-8")).hexdigest()[:24]
        await client.hset(bucket, entry_id, json.dumps(entry, ensure_ascii=False))
        await client.expire(bucket, settings.cache_ttl_seconds)
    except Exception:
        return
