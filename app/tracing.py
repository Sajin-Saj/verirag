"""Optional Langfuse tracing. Falls back to a no-op when keys are not configured."""

from contextlib import contextmanager
from typing import Any

from app.config import get_settings

_client: Any = None
_initialized = False


def get_langfuse():
    """Return a configured Langfuse client, or None when tracing is disabled/unavailable."""
    global _client, _initialized
    if _initialized:
        return _client
    _initialized = True

    settings = get_settings()
    if not (settings.langfuse_public_key.strip() and settings.langfuse_secret_key.strip()):
        return None

    try:
        from langfuse import Langfuse

        _client = Langfuse(
            public_key=settings.langfuse_public_key.strip(),
            secret_key=settings.langfuse_secret_key.strip(),
            host=settings.langfuse_host.strip() or "https://cloud.langfuse.com",
        )
    except Exception:
        _client = None
    return _client


@contextmanager
def trace_span(
    name: str,
    *,
    as_type: str = "span",
    input: Any = None,
    metadata: dict | None = None,
):
    """Open a Langfuse observation span; yields the span or None if tracing is off."""
    client = get_langfuse()
    if client is None:
        yield None
        return

    try:
        manager = client.start_as_current_observation(
            name=name, as_type=as_type, input=input, metadata=metadata
        )
    except Exception:
        yield None
        return

    with manager as span:
        yield span


def set_span_output(span: Any, output: Any) -> None:
    if span is not None:
        try:
            span.update(output=output)
        except Exception:
            pass


def score_trace(name: str, value: float | str, *, comment: str | None = None) -> None:
    client = get_langfuse()
    if client is not None:
        try:
            client.score_current_trace(name=name, value=value, comment=comment)
        except Exception:
            pass


def flush_tracing() -> None:
    client = get_langfuse()
    if client is not None:
        try:
            client.flush()
        except Exception:
            pass
