"""Input guardrails and retrieved-context sanitization for the agent."""

import re

from pydantic import BaseModel

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+|any\s+)?(previous|prior|above|earlier)\s+instructions?", re.I),
    re.compile(r"disregard\s+(all\s+|any\s+)?(previous|prior|above|earlier)\s+instructions?", re.I),
    re.compile(r"forget\s+(everything|all|all\s+your)\s+(above|before|previous|instructions?)", re.I),
    re.compile(r"reveal\s+(your\s+|the\s+)?(system\s+prompt|hidden\s+prompt|instructions)", re.I),
    re.compile(r"(print|show|leak|repeat)\s+(your\s+|the\s+)?(system\s+prompt|initial\s+instructions)", re.I),
    re.compile(r"you\s+are\s+now\s+(in\s+)?(developer|admin|god|jailbreak|dan)\s+mode", re.I),
    re.compile(r"(override|bypass)\s+(your\s+|the\s+)?(system\s+)?(instructions|rules|safety)", re.I),
    re.compile(r"act\s+as\s+(if\s+you\s+have\s+no\s+|an\s+)?unrestricted", re.I),
]

BLOCKED_MESSAGE = "I can't help with requests that try to override my instructions."


class GuardrailResult(BaseModel):
    blocked: bool
    reason: str | None = None
    sanitized_query: str = ""


def sanitize_query(text: str, max_chars: int = 2000) -> str:
    """Strip control characters, collapse whitespace, and cap length."""
    cleaned = "".join(ch for ch in text if ch.isprintable() or ch in "\n\t")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_chars]


def check_user_input(text: str) -> GuardrailResult:
    """Detect prompt-injection attempts in a user query."""
    cleaned = sanitize_query(text)
    if not cleaned:
        return GuardrailResult(blocked=True, reason="empty query", sanitized_query="")

    for pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            return GuardrailResult(
                blocked=True,
                reason=f"matched guardrail pattern: {pattern.pattern}",
                sanitized_query=cleaned,
            )

    return GuardrailResult(blocked=False, sanitized_query=cleaned)


def neutralize_context(text: str) -> str:
    """Replace injection-like phrases inside retrieved documents before prompting."""
    cleaned = text
    for pattern in _INJECTION_PATTERNS:
        cleaned = pattern.sub("[filtered instruction]", cleaned)
    return cleaned
