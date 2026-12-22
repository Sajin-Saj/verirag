"""Hosted LLM access (OpenAI-compatible) through LangChain, plus JSON helpers."""

import json
import re
from functools import lru_cache
from typing import TypeVar

from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from app.config import get_settings

T = TypeVar("T", bound=BaseModel)


class LLMNotConfiguredError(RuntimeError):
    """Raised when a hosted LLM call is required but no provider/key is configured."""


def is_mock_llm() -> bool:
    """Offline deterministic mode used for tests (no external API calls)."""
    return get_settings().llm_provider.strip().lower() == "mock"


def is_llm_configured() -> bool:
    settings = get_settings()
    return is_mock_llm() or bool(settings.llm_api_key.strip())


@lru_cache(maxsize=4)
def get_chat_model(temperature: float | None = None) -> ChatOpenAI:
    """Create (and cache) the hosted chat model from settings."""
    settings = get_settings()
    if is_mock_llm():
        raise LLMNotConfiguredError("LLM_PROVIDER=mock does not use a chat model")
    if not settings.llm_api_key.strip():
        raise LLMNotConfiguredError(
            "LLM_API_KEY is not set. Add a hosted API key to .env or set LLM_PROVIDER=mock."
        )

    kwargs: dict = {
        "model": settings.llm_model,
        "api_key": settings.llm_api_key.strip(),
        "temperature": settings.llm_temperature if temperature is None else temperature,
    }
    if settings.llm_base_url and settings.llm_base_url.strip():
        kwargs["base_url"] = settings.llm_base_url.strip()
    return ChatOpenAI(**kwargs)


def extract_json_object(text: str) -> dict:
    """Parse the first JSON object out of an LLM reply (tolerates code fences/prose)."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("LLM reply did not contain a JSON object")
        value = json.loads(cleaned[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("LLM reply JSON was not an object")
    return value


def message_text(response) -> str:
    """Normalize a LangChain AIMessage content field into plain text."""
    content = response.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return str(content)


async def ask_structured(
    system: str,
    user: str,
    schema: type[T],
    *,
    temperature: float = 0.0,
) -> T:
    """Ask the hosted LLM and validate its JSON reply against a Pydantic schema."""
    model = get_chat_model(temperature=temperature)
    response = await model.ainvoke([("system", system), ("user", user)])
    payload = extract_json_object(message_text(response))
    return schema.model_validate(payload)
