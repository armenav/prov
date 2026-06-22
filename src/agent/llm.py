"""Factory for the chat model used by routing and synthesis.

Kept tiny and import-light so nodes can be unit tested with a fake LLM
without importing OpenAI or requiring an API key.
"""

from __future__ import annotations

from typing import Any

from .config import Settings, settings


def make_llm(config: Settings = settings, **overrides: Any):
    """Create a ``ChatOpenAI`` instance from settings.

    Raises a clear error if no API key is configured.
    """
    if not config.openai_api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to your environment or .env "
            "file, or pass a model explicitly to build_graph(llm=...)."
        )

    from langchain_openai import ChatOpenAI

    params: dict[str, Any] = {
        "model": config.model,
        "temperature": config.temperature,
        "api_key": config.openai_api_key,
    }
    params.update(overrides)
    return ChatOpenAI(**params)
