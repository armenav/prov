"""Central configuration for the agentic system.

Values can be overridden via environment variables (loaded from ``.env``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the agent."""

    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    model: str = os.getenv("AGENT_MODEL", "gpt-4o-mini")
    temperature: float = float(os.getenv("AGENT_TEMPERATURE", "0"))

    # Circuit breaker tuning (per simulated tool).
    breaker_failure_threshold: int = int(os.getenv("BREAKER_FAILURE_THRESHOLD", "3"))
    breaker_reset_timeout: float = float(os.getenv("BREAKER_RESET_TIMEOUT", "30"))

    # LangGraph node retry tuning for transient tool failures.
    node_max_attempts: int = int(os.getenv("NODE_MAX_ATTEMPTS", "3"))


settings = Settings()
