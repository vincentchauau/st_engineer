"""Runtime configuration read from environment variables, with safe defaults."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

VALID_PROVIDERS = ("mock", "openai")


@dataclass(frozen=True)
class Config:
    llm_provider: str
    llm_model: str
    llm_base_url: str
    llm_api_key: str
    llm_timeout_s: float
    max_steps: int
    run_timeout_ms: int
    tool_timeout_s: float
    max_tool_retries: int
    max_llm_attempts: int
    retry_base_delay_s: float
    port: int
    trace_dir: str
    max_runs: int
    max_tool_workers: int


def _int(env: Mapping[str, str], key: str, default: str, minimum: int) -> int:
    raw = env.get(key, default)
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid {key}: must be an integer") from exc
    if value < minimum:
        raise ValueError(f"Invalid {key}: must be >= {minimum}")
    return value


def load_config(env: Mapping[str, str]) -> Config:
    """Build a Config from an environment-like mapping. Raises ValueError on bad values."""
    provider = env.get("LLM_PROVIDER", "mock")
    if provider not in VALID_PROVIDERS:
        raise ValueError(f"Invalid LLM_PROVIDER: {provider} (use 'mock' or 'openai')")
    return Config(
        llm_provider=provider,
        llm_model=env.get("LLM_MODEL", "gpt-4o-mini"),
        llm_base_url=env.get("LLM_BASE_URL", "https://api.openai.com/v1"),
        llm_api_key=env.get("OPENAI_API_KEY", ""),
        llm_timeout_s=_int(env, "LLM_TIMEOUT_MS", "30000", 1) / 1000,
        max_steps=_int(env, "MAX_STEPS", "8", 1),
        run_timeout_ms=_int(env, "RUN_TIMEOUT_MS", "60000", 1),
        tool_timeout_s=_int(env, "TOOL_TIMEOUT_MS", "5000", 1) / 1000,
        max_tool_retries=_int(env, "MAX_TOOL_RETRIES", "2", 0),
        max_llm_attempts=_int(env, "MAX_LLM_ATTEMPTS", "3", 1),
        retry_base_delay_s=_int(env, "RETRY_BASE_DELAY_MS", "200", 0) / 1000,
        port=_int(env, "PORT", "3000", 0),
        trace_dir=env.get("TRACE_DIR", ""),
        max_runs=_int(env, "MAX_RUNS", "1000", 1),
        max_tool_workers=_int(env, "MAX_TOOL_WORKERS", "8", 1),
    )
