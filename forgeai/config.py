import os
import math


def _optional_int(name: str) -> int | None:
    value = os.getenv(name)
    if value is None or not value.strip():
        return None
    try:
        parsed = int(value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer") from error
    if parsed < 1:
        raise ValueError(f"{name} must be at least 1")
    return parsed


def _optional_float(name: str) -> float | None:
    value = os.getenv(name)
    if value is None or not value.strip():
        return None
    try:
        parsed = float(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a number") from error
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"{name} must be greater than 0")
    return parsed


MODEL = os.getenv("FORGE_MODEL", "qwen2.5:3b")
EMBED_MODEL = os.getenv("FORGE_EMBED", "nomic-embed-text")
TEMPERATURE = 0.2
MAX_LLM_CALLS = _optional_int("FORGE_MAX_LLM_CALLS")
MAX_RUNTIME_MINUTES = _optional_float("FORGE_MAX_RUNTIME_MINUTES")
MAX_TOKENS = _optional_int("FORGE_MAX_TOKENS")
REQUEST_TIMEOUT_SECONDS = _optional_float("FORGE_REQUEST_TIMEOUT") or 120.0

STRUCTURED_CITATIONS = os.getenv("FORGE_STRUCTURED_CITATIONS", "").strip().casefold() in {"1", "true", "yes"}
