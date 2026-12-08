"""Runtime configuration loaded from the installation, independent of repository contents."""

from __future__ import annotations

import math
import os
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv


def clean_env(value: str | None) -> str | None:
    return (value.strip() or None) if value is not None else None


def load_env_file() -> None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)


def _infer_protocol(base: str) -> str:
    parsed = urlparse(base)
    path = parsed.path.lower().rstrip("/")
    if parsed.hostname == "api.anthropic.com" or path.endswith("/anthropic") or "/anthropic/" in path:
        return "anthropic"
    return "openai"


def resolve_api_config(base: str | None = None, protocol: str | None = None) -> tuple[str | None, str | None, bool]:
    def env(name: str) -> str | None:
        return clean_env(os.environ.get(name))

    generic_key = env("APIKEY") or env("MINI_CLAUDE_API_KEY")
    generic_base = env("API") or env("MINI_CLAUDE_API_BASE")
    openai_key, openai_base = env("OPENAI_API_KEY"), env("OPENAI_BASE_URL")
    anthropic_key, anthropic_base = env("ANTHROPIC_API_KEY"), env("ANTHROPIC_BASE_URL")
    explicit_base = clean_env(base)
    env_protocol = env("API_PROTOCOL")
    configured = env_protocol or (_infer_protocol(generic_base) if generic_base else None)
    selected = protocol or env_protocol
    if selected is not None and selected not in {"openai", "anthropic"}:
        raise ValueError("API_PROTOCOL must be openai or anthropic.")
    if selected is None:
        if explicit_base:
            selected = _infer_protocol(explicit_base)
        elif configured:
            selected = configured
        elif (openai_key or openai_base) and (anthropic_key or anthropic_base):
            raise ValueError("Both API families are configured. Select one with --api-protocol or API_PROTOCOL.")
        else:
            selected = "openai" if openai_key or openai_base else "anthropic"
    if configured is not None and selected != configured:
        generic_base, generic_key = None, None
    override = explicit_base or generic_base
    if selected == "openai":
        return override or openai_base, generic_key or openai_key, True
    return override or anthropic_base, generic_key or anthropic_key, False


def load_token_rates() -> tuple[float, float] | None:
    left = os.environ.get("BEAR_INPUT_USD_PER_MILLION")
    right = os.environ.get("BEAR_OUTPUT_USD_PER_MILLION")
    if left is None and right is None:
        return None
    try:
        rates = float(left or ""), float(right or "")
    except ValueError:
        raise ValueError("Set both BearCode token price variables to numeric values.") from None
    if any(not math.isfinite(value) or value < 0 for value in rates):
        raise ValueError("Token prices must be finite and non-negative.")
    return rates
