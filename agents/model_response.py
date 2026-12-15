"""The common response consumed by the Agent loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# Only applied after the adapter's own bounded retries are exhausted.
PROVIDER_STOP_STATUSES = frozenset({401, 402, 403, 429})


def provider_stop(exc: BaseException) -> bool:
    return getattr(exc, "status_code", None) in PROVIDER_STOP_STATUSES


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cache_additional_input_tokens: int = 0

    @property
    def total_input_tokens(self) -> int:
        return self.input_tokens + self.cache_additional_input_tokens

    def as_dict(self) -> dict[str, int]:
        return {"input": self.input_tokens, "output": self.output_tokens}


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: object
    parse_error: str | None = None
    invalid_input: str | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class ModelResponse:
    text: str
    stop_reason: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    tool_calls: tuple[ToolCall, ...] = ()
    native_message: dict[str, Any] = field(default_factory=dict)
    ended_early: bool = False


class ModelProtocolError(RuntimeError):
    """A provider returned an incomplete or unusable message."""


class InvalidToolStream(ModelProtocolError):
    """The provider streamed tool input that the SDK could not parse."""

    def __init__(self, message: str, usage: TokenUsage | None = None):
        super().__init__(message)
        self.usage = usage
