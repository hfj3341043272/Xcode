"""Provider-specific streaming and history serialization."""

from __future__ import annotations

import asyncio
import json
import random
from typing import Any, Awaitable, Callable, Protocol
from urllib.parse import urlparse

import anthropic
import httpx2
import openai

from .model_response import InvalidToolStream, ModelProtocolError, ModelResponse, TokenUsage, ToolCall

TextCallback = Callable[[str], None]
RetryCallback = Callable[[dict[str, Any]], None]
SideQuery = Callable[[str, str], Awaitable[str]]


class ModelAdapter(Protocol):
    model: str
    protocol: str

    async def generate(self, system: str, messages: list[dict], tools: list[dict], *,
                       on_text: TextCallback, on_retry: RetryCallback,
                       required_tool: str | None = None) -> ModelResponse: ...

    def append_results(self, messages: list[dict], results: list[tuple[ToolCall, str, bool]]) -> None: ...

    async def side_query(self, system: str, prompt: str, *, max_tokens: int,
                         on_retry: RetryCallback) -> ModelResponse: ...

    async def close(self) -> None: ...


def is_transport_failure(error: Exception) -> bool:
    return isinstance(error, (
        httpx2.NetworkError, httpx2.TimeoutException, httpx2.RemoteProtocolError,
        anthropic.APIConnectionError, openai.APIConnectionError,
    ))


def _retryable(error: Exception) -> bool:
    status = getattr(error, "status_code", None) or getattr(error, "status", None)
    if status is not None:
        return status in (429, 503, 529)
    return is_transport_failure(error) or any(
        marker in str(error) for marker in ("overloaded", "ECONNRESET", "ETIMEDOUT")
    )


async def with_retry(request, *, on_retry: RetryCallback, can_retry: Callable[[], bool] = lambda: True):
    for attempt in range(4):
        try:
            return await request()
        except Exception as error:
            if attempt == 3 or not can_retry() or not _retryable(error):
                raise
            delay = 2 ** attempt + random.random()
            on_retry({"event": "model_retry", "attempt": attempt + 1, "error": type(error).__name__, "delay": delay})
            await asyncio.sleep(delay)


def safe_text(text: str) -> str:
    return text.encode("utf-8", errors="replace").decode("utf-8")


def _safe_json(value: Any) -> Any:
    if isinstance(value, str):
        return safe_text(value)
    if isinstance(value, dict):
        return {safe_text(key): _safe_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_safe_json(item) for item in value]
    return value


def _anthropic_messages(messages: list[dict]) -> list[dict]:
    native = []
    for message in messages:
        if native and native[-1]["role"] == message["role"] == "user":
            previous = native[-1]["content"]
            current = message["content"]
            previous_blocks = [{"type": "text", "text": previous}] if isinstance(previous, str) else previous
            current_blocks = [{"type": "text", "text": current}] if isinstance(current, str) else current
            native[-1] = {"role": "user", "content": [*previous_blocks, *current_blocks]}
        else:
            native.append(message)
    return native


def _usage(value: Any, input_name: str, output_name: str, *, cached: int = 0, additional: int = 0) -> TokenUsage:
    return TokenUsage(int(getattr(value, input_name, 0) or 0), int(getattr(value, output_name, 0) or 0), cached, additional)


def _openai_usage(value: Any) -> TokenUsage:
    cached = int(getattr(getattr(value, "prompt_tokens_details", None), "cached_tokens", 0) or 0)
    return _usage(value, "prompt_tokens", "completion_tokens", cached=cached)


def _invalid_constant(value: str) -> None:
    raise ValueError("Non-JSON number.")


def _openai_call(call: dict) -> ToolCall:
    function = call["function"]
    try:
        arguments = json.loads(function["arguments"], parse_constant=_invalid_constant)
    except (TypeError, ValueError):
        return ToolCall(call["id"], function["name"], None, "Function arguments contain invalid JSON.")
    return ToolCall(call["id"], function["name"], arguments)


class OpenAIAdapter:
    protocol = "openai"

    def __init__(self, model: str, api_key: str, base_url: str | None = None, *, thinking: bool = False, client=None):
        self.model = model
        self.client = client or openai.AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=90, max_retries=0)
        self.deepseek = urlparse(base_url or "").hostname == "api.deepseek.com"
        self.thinking = thinking if self.deepseek else False

    def _params(self, system: str, messages: list[dict], *, thinking: bool) -> dict:
        native = _safe_json([{"role": "system", "content": system}, *messages])
        params: dict[str, Any] = {"model": self.model, "messages": native}
        if self.deepseek:
            params["extra_body"] = {"thinking": {"type": "enabled" if thinking else "disabled"}}
            if not thinking:
                for message in native:
                    message.pop("reasoning_content", None)
        return params

    async def generate(self, system: str, messages: list[dict], tools: list[dict], *,
                       on_text: TextCallback, on_retry: RetryCallback,
                       required_tool: str | None = None) -> ModelResponse:
        emitted = False

        async def request() -> ModelResponse:
            nonlocal emitted
            params = self._params(system, messages, thinking=self.thinking)
            if tools:
                params["tools"] = [{
                    "type": "function",
                    "function": {"name": tool["name"], "description": tool["description"],
                                 "parameters": tool["input_schema"]},
                } for tool in tools]
                if required_tool and not self.thinking:
                    params["tool_choice"] = {"type": "function", "function": {"name": required_tool}}
            fragments: dict[int, dict] = {}
            text, reasoning = [], []
            usage = TokenUsage()
            stop = None
            stream = await self.client.chat.completions.create(
                **params, stream=True, stream_options={"include_usage": True},
            )
            async with stream:
                async for chunk in stream:
                    if chunk.usage is not None:
                        usage = _openai_usage(chunk.usage)
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    delta = choice.delta
                    if delta is not None:
                        if delta.content:
                            value = safe_text(delta.content)
                            text.append(value)
                            emitted = True
                            on_text(value)
                        if value := getattr(delta, "reasoning_content", None):
                            reasoning.append(safe_text(value))
                        for call in delta.tool_calls or ():
                            entry = fragments.setdefault(call.index, {"id": "", "name": "", "arguments": []})
                            if call.id:
                                if entry["id"] and entry["id"] != call.id:
                                    raise ModelProtocolError("The provider changed a tool call ID within a stream.")
                                entry["id"] = call.id
                            if call.function:
                                if call.function.name:
                                    entry["name"] += call.function.name
                                if call.function.arguments:
                                    entry["arguments"].append(call.function.arguments)
                    stop = choice.finish_reason or stop
            if not stop:
                raise ModelProtocolError("The OpenAI-compatible stream ended before a finish marker.")
            raw_calls = [{
                "id": item["id"], "type": "function",
                "function": {"name": item["name"], "arguments": "".join(item["arguments"])},
            } for _, item in sorted(fragments.items())]
            early = stop in {"length", "content_filter"}
            if not early and (stop == "tool_calls") != bool(raw_calls):
                raise ModelProtocolError("The OpenAI-compatible finish marker does not match the tool calls.")
            content = "".join(text)
            native: dict[str, Any] = {"role": "assistant", "content": content or None}
            if raw_calls and not early:
                native["tool_calls"] = raw_calls
            if reasoning and not early:
                native["reasoning_content"] = "".join(reasoning)
            calls = tuple(_openai_call(call) for call in raw_calls) if not early else ()
            return ModelResponse(content, stop, usage, calls, native, early)

        return await with_retry(request, can_retry=lambda: not emitted, on_retry=on_retry)

    def append_results(self, messages: list[dict], results: list[tuple[ToolCall, str, bool]]) -> None:
        messages.extend({"role": "tool", "tool_call_id": call.id, "content": text} for call, text, _ in results)

    async def side_query(self, system: str, prompt: str, *, max_tokens: int,
                         on_retry: RetryCallback) -> ModelResponse:
        async def request() -> ModelResponse:
            params = self._params(system, [{"role": "user", "content": prompt}], thinking=False)
            response = await self.client.chat.completions.create(**params, max_tokens=max_tokens)
            if not response.choices:
                raise ModelProtocolError("The auxiliary OpenAI-compatible request returned no answer.")
            choice = response.choices[0]
            return ModelResponse(choice.message.content or "", choice.finish_reason or "stop",
                                 _openai_usage(response.usage))

        return await with_retry(request, on_retry=on_retry)

    async def close(self) -> None:
        await self.client.close()


def _anthropic_usage(value: Any) -> TokenUsage:
    cached = int(getattr(value, "cache_read_input_tokens", 0) or 0)
    created = int(getattr(value, "cache_creation_input_tokens", 0) or 0)
    return _usage(value, "input_tokens", "output_tokens", cached=cached, additional=cached + created)


class AnthropicAdapter:
    protocol = "anthropic"

    def __init__(self, model: str, api_key: str, base_url: str | None = None, *, thinking: bool = False, client=None):
        self.model = model
        options: dict[str, Any] = {"api_key": api_key, "timeout": 90, "max_retries": 0}
        if base_url:
            options["base_url"] = base_url
        self.client = client or anthropic.AsyncAnthropic(**options)
        host = urlparse(base_url or "").hostname
        self.deepseek = host == "api.deepseek.com"
        self.minimax_m4 = host in {"api.minimax.cn", "api.minimax.io"} and model.lower() == "minimax-m4"
        self.thinking = thinking

    def _output_budget(self) -> int:
        model = self.model.lower()
        if "opus-4-6" in model:
            return 64000
        if any(name in model for name in ("opus-4", "sonnet-4", "haiku-4")):
            return 32000
        return 16384

    def _thinking_params(self, limit: int, *, auxiliary: bool = False) -> dict:
        if self.minimax_m4:
            # M4 always reasons. Keep routine calls bounded and honor explicit deep reasoning.
            return {"output_config": {"effort": "high" if self.thinking and not auxiliary else "medium"}}
        if self.deepseek:
            return {"thinking": {"type": "enabled" if self.thinking and not auxiliary else "disabled"}}
        model = self.model.lower()
        if auxiliary or not self.thinking or not any(name in model for name in ("opus-4", "sonnet-4", "haiku-4")):
            return {}
        if "opus-4-6" in model or "sonnet-4-6" in model:
            return {"thinking": {"type": "adaptive"}}
        return {"thinking": {"type": "enabled", "budget_tokens": limit - 1}}

    def generation_settings(self, required_tool: str | None) -> dict:
        if self.minimax_m4 and required_tool == "submit_review":
            return {"output_config": {"effort": "low"}}
        return self._thinking_params(self._output_budget())

    async def generate(self, system: str, messages: list[dict], tools: list[dict], *,
                       on_text: TextCallback, on_retry: RetryCallback,
                       required_tool: str | None = None) -> ModelResponse:
        emitted = False

        async def request() -> ModelResponse:
            nonlocal emitted
            limit = self._output_budget()
            # A final structured submission can be read as one object. DeepSeek's
            # streaming tool fragments sometimes fail the SDK's incremental parser.
            single_response = bool(required_tool and self.deepseek)
            if single_response and not self.thinking:
                limit = min(limit, 8192)
            params: dict[str, Any] = {"model": self.model, "system": safe_text(system),
                                     "messages": _safe_json(_anthropic_messages(messages)), "max_tokens": limit}
            params.update(self.generation_settings(required_tool))
            if tools:
                params["tools"] = tools
                if required_tool and not self.minimax_m4 and params.get("thinking", {}).get("type") not in {"enabled", "adaptive"}:
                    params["tool_choice"] = {"type": "tool", "name": required_tool}
            stopped = False
            arguments: dict[int, list[str]] = {}
            if single_response:
                message = await self.client.messages.create(**params)
                stopped = True
            else:
                observed_usage = None
                try:
                    async with self.client.messages.stream(**params) as stream:
                        async for event in stream:
                            if event.type == "message_start":
                                observed_usage = _anthropic_usage(event.message.usage)
                            if event.type == "message_stop":
                                stopped = True
                            if event.type != "content_block_delta":
                                continue
                            if event.delta.type == "input_json_delta":
                                arguments.setdefault(event.index, []).append(event.delta.partial_json)
                            elif event.delta.type == "text_delta":
                                value = safe_text(event.delta.text)
                                if value:
                                    emitted = True
                                    on_text(value)
                        message = await stream.get_final_message()
                except ValueError as exc:
                    if not str(exc).startswith("Unable to parse tool parameter JSON from model"):
                        raise
                    raise InvalidToolStream("The model streamed malformed tool input.", observed_usage) from None
            stop = message.stop_reason
            if not stopped or not stop:
                raise ModelProtocolError("The Anthropic-compatible stream ended before a finish marker.")
            blocks = [block.model_dump(exclude_none=True) for block in message.content]
            text = "".join(block["text"] for block in blocks if block["type"] == "text")
            early = stop in {"max_tokens", "model_context_window_exceeded", "refusal", "pause_turn"}
            calls = () if early else tuple(
                self._tool_call(block, arguments.get(index)) for index, block in enumerate(blocks)
                if block["type"] == "tool_use"
            )
            if not early and (stop == "tool_use") != bool(calls):
                raise ModelProtocolError("The Anthropic-compatible stop reason does not match the tool calls.")
            if early:
                blocks = [block for block in blocks if block["type"] == "text"]
            if single_response and text:
                on_text(safe_text(text))
            return ModelResponse(text, stop, _anthropic_usage(message.usage), calls,
                                 {"role": "assistant", "content": blocks}, early)

        return await with_retry(request, can_retry=lambda: not emitted, on_retry=on_retry)

    @staticmethod
    def _tool_call(block: dict, fragments: list[str] | None) -> ToolCall:
        try:
            value = json.loads("".join(fragments), parse_constant=_invalid_constant) if fragments else block.get("input")
            if not isinstance(value, dict):
                raise ValueError("Tool input must be an object.")
        except (TypeError, ValueError):
            # The SDK permits partial JSON while streaming. Never dispatch that partial state.
            raw = "".join(fragments) if fragments else json.dumps(block.get("input"), ensure_ascii=False)
            block["input"] = {}
            return ToolCall(block["id"], block["name"], None, "Tool input must be a complete JSON object.",
                            invalid_input=raw[:4000])
        return ToolCall(block["id"], block["name"], value)

    def append_results(self, messages: list[dict], results: list[tuple[ToolCall, str, bool]]) -> None:
        messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call.id, "content": text, "is_error": not ok}
            for call, text, ok in results
        ]})

    async def side_query(self, system: str, prompt: str, *, max_tokens: int,
                         on_retry: RetryCallback) -> ModelResponse:
        async def request() -> ModelResponse:
            response = await self.client.messages.create(
                model=self.model, system=safe_text(system), messages=[{"role": "user", "content": safe_text(prompt)}],
                max_tokens=max_tokens, **self._thinking_params(max_tokens, auxiliary=True),
            )
            text = "".join(block.text for block in response.content if block.type == "text")
            return ModelResponse(text, response.stop_reason or "end_turn", _anthropic_usage(response.usage))

        return await with_retry(request, on_retry=on_retry)

    async def close(self) -> None:
        await self.client.close()


def make_adapter(protocol: str, model: str, api_key: str, base_url: str | None = None, *,
                 thinking: bool = False) -> ModelAdapter:
    if protocol == "openai":
        return OpenAIAdapter(model, api_key, base_url, thinking=thinking)
    if protocol == "anthropic":
        return AnthropicAdapter(model, api_key, base_url, thinking=thinking)
    raise ValueError("Model protocol must be openai or anthropic.")
