"""Manage task-local provider history and compact eligible tool output."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import json
from time import monotonic
from typing import Awaitable, Callable

from .model_response import ToolCall, TokenUsage, provider_stop
from .session_memory import (
    FOLD_COMPONENT_SYSTEMS,
    FOLD_SESSION_MEMORY_SYSTEM,
    build_anthropic_transcript,
    build_folding_user_prompt,
    build_openai_transcript,
    fallback_folded_memory,
    format_folded_memory,
    has_fold_content,
    parse_fold_component,
    parse_folded_memory,
)

AUTO_COMPACT_THRESHOLD = 0.70
SNIP_THRESHOLD = 0.60
SNIP_PLACEHOLDER = "[Content snipped - re-read if needed]"
IDLE_PLACEHOLDER = "[Old result cleared]"
MICROCOMPACT_IDLE_S = 5 * 60
KEEP_RECENT_RESULTS = 3
SNIPPABLE_TOOLS = {"read_file", "grep_search", "list_files"}


@dataclass(frozen=True)
class ToolOutput:
    id: str
    name: str
    arguments: object
    block: dict


def tool_batches(messages: list[dict], protocol: str) -> list[tuple[list[dict], list[ToolOutput]]]:
    batches = []
    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        end = index + 1
        if protocol == "openai":
            calls = {item["id"]: item["function"] for item in message.get("tool_calls") or []}
            while end < len(messages) and messages[end].get("role") == "tool":
                end += 1
            results = {item["tool_call_id"]: item for item in messages[index + 1:end]}
            outputs = [ToolOutput(call_id, calls[call_id]["name"], _arguments(calls[call_id]["arguments"]), item)
                       for call_id, item in results.items()] if calls and calls.keys() == results.keys() else []
        else:
            calls = {item["id"]: item for item in (message.get("content") or [])
                     if isinstance(item, dict) and item.get("type") == "tool_use"}
            following = messages[end] if end < len(messages) else {}
            content = following.get("content")
            results = {item["tool_use_id"]: item for item in content
                       if isinstance(item, dict) and item.get("type") == "tool_result"} \
                if following.get("role") == "user" and isinstance(content, list) else {}
            outputs = [ToolOutput(call_id, calls[call_id]["name"], calls[call_id]["input"], item)
                       for call_id, item in results.items()] if calls and calls.keys() == results.keys() else []
            end += 1
        if outputs:
            batches.append((messages[index:end], outputs))
    return batches


def _arguments(text: str) -> object:
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


class ContextManager:
    def __init__(self, protocol: str, model: str, *, enabled: bool = True, limit: int | None = None,
                 mode: str = "single_json", threshold: float = AUTO_COMPACT_THRESHOLD):
        if not 0 < threshold < 1 or limit is not None and limit < 0:
            raise ValueError("Invalid context folding threshold or limit.")
        if mode not in {"single_json", "three_parallel"}:
            raise ValueError("fold_memory_mode must be single_json or three_parallel")
        self.protocol = protocol
        self.enabled = enabled
        self.limit = limit
        self.mode = mode
        self.threshold = threshold
        self.window = (128_000 if model in {"gpt-4o", "gpt-4o-mini"} else 200_000) - 20_000
        self.messages: list[dict] = []
        self.task = ""
        self.latest_prompt = ""
        self.events: list[dict] = []
        self.last_input = 0
        self.last_request = 0.0
        self.unresolved: dict[str, str] = {}

    @property
    def fold_count(self) -> int:
        return len(self.events)

    def add_prompt(self, prompt: str) -> None:
        if not self.messages:
            self.task = prompt
        self.latest_prompt = prompt
        self.messages.append({"role": "user", "content": prompt})

    def record_request(self, usage: TokenUsage) -> None:
        self.last_input = usage.total_input_tokens
        self.last_request = monotonic()

    def record_result(self, call: ToolCall, ok: bool) -> None:
        signature = json.dumps([call.name, call.arguments], sort_keys=True, ensure_ascii=True)
        key = hashlib.sha256(signature.encode("ascii")).hexdigest()
        if ok:
            self.unresolved.pop(key, None)
        else:
            self.unresolved[key] = call.id

    def _protected(self, batches: list[tuple[list[dict], list[ToolOutput]]]) -> set[str]:
        ids = set(self.unresolved.values())
        for index, (_, items) in enumerate(batches):
            if index == len(batches) - 1 or any(item.id in ids for item in items):
                ids.update(item.id for item in items)
        return ids

    def compress_results(self) -> None:
        batches = tool_batches(self.messages, self.protocol)
        protected = self._protected(batches)
        outputs = [item for _, items in batches for item in items if isinstance(item.block.get("content"), str)]
        utilization = self.last_input / self.window
        if utilization >= 0.5:
            budget = 15000 if utilization > 0.7 else 30000
            keep = (budget - 80) // 2
            for item in outputs:
                text = item.block["content"]
                if item.id not in protected and len(text) > budget:
                    item.block["content"] = (text[:keep] + f"\n\n[... budgeted: {len(text) - 2 * keep} chars truncated ...]\n\n"
                                             + text[-keep:])
        if utilization >= SNIP_THRESHOLD:
            eligible = [item for item in outputs if item.block["content"] not in {SNIP_PLACEHOLDER, IDLE_PLACEHOLDER}
                        and item.name in SNIPPABLE_TOOLS]
            if len(eligible) > KEEP_RECENT_RESULTS:
                for index in range(len(eligible) - 1, -1, -1):
                    item = eligible[index]
                    # Same path can mean different ranges or different revisions after an edit.
                    stale = index < len(eligible) - KEEP_RECENT_RESULTS
                    if stale and item.id not in protected:
                        item.block["content"] = SNIP_PLACEHOLDER
        if self.last_request and monotonic() - self.last_request >= MICROCOMPACT_IDLE_S:
            eligible = [item for item in outputs if item.block["content"] not in {SNIP_PLACEHOLDER, IDLE_PLACEHOLDER}]
            for item in eligible[:-KEEP_RECENT_RESULTS]:
                if item.id not in protected:
                    item.block["content"] = IDLE_PLACEHOLDER

    async def prepare(self, side_query, notify: Callable[[dict], None]) -> None:
        if self.last_input > self.threshold * self.window:
            await self.fold(side_query, notify, trigger="auto")
        self.compress_results()

    async def fold(self, side_query: Callable[..., Awaitable[str]], notify: Callable[[dict], None], *,
                   trigger: str, pending: bool = False) -> bool:
        minimum = 3 if self.protocol == "openai" else 4
        if not self.enabled or (self.limit is not None and self.fold_count >= self.limit) or len(self.messages) < minimum:
            return False
        build = build_openai_transcript if self.protocol == "openai" else build_anthropic_transcript
        transcript = build(self.messages)
        if not transcript.strip():
            return False
        memory, fallback = await self._generate_memory(transcript, side_query)
        batches = tool_batches(self.messages, self.protocol)
        protected = self._protected(batches)
        retained = [message for batch, outputs in batches
                    if any(item.id in protected for item in outputs) for message in batch]
        event = {
            "trigger": trigger, "fold_memory_mode": self.mode, "transcript": transcript, "memory": memory,
            "pre_fold_input_tokens": self.last_input, "fallback": fallback,
        }
        try:
            notify(event)
        except OSError:
            return False
        task = f"Original task:\n{self.task}"
        if self.latest_prompt != self.task:
            task += f"\n\nCurrent instruction:\n{self.latest_prompt}"
        messages = [{"role": "user", "content": task + "\n\n" + format_folded_memory(memory)}, *retained]
        if pending:
            messages.append(self.messages[-1])
        self.messages[:] = messages
        self.events.append(event)
        self.last_input = 0
        return True

    async def _generate_memory(self, transcript: str, side_query) -> tuple[dict, bool]:
        try:
            if self.mode == "single_json":
                raw = await side_query(FOLD_SESSION_MEMORY_SYSTEM, build_folding_user_prompt(transcript), max_tokens=6000)
                return parse_folded_memory(raw), False
            prompt = "Extract the requested memory from this conversation.\n\nConversation transcript:\n" + transcript
            names = tuple(FOLD_COMPONENT_SYSTEMS)
            results = await asyncio.gather(
                *(side_query(FOLD_COMPONENT_SYSTEMS[name], prompt, max_tokens=2500) for name in names),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException) and (provider_stop(result) or isinstance(result, asyncio.CancelledError)):
                    raise result
            if any(isinstance(result, BaseException) for result in results):
                return fallback_folded_memory(transcript), True
            memory = {name: parse_fold_component(name, raw) for name, raw in zip(names, results)}
            if has_fold_content(memory):
                return memory, False
        except Exception as exc:
            if provider_stop(exc):
                raise
        return fallback_folded_memory(transcript), True
