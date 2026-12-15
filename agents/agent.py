"""The shared execution loop used by Review, Fix and Explore."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
import math
from time import monotonic
from uuid import uuid4

from .config import load_token_rates
from .context import AUTO_COMPACT_THRESHOLD, ContextManager
from .model_adapter import ModelAdapter, TextCallback, safe_text
from .model_response import InvalidToolStream, ModelProtocolError, ModelResponse, TokenUsage, ToolCall, provider_stop
from .permissions import WorkspacePermissions
from .subagent import EXPLORE_PROMPT
from .tool_executor import ToolExecutor
from .tool_registry import ToolContext, ToolRegistry, ToolResult, ToolSpec
from .tool_schemas import CompactContextArgs, ExploreArgs
from .tools import READ_ONLY_TOOLS


@dataclass
class RequestBudget:
    max_tokens: int | None = None
    max_requests: int | None = None
    tokens: int = 0
    requests: int = 0

    def exceeded(self) -> str | None:
        if self.max_tokens is not None and self.tokens >= self.max_tokens:
            return "Evaluation token limit reached."
        if self.max_requests is not None and self.requests >= self.max_requests:
            return "Evaluation model request limit reached."
        return None

    def request(self) -> None:
        if reason := self.exceeded():
            raise RuntimeError(reason)
        self.requests += 1


@dataclass
class Budget:
    max_turns: int | None = None
    max_tokens: int | None = None
    max_cost: float | None = None
    rates: tuple[float, float] | None = None
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    side_input: int = 0
    side_output: int = 0
    additional_input: int = 0
    side_additional_input: int = 0
    shared: RequestBudget | None = None
    max_tools: int | None = None
    tool_calls: int = 0

    def __post_init__(self) -> None:
        if (self.max_turns is not None and self.max_turns < 0
                or any(limit is not None and limit <= 0 for limit in (self.max_tokens, self.max_tools))):
            raise ValueError("Invalid tool batch or token budget.")
        if self.max_cost is not None and (not math.isfinite(self.max_cost) or self.max_cost <= 0 or self.rates is None):
            raise ValueError("A cost limit requires a positive value and configured token prices.")

    @property
    def cost(self) -> float | None:
        if self.rates is None:
            return None
        return ((self.input_tokens + self.side_input + self.additional_input + self.side_additional_input) * self.rates[0]
                + (self.output_tokens + self.side_output) * self.rates[1]) / 1_000_000

    @property
    def total_tokens(self) -> int:
        return (self.input_tokens + self.output_tokens + self.side_input + self.side_output
                + self.additional_input + self.side_additional_input)

    @property
    def remaining_tokens(self) -> int | None:
        limits = []
        if self.max_tokens is not None:
            limits.append(self.max_tokens - self.total_tokens)
        if self.shared is not None and self.shared.max_tokens is not None:
            limits.append(self.shared.max_tokens - self.shared.tokens)
        return min(limits) if limits else None

    def exceeded(self, *, include_turns: bool, include_tokens: bool = True) -> str | None:
        cost = self.cost
        if self.max_cost is not None and cost is not None and cost >= self.max_cost:
            return "Cost limit reached."
        if include_tokens and self.max_tokens is not None and self.total_tokens >= self.max_tokens:
            return "Token limit reached."
        if self.max_tools is not None and self.tool_calls >= self.max_tools:
            return "Tool call limit reached."
        if include_turns and self.max_turns is not None and self.turns >= self.max_turns:
            return "Tool batch limit reached."
        return None

    def add_usage(self, usage: TokenUsage, *, side: bool = False) -> None:
        if self.shared is not None:
            self.shared.tokens += usage.total_input_tokens + usage.output_tokens
        if side:
            self.side_input += usage.input_tokens
            self.side_output += usage.output_tokens
            self.side_additional_input += usage.cache_additional_input_tokens
        else:
            self.input_tokens += usage.input_tokens
            self.output_tokens += usage.output_tokens
            self.additional_input += usage.cache_additional_input_tokens


class Agent:
    def __init__(self, *, adapter: ModelAdapter, permissions: WorkspacePermissions, system: str,
                 registry: ToolRegistry, budget: Budget | None = None, explore: bool = False,
                 enable_folding: bool = True, compact_tool: bool = True, max_fold_limit: int | None = None,
                 fold_memory_mode: str = "single_json", auto_compact_threshold: float = AUTO_COMPACT_THRESHOLD,
                 run_observer: Callable[[dict], None] | None = None, fold_observer: Callable[[dict], None] | None = None,
                 snapshot_observer: Callable[[dict], None] | None = None,
                 on_text: TextCallback | None = None):
        self.adapter = adapter
        self.permissions = permissions
        self.system = system
        self.session_id = uuid4().hex
        self.registry = registry.subset(registry.names())
        self.budget = budget if budget is not None else Budget(rates=load_token_rates())
        self.context = ContextManager(
            adapter.protocol, adapter.model, enabled=enable_folding,
            limit=max_fold_limit, mode=fold_memory_mode, threshold=auto_compact_threshold,
        )
        self.run_observer = run_observer
        self.fold_observer = fold_observer
        self.snapshot_observer = snapshot_observer
        self.request_number = 0
        self.recoveries = 0
        self.on_text = on_text
        self.executor = ToolExecutor(permissions, agent_id=self.session_id, observer=self._observe)
        self._task: asyncio.Task | None = None
        self._aborted = False
        if enable_folding and compact_tool:
            self.registry.register(ToolSpec(
                "compact_context", "Fold the current task context. Call this tool in a batch of its own.",
                CompactContextArgs, self._compact_tool,
            ))
        if explore and not permissions.edit:
            self.registry.register(ToolSpec(
                "agent", "Use a read-only Explore agent to investigate a focused cross-file question.",
                ExploreArgs, self._explore,
            ))

    @property
    def current_turns(self) -> int:
        return self.budget.turns

    def abort(self) -> None:
        if self._task is not None:
            self._aborted = True
            self._task.cancel()

    async def aclose(self) -> None:
        await self.adapter.close()

    def _observe(self, event: dict) -> None:
        if self.run_observer is not None:
            self.run_observer({"agent_session_id": self.session_id, **event})

    @contextmanager
    def _trace_request(self, kind: str, snapshot: dict | None = None):
        if self.budget.shared is not None:
            self.budget.shared.request()
        request_id = uuid4().hex
        self.request_number += 1
        details = {"request_id": request_id, "kind": kind, "tool_batches": self.current_turns,
                   "protocol": self.adapter.protocol, "model": self.adapter.model}
        started = monotonic()
        self._observe({"event": "model_request", **details})
        if self.snapshot_observer and snapshot is not None:
            snapshot.update(details, agent_session_id=self.session_id, request_number=self.request_number)
            self.snapshot_observer(snapshot)
        try:
            yield details
        except asyncio.CancelledError:
            details["status"] = "interrupted"
            details.setdefault("metering", "unavailable")
            raise
        except Exception as exc:
            details.update(status="failed", error=type(exc).__name__)
            if isinstance(exc, InvalidToolStream):
                details["metering"] = "input_only" if exc.usage is not None else "unavailable"
                if exc.usage is not None:
                    self.budget.add_usage(exc.usage)
                    details.update(tokens=exc.usage.as_dict(), total_input_tokens=exc.usage.total_input_tokens,
                                   cached_input_tokens=exc.usage.cached_input_tokens)
            elif "tokens" not in details:
                details["metering"] = "unavailable"
            if isinstance(status := getattr(exc, "status_code", None), int):
                details["http_status"] = status
            raise
        else:
            details["status"] = "complete"
        finally:
            details["elapsed_seconds"] = round(monotonic() - started, 3)
            self._observe({"event": "model_response", **details})
            if self.snapshot_observer and snapshot is not None:
                snapshot.update(details)
                self.snapshot_observer(snapshot)

    def _retry(self, event: dict, trace: dict) -> None:
        if self.budget.shared is not None:
            self.budget.shared.request()
        self._observe({**event, "request_id": trace["request_id"]})
        trace.setdefault("retries", []).append(event)

    def _record_usage(self, response: ModelResponse, trace: dict, *, side: bool = False, snapshot: dict | None = None) -> None:
        self.budget.add_usage(response.usage, side=side)
        trace.update(tokens=response.usage.as_dict(), total_input_tokens=response.usage.total_input_tokens,
                     stop_reason=response.stop_reason)
        if response.usage.cached_input_tokens:
            trace["cached_input_tokens"] = response.usage.cached_input_tokens
        if snapshot is not None:
            snapshot["response"] = response.native_message or {"text": response.text}
            snapshot["tool_calls"] = [{"id": call.id, "name": call.name, "arguments": call.arguments,
                                       "parse_error": call.parse_error,
                                       **({"invalid_input": call.invalid_input} if call.invalid_input else {})}
                                      for call in response.tool_calls]

    def _request_snapshot(self, system: str, messages: list[dict], tools: list[dict], **settings) -> dict | None:
        if self.snapshot_observer is None:
            return None
        return {
            "system": system, "messages": messages, "tools": tools, "settings": settings,
            "budget_state": {
                "tool_batches": self.current_turns, "tool_limit": self.budget.max_turns,
                "tool_calls": self.budget.tool_calls, "input_tokens": self.budget.input_tokens,
                "output_tokens": self.budget.output_tokens, "side_input_tokens": self.budget.side_input,
                "side_output_tokens": self.budget.side_output, "token_limit": self.budget.max_tokens,
            },
            "fold_count": self.context.fold_count, "unresolved_calls": list(self.context.unresolved.values()),
        }

    async def side_query(self, system: str, prompt: str, *, max_tokens: int) -> str:
        if reason := self.budget.exceeded(include_turns=False):
            raise RuntimeError(reason)
        snapshot = self._request_snapshot(system, [{"role": "user", "content": prompt}], [], max_tokens=max_tokens)
        with self._trace_request("side_query", snapshot) as trace:
            response = await self.adapter.side_query(
                system, prompt, max_tokens=max_tokens,
                on_retry=lambda event: self._retry(event, trace),
            )
            self._record_usage(response, trace, side=True, snapshot=snapshot)
        return response.text

    def _on_fold(self, event: dict) -> None:
        if self.fold_observer is not None:
            self.fold_observer({"agent_session_id": self.session_id, **event})
        self._observe({"event": "context_fold", "trigger": event["trigger"],
                       "input_tokens": event["pre_fold_input_tokens"], "fallback": event["fallback"]})

    async def compact(self, *, trigger: str = "manual") -> bool:
        return await self.context.fold(self.side_query, self._on_fold, trigger=trigger)

    async def _compact_tool(self, arguments: CompactContextArgs, context: ToolContext) -> ToolResult:
        if self.context.limit is not None and self.context.fold_count >= self.context.limit:
            return ToolResult(f"Context folding limit reached ({self.context.limit}).", ok=False)
        if not await self.context.fold(self.side_query, self._on_fold, trigger="tool", pending=True):
            return ToolResult("Context was not compacted. Check the conversation length and fold storage.", ok=False)
        suffix = f"\nReason: {arguments.reason}" if arguments.reason else ""
        return ToolResult("Context compacted. Continue using the folded task state." + suffix)

    async def _explore(self, arguments: ExploreArgs, context: ToolContext) -> ToolResult:
        if reason := self.budget.exceeded(include_turns=True):
            return ToolResult(f"Explore skipped: {reason}", ok=False)
        child = Agent(
            adapter=self.adapter, system=EXPLORE_PROMPT,
            permissions=WorkspacePermissions(self.permissions.workspace, archives=self.permissions.archives),
            registry=self.registry.subset(READ_ONLY_TOOLS), budget=self.budget, compact_tool=False,
            enable_folding=self.context.enabled, max_fold_limit=self.context.limit,
            fold_memory_mode=self.context.mode, auto_compact_threshold=self.context.threshold,
            run_observer=self.run_observer, fold_observer=self.fold_observer,
            snapshot_observer=self.snapshot_observer,
        )
        self._observe({"event": "explore_started", "child_agent_session_id": child.session_id})
        ok = False
        try:
            result = await child.run_once(arguments.description + "\n\n" + arguments.prompt)
            ok = bool(result["text"]) and result["stop_reason"] != "interrupted"
            return ToolResult(result["text"] or "(Explore produced no output)", ok=ok)
        except Exception as exc:
            if provider_stop(exc):
                raise
            return ToolResult(f"Explore failed: {type(exc).__name__}.", ok=False)
        finally:
            self._observe({"event": "explore_finished", "child_agent_session_id": child.session_id, "ok": ok})

    async def run_once(self, prompt: str, *, stop_at_tool_limit: bool = False,
                       required_tool: str | None = None,
                       completion_check: Callable[[], bool] | None = None,
                       before_request: Callable[[], str | None] | None = None,
                       settle_tool: str | None = None) -> dict:
        if self._task is not None:
            raise RuntimeError("This agent is already running.")
        if required_tool and self.registry.get(required_tool) is None:
            raise ValueError(f"The required tool is unavailable: {required_tool}")
        self._task = asyncio.current_task()
        self._aborted = False
        text: list[str] = []
        initial_input, initial_output = self.budget.input_tokens, self.budget.output_tokens

        def emit(delta: str) -> None:
            text.append(delta)
            if self.on_text is not None:
                self.on_text(delta)

        try:
            self.context.add_prompt(safe_text(prompt))
            stop = await self._run_loop(emit, stop_at_tool_limit=stop_at_tool_limit, required_tool=required_tool,
                                        completion_check=completion_check, before_request=before_request,
                                        settle_tool=settle_tool)
        except asyncio.CancelledError:
            if not self._aborted:
                raise
            stop = "interrupted"
        finally:
            self._task = None
        return {"text": "".join(text), "stop_reason": stop, "tokens": {
            "input": self.budget.input_tokens - initial_input, "output": self.budget.output_tokens - initial_output,
        }}

    async def _run_loop(self, emit: TextCallback, *, stop_at_tool_limit: bool,
                        required_tool: str | None = None,
                        completion_check: Callable[[], bool] | None = None,
                        before_request: Callable[[], str | None] | None = None,
                        settle_tool: str | None = None) -> str:
        while True:
            if self.budget.exceeded(include_turns=False):
                return "budget_exceeded"
            if before_request is not None and (reason := before_request()):
                return reason
            await self.context.prepare(self.side_query, self._on_fold)
            if self.budget.exceeded(include_turns=False):
                return "budget_exceeded"
            if self.budget.shared is not None and self.budget.shared.exceeded():
                return "budget_exceeded"
            tools = self.registry.schemas()
            settings = getattr(self.adapter, "generation_settings", None)
            snapshot = self._request_snapshot(self.system, self.context.messages, tools, required_tool=required_tool,
                                              **(settings(required_tool) if settings else {}))
            try:
                with self._trace_request("agent_loop", snapshot) as trace:
                    response = await self.adapter.generate(
                        self.system, self.context.messages, tools, on_text=emit,
                        on_retry=lambda event: self._retry(event, trace),
                        **({"required_tool": required_tool} if required_tool else {}),
                    )
                    self._record_usage(response, trace, snapshot=snapshot)
                    self.context.record_request(response.usage)
                    self._validate_calls(response.tool_calls)
            except InvalidToolStream:
                if not self._recover_output("invalid_tool_stream"):
                    return "invalid_tool_stream"
                continue
            if response.ended_early:
                if response.stop_reason in {"length", "max_tokens"} and self._recover_output(response.stop_reason):
                    continue
                if response.text:
                    self.context.messages.append({"role": "assistant", "content": response.text})
                return response.stop_reason
            self.context.messages.append(response.native_message)
            if not response.tool_calls:
                return response.stop_reason
            if reason := await self._execute_tool_batch(response.tool_calls, trace["request_id"], settle_tool=settle_tool):
                return reason
            if completion_check is not None and completion_check():
                return "task_complete"
            if stop_at_tool_limit and self.budget.exceeded(include_turns=True):
                return "budget_exceeded"

    def _recover_output(self, reason: str) -> bool:
        if (self.recoveries >= 2 or self.budget.exceeded(include_turns=True)
                or self.budget.shared is not None and self.budget.shared.exceeded()):
            return False
        self.recoveries += 1
        self._observe({"event": "model_output_recovery", "reason": reason, "attempt": self.recoveries})
        self.context.messages.append({"role": "user", "content": (
            "The preceding response was unusable. Continue from the existing tool results. "
            "Use one concise action and return complete JSON for any tool call."
        )})
        return True

    @staticmethod
    def _validate_calls(calls: tuple[ToolCall, ...]) -> None:
        if (any(not isinstance(call.id, str) or not call.id or not isinstance(call.name, str) or not call.name
                for call in calls) or len({call.id for call in calls}) != len(calls)):
            raise ModelProtocolError("The model returned missing or repeated tool call IDs, or an empty name.")

    async def _execute_tool_batch(self, calls: tuple[ToolCall, ...], request_id: str, *,
                                  settle_tool: str | None = None) -> str | None:
        results: list[tuple[ToolCall, str, bool]] = []
        terminal = False
        remaining = self.budget.remaining_tokens if settle_tool else None
        settling = (settle_tool is not None and remaining is not None and remaining <= 0
                    and len(calls) == 1 and calls[0].name == settle_tool and not calls[0].parse_error
                    and self.registry.get(settle_tool) is not None
                    and self.budget.exceeded(include_turns=True, include_tokens=False) is None)
        if settling:
            self._observe({"event": "settle_paid_tool_call", "request_id": request_id, "tool": settle_tool})
        denied_batch = self.budget.exceeded(include_turns=True)
        if settling:
            denied_batch = None
        if not denied_batch:
            self.budget.turns += 1
        try:
            for call in calls:
                reason = denied_batch or self.budget.exceeded(include_turns=False, include_tokens=not settling)
                if reason:
                    result = ToolResult(f"Tool execution skipped: {reason}", ok=False)
                elif terminal:
                    result = ToolResult("Tool skipped after a terminal result.", ok=False)
                elif call.name == settle_tool and len(calls) != 1:
                    result = ToolResult(f"Request {settle_tool} separately after receiving tool results.", ok=False)
                elif call.name == "compact_context" and len(calls) != 1:
                    result = ToolResult("Request compact_context separately after receiving this batch's results.", ok=False)
                else:
                    self.budget.tool_calls += 1
                    result = await self.executor.execute(call, self.registry)
                results.append((call, result.text, result.ok))
                self.context.record_result(call, result.ok)
                terminal |= result.ok and result.terminal
                self._observe({"event": "tool_result", "request_id": request_id, "call_id": call.id,
                               "tool": call.name, "ok": result.ok, "terminal": result.terminal,
                               **({"error_detail": result.text[:1500]} if call.name == "submit_review" and not result.ok else {})})
        finally:
            for call in calls[len(results):]:
                results.append((call, "Tool execution skipped because the request was interrupted.", False))
                self.context.record_result(call, False)
                self._observe({"event": "tool_result", "request_id": request_id, "call_id": call.id,
                               "tool": call.name, "ok": False, "terminal": False, "interrupted": True})
            self.adapter.append_results(self.context.messages, results)
        if terminal:
            return "terminal"
        return "budget_exceeded" if denied_batch else None
