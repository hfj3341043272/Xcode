from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from time import monotonic
from typing import Any, AsyncIterator, Awaitable, Callable, ClassVar
from uuid import uuid4

from agents.agent import Agent, Budget, RequestBudget
from agents.config import clean_env, load_env_file, load_token_rates, resolve_api_config
from agents.model_adapter import SideQuery, is_transport_failure, make_adapter
from agents.model_response import InvalidToolStream
from agents.permissions import WorkspacePermissions
from agents.skill_evolution import redact_skill_text
from agents.storage import atomic_write_text
from agents.tool_registry import ToolRegistry


def write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _redact_snapshot(value: Any, key: str) -> Any:
    if isinstance(value, dict):
        return {_redact_snapshot(name, key): (
            "[redacted]" if name.casefold() in {"authorization", "api_key", "apikey", "password", "access_token"}
            else _redact_snapshot(item, key)
        ) for name, item in value.items()
                if name != "signature"}
    if isinstance(value, list):
        return [_redact_snapshot(item, key) for item in value]
    if isinstance(value, str):
        if key:
            value = value.replace(key, "[redacted]")
        value = re.sub(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]{8,}=*", "Bearer [redacted]", value)
        return redact_skill_text(value).encode("utf-8", errors="replace").decode("utf-8")
    return value


_LEGACY_TRANSPORT_REASONS = {"ConnectError", "ReadError", "WriteError", "CloseError", "RemoteProtocolError",
                             "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout"}


def model_failure(exc: Exception) -> str:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return f"model_http_{status}"
    if is_transport_failure(exc):
        return "model_connection_error"
    return type(exc).__name__


def provider_error(reason: str | None) -> bool:
    return bool(reason and (reason.startswith("model_http_") or reason == "model_connection_error"
                            or reason in _LEGACY_TRANSPORT_REASONS))


class Run:
    def __init__(self, output: Path, mode: str, **details: Any):
        self.run_id = uuid4().hex
        self.path = output.resolve() / self.run_id
        self.path.mkdir(parents=True)
        self.started_at = monotonic()
        self.details = {"run_id": self.run_id, "mode": mode, "status": "running", **details}
        self.write("task.json", self.details)
        self.event({"event": "started", "mode": mode})

    def write(self, name: str, value: Any) -> None:
        write_json(self.path / name, value)

    def event(self, data: dict) -> None:
        event = {"time": datetime.now(timezone.utc).isoformat(), "run_id": self.run_id, **data}
        with (self.path / "trace.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(event, ensure_ascii=False) + "\n")

    def finish(self, status: str, **details: Any) -> None:
        self.details.update(status=status, elapsed_seconds=round(monotonic() - self.started_at, 3), **details)
        self.write("task.json", self.details)
        self.event({"event": "finished", "status": status})


@dataclass(frozen=True)
class Model:
    RUNTIME_VERSION: ClassVar[int] = 5

    name: str
    protocol: str
    base: str | None
    key: str = field(repr=False)
    max_turns: int = 18
    timeout: int = 180
    max_tokens: int | None = None
    max_cost: float | None = None
    fold_memory_mode: str = "single_json"
    thinking: bool = False
    on_text: Callable[[str], None] | None = field(default=None, repr=False, compare=False)
    max_tools: int | None = None
    request_budget: RequestBudget | None = field(default=None, repr=False, compare=False)
    record_snapshots: bool = False

    @classmethod
    def configured(
        cls, *, name: str | None, protocol: str | None, max_turns: int, timeout: int, **options,
    ) -> Model:
        load_env_file()
        base, key, use_openai = resolve_api_config(None, protocol)
        name = clean_env(name) or clean_env(os.environ.get("MODEL")) or clean_env(os.environ.get("MINI_CLAUDE_MODEL"))
        if not name or not key:
            raise ValueError("Set MODEL and the API key in the BearCode .env before running a model task.")
        model = cls(name, "openai" if use_openai else "anthropic", base, key, max_turns, timeout, **options)
        model._budget(max_turns)
        return model

    def describe(self) -> dict:
        return {
            "runtime_version": self.RUNTIME_VERSION, "model": self.name, "protocol": self.protocol, "max_tool_batches": self.max_turns,
            "max_tool_calls": self.max_tools,
            "timeout_seconds": self.timeout, "max_tokens": self.max_tokens, "max_cost": self.max_cost,
            "fold_memory_mode": self.fold_memory_mode, "thinking": self.thinking,
            "record_snapshots": self.record_snapshots,
            "token_rates": list(rates) if (rates := load_token_rates()) else None,
            "endpoint_sha256": hashlib.sha256(self.base.encode("utf-8")).hexdigest() if self.base else None,
        }

    def _budget(self, turns: int) -> Budget:
        return Budget(turns, max_tokens=self.max_tokens, max_cost=self.max_cost, rates=load_token_rates(),
                      shared=self.request_budget, max_tools=self.max_tools)

    def _agent(self, workspace: Path, run: Run, *, edit: bool = False, protected: set[str] | None = None,
               turns: int | None = None, observer: Callable[[dict], None] | None = None, **options) -> Agent:
        budget = self._budget(self.max_turns if turns is None else turns)
        def save_snapshot(snapshot: dict) -> None:
            directory = run.path / "snapshots"
            path = directory / f"{snapshot['request_id']}.json"
            snapshot.setdefault("time", datetime.now(timezone.utc).isoformat())
            data = {
                "run_id": run.run_id, "skill_sha256": run.details.get("skill_sha256"),
                "skill_rule_ids": run.details.get("skill_rule_ids", []), **snapshot,
            }
            try:
                directory.mkdir(exist_ok=True, mode=0o700)
                write_json(path, _redact_snapshot(data, self.key))
            except OSError as exc:
                run.event({"event": "snapshot_write_failed", "request_id": snapshot["request_id"],
                           "reason": type(exc).__name__})
        return Agent(
            adapter=make_adapter(self.protocol, self.name, self.key, self.base, thinking=self.thinking),
            permissions=WorkspacePermissions(workspace, edit=edit, archives=run.path / "tool-results",
                                             protected=protected),
            budget=budget, fold_memory_mode=self.fold_memory_mode, run_observer=observer or run.event,
            on_text=self.on_text,
            snapshot_observer=save_snapshot if self.record_snapshots else None,
            **options,
        )

    @asynccontextmanager
    async def skill_query(self, workspace: Path, run: Run) -> AsyncIterator[SideQuery]:
        agent = self._agent(workspace, run, system="Review feedback", registry=ToolRegistry(), enable_folding=False)
        try:
            async def query(system: str, message: str) -> str:
                run.event({"event": "skill_model_request"})
                try:
                    return await agent.side_query(system, message, max_tokens=2200)
                except Exception as exc:
                    reason = model_failure(exc)
                    run.event({"event": "skill_model_error", "reason": reason})
                    raise

            yield query
        finally:
            run.event({"event": "skill_model_finished", "tokens": {
                "input": agent.budget.side_input, "output": agent.budget.side_output,
            }})
            await agent.aclose()

    async def run(
        self, *, workspace: Path, run: Run, instructions: str, prompt: str, registry: ToolRegistry, edit: bool,
        protected: set[str] | None = None, explore: bool = False, compact_tool: bool = True,
        review_submitted: Callable[[], bool] | None = None,
        review_evidence: Callable[[], dict] | None = None,
        review_observer: Callable[[dict], None] | None = None,
        review_verifier: Callable[[SideQuery], Awaitable[None]] | None = None,
        fix_verified: Callable[[], bool] | None = None,
    ) -> dict:
        is_complete = review_submitted or fix_verified
        reserved_turns = min(self.max_turns - 1, 2 if review_submitted else 3) if is_complete else 0

        def observe_fold(fold: dict) -> None:
            run.write(f"folded-{fold['agent_session_id']}.json", fold["memory"])

        def observe(event: dict) -> None:
            run.event(event)
            if review_observer:
                review_observer(event)

        agent = self._agent(
            workspace, run, turns=self.max_turns - reserved_turns, edit=edit, protected=protected,
            explore=explore, compact_tool=compact_tool, max_fold_limit=2, fold_observer=observe_fold,
            system=instructions, registry=registry, observer=observe,
        )

        async def run_batch(message: str, *, required_tool: str | None = None) -> dict:
            try:
                return await agent.run_once(message, stop_at_tool_limit=is_complete is not None,
                                            required_tool=required_tool)
            except InvalidToolStream:
                if review_submitted is None:
                    raise
                run.event({"event": "review_tool_stream_error"})
                return {"text": "", "stop_reason": "invalid_tool_stream"}

        async def execute() -> dict:
            if (review_submitted is not None and self.max_turns == 1 and review_evidence is not None
                    and not review_evidence()["unread_count"]):
                agent.registry = agent.registry.subset(("submit_review",))
                run.event({"event": "review_finalization", "complete_diff_in_prompt": True})
                return await run_batch(prompt + "\nSubmit the review from the supplied diff in this batch.",
                                       required_tool="submit_review")
            if is_complete is None or reserved_turns == 0:
                return await run_batch(prompt)
            deadline = monotonic() + self.timeout
            analysis_timeout = self.timeout - min(40, self.timeout * 0.25)
            try:
                result = await asyncio.wait_for(run_batch(prompt), analysis_timeout)
            except asyncio.TimeoutError:
                run.event({"event": "analysis_timeout"})
                result = {"text": "", "stop_reason": "analysis_timeout"}
            if (review_submitted and not review_submitted() and review_evidence
                    and result["stop_reason"] in {"end_turn", "stop", "analysis_timeout", "invalid_tool_stream"}
                    and agent.current_turns < self.max_turns - reserved_turns
                    and (pending := review_evidence()) and (pending["unread_count"] or pending["rejected_findings"])
                    and monotonic() < deadline - min(20, self.timeout * 0.25)):
                run.event({"event": "review_analysis_resumed", "pending": pending})
                try:
                    continuation = await asyncio.wait_for(run_batch(
                        "Continue from the existing evidence and address the remaining gaps:\n" + json.dumps(pending)
                    ), max(0, deadline - monotonic() - min(20, self.timeout * 0.25)))
                except asyncio.TimeoutError:
                    run.event({"event": "analysis_timeout"})
                else:
                    result["text"] += "\n" + continuation["text"]
                    result["stop_reason"] = continuation["stop_reason"]
            if is_complete() or result["stop_reason"] == "interrupted" or agent.current_turns >= self.max_turns:
                return result
            if review_submitted is not None:
                run.event({"event": "review_finalization"})
                final_limit = min(self.max_turns, agent.current_turns + reserved_turns)
                evidence_tools = agent.registry.subset(("review_diff", "read_file", "grep_search", "compare_behavior",
                                                        "submit_review"))
                submit_only = agent.registry.subset(("submit_review",))
                attempts = final_limit - agent.current_turns
                for attempt in range(attempts):
                    pending = review_evidence() if review_evidence is not None else None
                    if attempt:
                        run.event({"event": "review_submission_retry", "previous_stop": result["stop_reason"]})
                    agent.budget.max_turns = agent.current_turns + 1
                    last = attempt == attempts - 1
                    if last:
                        agent.registry = submit_only
                        closing = (
                            "Finish the review in this last batch. Call submit_review now. Correct prior errors using "
                            "the returned source and omit optional citations you cannot support. For each supported defect, "
                            "give the changed line and set behavior to {trigger, old_behavior, new_behavior} or cite a "
                            "supporting behavior_check. Submit an empty findings array if no claim is supported."
                        )
                    else:
                        agent.registry = evidence_tools
                        run.event({"event": "review_evidence_recheck", "pending": pending})
                        closing = (
                            "Call submit_review now if the evidence supports your findings. If a specific question remains, "
                            "use this batch for targeted reads, including any exact source requested by the submission validator. "
                            "The last batch is reserved for the report."
                        )
                    if pending:
                        closing += "\nHost coverage and validation state:\n" + json.dumps(pending, ensure_ascii=False)
                    if last:
                        final = await run_batch(closing, required_tool="submit_review")
                    else:
                        recheck_timeout = min(12, max(0, deadline - monotonic()) / 2)
                        try:
                            final = await asyncio.wait_for(run_batch(closing), recheck_timeout)
                        except asyncio.TimeoutError:
                            run.event({"event": "review_evidence_recheck_timeout"})
                            continue
                    result["text"] += "\n" + final["text"]
                    result["stop_reason"] = final["stop_reason"]
                    if (review_submitted() or final["stop_reason"] in {"terminal", "interrupted"}
                            or agent.budget.exceeded(include_turns=False)):
                        break
                return result
            agent.budget.max_turns = self.max_turns
            run.event({"event": "fix_finalization"})
            closing = ("Use the remaining tool batches for the repair. Work from the failing test evidence and the code already inspected. "
                       "Make the smallest edit that fixes the cause across affected inputs. Run verify_fix_tests on the candidate.")
            final = await run_batch(closing)
            result["text"] += "\n" + final["text"]
            result["stop_reason"] = final["stop_reason"]
            return result

        try:
            deadline = monotonic() + self.timeout
            result = await asyncio.wait_for(execute(), self.timeout)
            if review_verifier is not None and review_submitted is not None and review_submitted():
                async def query(system: str, prompt: str, *, max_tokens: int) -> str:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise TimeoutError("The review deadline was reached.")
                    run.event({"event": "finding_verification_request"})
                    return await asyncio.wait_for(agent.side_query(system, prompt, max_tokens=max_tokens), remaining)

                await review_verifier(query)
        except Exception as exc:
            run.event({"event": "model_error", "reason": model_failure(exc)})
            raise
        finally:
            await agent.aclose()
        result["tokens"] = {"input": agent.budget.input_tokens, "output": agent.budget.output_tokens}
        result["usage"] = {"tool_batches": agent.current_turns,
                           "input_tokens": agent.budget.input_tokens + agent.budget.additional_input,
                           "output_tokens": agent.budget.output_tokens,
                           "side_input_tokens": agent.budget.side_input + agent.budget.side_additional_input,
                           "side_output_tokens": agent.budget.side_output}
        atomic_write_text(run.path / "assistant.txt", result["text"])
        run.event({"event": "model_finished", "tokens": result["tokens"], "tool_batches": agent.current_turns,
                   "side_tokens": {"input": agent.budget.side_input, "output": agent.budget.side_output},
                   "total_input_tokens": agent.budget.input_tokens + agent.budget.additional_input,
                   "total_side_input_tokens": agent.budget.side_input + agent.budget.side_additional_input,
                   "estimated_cost": agent.budget.cost, "stop_reason": result["stop_reason"]})
        return result
