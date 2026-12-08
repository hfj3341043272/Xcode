from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from time import monotonic
from typing import Any, AsyncIterator, Callable, ClassVar
from uuid import uuid4

from agents.agent import Agent, Budget
from agents.config import clean_env, load_env_file, load_token_rates, resolve_api_config
from agents.model_adapter import SideQuery, is_transport_failure, make_adapter
from agents.permissions import WorkspacePermissions
from agents.storage import atomic_write_text
from agents.tool_registry import ToolRegistry


def write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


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
    RUNTIME_VERSION: ClassVar[int] = 3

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
            "timeout_seconds": self.timeout, "max_tokens": self.max_tokens, "max_cost": self.max_cost,
            "fold_memory_mode": self.fold_memory_mode, "thinking": self.thinking,
            "token_rates": list(rates) if (rates := load_token_rates()) else None,
            "endpoint_sha256": hashlib.sha256(self.base.encode("utf-8")).hexdigest() if self.base else None,
        }

    def _budget(self, turns: int) -> Budget:
        return Budget(turns, max_tokens=self.max_tokens, max_cost=self.max_cost, rates=load_token_rates())

    def _agent(self, workspace: Path, run: Run, *, edit: bool = False, protected: set[str] | None = None,
               turns: int | None = None, **options) -> Agent:
        budget = self._budget(self.max_turns if turns is None else turns)
        return Agent(
            adapter=make_adapter(self.protocol, self.name, self.key, self.base, thinking=self.thinking),
            permissions=WorkspacePermissions(workspace, edit=edit, archives=run.path / "tool-results",
                                             protected=protected),
            budget=budget, fold_memory_mode=self.fold_memory_mode, run_observer=run.event,
            on_text=self.on_text,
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
        fix_verified: Callable[[], bool] | None = None,
    ) -> dict:
        is_complete = review_submitted or fix_verified
        reserved_turns = min(self.max_turns - 1, 2 if review_submitted else 3) if is_complete else 0

        def observe_fold(fold: dict) -> None:
            run.write(f"folded-{fold['agent_session_id']}.json", fold["memory"])

        agent = self._agent(
            workspace, run, turns=self.max_turns - reserved_turns, edit=edit, protected=protected,
            explore=explore, compact_tool=compact_tool, max_fold_limit=2, fold_observer=observe_fold,
            system=instructions, registry=registry,
        )

        async def execute() -> dict:
            if is_complete is None or reserved_turns == 0:
                return await agent.run_once(prompt, stop_at_tool_limit=is_complete is not None)
            analysis_timeout = self.timeout - min(40, self.timeout * 0.25)
            try:
                result = await asyncio.wait_for(agent.run_once(prompt, stop_at_tool_limit=True), analysis_timeout)
            except asyncio.TimeoutError:
                run.event({"event": "analysis_timeout"})
                result = {"text": "", "stop_reason": "analysis_timeout"}
            if is_complete() or agent.current_turns >= self.max_turns:
                return result
            if review_submitted is not None:
                run.event({"event": "review_finalization"})
                final_limit = min(self.max_turns, agent.current_turns + reserved_turns)
                submit_only = agent.registry.subset(("submit_review",))
                if final_limit - agent.current_turns > 1:
                    agent.budget.max_turns = final_limit - 1
                    agent.registry = agent.registry.subset(("review_diff", "read_file", "grep_search", "submit_review"))
                    run.event({"event": "review_evidence_recheck"})
                    try:
                        checked = await asyncio.wait_for(agent.run_once(
                            "Use this round for one focused evidence batch if there are unread diffs or a likely finding needs checking. "
                            "Read the relevant diff pages, old or new source, or a specific caller. "
                            "If the evidence is already sufficient, submit directly. The last tool batch is held for submission.",
                            stop_at_tool_limit=True,
                        ), min(12, (self.timeout - analysis_timeout) / 2))
                    except asyncio.TimeoutError:
                        run.event({"event": "review_evidence_recheck_timeout"})
                    else:
                        result["text"] += "\n" + checked["text"]
                        result["stop_reason"] = checked["stop_reason"]
                        if review_submitted():
                            return result
                agent.budget.max_turns = final_limit
                agent.registry = submit_only
                closing = ("Submit the supported findings with submit_review. Give the triggering input or caller and the old "
                           "and new outcomes. Anchor each finding to the changed root cause. Use changed tests as evidence "
                           "when they reveal the same outcome. Submit an empty list if the evidence supports no regression.")
            else:
                agent.budget.max_turns = self.max_turns
                run.event({"event": "fix_finalization"})
                closing = ("Use the remaining tool batches for the repair. Work from the failing test evidence and the code already inspected. "
                           "Make the smallest edit that fixes the cause across affected inputs. Run verify_fix_tests on the candidate.")
            final = await agent.run_once(closing, stop_at_tool_limit=True)
            result["text"] += "\n" + final["text"]
            result["stop_reason"] = final["stop_reason"]
            return result

        try:
            result = await asyncio.wait_for(execute(), self.timeout)
        except Exception as exc:
            run.event({"event": "model_error", "reason": model_failure(exc)})
            raise
        finally:
            await agent.aclose()
        result["tokens"] = {"input": agent.budget.input_tokens, "output": agent.budget.output_tokens}
        atomic_write_text(run.path / "assistant.txt", result["text"])
        run.event({"event": "model_finished", "tokens": result["tokens"], "tool_batches": agent.current_turns,
                   "side_tokens": {"input": agent.budget.side_input, "output": agent.budget.side_output},
                   "total_input_tokens": agent.budget.input_tokens + agent.budget.additional_input,
                   "total_side_input_tokens": agent.budget.side_input + agent.budget.side_additional_input,
                   "estimated_cost": agent.budget.cost, "stop_reason": result["stop_reason"]})
        return result
