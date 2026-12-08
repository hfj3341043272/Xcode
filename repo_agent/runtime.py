from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import monotonic
from typing import Any, AsyncIterator, Callable
from uuid import uuid4

from agents.agent import Agent, _is_transport_failure
from agents.main import _clean_env, _load_env_file, _resolve_api_config
from agents.online_skill_evolution import SideQuery
from agents.storage import atomic_write_text
from agents.tools import tool_definitions

from .workspace import protected_path


def write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


_LEGACY_TRANSPORT_REASONS = {"ConnectError", "ReadError", "WriteError", "CloseError", "RemoteProtocolError",
                             "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout"}


def model_failure(exc: Exception) -> str:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return f"model_http_{status}"
    if _is_transport_failure(exc) or type(exc).__name__ in {"APIConnectionError", "APITimeoutError"}:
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
    name: str
    protocol: str
    base: str | None
    key: str = field(repr=False)
    max_turns: int = 18
    timeout: int = 180

    @classmethod
    def configured(
        cls, *, name: str | None, protocol: str | None, max_turns: int, timeout: int,
    ) -> Model:
        _load_env_file()
        base, key, use_openai = _resolve_api_config(None, protocol)
        name = _clean_env(name) or _clean_env(os.environ.get("MODEL")) or _clean_env(os.environ.get("MINI_CLAUDE_MODEL"))
        if not name or not key:
            raise ValueError("Set MODEL and the API key in the BearCode .env before running a model task.")
        return cls(name, "openai" if use_openai else "anthropic", base, key, max_turns, timeout)

    def describe(self) -> dict:
        return {"model": self.name, "protocol": self.protocol, "max_tool_batches": self.max_turns, "timeout_seconds": self.timeout}

    def _agent(self, workspace: Path, run: Run, **options) -> Agent:
        return Agent(
            model=self.name, api_protocol=self.protocol, api_key=self.key,
            api_base=self.base if self.protocol == "openai" else None,
            anthropic_base_url=self.base if self.protocol == "anthropic" else None,
            workspace=workspace, run_artifacts_dir=run.path,
            persist_sessions=False, enable_mcp=False, enable_memory_prefetch=False, quiet=True,
            enable_skill_context=False, enable_online_evolution=False, run_observer=run.event,
            **options,
        )

    @asynccontextmanager
    async def skill_query(self, workspace: Path, run: Run) -> AsyncIterator[SideQuery]:
        agent = self._agent(workspace, run, custom_system_prompt="Review feedback", custom_tools=[], is_sub_agent=True)
        try:
            side_query = agent._build_side_query(max_tokens=2200)
            if side_query is None:
                raise ValueError("Skill evolution requires a configured model client.")

            async def query(system: str, message: str) -> str:
                run.event({"event": "skill_model_request"})
                try:
                    return await side_query(system, message)
                except Exception as exc:
                    reason = model_failure(exc)
                    run.event({"event": "skill_model_error", "reason": reason})
                    raise RuntimeError(reason) from exc

            yield query
        finally:
            run.event({"event": "skill_model_finished", "tokens": {
                "input": agent.side_input_tokens, "output": agent.side_output_tokens,
            }})
            await agent.aclose()

    async def run(
        self, *, workspace: Path, run: Run, instructions: str, prompt: str, tools: list,
        handlers: dict, path_guard, edit: bool, review_submitted: Callable[[], bool] | None = None,
        fix_verified: Callable[[], bool] | None = None,
    ) -> dict:
        is_complete = review_submitted or fix_verified
        reserved_turns = min(self.max_turns - 1, 2 if review_submitted else 3) if is_complete else 0

        def observe_fold(fold: dict) -> None:
            run.event({"event": "context_fold", "trigger": fold["trigger"],
                       "agent_session_id": fold["agent_session_id"], "input_tokens": fold["pre_fold_input_tokens"]})
            run.write(f"folded-{fold['agent_session_id']}.json", fold["memory"])

        agent = self._agent(
            workspace, run, max_turns=self.max_turns - reserved_turns,
            permission_mode="acceptEdits" if edit else "dontAsk",
            is_sub_agent=not any(tool["name"] == "agent" for tool in tools),
            enable_folding=True, max_fold_limit=2, fold_observer=observe_fold,
            custom_system_prompt=instructions, custom_tools=tools, tool_handlers=handlers,
            tool_path_guard=path_guard,
        )

        async def execute() -> dict:
            if is_complete is None or reserved_turns == 0:
                return await agent.run_once(prompt)
            analysis_timeout = self.timeout - min(40, self.timeout * 0.25)
            try:
                result = await asyncio.wait_for(agent.run_once(prompt), analysis_timeout)
            except asyncio.TimeoutError:
                run.event({"event": "analysis_timeout"})
                result = {"text": "", "tokens": {"input": agent.total_input_tokens, "output": agent.total_output_tokens},
                          "stop_reason": "analysis_timeout"}
            if is_complete() or agent.current_turns >= self.max_turns:
                return result
            agent.max_turns = min(self.max_turns, agent.current_turns + reserved_turns)
            if review_submitted is not None:
                agent.tools = [tool for tool in tools if tool["name"] == "submit_review"]
                run.event({"event": "review_finalization"})
                closing = ("Submit the review with submit_review now. Copy exact diff line numbers and sides. "
                           "Correct or omit findings with invalid locations. Submit an empty list if no finding has enough evidence.")
            else:
                run.event({"event": "fix_finalization"})
                closing = ("Use the remaining tool batches for the repair. Work from the failing test evidence and the code already inspected. "
                           "Make the smallest edit that fixes the cause across affected inputs. Run verify_fix_tests on the candidate.")
            final = await agent.run_once(closing)
            result["text"] += "\n" + final["text"]
            for name, count in final["tokens"].items():
                result["tokens"][name] += count
            return result

        try:
            result = await asyncio.wait_for(execute(), self.timeout)
        except Exception as exc:
            run.event({"event": "model_error", "reason": model_failure(exc)})
            raise
        finally:
            await agent.aclose()
        atomic_write_text(run.path / "assistant.txt", result["text"])
        run.event({"event": "model_finished", "tokens": result["tokens"], "tool_batches": agent.current_turns})
        return result


def file_tools(*, edit: bool = False, explore: bool = False) -> list:
    names = {"read_file", "list_files", "grep_search", "compact_context"}
    if edit:
        names |= {"edit_file", "write_file"}
    selected = [tool for tool in tool_definitions if tool["name"] in names]
    if explore:
        selected.append({
            "name": "agent", "description": "Use the existing read-only Explore sub-agent for cross-file investigation.",
            "input_schema": {"type": "object", "additionalProperties": False,
                "properties": {"type": {"type": "string", "enum": ["explore"]},
                               "description": {"type": "string"}, "prompt": {"type": "string"}},
                "required": ["type", "description", "prompt"]},
        })
    return selected


def path_guard(workspace: Path, protected: set[str] | None = None, *, tool_results: Path | None = None):
    fixed_paths = {path.casefold() for path in protected or set()}

    def guard(tool: str, path: Path) -> str | None:
        if not path.is_relative_to(workspace):
            if tool == "read_file" and tool_results is not None and path.is_relative_to(tool_results):
                return None
            return "The path must be inside the repository snapshot."
        relative = path.relative_to(workspace).as_posix()
        if protected_path(relative):
            return "The repository path is protected."
        if tool in {"edit_file", "write_file"} and (relative.casefold() in fixed_paths or path.name.casefold() == "conftest.py"):
            return "The verification file is read-only."
        return None

    return guard
