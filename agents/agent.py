#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import hashlib
from contextlib import contextmanager
import json
import logging
import math
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Awaitable, Any
from urllib.parse import urlparse

import anthropic
import httpx2
import openai

from agents.mcp_client import McpManager
from agents.memory import (
    MAX_SESSION_MEMORY_BYTES, format_memories_for_injection, get_project_id, is_project_memory_file,
    start_memory_prefetch,
)
from agents.prompt import build_system_prompt
from agents.session_memory import (
    FOLD_COMPONENT_SYSTEMS,
    FOLD_SESSION_MEMORY_SYSTEM,
    build_anthropic_transcript,
    build_folding_user_prompt,
    build_openai_transcript,
    fallback_folded_memory,
    format_folded_memory,
    has_fold_content,
    parse_folded_memory,
    parse_fold_component,
)
from agents.session import get_session_store, save_folded_session_memory, save_session, session_matches
from agents.session_tree import SessionTreeError
from agents.storage import atomic_write_text
from agents.subagent import get_sub_agent_config
from agents.tools import (
    FILE_WRITE_TOOLS, PATH_TOOLS, ToolDef, ToolResult, check_permission, execute_tool_result, get_active_tool_definitions,
    tool_definitions, validate_tool_input,
)
from agents.ui import print_info, print_divider, print_assistant_text, print_sub_agent_start, print_sub_agent_end, \
    start_spinner, stop_spinner, print_cost, print_tool_call, print_tool_result, print_confirmation, print_retry, \
    print_error


# 指数退避重试


def _is_transport_failure(error: Exception) -> bool:
    return isinstance(error, (
        httpx2.NetworkError, httpx2.TimeoutException, httpx2.RemoteProtocolError,
        anthropic.APIConnectionError, openai.APIConnectionError,
    ))


def _is_retryable(error: Exception) -> bool:
    status = getattr(error, "status_code", None) or getattr(error, "status", None)
    if status in (429, 503, 529) or _is_transport_failure(error):
        return True
    msg = str(error)
    if "overloaded" in msg or "ECONNRESET" in msg or "ETIMEDOUT" in msg:
        return True
    return False


def _safe_utf8_text(value: object) -> str:
    return str(value).encode("utf-8", errors="replace").decode("utf-8")


def _sanitize_for_utf8(value: Any) -> Any:
    if isinstance(value, str):
        return _safe_utf8_text(value)
    if isinstance(value, list):
        return [_sanitize_for_utf8(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_for_utf8(item) for item in value)
    if isinstance(value, dict):
        return {
            _sanitize_for_utf8(key): _sanitize_for_utf8(item)
            for key, item in value.items()
        }
    return value


async def _with_retry(
    fn, max_retries: int = 3, *, can_retry: Callable[[], bool] | None = None,
    observer: Callable[[dict[str, Any]], None] | None = None, show_retry: bool = True,
):
    for attempt in range(max_retries + 1):
        try:
            return await fn()
        except Exception as error:
            if attempt >= max_retries or not _is_retryable(error) or (can_retry is not None and not can_retry()):
                raise
            delay = min(1000 * (2 ** attempt), 30000) / 1000 + (hash(str(time.time())) % 1000) / 1000
            status = getattr(error, "status_code", None) or getattr(error, "status", None)
            reason = f"HTTP {status}" if status else (getattr(error, "code", None) or "network error")
            if show_retry:
                print_retry(attempt + 1, max_retries, reason)
            if observer is not None:
                observer({"event": "model_retry", "attempt": attempt + 1, "error": type(error).__name__, "delay": delay})
            await asyncio.sleep(delay)

MODEL_CONTEXT = {
    "claude-opus-4-6": 200000,
    "claude-sonnet-4-6": 200000,
    "claude-sonnet-4-20250514": 200000,
    "claude-haiku-4-5-20251001": 200000,
    "claude-opus-4-20250514": 200000,
    "gpt-4o": 128000,
    "gpt-4o-mini": 128000,
    "deepseek-chat":200000
}

def _get_context_windows(model:str)->int:
    return MODEL_CONTEXT.get(model, 200000)


#多层级压缩常数
SNIP_THRESHOLD = 0.60
AUTO_COMPACT_THRESHOLD = 0.70
SNIP_PLACEHOLDER = "[Content snipped - re-read if needed]"
SNIPPABLE_TOOLS = {"read_file", "grep_search", "list_files", "run_shell"}
MICROCOMPACT_IDLE_S = 5 * 60  # 5 minutes

KEEP_RECENT_RESULTS = 3



def _get_max_output_tokens(model: str) -> int:
    m = model.lower()
    if "opus-4-6" in m:
        return 64000
    if "sonnet-4-6" in m:
        return 32000
    if any(x in m for x in ("opus-4", "sonnet-4", "haiku-4")):
        return 32000
    return 16384

#转换tool的形式到openai
def _to_openai_tools(tools: list[ToolDef]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in tools
    ]


def _load_token_rates() -> tuple[float, float] | None:
    raw_input = os.environ.get("BEAR_INPUT_USD_PER_MILLION")
    raw_output = os.environ.get("BEAR_OUTPUT_USD_PER_MILLION")
    if raw_input is None and raw_output is None:
        return None
    try:
        rates = (float(raw_input or ""), float(raw_output or ""))
    except ValueError:
        raise ValueError("Set both BearCode token price variables to numeric values.") from None
    if any(not math.isfinite(rate) or rate < 0 for rate in rates):
        raise ValueError("Token prices must be finite and non-negative.")
    return rates


class Agent:
    def __init__(self,
                 *,
                 permission_mode:str="default",
                 model:str="deepseek-chat",
                 api_base: str | None=None,
                 anthropic_base_url: str | None=None,
                 api_key: str | None=None,
                 api_protocol: str | None=None,
                 thinking: bool=False,
                 max_cost_usd: float | None=None,
                 max_turns: int | None=None,
                 confirm_fn:Callable[[str], Awaitable[bool]] | None=None,
                 custom_system_prompt: str | None=None,
                 custom_tools: list[ToolDef] | None=None,
                 is_sub_agent: bool=False,
                 enable_folding: bool=True,
                 max_fold_limit: int | None=None,
                 fold_memory_mode: str="single_json",
                 auto_compact_threshold: float=AUTO_COMPACT_THRESHOLD,
                 enable_memory_prefetch: bool=True,
                 enable_mcp: bool=True,
                 trust_project: bool=False,
                 persist_sessions: bool=True,
                 run_artifacts_dir: Path | None=None,
                 workspace: Path | None=None,
                 enable_skill_context: bool=True,
                 enable_online_evolution: bool=True,
                 quiet: bool=False,
                 tool_handlers: dict[str, Callable[[dict], Awaitable[ToolResult]]] | None=None,
                 tool_path_guard: Callable[[str, Path], str | None] | None=None,
                 run_observer: Callable[[dict[str, Any]], None] | None=None,
                 fold_observer: Callable[[dict[str, Any]], None] | None=None,):
        if not 0 < auto_compact_threshold < 1:
            raise ValueError("auto_compact_threshold must be between 0 and 1")
        if max_fold_limit is not None and max_fold_limit < 0:
            raise ValueError("max_fold_limit must be non-negative")
        if fold_memory_mode not in {"single_json", "three_parallel"}:
            raise ValueError("fold_memory_mode must be single_json or three_parallel")
        self.permission_mode = permission_mode
        self.thinking = thinking
        self.model = model
        self.api_protocol = api_protocol or ("openai" if api_base else "anthropic")
        if self.api_protocol not in {"openai", "anthropic"}:
            raise ValueError("Model protocol must be openai or anthropic.")
        self.use_openai = self.api_protocol == "openai"
        self.workspace = (workspace or Path.cwd()).resolve()
        self._persist_sessions = persist_sessions
        self._session_store = get_session_store() if persist_sessions and not is_sub_agent else None
        self.current_turn_id: str | None = None
        self._active_turn_id: str | None = None
        self._fork_on_next_turn = False
        self._turn_status = "partial"
        self._run_artifacts_dir = run_artifacts_dir.resolve() if run_artifacts_dir else None
        self._trust_project = trust_project
        self._resumed_from: str | None = None
        self._forked_from_turn: str | None = None
        self._previous_workspace: Path | None = None
        self.is_sub_agent = is_sub_agent
        self._quiet = quiet
        self._show_console = not is_sub_agent and not quiet
        self._api_base = api_base
        self._anthropic_base_url = anthropic_base_url
        configured_base_url = api_base if self.use_openai else anthropic_base_url
        self._deepseek_api = urlparse(configured_base_url or "").hostname == "api.deepseek.com"
        self._api_key = api_key
        self.enable_folding = enable_folding
        self.max_fold_limit = max_fold_limit
        self.fold_memory_mode = fold_memory_mode
        self.auto_compact_threshold = auto_compact_threshold
        self.enable_memory_prefetch = enable_memory_prefetch
        self.enable_mcp = enable_mcp
        self.enable_skill_context = enable_skill_context
        self.enable_online_evolution = enable_online_evolution
        self.fold_observer = fold_observer
        self._tool_handlers = dict(tool_handlers or {})
        if self._tool_handlers.keys() & {tool["name"] for tool in tool_definitions}:
            raise ValueError("Custom tool handlers must use names distinct from built-in tools.")
        self._tool_path_guard = tool_path_guard
        self._run_observer = run_observer
        available_tools = tool_definitions if custom_tools is None else custom_tools
        self.tools = [tool for tool in available_tools if enable_folding or tool["name"] != "compact_context"]
        self._activated_tools: set[str] = set()
        self.max_cost_usd = max_cost_usd
        self.token_rates = _load_token_rates()
        if max_cost_usd is not None and (not math.isfinite(max_cost_usd) or max_cost_usd <= 0 or self.token_rates is None):
            raise ValueError("--max-cost requires a positive limit and both BEAR_INPUT_USD_PER_MILLION and BEAR_OUTPUT_USD_PER_MILLION.")
        if max_turns is not None and max_turns < 1:
            raise ValueError("max_turns must be positive.")
        self.max_turns = max_turns
        self.confirm_fn = confirm_fn
        self._custom_system_prompt = custom_system_prompt
        self.effective_window=_get_context_windows(model) -20000
        self.session_id = uuid.uuid4().hex
        self._artifact_session_ids: set[str] = {self.session_id}
        self.session_start_time = datetime.now(timezone.utc).isoformat()

        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.side_input_tokens = 0
        self.side_output_tokens = 0
        self.last_input_token_count = 0
        self.current_turns = 0
        self.last_api_call_time = 0


        self._aborted = False
        #存储异步任务
        self._current_task:asyncio.Task | None = None
        # 计划模式”（Plan Mode）状态的变量
        self._pre_plan_mode: str | None=None
        self._plan_file_path: str | None=None
        self._plan_approval_fn : Callable[[str], Awaitable[dict[str, Any]]] | None=None
        self._context_cleared : bool=False
        self._active_stream_request: str | None = None

        #思考模式
        self._thinking_mode = self._resolve_thinking_mode()

        #子agent的输出缓存
        self._output_buffer: list[str] | None=None
        self._turn_output_buffer: list[str] | None = None

        # 编辑前读取
        self._read_file_state: dict[Path, bytes] = {}

        #MCP集成
        self._mcp_manager = McpManager(workspace=self.workspace, trust_project=trust_project)
        self._mcp_initialized = False

        #记忆回溯
        #记忆agent已经回答过的信息
        self._already_surfaced_memories: set[str] = set()
        #当前会话占用的字节数
        self._session_memory_bytes = 0

        #区分message的历史消息
        self._anthropic_messages: list[dict] = []
        self._openai_messages: list[dict] = []
        self._last_retrieved_skill_reference: dict[str, Any] | None = None
        self._last_retrieved_skill_hits: list[dict[str, Any]] = []
        self._pending_skill_extraction_window: dict[str, Any] | None = None
        self._background_skill_tasks: set[asyncio.Task] = set()
        self._folded_session_memories: list[dict[str, Any]] = []
        self._fold_last_time: float = 0.0
        self._fold_count: int = 0
        self._tool_error_streak: int = 0
        self._unresolved_tool_results: dict[str, str] = {}
        self._same_tool_repeat_count: int = 0
        self._last_tool_name: str = ""

        #构建系统提示词
        self._base_system_prompt = custom_system_prompt or build_system_prompt()

        if self.permission_mode == "plan":
            self._plan_file_path = self._generate_plan_file_path()
            self._system_prompt = self._base_system_prompt + self._build_plan_mode_prompt()
        else:
            self._system_prompt = self._base_system_prompt

        #初始化大模型客户端
        if self.use_openai:
            self._openai_client = openai.AsyncOpenAI(base_url=api_base, api_key=api_key, timeout=90, max_retries=0)
            self._anthropic_client = None
            self._openai_messages.append({"role": "system", "content": self._system_prompt})
        else:
            kwargs: dict[str, Any] = {"timeout": 90, "max_retries": 0}
            if api_key:
                kwargs["api_key"] = api_key
            if anthropic_base_url:
                kwargs["base_url"] = anthropic_base_url
            self._anthropic_client = anthropic.AsyncAnthropic(**kwargs)
            self._openai_client = None

        self._refresh_runtime_system_prompt()

    #判断返回模型的思考模式
    def _resolve_thinking_mode(self) -> str:
        if not self.thinking:
            return "disabled"
        if not self._model_supports_thinking():
            return "disabled"

        if not self._deepseek_api and self._model_supports_adaptive_thinking():
            return "adaptive"
        return "enabled"

    def _model_supports_thinking(self) -> bool:
        if self._deepseek_api:
            return True
        if self.use_openai:
            return False
        m = self.model.lower()
        if "claude-3-" in m or "3-5-" in m or "3-7-" in m:
            return False
        if "claude" in m and any(x in m for x in ("opus", "sonnet", "haiku")):
            return True
        return False
    def _model_supports_adaptive_thinking(self) -> bool:
        m = self.model.lower()
        return "opus-4-6" in m or "sonnet-4-6" in m

    #生成一个用于保存 AI 计划（Plan）的 Markdown 文件的绝对路径。
    def _generate_plan_file_path(self) -> str:
        return str(self.workspace / ".bear" / "plans" / f"plan-{self.session_id}.md")

    def _build_plan_mode_prompt(self) -> str:
        return f"""

    # Plan Mode Active

    Plan mode is active. You MUST NOT make any edits (except the plan file below), run non-readonly tools, or make any changes to the system.

    ## Plan File: {self._plan_file_path}
    Write your plan incrementally to this file using write_file or edit_file. This is the ONLY file you are allowed to edit.

    ## Workflow
    1. **Explore**: Read code to understand the task. Use read_file, list_files, grep_search.
    2. **Design**: Design your implementation approach. Use the agent tool with type="plan" if the task is complex.
    3. **Write Plan**: Write a structured plan to the plan file including:
       - **Context**: Why this change is needed
       - **Steps**: Implementation steps with critical file paths
       - **Verification**: How to test the changes
    4. **Exit**: Call exit_plan_mode when your plan is ready for user review.

    IMPORTANT: When your plan is complete, you MUST call exit_plan_mode. Do NOT ask the user to approve — exit_plan_mode handles that."""

    #判断当前的任务所有的任务是否完成
    @property
    def is_processing(self)->bool:
        return self._current_task is not None and not self._current_task.done()

    #大模型调用的工厂方法,构建一个用于记忆召回（memory recall）的 sideQuery 可调用对象，兼容anthropic, openai。
    def _build_side_query(self, *, max_tokens: int = 256):
        if self._anthropic_client:
            client = self._anthropic_client
            model = self.model
            thinking_params = {"thinking": {"type": "disabled"}} if self._deepseek_api else {}
            async def _sq(system:str, user_message:str)->str:
                if self._check_budget(include_turns=False)["exceeded"]:
                    raise RuntimeError("Token budget reached before the background request.")
                with self._trace_model_request("side_query") as trace:
                    resp = await client.messages.create(
                        model=model, max_tokens=max(1, int(max_tokens)), system=system,
                        messages=[{"role": "user", "content": user_message}],
                        **thinking_params,
                    )
                    usage = getattr(resp, "usage", None)
                    input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
                    output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
                    trace.update(tokens={"input": input_tokens, "output": output_tokens}, stop_reason=getattr(resp, "stop_reason", None))
                self.side_input_tokens += input_tokens
                self.side_output_tokens += output_tokens
                text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
                if not text.strip():
                    block_types = [str(getattr(b, "type", "")) for b in getattr(resp, "content", [])]
                    logging.warning(
                        "side_query returned empty Anthropic-compatible response: model=%s stop_reason=%s content_block_types=%s",
                        getattr(resp, "model", model),
                        getattr(resp, "stop_reason", ""),
                        block_types,
                    )
                return text
            return _sq
        if self._openai_client:
            client = self._openai_client
            model = self.model
            thinking_params = {"extra_body": {"thinking": {"type": "disabled"}}} if self._deepseek_api else {}
            async def _sq_openai(system:str, user_message:str)->str:
                if self._check_budget(include_turns=False)["exceeded"]:
                    raise RuntimeError("Token budget reached before the background request.")
                with self._trace_model_request("side_query") as trace:
                    resp = await client.chat.completions.create(
                        model=model,
                        max_tokens=max(1, int(max_tokens)),
                        messages=[
                            {"role": "system", "content": system},
                            {"role": "user", "content": user_message},
                        ],
                        **thinking_params,
                    )
                    usage = getattr(resp, "usage", None)
                    input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                    output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                    stop_reason = getattr(resp.choices[0], "finish_reason", None) if resp.choices else None
                    trace.update(tokens={"input": input_tokens, "output": output_tokens}, stop_reason=stop_reason)
                self.side_input_tokens += input_tokens
                self.side_output_tokens += output_tokens
                if not resp.choices:
                    logging.warning("side_query returned no OpenAI-compatible choices: model=%s", model)
                    return ""
                choice = resp.choices[0]
                content = choice.message.content or ""
                if not content.strip():
                    logging.warning(
                        "side_query returned empty OpenAI-compatible response: model=%s finish_reason=%s message=%s",
                        model,
                        getattr(choice, "finish_reason", ""),
                        choice.message,
                    )
                return content
            return _sq_openai
        return None
    #异步任务取消（Abort）
    def abort(self) -> None:
        self._aborted = True
        if self._current_task and not self._current_task.done():
            self._current_task.cancel()

    def set_confirm_fn(self, fn:Callable[[str], Awaitable[bool]]) -> None:
        self.confirm_fn = fn

    def set_plan_approval_fn(self, fn:Callable[[str], Awaitable[dict[str, Any]]]) -> None:
        self._plan_approval_fn = fn


    #计划模式开关（“状态切换与现场保护”机制）
    def toggle_plan_mode(self) -> str:
        """
               1. 退出计划模式（从 plan 切回原模式）
               当当前模式已经是 plan 时，执行 if 分支：
               恢复之前的状态：self.permission_mode = self._pre_plan_mode or "default"。
                   在进入计划模式时，程序会把原本的模式保存在 _pre_plan_mode 里。退出时，就把它重新拿出来赋值回去，恢复到切换前的状态。
               清理计划模式的痕迹：把 _pre_plan_mode 和 _plan_file_path（计划文件路径）清空，并将系统提示词 _system_prompt 恢复为最基础的 _base_system_prompt。
               同步 OpenAI 消息：如果底层使用的是 OpenAI 接口，它还会同步更新消息列表里的第一条系统提示词，确保 AI 的上下文也跟着切换回来。
               反馈返回：打印退出提示，并返回恢复后的模式名称。

               2. 进入计划模式（从其他模式切入 plan）
       当当前模式不是 plan 时，执行 else 分支：
       保护当前现场：self._pre_plan_mode = self.permission_mode。先把当前正在使用的模式（比如正常模式或自动接受模式）暂存起来，方便以后能原路返回。
       切换并初始化：将当前模式设为 "plan"，生成一个专属的计划文件路径，并扩展系统提示词。通过拼接 _build_plan_mode_prompt()，给 AI 注入“只动脑不动手、输出结构化计划”的专属指令。
       同步 OpenAI 消息：同样地，如果使用 OpenAI，也会实时更新上下文里的系统提示词。
       反馈与返回：打印进入提示（包含计划文件的路径），并返回 "plan"。
        """
        if self.permission_mode == "plan":
            self.permission_mode = self._pre_plan_mode or "default"
            self._pre_plan_mode = None
            self._plan_file_path = None
            self._system_prompt = self._base_system_prompt
            if self.use_openai and self._openai_messages:
                self._openai_messages[0]["content"] =self._system_prompt
            print_info(f"Exited plan mode -> {self.permission_mode} mode")
            return self.permission_mode
        else:
            self._pre_plan_mode = self.permission_mode
            self.permission_mode = "plan"
            self._plan_file_path = self._generate_plan_file_path()
            self._system_prompt = self._base_system_prompt + self._build_plan_mode_prompt()
            self._refresh_runtime_system_prompt()
            print_info(f"Entered plan mode. Plan file: {self._plan_file_path}")
            return "plan"

    def get_token_usage(self) -> dict:
        return {"input":self.total_input_tokens, "output":self.total_output_tokens}

    #主入口

    async def chat(self, user_message: str) -> None:
        if self.is_processing:
            raise RuntimeError("This Agent is already processing a message.")
        if self._fork_on_next_turn:
            await self.drain_background_skill_tasks()
            self.fork_turn(self.current_turn_id)
        if self._session_store is not None:
            if self._active_turn_id is not None:
                self._auto_save()
            self._active_turn_id = self._session_store.begin_turn(
                self.session_id, self.current_turn_id, self._session_data(), _safe_utf8_text(user_message),
            )
        self._turn_status = "partial"
        self._aborted = False
        self._turn_output_buffer = []
        self._current_task = asyncio.create_task(self._chat_turn(user_message))
        try:
            await self._current_task
        except asyncio.CancelledError:
            self._turn_status = "interrupted"
            if not self._aborted:
                raise
        except Exception:
            self._turn_status = "failed"
            raise
        finally:
            self._current_task = None
            self._turn_output_buffer = None
            if self._show_console:
                stop_spinner()
                self._auto_save()

    async def _chat_turn(self, user_message: str) -> None:
        #懒加载MCP服务在第一次chat的时候
        if self.enable_mcp and not self._mcp_initialized and not self.is_sub_agent and self.permission_mode != "plan":
            try:
                await self._mcp_manager.load_and_connect()
                mcp_defs = self._mcp_manager.get_tool_definitions()
                if mcp_defs:
                    self.tools = self.tools + mcp_defs
                self._mcp_initialized = True
            except Exception as e:
                print_error(f"MCP init failed: {e}")

        original_user_message = _safe_utf8_text(user_message)
        self._last_retrieved_skill_reference = None
        self._last_retrieved_skill_hits = []
        if not self.is_sub_agent and self.enable_skill_context:
            user_message, self._last_retrieved_skill_reference = self._augment_user_message_with_skill_context(
                original_user_message
            )
        if self.use_openai:
            await self._chat_openai(user_message, memory_query=original_user_message)
        else:
            await self._chat_anthropic(user_message, memory_query=original_user_message)
        assistant_text = "".join(self._turn_output_buffer or []).strip()
        if not self.is_sub_agent and not self._aborted and self.enable_skill_context:
            ready_skill_extraction_window = self._pop_pending_skill_extraction_window(original_user_message)
            hits = list(self._last_retrieved_skill_hits)
            if hits:
                self._schedule_background_skill_task(self._run_skill_usage_tracking(original_user_message, assistant_text, hits))
            if ready_skill_extraction_window:
                self._schedule_background_skill_task(self._run_online_skill_evolution(ready_skill_extraction_window))
            self._set_pending_skill_extraction_window(
                original_user_message=original_user_message,
                assistant_text=assistant_text,
                retrieved_reference=self._last_retrieved_skill_reference,
            )
        if self._show_console:
            print_divider()



   #执行一次对话，收集本轮模型输出文本，并返回本轮消耗的 token 数
    async def run_once(self, prompt: str) -> dict[str, Any]:
        if self.is_processing:
            raise RuntimeError("This Agent is already processing a message.")
        self._output_buffer = []
        prev_in = self.total_input_tokens
        prev_out = self.total_output_tokens
        try:
            await self.chat(prompt)
            text = "".join(self._output_buffer)
        finally:
            self._output_buffer = None
        return {
            "text": text,
            "tokens":{
                "input":self.total_input_tokens-prev_in,
                "output":self.total_output_tokens-prev_out
            },
        }

    #输出工具：统一处理模型输出文本。根据当前是否处于“收集输出”的模式
    # 决定是把文本存进缓冲区，还是直接打印到终端。
    def _emit_text(self, text:str)->None:
        text = _safe_utf8_text(text)
        if self._turn_output_buffer is not None:
            self._turn_output_buffer.append(text)
        if self._output_buffer is not None:
            self._output_buffer.append(text)
        elif not self._quiet:
            print_assistant_text(text)

    def _build_fold_guidance_section(self) -> str:
        if self._custom_system_prompt is not None or not self.enable_folding:
            return ""
        if self._fold_limit_reached():
            return "\n\n# Runtime Fold Guidance\n- Context folding limit reached. Continue without calling `compact_context`.\n"
        utilization = self.last_input_token_count / self.effective_window if self.effective_window else 0.0
        last_fold = "never" if not self._fold_last_time else f"{int((time.time() - self._fold_last_time) / 60)}m ago"
        return (
            "\n\n# Runtime Fold Guidance\n"
            f"- Current context utilization: {utilization:.0%}\n"
            f"- Recent tool error streak: {self._tool_error_streak}\n"
            f"- Same tool repeat count: {self._same_tool_repeat_count}\n"
            f"- Last fold: {last_fold}\n"
            "- If the context is getting long, the same tool is being retried without progress, or tool failures are accumulating, call `compact_context` before trying more tools.\n"
            "- If you folded very recently and the next step is clear, prefer continuing rather than folding again.\n"
        )

    def _refresh_runtime_system_prompt(self, *, rebuild_base: bool = False) -> None:
        if self._custom_system_prompt is not None:
            return
        if rebuild_base:
            self._base_system_prompt = build_system_prompt()
        if self.permission_mode == "plan":
            self._system_prompt = self._base_system_prompt + self._build_plan_mode_prompt()
        else:
            self._system_prompt = self._base_system_prompt
        self._system_prompt += self._build_fold_guidance_section()
        if self.use_openai and self._openai_messages:
            self._openai_messages[0]["content"] = self._system_prompt

    def _record_tool_outcome(self, tool_name: str, success: bool) -> None:
        if tool_name == self._last_tool_name:
            self._same_tool_repeat_count += 1
        else:
            self._same_tool_repeat_count = 1
        self._last_tool_name = tool_name
        if success:
            self._tool_error_streak = 0
        else:
            self._tool_error_streak += 1

    def _record_fold_event(self) -> None:
        self._fold_last_time = time.time()
        self._fold_count += 1
        self._tool_error_streak = 0
        self._same_tool_repeat_count = 0
        self._last_tool_name = ""

    def _augment_user_message_with_skill_context(self, user_message: str) -> tuple[str, dict[str, Any] | None]:
        try:
            from .skills import format_retrieved_skill_context

            context, top_ref = format_retrieved_skill_context(user_message, limit=3)
        except Exception:
            return user_message, None
        if top_ref and isinstance(top_ref.get("all_hits"), list):
            self._last_retrieved_skill_hits = list(top_ref.get("all_hits") or [])
        if not context.strip():
            return user_message, top_ref
        return f"{user_message}\n\n{context}", top_ref

    def _strip_runtime_injections(self, text: str) -> str:
        return re.sub(
            r"\n*<(retrieved_skills|system-reminder)>.*?</\1>\s*", "", str(text or ""), flags=re.DOTALL
        ).strip()

    def _message_text(self, msg: dict[str, Any]) -> str:
        content = msg.get("content")
        if isinstance(content, str):
            return self._strip_runtime_injections(content)
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        parts.append(str(block.get("text") or ""))
                    elif "content" in block and block.get("type") not in {"tool_result", "tool_use"}:
                        parts.append(str(block.get("content") or ""))
            return self._strip_runtime_injections("\n".join(parts))
        return ""

    def _recent_dialog_messages(self, *, max_messages: int = 8) -> list[dict[str, str]]:
        raw_messages = self._openai_messages if self.use_openai else self._anthropic_messages
        out: list[dict[str, str]] = []
        for msg in raw_messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "").strip().lower()
            if role not in {"user", "assistant"}:
                continue
            text = self._message_text(msg)
            if text:
                out.append({"role": role, "content": text})
        return out[-max(2, int(max_messages)) :]

    async def _confirm_online_skill_write(self, summary: str) -> bool:
        if self.permission_mode in {"bypassPermissions", "acceptEdits"}:
            return True
        if self.permission_mode in {"plan", "dontAsk"}:
            return False
        if self.confirm_fn is None:
            return False
        print_confirmation(summary)
        try:
            return bool(await self.confirm_fn(summary))
        except Exception:
            return False

    async def _confirm_background_online_skill_write(self, summary: str) -> bool:
        return self.permission_mode in {"bypassPermissions", "acceptEdits"}

    def _online_evolution_enabled(self) -> bool:
        if not self.enable_online_evolution:
            return False
        raw = os.environ.get("BEAR_AUTO_SKILL_EVOLUTION", "1").strip().lower()
        return raw not in {"0", "false", "no", "off"}

    def _schedule_background_skill_task(self, coro) -> None:
        if self.permission_mode == "plan":
            try:
                coro.close()
            except Exception:
                pass
            return
        task = asyncio.create_task(coro)
        self._background_skill_tasks.add(task)

        def _done(done_task: asyncio.Task) -> None:
            self._background_skill_tasks.discard(done_task)
            if done_task.cancelled():
                return
            try:
                done_task.result()
            except Exception:
                logging.exception("Background Skill task failed.")

        task.add_done_callback(_done)

    async def drain_background_skill_tasks(self) -> None:
        tasks = [task for task in self._background_skill_tasks if not task.done()]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def aclose(self) -> None:
        try:
            await self._mcp_manager.disconnect_all()
        finally:
            client = self._openai_client if self.use_openai else self._anthropic_client
            if client is not None:
                await client.close()

    def _pop_pending_skill_extraction_window(self, next_user_feedback: str) -> dict[str, Any] | None:
        pending = self._pending_skill_extraction_window
        self._pending_skill_extraction_window = None
        if not pending:
            return None
        messages = list(pending.get("messages") or [])
        feedback = _safe_utf8_text(next_user_feedback).strip()
        if feedback:
            messages.append({"role": "user", "content": feedback})
        pending["messages"] = messages[-10:]
        pending["next_user_feedback"] = feedback
        return pending

    def _set_pending_skill_extraction_window(
        self,
        *,
        original_user_message: str,
        assistant_text: str,
        retrieved_reference: dict[str, Any] | None,
    ) -> None:
        if not original_user_message.strip() or not assistant_text.strip():
            return
        self._pending_skill_extraction_window = {
            "messages": self._recent_dialog_messages(max_messages=8),
            "latest_user": original_user_message,
            "latest_assistant": assistant_text,
            "retrieved_reference": self._compact_retrieved_reference(retrieved_reference),
            "session_id": self.session_id,
        }

    def _compact_retrieved_reference(self, ref: dict[str, Any] | None) -> dict[str, Any] | None:
        if not ref:
            return None
        return {k: v for k, v in ref.items() if k != "all_hits"}

    async def _run_online_skill_evolution(
        self, window: dict[str, Any], *, interactive_confirm: bool = False,
    ) -> dict[str, Any]:
        if not self._online_evolution_enabled() or self.permission_mode == "plan":
            return {"ok": False, "error": "Online Skill evolution is disabled in this run."}
        if not interactive_confirm and self.permission_mode not in {"acceptEdits", "bypassPermissions"}:
            return {"ok": False, "error": "Automatic Skill writes require an editing permission mode."}
        messages = list(window.get("messages") or [])
        if not messages:
            return {"ok": False, "error": "No conversation to extract."}

        side_query = self._build_side_query(max_tokens=2200)
        if side_query is None:
            return {"ok": False, "error": "No model client available for Skill extraction."}

        try:
            from .online_skill_evolution import online_ingest
        except Exception:
            return {"ok": False, "error": "Could not load Skill evolution."}

        result = await online_ingest(
            messages=messages,
            side_query=side_query,
            retrieved_reference=window.get("retrieved_reference") or None,
            hint=str(window.get("hint") or ""),
            confirm_write=self._confirm_online_skill_write if interactive_confirm else self._confirm_background_online_skill_write,
            target=os.environ.get("BEAR_AUTO_SKILL_TARGET", "project").strip().lower(),
        )
        if result.get("ok"):
            if result.get("action") in {"add", "merge"}:
                self._refresh_runtime_system_prompt(rebuild_base=True)
                print_info(f"Online skill {result.get('action')}: {result.get('skill')}")
        elif result.get("action") not in {"add_denied", "merge_denied"}:
            print_error(f"Online skill evolution failed: {result.get('error') or result}")
        return result

    async def _run_skill_usage_tracking(
        self, original_user_message: str, assistant_text: str, hits: list[dict[str, Any]],
    ) -> None:
        if not self._online_evolution_enabled() or self.permission_mode == "plan":
            return
        if not hits or not assistant_text.strip():
            return
        side_query = self._build_side_query(max_tokens=700)
        try:
            from .online_skill_evolution import judge_retrieved_skill_usage
            from .skills import record_usage_judgments

            judgments = await judge_retrieved_skill_usage(
                hits=hits,
                user_message=original_user_message,
                assistant_text=assistant_text,
                side_query=side_query,
            )
            if judgments:
                record_usage_judgments(judgments)
        except Exception:
            return

    async def extract_now(self, hint: str = "") -> dict[str, Any]:
        pending = self._pending_skill_extraction_window
        if not pending:
            return {"ok": False, "error": "no pending online skill extraction window"}
        window = dict(pending)
        window["hint"] = hint
        result = await self._run_online_skill_evolution(window, interactive_confirm=True)
        if result.get("ok"):
            self._pending_skill_extraction_window = None
        return result


    def clear_history(self)->None:
        self._assert_can_switch_session()
        self._reset_history()
        self.session_id = uuid.uuid4().hex
        self.session_start_time = datetime.now(timezone.utc).isoformat()
        self._artifact_session_ids = {self.session_id}
        self.current_turn_id = None
        self._fork_on_next_turn = False
        self._resumed_from = None
        self._forked_from_turn = None
        if self.permission_mode == "plan":
            self._plan_file_path = self._generate_plan_file_path()
        self._refresh_runtime_system_prompt()
        print_info("Conversation cleared. A new session will start with the next message.")

    def _reset_history(self) -> None:
        self._anthropic_messages = []
        self._openai_messages = []
        self._pending_skill_extraction_window = None
        self._last_retrieved_skill_reference = None
        self._last_retrieved_skill_hits = []
        self._fold_last_time = 0.0
        self._fold_count = 0
        self._folded_session_memories.clear()
        self._already_surfaced_memories.clear()
        self._session_memory_bytes = 0
        self._read_file_state.clear()
        self._activated_tools.clear()
        self._tool_error_streak = 0
        self._unresolved_tool_results.clear()
        self._same_tool_repeat_count = 0
        self._last_tool_name = ""
        self._previous_workspace = None
        self._resumed_from = None
        self._forked_from_turn = None
        self._context_cleared = False
        self._aborted = False
        if self.use_openai:
            self._openai_messages.append({"role": "system", "content":self._system_prompt})
        self.last_input_token_count = 0

    def show_cost(self):
        print_cost(
            self.total_input_tokens + self.side_input_tokens,
            self.total_output_tokens + self.side_output_tokens,
            self._get_current_cost_usd(),
        )

    def _get_current_cost_usd(self) -> float | None:
        if self.token_rates is None:
            return None
        input_rate, output_rate = self.token_rates
        return (
            (self.total_input_tokens + self.side_input_tokens) * input_rate
            + (self.total_output_tokens + self.side_output_tokens) * output_rate
        ) / 1_000_000

    #检查预算
    def _check_budget(self, *, include_turns: bool = True) -> dict:
        cost = self._get_current_cost_usd()
        if self.max_cost_usd is not None and cost is not None and cost >= self.max_cost_usd:
            return {"exceeded": True, "reason": f"Cost limit reached (USD {cost:.4f} >= {self.max_cost_usd})"}
        if include_turns and self.max_turns is not None and self.current_turns >= self.max_turns:
            return {"exceeded": True, "reason": f"Turn limit reached ({self.current_turns} >= {self.max_turns})"}
        return {"exceeded": False}

    #压缩会话
    async def compact(self)->None:
        self._assert_can_switch_session()
        if self._fork_on_next_turn:
            self.fork_turn(self.current_turn_id)
        if not self.enable_folding:
            print_info("Context folding is disabled for this run.")
            return
        compacted = await self._compact_conversation(trigger="manual")
        if compacted:
            self._auto_save()
        else:
            print_info("Nothing to compact yet.")


    #恢复会话信息
    def restore_session(self, data: dict, *, fork: bool = True) -> None:
        self._assert_can_switch_session()
        self._validate_session_context(data)
        tree = data.get("tree")
        if not tree and self._session_store is not None:
            imported_id = uuid.uuid4().hex
            data = dict(data, metadata={**self._session_data()["metadata"], **data.get("metadata", {})})
            self._session_store.import_legacy(imported_id, data)
            data = self._session_store.load(imported_id)
            tree = data["tree"]
        if tree and self._session_store is not None:
            data = self._session_store.load(tree["sessionId"], tree["turnId"])
            if data is None:
                raise SessionTreeError("No saved context at this turn.")
            self._validate_session_context(data)
            if fork:
                metadata = self._session_data()["metadata"]
                metadata["startTime"] = datetime.now(timezone.utc).isoformat()
                new_id = uuid.uuid4().hex
                data = self._session_store.fork(tree["sessionId"], tree["turnId"], new_id, metadata)
            self.session_id = data["tree"]["sessionId"]
            self.session_start_time = data["metadata"].get("startTime") or self.session_start_time
            self.current_turn_id = data["tree"]["turnId"]
        self._restore_context(data)
        if tree and not fork:
            self._resumed_from = data["metadata"].get("resumedFrom")
        self._fork_on_next_turn = False
        if self.permission_mode == "plan":
            self._plan_file_path = self._generate_plan_file_path()
            self._refresh_runtime_system_prompt()
        print_info(f"Session restored ({self._get_message_count()} messages). Session {self.session_id}")

    def _validate_session_context(self, data: dict) -> None:
        metadata = data.get("metadata", {})
        protocol = metadata.get("protocol")
        if protocol is not None and protocol != self.api_protocol:
            raise SessionTreeError("This session uses another API protocol.")
        if metadata.get("cwd") or metadata.get("projectId"):
            if not session_matches(metadata, self.workspace):
                raise SessionTreeError("This session belongs to another workspace.")

    def _assert_can_switch_session(self) -> None:
        if self.is_processing or self._active_turn_id is not None:
            raise SessionTreeError("Finish or save the active turn before switching history.")
        if any(not task.done() for task in self._background_skill_tasks):
            raise SessionTreeError("Wait for background Skill tasks before switching history.")

    def _restore_context(self, data: dict) -> None:
        self._reset_history()
        if not self.use_openai and isinstance(data.get("anthropicMessages"), list):
            self._anthropic_messages = self._normalize_anthropic_messages(_sanitize_for_utf8(data["anthropicMessages"]))
        if self.use_openai and isinstance(data.get("openaiMessages"), list):
            self._openai_messages = self._normalize_openai_messages(_sanitize_for_utf8(data["openaiMessages"]))
        if isinstance(data.get("foldedSessionMemories"), list):
            self._folded_session_memories = _sanitize_for_utf8(data["foldedSessionMemories"])
            self._fold_count = len(self._folded_session_memories)
        context = data.get("contextState", {})
        unresolved = context.get("unresolvedToolResults", {})
        if isinstance(unresolved, dict):
            self._unresolved_tool_results = {
                key: value for key, value in unresolved.items() if isinstance(key, str) and isinstance(value, str)
            }
        self._artifact_session_ids = {self.session_id} | {
            value for value in context.get("artifactSessions", [])
            if isinstance(value, str) and re.fullmatch(r"[a-f0-9]{32}", value)
        }
        self.last_input_token_count = max(0, int(context.get("lastInputTokens", 0)))
        available = {tool["name"] for tool in self.tools}
        self._activated_tools = set(context.get("activatedTools", [])) & available
        metadata = data.get("metadata")
        if isinstance(metadata, dict):
            if isinstance(metadata.get("id"), str):
                self._resumed_from = metadata.get("resumedFrom") or metadata["id"]
            self._forked_from_turn = metadata.get("forkedFromTurn")
            project_id = get_project_id(self.workspace)
            old_cwd = context.get("previousWorkspace") or context.get("workspace") or metadata.get("cwd")
            if project_id and metadata.get("projectId") == project_id and isinstance(old_cwd, str):
                old_workspace = Path(old_cwd)
                if old_workspace.is_absolute() and old_workspace != self.workspace and old_workspace.parent != old_workspace:
                    self._previous_workspace = old_workspace
        self._refresh_runtime_system_prompt()

    def restore_turn(self, turn_id: str, *, session_id: str | None = None) -> None:
        self._assert_can_switch_session()
        if self._session_store is None:
            raise SessionTreeError("Session persistence is disabled.")
        data = self._session_store.load(session_id or self.session_id, turn_id)
        if data is None:
            raise SessionTreeError("No saved context at this turn.")
        self._validate_session_context(data)
        self._restore_context(data)
        self.session_id = data["tree"]["sessionId"]
        self.current_turn_id = data["tree"]["turnId"]
        self._fork_on_next_turn = True
        print_info(f"Restored turn {self.current_turn_id}. The next message will create a new branch.")

    def fork_turn(self, turn_id: str | None, *, session_id: str | None = None) -> None:
        self._assert_can_switch_session()
        if self._session_store is None or turn_id is None:
            raise SessionTreeError("Select a saved turn from /tree.")
        data = self._session_store.load(session_id or self.session_id, turn_id)
        if data is None:
            raise SessionTreeError("No saved context at this turn.")
        self.restore_session(data)

    def _record_message(self, message: dict) -> None:
        if self._session_store is not None and self._active_turn_id is not None:
            self._session_store.append_message(
                self.session_id, self._active_turn_id, _sanitize_for_utf8(message),
            )

    def _append_message(self, message: dict) -> None:
        self._record_message(message)
        messages = self._openai_messages if self.use_openai else self._anthropic_messages
        messages.append(message)



#整理 Anthropic 的历史消息，修正部分角色错误，并丢弃不合法的工具调用消息。
    def _normalize_anthropic_messages(self, messages: list[dict]) -> list[dict]:
        role_normalized = []
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") not in ("user", "assistant"):
                continue
            copied = dict(msg)
            content = copied.get("content")
            if copied.get("role") == "user" and isinstance(content, list):
                if any(isinstance(block, dict) and block.get("type") == "tool_use" for block in content):
                    copied["role"] = "assistant"
            role_normalized.append(copied)

        normalized = []
        i = 0
        while i < len(role_normalized):
            msg = role_normalized[i]
            tool_use_ids = self._anthropic_tool_use_ids(msg)
            if not tool_use_ids and not self._anthropic_tool_result_ids(msg):
                normalized.append(msg)
                i += 1
                continue
            if not tool_use_ids:
                i += 1
                continue

            next_msg = role_normalized[i + 1] if i + 1 < len(role_normalized) else None
            result_ids = self._anthropic_tool_result_ids(next_msg) if next_msg else set()
            if tool_use_ids == result_ids:
                normalized.append(msg)
                normalized.append(next_msg)
                i += 2
                continue

            i += 1
        return normalized

    def _normalize_openai_messages(self, messages: list[dict]) -> list[dict]:
        normalized = [{"role": "system", "content": self._system_prompt}]
        index = 0
        while index < len(messages):
            message = messages[index]
            index += 1
            if not isinstance(message, dict) or message.get("role") not in ("user", "assistant"):
                continue
            calls = message.get("tool_calls")
            if message["role"] != "assistant" or not calls:
                normalized.append(message)
                continue
            ids = [call.get("id") for call in calls if isinstance(call, dict)] if isinstance(calls, list) else []
            by_id: dict[str, dict] = {}
            while index < len(messages):
                result = messages[index]
                if not isinstance(result, dict) or result.get("role") != "tool":
                    break
                if isinstance(result.get("tool_call_id"), str):
                    by_id[result["tool_call_id"]] = result
                index += 1
            if ids and self._unique_tool_call_ids(ids) and all(call_id in by_id for call_id in ids):
                normalized.extend([message, *(by_id[call_id] for call_id in ids)])
            elif message.get("content"):
                normalized.append({"role": "assistant", "content": message["content"]})
        return normalized

    @staticmethod
    def _anthropic_tool_use_ids(msg: dict | None) -> set[str]:
        if not msg or msg.get("role") != "assistant" or not isinstance(msg.get("content"), list):
            return set()
        return {
            block.get("id")
            for block in msg["content"]
            if isinstance(block, dict) and block.get("type") == "tool_use"
            and isinstance(block.get("id"), str) and block["id"]
        }

    @staticmethod
    def _anthropic_tool_result_ids(msg: dict | None) -> set[str]:
        if not msg or msg.get("role") != "user" or not isinstance(msg.get("content"), list):
            return set()
        return {
            block.get("tool_use_id")
            for block in msg["content"]
            if isinstance(block, dict) and block.get("type") == "tool_result"
            and isinstance(block.get("tool_use_id"), str) and block["tool_use_id"]
        }

    def _get_message_count(self) -> int:
        return len(self._openai_messages) if self.use_openai else len(self._anthropic_messages)

    def _auto_save(self) -> None:
        if self._session_store is None:
            return
        if self._active_turn_id is None:
            if self._get_message_count() <= (1 if self.use_openai else 0):
                return
            self._active_turn_id = self._session_store.begin_turn(
                self.session_id, self.current_turn_id, self._session_data(), "/compact", kind="compact",
            )
            self._turn_status = "completed"
        save_session(self.session_id, self._session_data(), turn_id=self._active_turn_id, status=self._turn_status)
        self.current_turn_id = self._active_turn_id
        self._active_turn_id = None

    def _session_data(self) -> dict:
        return {
            "metadata": {
                "id": self.session_id,
                "model": self.model,
                "cwd": str(self.workspace),
                "projectId": get_project_id(self.workspace),
                "protocol": self.api_protocol,
                "startTime": self.session_start_time,
                "updatedAt": datetime.now(timezone.utc).isoformat(),
                "resumedFrom": self._resumed_from,
                "forkedFromTurn": self._forked_from_turn,
                "messageCount": self._get_message_count(),
            },
            "anthropicMessages": _sanitize_for_utf8(self._anthropic_messages) if not self.use_openai else None,
            "openaiMessages": _sanitize_for_utf8(self._openai_messages) if self.use_openai else None,
            "foldedSessionMemories": _sanitize_for_utf8(self._folded_session_memories),
            "contextState": {
                "lastInputTokens": self.last_input_token_count,
                "activatedTools": sorted(self._activated_tools),
                "workspace": str(self.workspace),
                "previousWorkspace": str(self._previous_workspace) if self._previous_workspace else None,
                "artifactSessions": sorted(self._artifact_session_ids),
                "unresolvedToolResults": dict(self._unresolved_tool_results),
            },
        }

    #自动压缩
    async def _check_and_compact(self)->None:
        if self.enable_folding and not self._fold_limit_reached() and self.last_input_token_count > self.effective_window * self.auto_compact_threshold:
            if not self._quiet:
                print_info("Context window filling up, compacting conversation...")
            await self._compact_conversation(trigger="auto")

    async def _compact_conversation(self, *, trigger: str = "manual")->bool:
        if not self.enable_folding or self._fold_limit_reached():
            return False
        if self.use_openai:
            compacted = await self._compact_openai(trigger=trigger)
        else:
            compacted = await self._compact_anthropic(trigger=trigger)
        if compacted and not self._quiet:
            print_info("Conversation compacted.")
        return compacted

    def _fold_limit_reached(self) -> bool:
        return self.max_fold_limit is not None and self._fold_count >= self.max_fold_limit

    async def _compact_anthropic(self, *, trigger: str)->bool:
        if len (self._anthropic_messages)<4:
            return False

        transcript = build_anthropic_transcript(_sanitize_for_utf8(self._anthropic_messages))
        if not transcript.strip():
            return False
        memory = await self._generate_folded_session_memory(transcript)
        if not self._record_folded_session_memory(trigger, memory, self._anthropic_messages):
            return False
        self._notify_fold_observer(trigger, transcript, memory)
        self._record_fold_event()
        self._anthropic_messages = [
            {"role": "user", "content": format_folded_memory(memory)}, *self._retained_tool_messages(),
        ]
        self.last_input_token_count = 0
        self._refresh_runtime_system_prompt()
        return True

    async def _compact_openai(self, *, trigger: str)->bool:
        if len (self._openai_messages)<4:
            return False
        system_msg = self._openai_messages[0]
        transcript = build_openai_transcript(_sanitize_for_utf8(self._openai_messages))
        if not transcript.strip():
            return False
        memory = await self._generate_folded_session_memory(transcript)
        if not self._record_folded_session_memory(trigger, memory, self._openai_messages):
            return False
        self._notify_fold_observer(trigger, transcript, memory)
        self._record_fold_event()
        self._openai_messages=[
            system_msg,
            {"role": "user", "content": format_folded_memory(memory)},
            *self._retained_tool_messages(),
        ]
        self.last_input_token_count=0
        self._refresh_runtime_system_prompt()
        return True

    async def _generate_folded_session_memory(self, transcript: str) -> dict[str, Any]:
        if self.fold_memory_mode == "three_parallel":
            side_query = self._build_side_query(max_tokens=2500)
            if side_query is None:
                return fallback_folded_memory(transcript)
            prompt = "Extract the requested memory from this conversation.\n\nConversation transcript:\n" + transcript
            names = tuple(FOLD_COMPONENT_SYSTEMS)
            results = await asyncio.gather(
                *(side_query(FOLD_COMPONENT_SYSTEMS[name], prompt) for name in names),
                return_exceptions=True,
            )
            if any(isinstance(result, BaseException) for result in results):
                logging.warning("parallel fold memory generation failed; preserving transcript in fallback memory")
                return fallback_folded_memory(transcript)
            try:
                memory = {name: parse_fold_component(name, raw) for name, raw in zip(names, results)}
                if not has_fold_content(memory):
                    raise ValueError("Folded memory has no task context.")
                return memory
            except (ValueError, TypeError, json.JSONDecodeError):
                logging.warning("parallel fold memory response was malformed; preserving transcript in fallback memory")
                return fallback_folded_memory(transcript)
        side_query = self._build_side_query(max_tokens=6000)
        if side_query is None:
            return fallback_folded_memory(transcript)
        try:
            raw = await side_query(FOLD_SESSION_MEMORY_SYSTEM, build_folding_user_prompt(transcript))
            return parse_folded_memory(raw)
        except Exception:
            return fallback_folded_memory(transcript)

    def _notify_fold_observer(self, trigger: str, transcript: str, memory: dict[str, Any]) -> None:
        if self.fold_observer is None:
            return
        try:
            self.fold_observer({
                "trigger": trigger,
                "fold_memory_mode": self.fold_memory_mode,
                "transcript": transcript,
                "memory": memory,
                "pre_fold_input_tokens": self.last_input_token_count,
                "agent_session_id": self.session_id,
            })
        except Exception:
            logging.exception("fold observer failed")

    def _record_folded_session_memory(
        self, trigger: str, memory: dict[str, Any], previous_messages: list[dict],
    ) -> bool:
        record = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "trigger": trigger,
            "fold_memory_mode": self.fold_memory_mode,
            "session_id": self.session_id,
            "fold_number": self._fold_count + 1,
            "pre_fold_input_tokens": self.last_input_token_count,
            "effective_window": self.effective_window,
            "folded_memory_characters": len(format_folded_memory(memory)),
            **memory,
        }
        if self._persist_sessions:
            try:
                record = _sanitize_for_utf8(record)
                save_folded_session_memory(
                    self.session_id, record, workspace=self.workspace,
                    previous_messages=_sanitize_for_utf8(previous_messages),
                )
            except (OSError, ValueError):
                logging.exception("Kept history because the fold could not be saved in session %s", self.session_id)
                return False
        self._folded_session_memories.append(record)
        return True

    def _tool_batches(self) -> list[tuple[list[dict], set[str]]]:
        messages = self._openai_messages if self.use_openai else self._anthropic_messages
        batches = []
        for index, message in enumerate(messages):
            if message.get("role") != "assistant":
                continue
            if self.use_openai:
                calls = message.get("tool_calls") or []
                ids = {call.get("id") for call in calls if isinstance(call, dict) and isinstance(call.get("id"), str)}
                end = index + 1
                while end < len(messages) and messages[end].get("role") == "tool":
                    end += 1
                result_ids = {result.get("tool_call_id") for result in messages[index + 1:end]}
            else:
                ids = self._anthropic_tool_use_ids(message)
                end = min(index + 2, len(messages))
                result_ids = self._anthropic_tool_result_ids(messages[index + 1] if end == index + 2 else None)
            if ids and ids == result_ids:
                batches.append((messages[index:end], ids))
        return batches

    def _protected_tool_ids(self, batches: list[tuple[list[dict], set[str]]], *, keep_latest: bool = True) -> set[str]:
        # A complete batch includes calls and results. Its newest results may still be waiting for delivery.
        protected = set(self._unresolved_tool_results.values())
        if keep_latest and batches:
            protected.update(batches[-1][1])
        return protected

    def _retained_tool_messages(self) -> list[dict]:
        batches = self._tool_batches()
        protected = self._protected_tool_ids(batches, keep_latest=self.is_processing)
        return [message for batch, ids in batches if ids & protected for message in batch]

    def _record_tool_result_state(self, call_id: str, name: str, arguments: object, ok: bool) -> None:
        # A successful retry releases the earlier failure for the same operation.
        operation = json.dumps([name, arguments], sort_keys=True, ensure_ascii=True)
        key = hashlib.sha256(operation.encode("ascii")).hexdigest()
        if ok:
            self._unresolved_tool_results.pop(key, None)
        else:
            self._unresolved_tool_results[key] = call_id

    #多层级压缩流水线
    def _run_compression_pipeline(self)->None:
        protected = self._protected_tool_ids(self._tool_batches())
        if self.use_openai:
            self._budget_tool_results_openai(protected)
            self._snip_stale_results_openai(protected)
            self._microcompact_openai(protected)
        else:
            self._budget_tool_results_anthropic(protected)
            self._snip_stale_results_anthropic(protected)
            self._microcompact_anthropic(protected)

    #第一层级压缩，预算压缩
    def _budget_tool_results_anthropic(self, protected: set[str])->None:
        #计算利用率：utilization = 已用Token / 有效窗口大小。
        utilization = self.last_input_token_count / self.effective_window if self.effective_window else 0
        #如果利用率低于 50%，说明空间还很充裕，直接返回，不做任何处理。
        if utilization < 0.5:
            return
        #动态预算（Budget）：危急状态（>70%）：如果利用率很高，允许单个工具结果保留 15,000 个字符。
        # 警戒状态（50%-70%）：如果利用率中等，只允许保留 30000 个字符。
        budget = 15000 if utilization > 0.7 else 30000

        for msg in self._anthropic_messages:

            #只处理 role 为 "user" 的消息。在工具调用流程中，工具的执行结果通常是以“用户”的身份反馈给模型的。

            if msg.get("role") != "user" or not isinstance(msg.get("content"), list):
                continue
            for block in msg["content"]:
                if (isinstance(block, dict) and block.get("type") == "tool_result"
                        and block.get("tool_use_id") not in protected
                        and isinstance(block.get("content"), str) and len(block["content"]) > budget):
                    #计算保留长度 (keep)：keep = (budget - 80) // 2 这里预留了约 80 个字符的空间给中间的提示语，剩下的长度平分给开头和结尾。
                    keep = (budget - 80) // 2
                    #重组新内容 = 开头部分 + 提示语 + 结尾部分
                    block["content"] = block["content"][:keep] + f"\n\n[... budgeted: {len(block['content']) - keep * 2} chars truncated ...]\n\n" + block["content"][-keep:]

    def _budget_tool_results_openai(self, protected: set[str])->None:
        #计算利用率：utilization = 已用Token / 有效窗口大小。
        utilization = self.last_input_token_count / self.effective_window if self.effective_window else 0
        #如果利用率低于 50%，说明空间还很充裕，直接返回，不做任何处理。
        if utilization < 0.5:
            return
        #动态预算（Budget）：危急状态（>70%）：如果利用率很高，允许单个工具结果保留 15,000 个字符。
        # 警戒状态（50%-70%）：如果利用率中等，只允许保留 30000 个字符。
        budget = 15000 if utilization > 0.7 else 30000

        for msg in self._openai_messages:
            if (msg.get("role") == "tool" and msg.get("tool_call_id") not in protected
                    and isinstance(msg.get("content"), str) and len(msg["content"]) > budget):
                keep = (budget - 80) // 2
                msg["content"] = msg["content"][:keep] + f"\n\n[... budgeted: {len(msg['content']) - keep * 2} chars truncated ...]\n\n" + msg["content"][-keep:]


    #第二级策略：修剪过期的工具执行结果
    def _snip_stale_results_anthropic(self, protected: set[str]) -> None:
        utilization = self.last_input_token_count / self.effective_window if self.effective_window else 0
        if utilization < SNIP_THRESHOLD:
            return
        results = []
        for mindex,  msg in enumerate(self._anthropic_messages):
            if msg.get("role") != "user" or not isinstance(msg.get("content"), list):
                continue

            for bindex, block in enumerate(msg["content"]):
                if isinstance(block, dict) and block.get("type") == "tool_result" and isinstance(block.get("content"), str) and block["content"] != SNIP_PLACEHOLDER:
                    tool_use_id = block.get("tool_use_id")
                    # 对每个 tool_result，通过 tool_use_id 反查它来自哪个工具
                    tool_info = self._find_tool_use_by_id(tool_use_id)
                    if tool_info and tool_info["name"] in SNIPPABLE_TOOLS:
                        results.append({"mindex": mindex, "bindex": bindex, "name": tool_info["name"], "file_path": tool_info.get("input", {}).get("file_path")})

        if len(results) <= KEEP_RECENT_RESULTS:
            return

        to_snip =  set()
        seen_files: dict[str, list[int]] = {}

        for i, r in enumerate(results):
            if r["name"] == "read_file" and r.get("file_path"):
                seen_files.setdefault(r["file_path"], []).append(i)
        #如果一个文件被读取了多次，只保留最后一次读取的结果，把前面几次读取的内容全部标记为“修剪”（Snip）。
        for indices in seen_files.values():
            if len (indices) >1 :
                for j in indices[:-1]:
                    to_snip.add (j)

        snip_before = len(results) - KEEP_RECENT_RESULTS
        for i in range (snip_before):
            to_snip.add(i)

        for idx in to_snip:
            r = results[idx]
            block = self._anthropic_messages[r["mindex"]]["content"][r["bindex"]]
            if block.get("tool_use_id") not in protected:
                block["content"] = SNIP_PLACEHOLDER

    def _snip_stale_results_openai(self, protected: set[str]) -> None:
        utilization = self.last_input_token_count / self.effective_window if self.effective_window else 0
        if utilization < SNIP_THRESHOLD:
            return
        tool_msgs = []
        for i, msg in enumerate(self._openai_messages):
            if msg.get("role") == "tool" and isinstance(msg.get("content"), str) and msg["content"] != SNIP_PLACEHOLDER:
                tool_msgs.append(i)
        if len(tool_msgs) <= KEEP_RECENT_RESULTS:
            return
        snip_count = len(tool_msgs) - KEEP_RECENT_RESULTS
        for i in range(snip_count):
            message = self._openai_messages[tool_msgs[i]]
            if message.get("tool_call_id") not in protected:
                message["content"] = SNIP_PLACEHOLDER

    #微压缩

    #基于“时间”的上下文瘦身策略，
    #如果已经很久没说话了，说明之前的工具执行结果你已经看完了，那就把它们清理掉，腾出空间

    def _microcompact_anthropic(self, protected: set[str]) -> None:
        if not self.last_api_call_time or (time.time() - self.last_api_call_time) < MICROCOMPACT_IDLE_S:
            return

        all_results = []
        for mindex, msg in enumerate(self._anthropic_messages):
            if msg.get("role")!="user" or not isinstance(msg.get("content"), list):
                continue
            for bindex, block in enumerate(msg["content"]):
                if isinstance(block, dict) and block.get("type") == "tool_result" and isinstance(block.get("content"), str) and block["content"] not in (SNIP_PLACEHOLDER, "[Old result cleared]"):
                    all_results.append((mindex, bindex))

        clear_count = len(all_results) - KEEP_RECENT_RESULTS
        for i in range(max(0, clear_count)):
            mi, bi = all_results[i]
            block = self._anthropic_messages[mi]["content"][bi]
            if block.get("tool_use_id") not in protected:
                block["content"] = "[Old result cleared]"

    def _microcompact_openai(self, protected: set[str]) -> None:
        if not self.last_api_call_time or (time.time() - self.last_api_call_time) < MICROCOMPACT_IDLE_S:
            return
        tool_msgs = []
        for i, msg in enumerate(self._openai_messages):
            if msg.get("role") == "tool" and isinstance(msg.get("content"), str) and msg["content"] not in (SNIP_PLACEHOLDER, "[Old result cleared]"):
                tool_msgs.append(i)
        clear_count = len(tool_msgs) - KEEP_RECENT_RESULTS
        for i in range(max(0, clear_count)):
            message = self._openai_messages[tool_msgs[i]]
            if message.get("tool_call_id") not in protected:
                message["content"] = "[Old result cleared]"

    def _find_tool_use_by_id(self, tool_use_id: str) -> dict | None:
        for msg in self._anthropic_messages:
            if msg.get("role") != "assistant" or not isinstance(msg.get("content"), list):
                continue

            for block in msg["content"]:
                if isinstance(block, dict) and block.get("type") == "tool_use" and block.get("id") == tool_use_id:
                    return {"name": block["name"], "input": block.get("input", {})}

    #大结果持久化
    #如果工具返回的结果太大（超过 30KB），不要硬塞进上下文里，而是把它存成一个临时文件。
    # 然后在对话里只留一个‘文件路径’和‘内容预览’。如果模型后面还需要看完整内容，它可以再次调用工具去读取这个文件

    def _persist_large_result(self, tool_name: str, result: str) -> str:
        THRESHOLD = 30 * 1024  # 30 KB
        #转换成字节
        if (len (result.encode())) <= THRESHOLD:
            return result

        root = self._run_artifacts_dir or self.workspace
        directory = (root / "tool-results" if self._run_artifacts_dir else root / ".bear" / "tool-results") / self.session_id
        if self._session_store is not None and self._run_artifacts_dir is None:
            root = self._session_store.artifacts_dir
            directory = root / self.session_id
        preview = result[:4_000]
        try:
            if not directory.resolve().is_relative_to(root):
                raise PermissionError("Tool result directory resolves outside its workspace.")
            directory.mkdir(parents=True, exist_ok=True)
            safe_name = re.sub(r"[^A-Za-z0-9_-]", "-", tool_name)[:60]
            path = directory / f"{uuid.uuid4().hex}-{safe_name}.txt"
            atomic_write_text(path, result)
        except OSError:
            logging.exception("Could not save a tool result in session %s", self.session_id)
            return f"[Result shortened because its output file could not be saved.]\n\n{preview}"
        return f"[Tool output saved to {path}. Use read_file with start_line/end_line to read it.]\n\n{preview}"

    #执行工具入口

    async def _execute_tool_call(self, name: str, inp: dict) -> str:
        return (await self._run_tool_call(name, inp)).text

    def _active_tools(self) -> list[ToolDef]:
        return get_active_tool_definitions(self.tools, self._activated_tools)

    async def _run_tool_call(self, name: str, inp: object) -> ToolResult:
        definition = next((tool for tool in self._active_tools() if tool["name"] == name), None)
        if definition is None:
            return ToolResult(f"Tool not available in this run: {name}", ok=False)
        error = validate_tool_input(definition, inp)
        if error:
            return ToolResult(f"Invalid tool arguments: {error}", ok=False)
        assert isinstance(inp, dict)
        if self._previous_workspace and name in PATH_TOOLS:
            key = "file_path" if name in FILE_WRITE_TOOLS or name == "read_file" else "path"
            if isinstance(inp.get(key), str):
                raw_path = Path(inp[key])
                if raw_path.is_absolute() and raw_path.is_relative_to(self._previous_workspace):
                    inp = {**inp, key: str(raw_path.relative_to(self._previous_workspace))}

        read_roots = (self._run_artifacts_dir,) if self._run_artifacts_dir else ()
        if self._session_store is not None:
            read_roots += tuple(self._session_store.artifacts_dir / value for value in self._artifact_session_ids)
        permission = check_permission(
            name, inp, self.permission_mode, self._plan_file_path, workspace=self.workspace,
            trust_project=self._trust_project, read_roots=read_roots,
        )
        if permission["action"] == "deny":
            return ToolResult(f"Action denied: {permission['message']}", ok=False)
        approved_path = permission.get("path")
        if self._tool_path_guard is not None and approved_path is not None:
            if reason := self._tool_path_guard(name, approved_path):
                return ToolResult(f"Action denied: {reason}", ok=False)
        if self._show_console:
            print_tool_call(name, inp)
        if permission["action"] == "confirm":
            if not await self._confirm_dangerous(permission["message"]):
                return ToolResult("User denied this action.", ok=False)
            current_permission = check_permission(
                name, inp, self.permission_mode, self._plan_file_path, workspace=self.workspace,
                trust_project=self._trust_project, read_roots=read_roots,
            )
            if current_permission["action"] == "deny" or current_permission.get("path") != permission.get("path"):
                return ToolResult("Permission or path changed before the tool could run.", ok=False)
        if self._aborted:
            return ToolResult("Tool call skipped because the request was interrupted.", ok=False)
        try:
            result = await self._dispatch_tool_call(name, inp, permission.get("path"), read_roots)
        except Exception as exc:
            return ToolResult(f"Error executing {name}: {exc}", ok=False)
        return ToolResult(self._persist_large_result(name, _safe_utf8_text(result.text)), result.ok, result.terminal)

    async def _dispatch_tool_call(
        self, name: str, inp: dict, approved_path: Path | None, read_roots: tuple[Path, ...],
    ) -> ToolResult:
        if name == "compact_context":
            text = await self._execute_compact_context_tool(inp)
            return ToolResult(text, ok=self._context_cleared)
        if name in ("enter_plan_mode", "exit_plan_mode"):
            return ToolResult(await self._execute_plan_mode_tool(name))
        if name == "agent":
            return await self._execute_agent_tool(inp)
        if name == "skill":
            return await self._execute_skill_tool(inp)
        if self._mcp_manager.is_mcp_tool(name):
            return await self._mcp_manager.call_tool(name, inp)
        if name == "tool_search":
            query = inp["query"].strip().casefold()
            if not query:
                return ToolResult("Provide a tool name or search term.", ok=False)
            matches = [
                tool for tool in self.tools if tool.get("deferred")
                and (query in tool["name"].casefold() or query in tool.get("description", "").casefold())
            ]
            self._activated_tools.update(tool["name"] for tool in matches)
            return ToolResult(json.dumps(get_active_tool_definitions(matches, self._activated_tools), ensure_ascii=False))
        if handler := self._tool_handlers.get(name):
            return await handler(inp)
        result = await execute_tool_result(
            name, inp, self._read_file_state, workspace=self.workspace, approved_path=approved_path,
            plan_file=Path(self._plan_file_path) if self._plan_file_path else None, read_roots=read_roots,
        )
        if result.ok and (
            name in {"skill_create", "skill_evolve"}
            or (name in {"edit_file", "write_file"} and approved_path is not None
                and is_project_memory_file(approved_path, self.workspace))
        ):
            self._refresh_runtime_system_prompt(rebuild_base=True)
        return result

    async def _execute_compact_context_tool(self, inp: dict) -> str:
        if not self.enable_folding:
            return "Context folding is disabled for this run. Continue without compacting."
        if self._fold_limit_reached():
            return f"Context folding limit reached ({self.max_fold_limit}). Continue without compacting."
        reason = str(inp.get("reason") or "").strip()
        compacted = await self._compact_conversation(trigger="tool")
        if not compacted:
            return "Context was not compacted. Check the conversation length and fold storage."
        self._context_cleared = True
        suffix = f"\nReason: {reason}" if reason else ""
        return (
            "Context compacted into structured session memory. "
            "Continue from the folded memory now present in the conversation context."
            f"{suffix}"
        )


    async def _execute_skill_tool(self, inp: dict) -> ToolResult:
        from .skills import execute_skill

        result = execute_skill(inp["skill_name"], inp.get("args", ""))
        if not result:
            return ToolResult(f"Unknown skill: {inp['skill_name']}", ok=False)
        if result["context"] != "fork":
            return ToolResult(f'[Skill "{inp["skill_name"]}" activated]\n\n{result["prompt"]}')

        permitted = result.get("allowed_tools")
        tools = [tool for tool in self.tools if permitted is None or tool["name"] in permitted]
        return await self._run_child(
            "skill-fork", inp["skill_name"], inp.get("args") or "Execute this skill task.",
            result["prompt"], tools,
        )

    async def _execute_plan_mode_tool(self, name):
        if name == "enter_plan_mode":
            if self.permission_mode == "plan":
                return "Already in plan mode."
            self._pre_plan_mode = self.permission_mode
            self.permission_mode = "plan"
            self._plan_file_path =  self._generate_plan_file_path()
            self._system_prompt = self._base_system_prompt + self._build_plan_mode_prompt()
            if self.use_openai and self._openai_messages:
                self._openai_messages[0]["content"] = self._system_prompt
            print_info("Entered plan mode (read-only). Plan file: " + self._plan_file_path)
            return f"Entered plan mode. You are now in read-only mode.\n\nYour plan file: {self._plan_file_path}\nWrite your plan to this file. This is the only file you can edit.\n\nWhen your plan is complete, call exit_plan_mode."
        if name == "exit_plan_mode":
            if self.permission_mode != "plan":
                return "Not in plan mode."
            plan_content = "(No plan file found)"
            path = Path(self._plan_file_path) if self._plan_file_path else None
            if path is not None and path.is_file() and path.resolve() == path and path.is_relative_to(self.workspace):
                try:
                    plan_content = path.read_text(encoding="utf-8-sig")
                except Exception as exc:
                    plan_content = f"(Unable to read plan file: {exc})\n\nPlan file: {self._plan_file_path}"
            # 交互式审批流程（如果有审批函数）
            if self._plan_approval_fn:
                result = await self._plan_approval_fn(plan_content)
                choice = result.get("choice", "manual-execute")

                if choice =="keep-planning":
                    feedback = result.get("feedback") or "Please revise the plan."
                    return (
                        f"User rejected the plan and wants to keep planning.\n\n"
                        f"User feedback: {feedback}\n\n"
                        f"Please revise your plan based on this feedback. When done, call exit_plan_mode again."
                    )

                if choice == "plan-only":
                    self._aborted = True
                    return (
                        f"Plan completed. One-shot plan mode does not execute changes.\n\n"
                        f"Plan file: {self._plan_file_path}\n\n"
                        f"## Plan:\n{plan_content}"
                    )

                if choice == "clear-and-execute":
                    target_mode = "acceptEdits"
                elif choice == "execute":
                    target_mode = "acceptEdits"
                else:  # manual-execute
                    target_mode = "default"

                #离开计划模式
                self.permission_mode = target_mode
                self._pre_plan_mode = None
                saved_plan_path = self._plan_file_path
                self._plan_file_path = None
                self._system_prompt = self._base_system_prompt
                self._refresh_runtime_system_prompt()
                if self.use_openai and self._openai_messages:
                    self._openai_messages[0]["content"] = self._system_prompt

                if choice == "clear-and-execute":
                    self._clear_history_keep_system()
                    self._context_cleared = True
                    print_info(f"Plan approved. Context cleared, executing in {target_mode} mode.")
                    return (
                        f"User approved the plan. Context was cleared. Permission mode: {target_mode}\n\n"
                        f"Plan file: {saved_plan_path}\n\n"
                        f"## Approved Plan:\n{plan_content}\n\n"
                        f"Proceed with implementation."
                    )
                print_info(f"Plan approved. Executing in {target_mode} mode.")
                return (
                    f"User approved the plan. Permission mode: {target_mode}\n\n"
                    f"## Approved Plan:\n{plan_content}\n\n"
                    f"Proceed with implementation."
                )
            return "Plan mode remains active until the caller explicitly approves execution."

        return f"Unknown plan mode tool: {name}"

    def _clear_history_keep_system(self) -> None:
        """清空历史信息，但是保留系统prompt."""
        self._anthropic_messages = []
        self._openai_messages = []
        if self.use_openai:
            self._openai_messages.append({"role": "system", "content": self._system_prompt})
        self.last_input_token_count = 0
        self._fold_last_time = 0.0
        self._fold_count = 0
        self._tool_error_streak = 0
        self._unresolved_tool_results.clear()
        self._same_tool_repeat_count = 0
        self._last_tool_name = ""

    async def _execute_agent_tool(self, inp: dict) -> ToolResult:
        agent_type = inp.get("type", "general")
        config = get_sub_agent_config(agent_type)
        return await self._run_child(
            agent_type, inp.get("description", "sub-agent task"), inp["prompt"],
            config["system_prompt"], config["tools"],
        )

    async def _run_child(
        self, kind: str, description: str, prompt: str, system_prompt: str, requested_tools: list[ToolDef],
    ) -> ToolResult:
        if self.is_sub_agent:
            return ToolResult("Sub-agents cannot spawn another sub-agent.", ok=False)
        budget = self._check_budget()
        if budget["exceeded"]:
            return ToolResult(f"Sub-agent skipped: {budget['reason']}", ok=False)

        parent_tools = {tool["name"]: tool for tool in self._active_tools()}
        tools = [
            parent_tools[tool["name"]] for tool in requested_tools if tool["name"] in parent_tools
            and tool["name"] not in {"agent", "enter_plan_mode", "exit_plan_mode"}
            and not tool["name"].startswith("mcp__")
        ]
        cost = self._get_current_cost_usd()
        child = Agent(
            model=self.model, api_base=self._api_base, anthropic_base_url=self._anthropic_base_url,
            api_key=self._api_key, api_protocol=self.api_protocol, thinking=self.thinking,
            custom_system_prompt=system_prompt, custom_tools=tools, is_sub_agent=True,
            confirm_fn=self.confirm_fn, permission_mode=self.permission_mode, trust_project=self._trust_project,
            max_cost_usd=self.max_cost_usd - cost if self.max_cost_usd is not None and cost is not None else None,
            max_turns=self.max_turns - self.current_turns if self.max_turns is not None else None,
            enable_folding=self.enable_folding, max_fold_limit=self.max_fold_limit,
            fold_memory_mode=self.fold_memory_mode, auto_compact_threshold=self.auto_compact_threshold,
            enable_memory_prefetch=False, enable_mcp=False, persist_sessions=False,
            run_artifacts_dir=self._run_artifacts_dir, workspace=self.workspace, enable_online_evolution=False,
            tool_path_guard=self._tool_path_guard, run_observer=self._run_observer, fold_observer=self.fold_observer,
            quiet=self._quiet,
        )
        if self._show_console:
            print_sub_agent_start(kind, description)
        success = False
        try:
            result = await child.run_once(prompt)
            success = bool(result.get("text")) and not child._aborted
            return ToolResult(result.get("text") or "(Sub-agent produced no output)", ok=success)
        except Exception as exc:
            return ToolResult(f"Sub-agent error: {exc}", ok=False)
        finally:
            self.total_input_tokens += child.total_input_tokens
            self.total_output_tokens += child.total_output_tokens
            self.side_input_tokens += child.side_input_tokens
            self.side_output_tokens += child.side_output_tokens
            self.current_turns += child.current_turns
            await child.aclose()
            if self._show_console:
                print_sub_agent_end(kind, description, success=success)

    async def _recall_memory_context(self, query: str) -> str:
        if self.is_sub_agent or not self.enable_memory_prefetch or self._check_budget(include_turns=False)["exceeded"]:
            return ""
        side_query = self._build_side_query()
        if side_query is None:
            return ""
        try:
            prefetch = start_memory_prefetch(
                query, side_query, self._already_surfaced_memories, self._session_memory_bytes, self.workspace,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            logging.warning("Could not start memory recall: %s", exc)
            return ""
        if prefetch is None:
            return ""
        try:
            memories = await asyncio.wait_for(prefetch.task, timeout=2.5)
        except TimeoutError:
            return ""
        selected = []
        for memory in memories:
            block_bytes = len(format_memories_for_injection([memory]).encode("utf-8")) + 2
            if self._session_memory_bytes + block_bytes > MAX_SESSION_MEMORY_BYTES:
                continue
            self._already_surfaced_memories.add(memory.path)
            self._session_memory_bytes += block_bytes
            selected.append(memory)
        return format_memories_for_injection(selected)

    def _start_model_request(self) -> bool:
        budget = self._check_budget(include_turns=False)
        if budget["exceeded"]:
            if self._show_console:
                print_info(f"Budget exceeded: {budget['reason']}")
            return False
        if self._show_console:
            start_spinner("Waiting for reply")
        return True

    @contextmanager
    def _trace_model_request(self, kind: str):
        if self._run_observer is None:
            yield {}
            return
        started = time.monotonic()
        trace = {"request_id": uuid.uuid4().hex, "agent_session_id": self.session_id, "kind": kind,
                 "tool_batches": self.current_turns, "protocol": self.api_protocol}
        self._run_observer({"event": "model_request", **trace})
        try:
            yield trace
        except asyncio.CancelledError:
            trace["status"] = "interrupted"
            raise
        except Exception as exc:
            trace.update(status="failed", error=type(exc).__name__)
            if isinstance(code := getattr(exc, "status_code", None), int):
                trace["http_status"] = code
            raise
        else:
            trace["status"] = "complete"
        finally:
            self._run_observer({"event": "model_response", "elapsed_seconds": round(time.monotonic() - started, 3), **trace})

    def _observe_model_retry(self, event: dict) -> None:
        if self._run_observer is not None:
            self._run_observer({**event, "agent_session_id": self.session_id, "request_id": self._active_stream_request})

    async def _execute_tool_batch(
        self, calls: list[tuple[str, str, object]], results: dict[str, ToolResult], *, request_id: str | None = None,
    ) -> bool:
        budget = self._check_budget()
        if budget["exceeded"]:
            if self._show_console:
                print_info(f"Budget exceeded: {budget['reason']}")
            results.update(
                (call_id, ToolResult(f"Tool execution skipped: {budget['reason']}", ok=False))
                for call_id, _, _ in calls
            )
            return False
        self.current_turns += 1
        for call_id, name, arguments in calls:
            if self._aborted or self._context_cleared:
                break
            budget = self._check_budget(include_turns=False)
            if budget["exceeded"]:
                result = ToolResult(f"Tool execution skipped: {budget['reason']}", ok=False)
            elif name == "compact_context" and len(calls) > 1:
                result = ToolResult("Request compact_context separately after receiving this batch's results.", ok=False)
            else:
                result = await self._run_tool_call(name, arguments)
                self._record_tool_result_state(call_id, name, arguments, result.ok)
            results[call_id] = result
            if self._run_observer is not None:
                self._run_observer({"event": "tool_result", "agent_session_id": self.session_id,
                                    "request_id": request_id, "call_id": call_id, "tool": name, "ok": result.ok,
                                    "terminal": result.terminal})
            if self._show_console:
                print_tool_result(name, result.text, ok=result.ok)
            self._record_tool_outcome(name, result.ok)
        if any(result.ok and result.terminal for result in results.values()):
            self._turn_status = "completed"
            return False
        return True

    async def _chat_anthropic(self, user_message: str, *, memory_query: str | None = None) -> None:
        self._anthropic_messages = self._normalize_anthropic_messages(self._anthropic_messages)
        memories = await self._recall_memory_context(memory_query if memory_query is not None else user_message)
        self._append_message({"role": "user", "content": user_message + ("\n\n" + memories if memories else "")})

        while not self._aborted:
            await self._check_and_compact()
            self._run_compression_pipeline()
            if not self._start_model_request():
                break
            try:
                with self._trace_model_request("agent_loop") as trace:
                    self._active_stream_request = trace.get("request_id")
                    response = await self._call_anthropic_stream()
                    trace.update(tokens={"input": response.usage.input_tokens, "output": response.usage.output_tokens},
                                 stop_reason=getattr(response, "stop_reason", None))
            finally:
                self._active_stream_request = None
                if self._show_console:
                    stop_spinner()
            self.last_api_call_time = time.time()
            self.total_input_tokens += response.usage.input_tokens
            self.total_output_tokens += response.usage.output_tokens
            self.last_input_token_count = response.usage.input_tokens

            stop_reason = getattr(response, "stop_reason", None)
            content = [self._block_to_dict(block) for block in response.content]
            uses = [block for block in content if block["type"] == "tool_use"]
            calls = [(block["id"], block["name"], block["input"]) for block in uses]
            if stop_reason in {"max_tokens", "model_context_window_exceeded", "refusal", "pause_turn"}:
                text_blocks = [block for block in content if block["type"] == "text"]
                if text_blocks:
                    self._append_message({"role": "assistant", "content": text_blocks})
                if self._show_console:
                    print_info(f"Model stopped early: {stop_reason}.")
                break
            if not content or (calls and not self._unique_tool_call_ids([call[0] for call in calls])):
                raise RuntimeError("The model returned an invalid response.")
            self._append_message({"role": "assistant", "content": content})
            if not calls:
                self._turn_status = "completed"
                if self._show_console:
                    self.show_cost()
                break

            results: dict[str, ToolResult] = {}
            try:
                continue_tools = await self._execute_tool_batch(calls, results, request_id=trace.get("request_id"))
            finally:
                self._finish_anthropic_tool_batch(calls, results)
            self._refresh_runtime_system_prompt()
            if not continue_tools:
                break

    @staticmethod
    def _unique_tool_call_ids(ids: list[object]) -> bool:
        return all(isinstance(call_id, str) and bool(call_id) for call_id in ids) and len(set(ids)) == len(ids)

    def _finish_anthropic_tool_batch(
        self, calls: list[tuple[str, str, object]], results: dict[str, ToolResult],
    ) -> None:
        output = []
        for call_id, _, _ in calls:
            result = results.get(call_id, ToolResult("Tool execution skipped because the request was interrupted.", ok=False))
            output.append({"type": "tool_result", "tool_use_id": call_id, "content": result.text, "is_error": not result.ok})
        self._record_message({"role": "user", "content": output})
        if self._context_cleared:
            self._context_cleared = False
            if results:
                self._anthropic_messages.append({"role": "user", "content": list(results.values())[-1].text})
            return
        self._anthropic_messages.append({"role": "user", "content": output})

    @staticmethod
    def _block_to_dict(block) -> dict:
        if block.type == "text":
            return {"type": "text", "text": _safe_utf8_text(block.text)}
        if block.type == "tool_use":
            raw_input = dict(block.input) if hasattr(block.input, 'items') else block.input
            return {"type": "tool_use", "id": _safe_utf8_text(block.id), "name": _safe_utf8_text(block.name), "input": _sanitize_for_utf8(raw_input)}
        if block.type in {"thinking", "redacted_thinking"}:
            return block.model_dump(exclude_none=True)
        # Fallback
        return {"type": _safe_utf8_text(block.type)}

    async def _call_anthropic_stream(self):
        emitted_text = False

        async def request():
            nonlocal emitted_text
            max_output = _get_max_output_tokens(self.model)
            params: dict[str, Any] = {
                "model": self.model,
                "max_tokens": max_output,
                "system": _safe_utf8_text(self._system_prompt),
                "messages": _sanitize_for_utf8(self._anthropic_messages),
            }
            if tools := self._active_tools():
                params["tools"] = _sanitize_for_utf8(tools)
            if self._deepseek_api:
                params["thinking"] = {"type": "disabled" if self._thinking_mode == "disabled" else "enabled"}
            elif self._thinking_mode == "adaptive":
                params["thinking"] = {"type": "adaptive"}
            elif self._thinking_mode == "enabled":
                params["thinking"] = {"type": "enabled", "budget_tokens": max_output - 1}

            answer_started = False
            thinking_started = False
            async with self._anthropic_client.messages.stream(**params) as stream:
                async for event in stream:
                    if event.type != "content_block_delta":
                        continue
                    delta = event.delta
                    if getattr(delta, "type", None) == "text_delta":
                        if not answer_started:
                            if self._show_console:
                                stop_spinner()
                            self._emit_text("\n")
                            answer_started = True
                        emitted_text = True
                        self._emit_text(delta.text)
                    elif getattr(delta, "type", None) == "thinking_delta" and self.thinking and self._output_buffer is None and not self._quiet:
                        if not thinking_started:
                            stop_spinner()
                            print_assistant_text("\n  [thinking] ")
                            thinking_started = True
                        emitted_text = True
                        print_assistant_text(delta.thinking)
                return await stream.get_final_message()

        return await _with_retry(request, can_retry=lambda: not emitted_text, observer=self._observe_model_retry,
                                 show_retry=not self._quiet)

    async def _chat_openai(self, user_message: str, *, memory_query: str | None = None) -> None:
        self._openai_messages = self._normalize_openai_messages(self._openai_messages)
        memories = await self._recall_memory_context(memory_query if memory_query is not None else user_message)
        self._append_message({"role": "user", "content": user_message + ("\n\n" + memories if memories else "")})

        while not self._aborted:
            await self._check_and_compact()
            self._run_compression_pipeline()
            if not self._start_model_request():
                break
            try:
                with self._trace_model_request("agent_loop") as trace:
                    self._active_stream_request = trace.get("request_id")
                    response = await self._call_openai_stream()
                    usage = response.get("usage") or {}
                    choices = response.get("choices") or []
                    trace.update(tokens={"input": usage.get("prompt_tokens"), "output": usage.get("completion_tokens")},
                                 stop_reason=choices[0].get("finish_reason") if choices else None)
            finally:
                self._active_stream_request = None
                if self._show_console:
                    stop_spinner()
            self.last_api_call_time = time.time()
            if usage := response.get("usage"):
                self.total_input_tokens += usage["prompt_tokens"]
                self.total_output_tokens += usage["completion_tokens"]
                self.last_input_token_count = usage["prompt_tokens"]

            choices = response.get("choices") or []
            if not choices or not isinstance(choices[0].get("message"), dict):
                raise RuntimeError("The model returned no assistant message.")
            choice = choices[0]
            message = choice["message"]
            finish_reason = choice.get("finish_reason")
            if finish_reason in {"length", "content_filter"}:
                if message.get("content"):
                    self._append_message({"role": "assistant", "content": message["content"]})
                if self._show_console:
                    print_info(f"Model stopped early: {finish_reason}.")
                break

            calls = []
            for tool_call in message.get("tool_calls") or []:
                function = tool_call.get("function") or {}
                try:
                    arguments = json.loads(function["arguments"]) if tool_call.get("type") == "function" else None
                except (KeyError, TypeError, ValueError):
                    arguments = None
                calls.append((tool_call.get("id"), function.get("name", ""), arguments))
            if calls and not self._unique_tool_call_ids([call[0] for call in calls]):
                raise RuntimeError("The model returned missing or repeated tool call IDs.")
            self._append_message(message)
            if not calls:
                self._turn_status = "completed"
                if self._show_console:
                    self.show_cost()
                break

            results: dict[str, ToolResult] = {}
            try:
                continue_tools = await self._execute_tool_batch(calls, results, request_id=trace.get("request_id"))
            finally:
                self._finish_openai_tool_batch(calls, results)
            self._refresh_runtime_system_prompt()
            if not continue_tools:
                break

    def _finish_openai_tool_batch(
        self, calls: list[tuple[str, str, object]], results: dict[str, ToolResult],
    ) -> None:
        output = []
        for call_id, _, _ in calls:
            result = results.get(call_id, ToolResult("Tool execution skipped because the request was interrupted.", ok=False))
            message = {"role": "tool", "tool_call_id": call_id, "content": result.text}
            self._record_message(message)
            output.append(message)
        if self._context_cleared:
            self._context_cleared = False
            if results:
                self._openai_messages.append({"role": "user", "content": list(results.values())[-1].text})
            return
        self._openai_messages.extend(output)

    async def _call_openai_stream(self) -> dict:
        emitted_text = False

        async def _do():
            nonlocal emitted_text
            params: dict[str, Any] = {
                "model": self.model,
                "messages": _sanitize_for_utf8(self._openai_messages),
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if self._deepseek_api:
                params["extra_body"] = {"thinking": {"type": self._thinking_mode}}
                if self._thinking_mode == "disabled":
                    for message in params["messages"]:
                        message.pop("reasoning_content", None)
            if tools := self._active_tools():
                params["tools"] = _sanitize_for_utf8(_to_openai_tools(tools))
            stream = await self._openai_client.chat.completions.create(**params)

            content = ""
            first_text = True
            reasoning: list[str] = []
            tool_calls: dict[int, dict] = {}
            finish_reason = ""
            usage = None

            async with stream:
                async for chunk in stream:
                    if chunk.usage:
                        usage = {
                            "prompt_tokens": chunk.usage.prompt_tokens,
                            "completion_tokens": chunk.usage.completion_tokens,
                        }
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    delta = choice.delta
                    if self._deepseek_api and self._thinking_mode != "disabled" and (
                        reasoning_delta := getattr(delta, "reasoning_content", None)
                    ):
                        if self._output_buffer is None and not self._quiet:
                            if not reasoning:
                                stop_spinner()
                                print_assistant_text("\n  [thinking] ")
                            emitted_text = True
                            print_assistant_text(reasoning_delta)
                        reasoning.append(_safe_utf8_text(reasoning_delta))
                    if delta and delta.content:
                        if first_text:
                            if self._show_console:
                                stop_spinner()
                            self._emit_text("\n")
                            first_text = False
                        emitted_text = True
                        self._emit_text(delta.content)
                        content += _safe_utf8_text(delta.content)
                    if delta and delta.tool_calls:
                        for tc in delta.tool_calls:
                            item = tool_calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                            if tc.id:
                                item["id"] = _safe_utf8_text(tc.id)
                            if tc.function and tc.function.name:
                                item["name"] = _safe_utf8_text(tc.function.name)
                            if tc.function and tc.function.arguments:
                                item["arguments"] += _safe_utf8_text(tc.function.arguments)
                    if choice.finish_reason:
                        finish_reason = choice.finish_reason

            if not finish_reason:
                raise RuntimeError("Incomplete model response: the stream closed before its finish marker.")

            assembled = None
            if tool_calls:
                assembled = [
                    {"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}}
                    for _, tc in sorted(tool_calls.items())
                ]

            message = {"role": "assistant", "content": content or None, "tool_calls": assembled}
            if reasoning:
                message["reasoning_content"] = "".join(reasoning)
            return {"choices": [{"message": message, "finish_reason": finish_reason}], "usage": usage}

        return await _with_retry(_do, can_retry=lambda: not emitted_text, observer=self._observe_model_retry,
                                 show_retry=not self._quiet)

    async def _confirm_dangerous(self, command: str) -> bool:
        print_confirmation(command)
        if self.confirm_fn:
            return await self.confirm_fn(command)
        return False
