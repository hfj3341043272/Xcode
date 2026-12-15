"""The common execution boundary for every model tool call."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import re
from uuid import uuid4

from pydantic import ValidationError

from .model_response import ToolCall, provider_stop
from .permissions import WorkspacePermissions
from .storage import atomic_write_text
from .tool_registry import INLINE_TOOL_RESULT_BYTES, ToolContext, ToolRegistry, ToolResult


class ToolExecutor:
    def __init__(self, permissions: WorkspacePermissions, *, agent_id: str,
                 observer: Callable[[dict], None]):
        self.permissions = permissions
        self.read_versions: dict[Path, bytes] = {}
        self.agent_id = agent_id
        self.observer = observer

    async def execute(self, call: ToolCall, registry: ToolRegistry) -> ToolResult:
        if call.parse_error:
            return ToolResult("Invalid tool arguments: " + call.parse_error, ok=False)
        tool = registry.get(call.name)
        if tool is None:
            return ToolResult(f"Tool not available in this run: {call.name}", ok=False)
        try:
            arguments = tool.args_model.model_validate(call.arguments)
        except ValidationError as exc:
            errors = exc.errors(include_input=False, include_context=False, include_url=False)
            problems = [f"{'.'.join(map(str, err['loc'])) or 'arguments'}: {err['msg']}" for err in errors]
            return ToolResult("Invalid tool arguments: " + "; ".join(problems)[:2000], ok=False)
        try:
            path = getattr(arguments, tool.path_field) if tool.path_field else None
            approved = self.permissions.authorize(tool.name, path, writes=tool.writes)
        except (OSError, RuntimeError, ValueError) as exc:
            return ToolResult(f"Action denied: {exc}", ok=False)
        try:
            result = await tool.handler(arguments, ToolContext(self.permissions, self.read_versions, approved))
        except (OSError, RuntimeError, TypeError, ValueError, re.error) as exc:
            if provider_stop(exc):
                raise
            result = ToolResult(f"Error executing {tool.name}: {exc}", ok=False)
        except Exception as exc:
            if provider_stop(exc):
                raise
            self.observer({"event": "tool_handler_error", "tool": tool.name, "error": type(exc).__name__})
            result = ToolResult(f"The {tool.name} handler failed. Check the task trace.", ok=False)
        text = result.text.encode("utf-8", errors="replace").decode("utf-8")
        delivered = self._archive(tool.name, text)
        if result.evidence is not None:
            self.observer({"event": "tool_evidence", "tool": tool.name, "call_id": call.id,
                           "delivery": "inline" if delivered == text else "preview",
                           **result.evidence})
        return ToolResult(delivered, result.ok, result.terminal)

    def _archive(self, name: str, text: str) -> str:
        if len(text.encode("utf-8")) <= INLINE_TOOL_RESULT_BYTES:
            return text
        preview = text[:4000]
        root = self.permissions.archives
        try:
            if root is None:
                raise OSError("No run archive configured.")
            directory = root / self.agent_id
            if directory.resolve() != directory:
                raise OSError("Archive directories must not be redirected.")
            directory.mkdir(parents=True, exist_ok=True)
            safe_name = re.sub(r"[^a-zA-Z0-9_-]", "-", name)[:60]
            path = directory / f"{uuid4().hex}-{safe_name}.txt"
            atomic_write_text(path, text, replace=False)
        except (OSError, RuntimeError, ValueError) as exc:
            self.observer({"event": "tool_archive_failed", "tool": name, "error": type(exc).__name__})
            return "[Result shortened because its output file could not be saved.]\n\n" + preview
        self.observer({"event": "tool_archive", "tool": name, "path": str(path)})
        return f"[Tool output saved to {path}. Use read_file with start_line/end_line.]\n\n{preview}"
