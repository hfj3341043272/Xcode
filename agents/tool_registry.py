"""Task-local tool registration and provider-independent schemas."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .permissions import WorkspacePermissions


INLINE_TOOL_RESULT_BYTES = 30 * 1024


@dataclass(frozen=True)
class ToolResult:
    text: str
    ok: bool = True
    terminal: bool = False
    evidence: dict[str, Any] | None = None


@dataclass(frozen=True)
class ToolContext:
    permissions: WorkspacePermissions
    read_versions: dict[Path, bytes]
    path: Path | None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Any, ToolContext], Awaitable[ToolResult]]
    path_field: str | None = None
    writes: bool = False


class ToolRegistry:
    def __init__(self, tools: Iterable[ToolSpec] = ()):
        self._tools: dict[str, ToolSpec] = {}
        self.extend(tools)

    def register(self, tool: ToolSpec) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def extend(self, tools: Iterable[ToolSpec]) -> None:
        for tool in tools:
            self.register(tool)

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict]:
        return [{"name": tool.name, "description": tool.description, "input_schema": tool.args_model.model_json_schema()}
                for tool in self._tools.values()]

    def subset(self, names: Iterable[str]) -> ToolRegistry:
        selected = set(names)
        return ToolRegistry(tool for name, tool in self._tools.items() if name in selected)
