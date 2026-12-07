"""MCP client for trusted stdio servers."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .tools import ToolResult, stop_subprocess, subprocess_environment
from .ui import print_error, print_info


REQUEST_TIMEOUT = 30.0
HANDSHAKE_TIMEOUT = 15.0
MAX_MESSAGE_BYTES = 1024 * 1024


class McpConnection:
    def __init__(
        self, server_name: str, command: str, args: list[str], env: dict[str, str], workspace: Path,
    ) -> None:
        self.server_name = server_name
        self.command = command
        self.args = args
        self.env = env
        self.workspace = workspace
        self._process: asyncio.subprocess.Process | None = None
        self._next_id = 1
        self._pending: dict[int, asyncio.Future] = {}
        self._reader_task: asyncio.Task | None = None
        self._stderr_task: asyncio.Task | None = None

    async def connect(self) -> None:
        env = subprocess_environment(self.env)
        command = self.command
        if os.name == "nt" and Path(command).name == command:
            command = shutil.which(command, path=env.get("PATH")) or command
        process = await asyncio.create_subprocess_exec(
            command, *self.args, cwd=self.workspace, env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            limit=MAX_MESSAGE_BYTES,
            **({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}),
        )
        self._process = process
        self._reader_task = asyncio.create_task(self._read_loop(process))
        self._stderr_task = asyncio.create_task(self._drain_stderr(process))

    async def _read_loop(self, process: asyncio.subprocess.Process) -> None:
        assert process.stdout is not None
        error = RuntimeError(f"MCP server '{self.server_name}' disconnected.")
        try:
            while line := await process.stdout.readline():
                try:
                    message = json.loads(line)
                except (UnicodeError, ValueError):
                    continue
                if not isinstance(message, dict):
                    continue
                message_id = message.get("id")
                if type(message_id) is not int or "method" in message:
                    continue
                future = self._pending.pop(message_id, None)
                if future is None or future.done():
                    continue
                if "error" in message:
                    detail = message["error"]
                    reason = detail.get("message") if isinstance(detail, dict) else ""
                    future.set_exception(RuntimeError(f"MCP tool error: {str(reason)[:500]}"))
                else:
                    future.set_result(message.get("result"))
        except (OSError, ValueError) as exc:
            error = RuntimeError(f"MCP response stream failed: {type(exc).__name__}")
        finally:
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(error)
            self._pending.clear()

    @staticmethod
    async def _drain_stderr(process: asyncio.subprocess.Process) -> None:
        assert process.stderr is not None
        while await process.stderr.read(16_384):
            pass

    async def _send_request(
        self, method: str, params: dict | None = None, *, timeout: float = REQUEST_TIMEOUT,
    ) -> Any:
        process = self._process
        if process is None or process.stdin is None or self._reader_task is None or self._reader_task.done():
            raise RuntimeError(f"MCP server '{self.server_name}' is not connected.")
        request_id = self._next_id
        self._next_id += 1
        message = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}}
        payload = (json.dumps(message) + "\n").encode("utf-8")
        if len(payload) > MAX_MESSAGE_BYTES:
            raise ValueError("MCP request exceeds the message size limit.")
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        try:
            async with asyncio.timeout(timeout):
                process.stdin.write(payload)
                await process.stdin.drain()
                return await future
        except TimeoutError:
            raise TimeoutError(f"MCP request {method} timed out after {timeout:g} seconds.") from None
        finally:
            self._pending.pop(request_id, None)
            if not future.done():
                future.cancel()
            elif not future.cancelled():
                future.exception()

    async def initialize(self) -> None:
        info = await self._send_request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "BearCode", "version": "1.0.0"},
        }, timeout=HANDSHAKE_TIMEOUT)
        if not isinstance(info, dict) or not isinstance(info.get("protocolVersion"), str):
            raise RuntimeError("MCP server returned an invalid initialization response.")
        assert self._process is not None and self._process.stdin is not None
        notification = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        self._process.stdin.write((json.dumps(notification) + "\n").encode("utf-8"))
        await asyncio.wait_for(self._process.stdin.drain(), HANDSHAKE_TIMEOUT)

    async def list_tools(self) -> list[dict]:
        tools = []
        params = {}
        seen = set()
        for _ in range(16):
            result = await self._send_request("tools/list", params, timeout=HANDSHAKE_TIMEOUT)
            if not isinstance(result, dict) or not isinstance(result.get("tools"), list):
                raise RuntimeError("MCP server returned an invalid tool list.")
            for tool in result["tools"]:
                if isinstance(tool, dict) and isinstance(tool.get("name"), str) and tool["name"]:
                    tools.append(tool)
            cursor = result.get("nextCursor")
            if not cursor:
                return tools
            if not isinstance(cursor, str) or cursor in seen:
                raise RuntimeError("MCP server returned an invalid tool list cursor.")
            seen.add(cursor)
            params = {"cursor": cursor}
        raise RuntimeError("MCP tool list exceeded the page limit.")

    async def call_tool(self, name: str, args: dict) -> ToolResult:
        result = await self._send_request("tools/call", {"name": name, "arguments": args})
        if not isinstance(result, dict):
            return ToolResult("MCP server returned an invalid tool result.", ok=False)
        content = result.get("content", [])
        text = [
            block["text"] for block in content
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
        ] if isinstance(content, list) else []
        if "structuredContent" in result:
            text.append(json.dumps(result["structuredContent"], ensure_ascii=False))
        if not text:
            text.append("MCP tool returned no text or structured result.")
        return ToolResult("\n".join(text), ok=result.get("isError") is not True)

    async def close(self) -> None:
        process, self._process = self._process, None
        try:
            if process is not None:
                if process.stdin is not None:
                    process.stdin.close()
                try:
                    await asyncio.wait_for(process.wait(), 2)
                except TimeoutError:
                    await stop_subprocess(process)
        finally:
            tasks = [task for task in (self._reader_task, self._stderr_task) if task is not None]
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            self._reader_task = self._stderr_task = None


def _tool_alias(server: str, name: str) -> str:
    value = f"mcp__{server}__{name}"
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", value)
    if cleaned == value and len(value) <= 64:
        return cleaned
    suffix = hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]
    return f"{cleaned[:51]}_{suffix}"


class McpManager:
    def __init__(self, *, workspace: Path | None = None, trust_project: bool = False) -> None:
        self.workspace = (workspace or Path.cwd()).resolve()
        self.trust_project = trust_project
        self._connections: dict[str, McpConnection] = {}
        self._tools: dict[str, tuple[McpConnection, dict]] = {}
        self._connected = False

    async def load_and_connect(self) -> None:
        if self._connected:
            return
        try:
            for name, config in self._load_configs().items():
                connection = McpConnection(name, config["command"], config["args"], config["env"], self.workspace)
                try:
                    async with asyncio.timeout(HANDSHAKE_TIMEOUT):
                        await connection.connect()
                        await connection.initialize()
                        tools = await connection.list_tools()
                except asyncio.CancelledError:
                    await connection.close()
                    raise
                except Exception as exc:
                    await connection.close()
                    print_error(f"MCP connection failed: {name}: {exc}")
                    continue
                self._connections[name] = connection
                for tool in tools:
                    alias = _tool_alias(name, tool["name"])
                    if alias not in self._tools:
                        self._tools[alias] = connection, tool
                print_info(f"MCP connected: {name} ({len(tools)} tools)")
            self._connected = True
        except asyncio.CancelledError:
            await self.disconnect_all()
            raise

    def get_tool_definitions(self) -> list[dict]:
        return [
            {
                "name": alias,
                "description": str(tool.get("description") or f"MCP tool {tool['name']}"),
                "input_schema": tool["inputSchema"] if isinstance(tool.get("inputSchema"), dict)
                else {"type": "object", "properties": {}},
            }
            for alias, (_, tool) in self._tools.items()
        ]

    def is_mcp_tool(self, name: str) -> bool:
        return name in self._tools

    async def call_tool(self, alias: str, args: dict) -> ToolResult:
        entry = self._tools.get(alias)
        if entry is None:
            return ToolResult("MCP tool is not available.", ok=False)
        connection, tool = entry
        return await connection.call_tool(tool["name"], args)

    async def disconnect_all(self) -> None:
        connections = tuple(self._connections.values())
        self._connections.clear()
        self._tools.clear()
        self._connected = False
        if connections:
            await asyncio.gather(*(connection.close() for connection in connections))

    def _load_configs(self) -> dict[str, dict]:
        merged = {}
        paths = [Path.home() / ".bear" / "settings.json"]
        if self.trust_project:
            paths.extend([self.workspace / ".bear" / "settings.json", self.workspace / ".mcp.json"])
        for path in paths:
            if not path.is_file():
                continue
            try:
                if path in paths[1:] and not path.resolve().is_relative_to(self.workspace):
                    raise ValueError("Project configuration must be inside the workspace.")
                raw = json.loads(path.read_text(encoding="utf-8-sig"))
                servers = raw.get("mcpServers", raw) if isinstance(raw, dict) else None
                if not isinstance(servers, dict):
                    raise ValueError("MCP configuration is not an object.")
                for name, config in servers.items():
                    if not isinstance(config, dict) or "command" not in config:
                        continue
                    command, args, env = config["command"], config.get("args", []), config.get("env", {})
                    if not isinstance(command, str) or not command.strip() or not isinstance(args, list) or any(
                        not isinstance(item, str) for item in args
                    ) or not isinstance(env, dict) or any(not isinstance(value, str) for value in env.values()):
                        print_error(f"Invalid MCP server configuration: {name}")
                        continue
                    merged[name] = {"command": command, "args": args, "env": env}
            except (OSError, ValueError) as exc:
                print_error(f"Could not load MCP settings from {path.name}: {type(exc).__name__}")
        return merged

