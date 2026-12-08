#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import codecs
import fnmatch
import hashlib
import json
import locale
import math
import os
import re
import signal
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path

from agents.memory import get_memory_dir, is_project_memory_file, update_memory_index
from agents.storage import atomic_write_bytes

ToolDef = dict  # Anthropic tool schema dict
#权限模式
PermissionMode = str  # "default" | "plan" | "acceptEdits" | "bypassPermissions" | "dontAsk"

READ_TOOLS = {"read_file", "list_files", "grep_search", "compact_context"}
FILE_WRITE_TOOLS = {"write_file", "edit_file"}
EDIT_TOOLS = FILE_WRITE_TOOLS | {"skill_evolve", "skill_create"}
PATH_TOOLS = READ_TOOLS - {"compact_context"} | FILE_WRITE_TOOLS



#工具定义
tool_definitions: list[ToolDef] = [
    {
        "name": "read_file",
        "description": "Read a text file with line numbers. Large files are shown in pages. Set start_line and end_line to continue.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "The path to the file to read"},
                "start_line": {"type": "integer", "minimum": 1, "description": "First line to show, inclusive (default: 1)"},
                "end_line": {"type": "integer", "minimum": 1, "description": "Last line to show, inclusive (default: end of file)"},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write content to a file. Creates the file if it doesn't exist, overwrites if it does.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "The path to the file to write"},
                "content": {"type": "string", "description": "The content to write to the file"},
            },
            "required": ["file_path", "content"],
        },
    },
    {
        "name": "edit_file",
        "description": "Edit a file by replacing an exact string match with new content. The old_string must match exactly (including whitespace and indentation).",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "The path to the file to edit"},
                "old_string": {"type": "string", "description": "The exact string to find and replace"},
                "new_string": {"type": "string", "description": "The string to replace it with"},
            },
            "required": ["file_path", "old_string", "new_string"],
        },
    },
    {
        "name": "list_files",
        "description": "List files matching a glob pattern. Returns matching file paths.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": 'Glob pattern to match files (e.g., "**/*.ts", "src/**/*")'},
                "path": {"type": "string", "description": "Base directory to search from. Defaults to current directory."},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "grep_search",
        "description": "Search for a pattern in files. Returns matching lines with file paths and line numbers.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "The regex pattern to search for"},
                "path": {"type": "string", "description": "Directory or file to search in. Defaults to current directory."},
                "include": {"type": "string", "description": 'File glob pattern to include (e.g., "*.ts", "*.py")'},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "run_shell",
        "description": "Execute a shell command and return its output. Use this for running tests, installing packages, git operations, etc.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The shell command to execute"},
                "timeout": {"type": "number", "description": "Timeout in milliseconds (default: 30000)"},
            },
            "required": ["command"],
        },
    },
    {
        "name": "skill",
        "description": "Invoke a registered skill by name. Skills are prompt templates loaded from .bear/skills/. Returns the skill's resolved prompt to follow.",
        "input_schema": {
            "type": "object",
            "properties": {
                "skill_name": {"type": "string", "description": "The name of the skill to invoke"},
                "args": {"type": "string", "description": "Optional arguments to pass to the skill"},
            },
            "required": ["skill_name"],
        },
    },
    {
        "name": "compact_context",
        "description": "Compact the current conversation context into structured session memory when the context is long, tool results are noisy, or a strategy reset is useful. This preserves task progress, current next steps, and tool-use experience, then continues from the folded memory.",
        "input_schema": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Brief reason for compacting now, such as long context, many tool calls, repeated failures, or strategy change.",
                },
            },
        },
    },
    {
        "name": "skill_evolve",
        "description": "Persist an explicit reusable user correction or workflow preference into an existing skill. Creates a version snapshot before editing the skill.",
        "input_schema": {
            "type": "object",
            "properties": {
                "skill_name": {"type": "string", "description": "The registered skill name to evolve"},
                "lesson": {"type": "string", "description": "Durable reusable rule to add to the skill"},
                "rationale": {"type": "string", "description": "Why this lesson should affect future similar tasks"},
                "target": {
                    "type": "string",
                    "enum": ["active", "project", "user"],
                    "description": "Which skill file to update. Defaults to active.",
                },
            },
            "required": ["skill_name", "lesson"],
        },
    },
    {
        "name": "skill_create",
        "description": "Create a new reusable skill from explicit durable workflow guidance when no suitable existing skill exists.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Concise reusable skill name"},
                "description": {"type": "string", "description": "One-sentence description of what the skill does and when to use it"},
                "instructions": {"type": "string", "description": "Reusable SKILL.md body. Focus on durable method, constraints, and workflow, not one-off task content."},
                "when_to_use": {"type": "string", "description": "Trigger condition for auto-invocation"},
                "target": {
                    "type": "string",
                    "enum": ["project", "user"],
                    "description": "Where to create the skill. Defaults to project.",
                },
                "context": {
                    "type": "string",
                    "enum": ["inline", "fork"],
                    "description": "Skill execution mode. Defaults to inline.",
                },
                "user_invocable": {"type": "boolean", "description": "Whether users can invoke it manually with /<skill>. Defaults to false."},
                "allowed_tools": {"type": "string", "description": "Optional comma-separated allowed tools for fork mode"},
                "evidence": {"type": "string", "description": "Short user-provided evidence showing why this is reusable"},
            },
            "required": ["name", "description", "instructions"],
        },
    },
    {
        "name": "enter_plan_mode",
        "description": "Enter plan mode to switch to a read-only planning phase. In plan mode, you can only read files and write to the plan file.",
        "input_schema": {"type": "object", "properties": {}},
        "deferred": True,
    },
    {
        "name": "exit_plan_mode",
        "description": "Exit plan mode after you have finished writing your plan to the plan file.",
        "input_schema": {"type": "object", "properties": {}},
        "deferred": True,
    },
    {
        "name": "agent",
        "description": "Launch a sub-agent with isolated context. Built-in types are explore, plan and general. Custom types are listed in the system prompt.",
        "input_schema": {
            "type": "object",
            "properties": {
                "description": {"type": "string", "description": "Short (3-5 word) description of the sub-agent's task"},
                "prompt": {"type": "string", "description": "Detailed task instructions for the sub-agent"},
                "type": {"type": "string", "description": "Registered agent type. Default: general."},
            },
            "required": ["description", "prompt"],
        },
    },
    # ─── Tool search (deferred tool loader) ─────────────────────
    {
        "name": "tool_search",
        "description": "Search for available tools by name or keyword. Returns full schema definitions for matching deferred tools so you can use them.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Tool name or search keywords"},
            },
            "required": ["query"],
        },
    },
]





#----------------------工具调用----------------------------

@dataclass(frozen=True)
class ToolResult:
    text: str
    ok: bool = True
    terminal: bool = False


MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_READ_CHARS = 24_000
MAX_PROCESS_BYTES = 512 * 1024
_LINE_BREAK = re.compile(r"\r\n|\n|\r")
_QUOTES = str.maketrans("‘’′“”″", "'''\"\"\"")


def get_active_tool_definitions(
    all_tools: list[ToolDef] | None = None, activated: set[str] | None = None,
) -> list[ToolDef]:
    available = tool_definitions if all_tools is None else all_tools
    return [
        {k: v for k, v in tool.items() if k != "deferred"}
        for tool in available
        if not tool.get("deferred") or tool["name"] in (activated or ())
    ]


def get_deferred_tool_names(all_tools: list[ToolDef] | None = None, activated: set[str] | None = None) -> list[str]:
    available = tool_definitions if all_tools is None else all_tools
    return [tool["name"] for tool in available if tool.get("deferred") and tool["name"] not in (activated or ())]


def _is_protected(path: Path, root: Path) -> bool:
    parts = [part.lower() for part in path.relative_to(root).parts]
    if not parts:
        return False
    name = parts[-1]
    return (
        any(part in {".git", ".venv", ".idea"} for part in parts)
        or (
            (name == ".env" or name.startswith(".env."))
            and name not in {".env.example", ".env.sample", ".env.template"}
        )
        or name == ".mcp.json"
        or (len(parts) >= 2 and parts[-2] == ".bear" and name in {"settings.json", "project-id"})
    )


def _resolve_tool_path(
    raw_path: str, workspace: Path, *, write: bool = False,
    plan_file: Path | None = None, read_roots: tuple[Path, ...] = (),
) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("Provide a non-empty path relative to the workspace or an allowed absolute path.")
    original = Path(raw_path)
    parts = original.parts[1:] if original.anchor else original.parts
    if os.name == "nt" and any(":" in part or (part != ".." and part.endswith((" ", "."))) for part in parts):
        raise ValueError("Use a regular Windows file or directory path.")
    candidate = workspace / original
    path = candidate.resolve()
    if candidate.is_relative_to(workspace) and _is_protected(candidate, workspace):
        raise PermissionError("This workspace file is protected.")
    if plan_file is not None and path == plan_file.absolute() and not candidate.is_symlink():
        return path
    if path.is_relative_to(workspace) and not _is_protected(path, workspace):
        return path
    if not write and any(path.is_relative_to(root) for root in read_roots):
        return path
    memory = get_memory_dir(workspace, create=False).resolve()
    if path == memory and not write:
        return path
    if path.parent == memory and path.suffix.lower() == ".md" and (not write or path.name != "MEMORY.md"):
        return path
    raise PermissionError("Path is outside the allowed workspace or protected. Use a workspace-relative path.")


def _read_bytes(path: Path) -> bytes:
    if not path.is_file():
        raise ValueError("Not a regular file: " + str(path))
    with path.open("rb") as handle:
        data = handle.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"File exceeds the {MAX_FILE_BYTES // (1024 * 1024)} MiB text tool limit.")
    return data


@dataclass(frozen=True)
class _TextFile:
    text: str
    encoding: str
    bom: bytes
    version: bytes

    def encode(self, text: str) -> bytes:
        return self.bom + text.encode(self.encoding)


def _load_text_file(path: Path) -> _TextFile:
    data = _read_bytes(path)
    for bom, encoding in (
        (codecs.BOM_UTF8, "utf-8"), (codecs.BOM_UTF32_LE, "utf-32-le"),
        (codecs.BOM_UTF32_BE, "utf-32-be"), (codecs.BOM_UTF16_LE, "utf-16-le"),
        (codecs.BOM_UTF16_BE, "utf-16-be"),
    ):
        if data.startswith(bom):
            return _TextFile(data[len(bom):].decode(encoding), encoding, bom, hashlib.sha256(data).digest())
    if b"\x00" in data:
        raise ValueError("Binary files cannot be read or edited with the text tools.")
    try:
        text = data.decode("utf-8")
        encoding = "utf-8"
    except UnicodeDecodeError:
        encoding = locale.getpreferredencoding(False)
        text = data.decode(encoding)
    return _TextFile(text, encoding, b"", hashlib.sha256(data).digest())


def _read_file(file: _TextFile, start: int = 1, end: int | None = None) -> str:
    lines = _LINE_BREAK.split(file.text)
    if start > len(lines):
        raise ValueError(f"Start line {start} is past the end of the file ({len(lines)} lines).")
    last = min(len(lines), end if end is not None else len(lines))
    if last < start:
        raise ValueError("end_line must be at least start_line.")
    output = []
    size = 0
    for number in range(start, last + 1):
        line = f"{number:4d} | {lines[number - 1]}"
        if size + len(line) > MAX_READ_CHARS:
            if not output:
                output.append(line[:MAX_READ_CHARS] + " [line truncated]")
                number += 1
            output.append(
                f"[More text starts at line {number}. Total file lines: {len(lines)}.]"
                if number <= len(lines) else f"[End of file. Total file lines: {len(lines)}.]"
            )
            break
        output.append(line)
        size += len(line) + 1
    else:
        if last < len(lines):
            output.append(f"[More text starts at line {last + 1}. Total file lines: {len(lines)}.]")
    return "\n".join(output)


def _replacement_span(text: str, old_string: str) -> tuple[int, int]:
    if not old_string:
        raise ValueError("old_string must not be empty.")
    for source, target in ((text, old_string), (text.translate(_QUOTES), old_string.translate(_QUOTES))):
        pattern = re.compile(r"(?:\r\n|\n|\r)".join(re.escape(part) for part in _LINE_BREAK.split(target)))
        first = pattern.search(source)
        if first:
            if pattern.search(source, first.start() + 1):
                raise ValueError("old_string matches more than once. Include enough surrounding context to make it unique.")
            return first.span()
    raise ValueError("old_string was not found in the file.")


def _match_line_endings(text: str, reference: str) -> str:
    existing = _LINE_BREAK.search(reference)
    return _LINE_BREAK.sub(lambda _: existing.group(), text) if existing else text


def _commit_file(path: Path, data: bytes, expected: bytes | None) -> None:
    def verify() -> None:
        if path.is_symlink() or path.resolve() != path:
            raise ValueError("The file path changed before the edit could be saved.")
        if expected is None:
            if path.exists():
                raise ValueError("A file appeared at this path before the write. Read it before replacing it.")
        elif not path.is_file() or hashlib.sha256(_read_bytes(path)).digest() != expected:
            raise ValueError("The file changed since the last successful read. Read it again before editing.")

    atomic_write_bytes(path, data, verify=verify, replace=expected is not None)


def _visible_files(base: Path, pattern: str, workspace: Path, read_roots: tuple[Path, ...]):
    glob_path = Path(pattern)
    if glob_path.anchor or ".." in glob_path.parts:
        raise ValueError("Glob patterns must stay inside their base directory.")
    if pattern in {"**/*", "**"}:
        hidden_dirs = {".git", ".venv", ".idea", "node_modules", "__pycache__"}

        def walk_files():
            for directory, folders, files in os.walk(base, followlinks=False):
                parent = Path(directory)
                folders[:] = [
                    name for name in folders
                    if name.lower() not in hidden_dirs and (parent / name).resolve() == parent / name
                ]
                yield from (parent / name for name in files)
        paths = walk_files()
    else:
        paths = base.glob(pattern)
    for path in paths:
        if not path.is_file() or path.is_symlink() or "node_modules" in path.parts:
            continue
        try:
            _resolve_tool_path(str(path), workspace, read_roots=read_roots)
        except (OSError, PermissionError, ValueError):
            continue
        yield path


def _list_files(base: Path, pattern: str, workspace: Path, read_roots: tuple[Path, ...]) -> str:
    if not base.is_dir():
        raise ValueError(f"Search directory not found: {base}")
    files = []
    for path in _visible_files(base, pattern, workspace, read_roots):
        if len(files) >= 200:
            files.append("[Stopped after 200 files. Use a narrower pattern to see more.]")
            break
        files.append(path.relative_to(base).as_posix())
    return "\n".join(files) if files else "No files found matching the pattern."


def _grep_search(
    base: Path, pattern: str, include: str | None, workspace: Path, read_roots: tuple[Path, ...],
) -> str:
    if not base.is_file() and not base.is_dir():
        raise ValueError(f"Search path not found: {base}")
    regex = re.compile(pattern)
    paths = (base,) if base.is_file() else _visible_files(base, "**/*", workspace, read_roots)
    matches = []
    for count, path in enumerate(paths, 1):
        if count > 5_000:
            matches.append("[Search stopped after 5000 files. Narrow the search path.]")
            break
        if include and not fnmatch.fnmatch(path.name, include):
            continue
        try:
            text = _load_text_file(path).text
        except (OSError, UnicodeError, ValueError):
            continue
        for number, line in enumerate(_LINE_BREAK.split(text), 1):
            if regex.search(line):
                if len(matches) >= 100:
                    matches.append("[Stopped after 100 matches. Narrow the search.]")
                    return "\n".join(matches)
                matches.append(f"{path}:{number}:{line[:2_000]}")
    return "\n".join(matches) if matches else "No matches found."


def subprocess_environment(extra: dict[str, str] | None = None) -> dict[str, str]:
    inherited = {
        "PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "TMPDIR",
        "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "LANG", "LC_ALL", "LC_CTYPE", "TERM",
    }
    return {**{k: v for k, v in os.environ.items() if k.upper() in inherited}, **(extra or {})}


async def _bounded_output(stream: asyncio.StreamReader) -> str:
    buffer = bytearray()
    omitted = 0
    while chunk := await stream.read(65_536):
        keep = min(len(chunk), MAX_PROCESS_BYTES - len(buffer))
        buffer.extend(chunk[:keep])
        omitted += len(chunk) - keep
    try:
        output = buffer.decode("utf-8")
    except UnicodeDecodeError:
        output = buffer.decode(locale.getpreferredencoding(False), errors="replace")
    if omitted:
        output += f"\n[Output limit reached. {omitted} additional bytes omitted.]"
    return output


async def stop_subprocess(process: asyncio.subprocess.Process) -> None:
    if os.name == "nt":
        system_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        try:
            killer = await asyncio.create_subprocess_exec(
                str(system_root / "System32" / "taskkill.exe"), "/PID", str(process.pid), "/T", "/F",
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            status = await asyncio.wait_for(killer.wait(), 5)
            if status and process.returncode is None:
                process.kill()
        except (OSError, TimeoutError):
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if process.returncode is None:
        try:
            await asyncio.wait_for(process.wait(), 5)
        except TimeoutError:
            pass


async def _run_shell(command: str, timeout: int | float, workspace: Path) -> ToolResult:
    if not command.strip():
        raise ValueError("A command is required.")
    if not math.isfinite(timeout) or not 0 < timeout <= 600_000:
        raise ValueError("Shell timeout must be between 1 and 600000 milliseconds.")
    process = await asyncio.create_subprocess_shell(
        command, cwd=workspace, env=subprocess_environment(),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        **({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}),
    )
    assert process.stdout is not None and process.stderr is not None
    stdout_task = asyncio.create_task(_bounded_output(process.stdout))
    stderr_task = asyncio.create_task(_bounded_output(process.stderr))
    try:
        async with asyncio.timeout(timeout / 1000):
            stdout, stderr = await asyncio.gather(asyncio.shield(stdout_task), asyncio.shield(stderr_task))
            exit_code = await process.wait()
    except (OSError, TimeoutError, asyncio.CancelledError) as error:
        await stop_subprocess(process)
        for task in (stdout_task, stderr_task):
            task.cancel()
        await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
        if not isinstance(error, TimeoutError):
            raise
        return ToolResult(f"Command timed out after {timeout}ms.", ok=False)
    output = stdout + (f"\nStderr:\n{stderr}" if stderr else "")
    if exit_code != 0:
        return ToolResult(f"Command failed (exit code {exit_code}).\n{output}", ok=False)
    return ToolResult(output or "(no output)")


def _load_permission_rules(workspace: Path, *, trust_project: bool) -> tuple[list[str], list[str]]:
    allow: list[str] = []
    deny: list[str] = []
    for path, trusted in (
        (Path.home() / ".bear" / "settings.json", True),
        (workspace / ".bear" / "settings.json", trust_project),
    ):
        if not path.is_file():
            continue
        if not trusted and (path.is_symlink() or not path.resolve().is_relative_to(workspace)):
            continue
        settings = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(settings, dict):
            raise ValueError(f"Invalid settings object: {path.name}")
        permissions = settings.get("permissions", {})
        if not isinstance(permissions, dict):
            raise ValueError(f"Invalid permissions object: {path.name}")
        for key, entries in (("allow", allow), ("deny", deny)):
            if key == "allow" and not trusted:
                continue
            values = permissions.get(key, [])
            if not isinstance(values, list) or any(not isinstance(rule, str) for rule in values):
                raise ValueError(f"Invalid {key} rules: {path.name}")
            entries.extend(values)
    return allow, deny


def _matches_rule(rule: str, tool_name: str, inp: dict, path: Path | None, workspace: Path) -> bool:
    if rule == tool_name:
        return True
    match = re.fullmatch(r"([\w-]+)\((.+)\)", rule)
    if match is None or match[1] != tool_name:
        return False
    pattern = match[2]
    if tool_name == "run_shell":
        command = inp.get("command", "")
        return command.startswith(pattern[:-1]) if pattern.endswith("*") else command == pattern
    if path is None:
        return False
    pattern = os.path.normcase(os.path.normpath(workspace / pattern))
    return fnmatch.fnmatchcase(os.path.normcase(str(path)), pattern)


def validate_tool_input(tool: ToolDef, inp: object) -> str | None:
    if not isinstance(inp, dict):
        return "Tool parameters must be a JSON object."
    schema = tool.get("input_schema") or {}
    required, properties = schema.get("required", []), schema.get("properties", {})
    if not isinstance(required, list) or not isinstance(properties, dict):
        return "Invalid tool schema."
    for name in required:
        if not isinstance(name, str):
            return "Invalid tool schema."
        if name not in inp:
            return f"Missing required parameter: {name}."
    types = {"string": str, "object": dict, "array": list, "boolean": bool, "integer": int, "number": (int, float)}
    for name, value in inp.items():
        field = properties.get(name, schema.get("additionalProperties", True))
        if field is True:
            continue
        if field is False:
            return f"Unexpected parameter: {name}."
        if not isinstance(field, dict):
            return "Invalid tool schema."
        kind = field.get("type")
        expected = types.get(kind) if isinstance(kind, str) else None
        if expected and (not isinstance(value, expected) or (kind in {"number", "integer"} and isinstance(value, bool))):
            return f"Invalid parameter {name}: expected {kind}."
        if isinstance(field.get("enum"), list) and value not in field["enum"]:
            return f"Invalid parameter {name}: expected one of {field['enum']}."
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            minimum, maximum = field.get("minimum", -math.inf), field.get("maximum", math.inf)
            if not isinstance(minimum, (int, float)) or not isinstance(maximum, (int, float)):
                return "Invalid numeric bounds in tool schema."
            if (isinstance(value, float) and not math.isfinite(value)) or value < minimum or value > maximum:
                return f"Invalid parameter {name}: number is outside its allowed range."
    return None


def check_permission(
    tool_name: str, inp: dict, mode: str = "default", plan_file_path: str | None = None,
    *, workspace: Path | None = None, trust_project: bool = False, read_roots: tuple[Path, ...] = (),
) -> dict:
    workspace = (workspace or Path.cwd()).resolve()
    plan_file = Path(plan_file_path) if plan_file_path else None
    try:
        path = None
        if tool_name in PATH_TOOLS:
            key = "file_path" if tool_name in FILE_WRITE_TOOLS | {"read_file"} else "path"
            path = _resolve_tool_path(
                inp.get(key, "." if key == "path" else ""), workspace,
                write=tool_name in FILE_WRITE_TOOLS, plan_file=plan_file, read_roots=read_roots,
            )
        allow, deny = _load_permission_rules(workspace, trust_project=trust_project)
        if any(_matches_rule(rule, tool_name, inp, path, workspace) for rule in deny):
            return {"action": "deny", "message": f"Denied by permission rules: {tool_name}"}
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        return {"action": "deny", "message": str(exc)}

    if mode == "plan" and (tool_name in EDIT_TOOLS | {"run_shell"} or tool_name.startswith("mcp__")):
        if tool_name in FILE_WRITE_TOOLS and plan_file is not None and path == plan_file.absolute():
            return {"action": "allow", "path": path}
        return {"action": "deny", "message": f"Blocked in plan mode: {tool_name}"}
    if mode == "bypassPermissions" or tool_name in READ_TOOLS:
        return {"action": "allow", "path": path}
    if tool_name in EDIT_TOOLS and (mode == "acceptEdits" or any(
        _matches_rule(rule, tool_name, inp, path, workspace) for rule in allow
    )):
        return {"action": "allow", "path": path}
    if tool_name in EDIT_TOOLS | {"run_shell"} or tool_name.startswith("mcp__"):
        if mode == "dontAsk":
            return {"action": "deny", "message": f"Confirmation is required for {tool_name}."}
        if tool_name == "run_shell":
            message = inp.get("command", "")
        elif path is not None:
            message = f"{tool_name}: {path}"
        else:
            target = inp.get("skill_name") or inp.get("name") or ""
            message = f"{tool_name} {target}".strip()
        return {"action": "confirm", "message": message, "path": path}
    return {"action": "allow", "path": path}


async def execute_tool_result(
    name: str, inp: dict, read_file_state: dict[Path, bytes] | None = None, *,
    workspace: Path | None = None, approved_path: Path | None = None,
    plan_file: Path | None = None, read_roots: tuple[Path, ...] = (),
) -> ToolResult:
    workspace = (workspace or Path.cwd()).resolve()
    try:
        path = None
        if name in PATH_TOOLS:
            key = "file_path" if name in FILE_WRITE_TOOLS | {"read_file"} else "path"
            path = _resolve_tool_path(
                inp.get(key, "." if key == "path" else ""), workspace, write=name in FILE_WRITE_TOOLS,
                plan_file=plan_file, read_roots=read_roots,
            )
            if approved_path is not None and path != approved_path:
                raise PermissionError("The resolved path changed after permission was checked.")
        if name == "read_file" and path is not None:
            file = _load_text_file(path)
            result = _read_file(file, start=inp.get("start_line", 1), end=inp.get("end_line"))
            if read_file_state is not None:
                read_file_state[path] = file.version
            return ToolResult(result)
        if name in FILE_WRITE_TOOLS and path is not None:
            file = _load_text_file(path) if path.exists() else None
            if file is not None and read_file_state is not None and read_file_state.get(path) != file.version:
                raise ValueError("Read this file with read_file before writing, or read it again if it changed.")
            if name == "edit_file":
                if file is None:
                    raise ValueError(f"File not found: {path}")
                start, end = _replacement_span(file.text, inp["old_string"])
                removed = file.text[start:end]
                newline_reference = removed if _LINE_BREAK.search(removed) else file.text
                replacement = _match_line_endings(inp["new_string"], newline_reference)
                content = file.text[:start] + replacement + file.text[end:]
                line_no = len(_LINE_BREAK.findall(file.text[:start])) + 1
                diff = "\n".join([f"@@ line {line_no} @@", *("- " + line for line in removed.splitlines()),
                                  *("+ " + line for line in replacement.splitlines())])
                summary = f"Successfully edited {path}\n\n{diff}"
            else:
                content = _match_line_endings(inp["content"], file.text) if file else inp["content"]
                summary = f"Successfully wrote {path}."
            data = file.encode(content) if file else content.encode("utf-8")
            if len(data) > MAX_FILE_BYTES:
                raise ValueError(f"Result exceeds the {MAX_FILE_BYTES // (1024 * 1024)} MiB text tool limit.")
            path.parent.mkdir(parents=True, exist_ok=True)
            _commit_file(path, data, file.version if file else None)
            if read_file_state is not None:
                read_file_state[path] = hashlib.sha256(data).digest()
            if is_project_memory_file(path, workspace):
                try:
                    update_memory_index(workspace)
                except (OSError, ValueError) as exc:
                    summary += f"\nMemory index could not be refreshed: {exc}"
            return ToolResult(summary)
        if name == "list_files" and path is not None:
            return ToolResult(await asyncio.to_thread(_list_files, path, inp["pattern"], workspace, read_roots))
        if name == "grep_search" and path is not None:
            return ToolResult(await asyncio.to_thread(_grep_search, path, inp["pattern"], inp.get("include"), workspace, read_roots))
        if name == "run_shell":
            return await _run_shell(inp["command"], inp.get("timeout", 30_000), workspace)
        if name == "skill_evolve":
            from .skills import evolve_skill

            result = evolve_skill(
                skill_name=inp.get("skill_name", ""), lesson=inp.get("lesson", ""),
                rationale=inp.get("rationale", ""), target=inp.get("target", "active"),
            )
            return ToolResult(json.dumps(result, ensure_ascii=False, indent=2), ok=result.get("ok") is True)
        if name == "skill_create":
            from .skills import create_skill

            result = create_skill(
                name=inp.get("name", ""), description=inp.get("description", ""),
                instructions=inp.get("instructions", ""), when_to_use=inp.get("when_to_use", ""),
                target=inp.get("target", "project"), context=inp.get("context", "inline"),
                user_invocable=inp.get("user_invocable", False),
                allowed_tools=inp.get("allowed_tools"), evidence=inp.get("evidence", ""),
            )
            return ToolResult(json.dumps(result, ensure_ascii=False, indent=2), ok=result.get("ok") is True)
        return ToolResult(f"Unknown tool: {name}", ok=False)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError, re.error) as exc:
        return ToolResult(f"Error: {exc}", ok=False)


async def execute_tool(name: str, inp: dict, read_file_state: dict[Path, bytes] | None = None) -> str:
    """Compatibility entry point for callers that only need the text result."""
    definition = next((tool for tool in tool_definitions if tool["name"] == name), None)
    if definition is not None:
        problem = validate_tool_input(definition, inp)
        if problem:
            return f"Error: {problem}"
    return (await execute_tool_result(name, inp, read_file_state)).text

