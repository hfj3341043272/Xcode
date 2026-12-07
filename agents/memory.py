"""
文件型记忆系统。

核心思路：
1. 每个项目有独立的 memory 目录，由项目 UUID 标识。
2. 每条记忆都是一个 Markdown 文件，文件头部用 YAML frontmatter 保存元信息。
3. MEMORY.md 是自动生成的索引，给 system prompt 快速展示已有记忆。
4. 对话时先轻量扫描记忆文件头，再用 side query 让模型挑出相关记忆。
5. 召回到的记忆会以 <system-reminder> 形式注入当前对话。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import locale
import logging
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .frontmatter import parse_frontmatter, format_frontmatter, read_frontmatter_header
from .storage import atomic_write_text
from typing import Callable
# side query 是一个异步函数：输入 system prompt 和 user prompt，返回模型文本。
# 这里标成 Any 是为了避免在运行时引入复杂 Awaitable 类型约束。
SideQueryFn = Callable[[str, str], Any]  # actually Awaitable[str]


VALID_TYPES = {"user", "feedback", "project", "reference"}
MAX_INDEX_LINES = 200       # MEMORY.md 注入 system prompt 前最多保留的行数。
MAX_INDEX_BYTES = 25000     # MEMORY.md 注入 system prompt 前最多保留的字节数。


class MemoryEntry:
    """完整 memory 条目，用于 /memory 列表和 CRUD 操作。"""

    __slots__ = ("name", "description", "type", "filename", "content")

    def __init__(self, name: str, description: str, type: str, filename: str, content: str):
        self.name = name
        self.description = description
        self.type = type
        self.filename = filename
        self.content = content




def _project_hash(workspace: Path) -> str:
    return hashlib.sha256(str(workspace).encode("utf-8")).hexdigest()[:16]


def get_project_id(workspace: Path | None = None, *, create: bool = False) -> str | None:
    workspace = (workspace or Path.cwd()).resolve()
    marker = workspace / ".bear" / "project-id"
    if marker.is_symlink() or marker.parent.resolve() != marker.parent:
        return None
    if create and not marker.exists():
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(marker, uuid.uuid4().hex + "\n", replace=False)
        except FileExistsError:
            pass
        except OSError:
            logging.warning("Could not create the project ID. Falling back to the workspace path.")
    try:
        return uuid.UUID(marker.read_text(encoding="ascii").strip()).hex
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        if create:
            logging.warning("Could not read a valid project ID. Falling back to the workspace path.")
        return None


def _memory_root() -> Path:
    return Path.home().resolve() / ".BearCode" / "projects"


def _read_memory_text(path: Path) -> str:
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return handle.read()
    except UnicodeDecodeError:
        with path.open(encoding=locale.getpreferredencoding(False), newline="") as handle:
            return handle.read()


def _copy_legacy_memories(source: Path, destination: Path) -> int:
    resolved = source.resolve()
    if resolved == destination or resolved != source or not source.is_dir():
        return 0
    copied = 0
    for old in sorted(source.glob("*.md")):
        new = destination / old.name
        if old.is_symlink() or old.name == "MEMORY.md":
            continue
        try:
            text = _read_memory_text(old)
            atomic_write_text(new, text, replace=False)
        except FileExistsError:
            continue
        except (OSError, UnicodeError):
            logging.warning("Could not copy a legacy memory: %s", old.name)
            continue
        copied += 1
    return copied


def get_memory_dir(workspace: Path | None = None, *, create: bool = True) -> Path:
    original = workspace or Path.cwd()
    workspace = original.resolve()
    root = _memory_root()
    project_id = get_project_id(workspace, create=create)
    legacy = root / _project_hash(original) / "memory"
    destination = root / (project_id or _project_hash(original)) / "memory"
    if destination.resolve() != destination:
        raise PermissionError("Project memory directory must not be redirected.")
    if create:
        first_use = not destination.is_dir()
        destination.mkdir(parents=True, exist_ok=True)
        if project_id and first_use and _copy_legacy_memories(legacy, destination):
            update_memory_index(workspace)
    return destination


def migrate_legacy_memories(old_workspace: Path, workspace: Path | None = None) -> int:
    destination = get_memory_dir(workspace)
    candidates = dict.fromkeys((old_workspace.absolute(), old_workspace.resolve()))
    copied = sum(_copy_legacy_memories(_memory_root() / _project_hash(path) / "memory", destination) for path in candidates)
    if copied:
        update_memory_index(workspace)
    return copied


def is_project_memory_file(path: Path, workspace: Path) -> bool:
    try:
        return path.parent == get_memory_dir(workspace, create=False)
    except (OSError, RuntimeError, ValueError):
        return False



def _slugify(text: str) -> str:
    """把记忆名称转成适合文件名的短 slug。"""
    s = re.sub(r"[^\w]+", "_", text.lower())
    s = s.strip("_")
    return s[:40] or hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]




def list_memories(workspace: Path | None = None) -> list[MemoryEntry]:
    """读取当前项目所有 memory 文件，并按修改时间倒序返回。"""
    d = get_memory_dir(workspace)
    entries: list[tuple[float, MemoryEntry]] = []
    for f in sorted(d.glob("*.md")):
        # MEMORY.md 是索引，不是一条真实记忆。
        if f.name == "MEMORY.md" or f.is_symlink():
            continue
        try:
            result = parse_frontmatter(_read_memory_text(f))
            meta = result.meta
            # 没有 name/type 的文件不算合法 memory。
            name, kind, description = meta.get("name"), meta.get("type"), meta.get("description", "")
            if not isinstance(name, str) or not name.strip() or not isinstance(kind, str):
                continue
            # type 不合法时降级为 project，避免坏文件中断列表。
            t = kind if kind in VALID_TYPES else "project"
            entries.append((f.stat().st_mtime, MemoryEntry(
                name=name,
                description=description if isinstance(description, str) else "",
                type=t,
                filename=f.name,
                content=result.body,
            )))
        except (OSError, ValueError) as exc:
            logging.warning("Skipping memory %s: %s", f.name, type(exc).__name__)
    # 最近修改的记忆排在前面，方便 /memory 展示。
    entries.sort(key=lambda item: item[0], reverse=True)
    return [entry for _, entry in entries]


def save_memory(name: str, description: str, type: str, content: str) -> str:
    """保存一条 memory，并刷新 MEMORY.md 索引。"""
    d = get_memory_dir()
    if type not in VALID_TYPES:
        raise ValueError("Invalid memory type.")
    filename = f"{type}_{_slugify(name)}.md"
    text = format_frontmatter({"name": name, "description": description, "type": type}, content)
    atomic_write_text(d / filename, text)
    update_memory_index()
    return filename


def delete_memory(filename: str) -> bool:
    """按文件名删除 memory，删除成功后刷新索引。"""
    if Path(filename).name != filename or filename == "MEMORY.md" or not filename.endswith(".md"):
        raise ValueError("Expected a memory file name.")
    filepath = get_memory_dir() / filename
    if not filepath.is_file() or filepath.is_symlink():
        return False
    filepath.unlink()
    update_memory_index()
    return True




def update_memory_index(workspace: Path | None = None) -> None:
    """根据当前 memory 文件重新生成 MEMORY.md。"""
    memories = list_memories(workspace)
    lines = ["# Memory Index", ""]
    for m in memories:
        lines.append(f"- **[{m.name}]({m.filename})** ({m.type}) — {' '.join(m.description.split())}")
    atomic_write_text(get_memory_dir(workspace) / "MEMORY.md", "\n".join(lines))


def load_memory_index(workspace: Path | None = None) -> str:
    """读取 MEMORY.md，并在注入 system prompt 前做长度保护。"""
    index_path = get_memory_dir(workspace) / "MEMORY.md"
    if not index_path.is_file() or index_path.is_symlink():
        return ""
    with index_path.open("rb") as handle:
        data = handle.read(MAX_INDEX_BYTES + 1)
    content = data[:MAX_INDEX_BYTES].decode("utf-8-sig", errors="ignore")
    lines = content.split("\n")
    if len(lines) > MAX_INDEX_LINES:
        content = "\n".join(lines[:MAX_INDEX_LINES]) + "\n\n[... truncated, too many memory entries ...]"
    if len(data) > MAX_INDEX_BYTES:
        content += "\n\n[... truncated, index too large ...]"
    return content


# ─── Memory Header (lightweight scan) ──────────────────────

class MemoryHeader:
    """轻量 memory 摘要，只包含召回筛选需要的元信息。"""

    __slots__ = ("filename", "file_path", "mtime_ms", "description", "type")

    def __init__(self, filename: str, file_path: str, mtime_ms: float,
                 description: str | None, type: str | None):
        self.filename = filename
        self.file_path = file_path
        self.mtime_ms = mtime_ms
        self.description = description
        self.type = type


MAX_MEMORY_FILES = 200                    # 参与召回筛选的最多 memory 文件数。
MAX_MEMORY_BYTES_PER_FILE = 4096          # 单个 memory 注入前的最大字节数。
MAX_SESSION_MEMORY_BYTES = 60 * 1024      # 单个会话最多注入的 memory 总量。


def scan_memory_headers(workspace: Path | None = None) -> list[MemoryHeader]:
    """快速扫描 memory 文件头，不读取完整正文，用于低成本召回筛选。"""
    d = get_memory_dir(workspace, create=False)
    headers: list[MemoryHeader] = []
    for f in d.glob("*.md"):
        if f.name == "MEMORY.md" or f.is_symlink() or not f.is_file():
            continue
        try:
            stat = f.stat()
            meta = read_frontmatter_header(f)
            t = meta.get("type")
            headers.append(MemoryHeader(
                filename=f.name,
                file_path=str(f),
                mtime_ms=stat.st_mtime * 1000,
                description=meta.get("description") if isinstance(meta.get("description"), str) else None,
                type=t if isinstance(t, str) and t in VALID_TYPES else None,
            ))
        except Exception:
            pass
    headers.sort(key=lambda h: h.mtime_ms, reverse=True)
    return headers[:MAX_MEMORY_FILES]


def format_memory_manifest(headers: list[MemoryHeader]) -> str:
    """把 memory 摘要列表格式化成给 side query 阅读的 manifest。"""
    lines = []
    for h in headers:
        tag = f"[{h.type}] " if h.type else ""
        ts = datetime.fromtimestamp(h.mtime_ms / 1000, tz=timezone.utc).isoformat()
        if h.description:
            lines.append(f"- {tag}{h.filename} ({ts}): {h.description}")
        else:
            lines.append(f"- {tag}{h.filename} ({ts})")
    return "\n".join(lines)


# ─── Memory Age / Freshness ────────────────────────────────

def memory_age(mtime_ms: float) -> str:
    """把修改时间转换成适合展示的相对时间。"""
    days = max(0, int((time.time() * 1000 - mtime_ms) / 86_400_000))
    if days == 0:
        return "today"
    if days == 1:
        return "yesterday"
    return f"{days} days ago"


def memory_freshness_warning(mtime_ms: float) -> str:
    """旧记忆可能过期，注入时提醒模型先核对当前代码。"""
    days = max(0, int((time.time() * 1000 - mtime_ms) / 86_400_000))
    if days <= 1:
        return ""
    return (f"This memory is {days} days old. Memories are point-in-time observations, "
            "not live state — claims about code behavior may be outdated. "
            "Verify against current code before asserting as fact.")



SELECT_MEMORIES_PROMPT = """You are selecting memories that will be useful to an AI coding assistant as it processes a user's query. You will be given the user's query and a list of available memory files with their filenames and descriptions.

Return a JSON object with a "selected_memories" array of filenames for the memories that will clearly be useful (up to 5). Only include memories that you are certain will be helpful based on their name and description.
- If you are unsure if a memory will be useful, do not include it.
- If no memories would clearly be useful, return an empty array."""


class RelevantMemory:
    """被召回并准备注入对话的完整 memory。"""

    __slots__ = ("path", "content", "mtime_ms", "header")

    def __init__(self, path: str, content: str, mtime_ms: float, header: str):
        self.path = path
        self.content = content
        self.mtime_ms = mtime_ms
        self.header = header

    @property
    def size(self) -> int:
        """当前 memory 内容占用的字节数，供 Agent 统计本会话注入预算。"""
        return len(self.content.encode())


async def select_relevant_memories(
    query: str,
    side_query: SideQueryFn,
    already_surfaced: set[str],
    workspace: Path | None = None,
) -> list[RelevantMemory]:
    """
    从 memory 目录中选择和当前 query 最相关的记忆。

    流程：
    1. 扫描 memory 头信息，避免一开始就读取所有正文。
    2. 排除本 session 已经注入过的 memory，避免重复污染上下文。
    3. 把候选摘要交给 side query，让模型选择最多 5 个文件名。
    4. 读取被选中的 memory 正文，截断过大的文件。
    5. 包装成 RelevantMemory，交给后续注入逻辑。
    """

    # 扫描所有 memory 文件头信息。
    headers = await asyncio.to_thread(scan_memory_headers, workspace)

    if not headers:
        return []

    # 排除已经展示过的 memory。
    candidates = [h for h in headers if h.file_path not in already_surfaced]
    if not candidates:
        return []

    # manifest 是给 side query 看的候选摘要列表。
    manifest = format_memory_manifest(candidates)

    # 调用 side_query，让模型根据文件名和描述挑选相关 memory。
    try:
        text = await side_query(
            SELECT_MEMORIES_PROMPT,
            f"Query: {query}\n\nAvailable memories:\n{manifest}",
        )

        # side query 可能返回解释文本，这里只提取其中的 JSON 对象。
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            return []

        # 解析 JSON，拿到被选中的 memory 文件名。
        parsed = json.loads(match.group(0))
        if not isinstance(parsed, dict) or not isinstance(parsed.get("selected_memories"), list):
            return []
        selected_filenames = {item for item in parsed["selected_memories"] if isinstance(item, str)}
        # 根据文件名筛选候选 memory，最多取 5 个。
        selected = [h for h in candidates if h.filename in selected_filenames][:5]

        result: list[RelevantMemory] = []
        for h in selected:
            # 读取每个选中的 memory 文件内容。
            path = Path(h.file_path)
            try:
                if path.is_symlink():
                    continue
                with path.open("rb") as handle:
                    data = handle.read(MAX_MEMORY_BYTES_PER_FILE + 1)
            except OSError:
                continue
            content = data[:MAX_MEMORY_BYTES_PER_FILE].decode("utf-8-sig", errors="ignore")
            if len(data) > MAX_MEMORY_BYTES_PER_FILE:
                content += "\n\n[... truncated, memory file too large ...]"

            # 根据 memory 修改时间生成提示头；旧记忆会附带 freshness warning。
            freshness = memory_freshness_warning(h.mtime_ms)
            header_text = (
                f"{freshness}\n\nMemory: {h.file_path}:" if freshness
                else f"Memory (saved {memory_age(h.mtime_ms)}): {h.file_path}:"
            )
            # 返回 RelevantMemory 列表，后续会被格式化成 <system-reminder>。
            result.append(RelevantMemory(
                path=h.file_path, content=content,
                mtime_ms=h.mtime_ms, header=header_text,
            ))
        return result
    except Exception as e:
        # 召回失败不应该影响主对话；取消类错误直接静默。
        if "cancel" in str(e).lower():
            return []
        print(f"[memory] semantic recall failed: {e}")
        return []


class MemoryPrefetch:
    """封装 memory 召回异步任务，供 Agent 主循环轮询。"""

    def __init__(self, task: asyncio.Task):
        self.task = task
        # consumed 表示结果是否已经注入过，避免同一个任务结果重复使用。
        self.consumed = False

    @property
    def settled(self) -> bool:
        """任务是否已经完成。"""
        return self.task.done()


def start_memory_prefetch(
    query: str,
    side_query: SideQueryFn,
    already_surfaced: set[str],
    session_memory_bytes: int,
    workspace: Path | None = None,
) -> MemoryPrefetch | None:
    """
    在主模型回复前，提前异步启动 memory 召回。

    返回值不是 memory 内容，而是 MemoryPrefetch 句柄。
    Agent 主循环后续会检查任务是否完成，完成后再把 memory 注入当前消息。
    """

    # Accept ordinary Chinese queries that do not use spaces.
    if sum(char.isalnum() for char in query) < 8 and not re.search(
        r"记得|上次|之前|记忆|\b(?:recall|remember|previous)\b", query, re.IGNORECASE
    ):
        return None

    # 当前 session 的 memory 使用量不能超过预算。
    if session_memory_bytes >= MAX_SESSION_MEMORY_BYTES:
        return None

    # memory 目录里必须真的有 memory 文件。
    d = get_memory_dir(workspace, create=False)
    has_memories = any(f.is_file() and not f.is_symlink() and f.name != "MEMORY.md" for f in d.glob("*.md"))
    if not has_memories:
        return None

    # 条件通过后创建异步任务，让召回和主模型请求并行推进。
    task = asyncio.create_task(
        select_relevant_memories(query, side_query, already_surfaced, workspace)
    )
    return MemoryPrefetch(task)


def format_memories_for_injection(memories: list[RelevantMemory]) -> str:
    """把召回的 memory 包成 system-reminder，便于注入到用户消息。"""
    parts = []
    for m in memories:
        parts.append(f"<system-reminder>\n{m.header}\n\n{m.content}\n</system-reminder>")
    return "\n\n".join(parts)


def build_memory_prompt_section() -> str:
    """
    生成注入 system prompt 的 Memory System 说明。

    这段说明告诉模型：
    - memory 文件存放在哪里；
    - 有哪些 memory 类型；
    - 如何通过 write_file 保存 memory；
    - 哪些内容不应该保存；
    - 当前 MEMORY.md 索引里有哪些记忆。
    """
    try:
        index = load_memory_index()
        memory_dir = str(get_memory_dir())
    except (OSError, RuntimeError, ValueError) as exc:
        logging.warning("Project memory is unavailable: %s", exc)
        return ""

    return f"""# Memory System

You have a persistent, file-based memory system at `{memory_dir}`.

## Memory Types
- **user**: User's role, preferences, knowledge level
- **feedback**: Corrections and guidance from the user (include Why + How to apply)
- **project**: Ongoing work, goals, deadlines, decisions
- **reference**: Pointers to external resources (URLs, tools, dashboards)

## How to Save Memories
Use the write_file tool to create a memory file with YAML frontmatter:

```markdown
---
name: memory name
description: one-line description
type: user|feedback|project|reference
---
Memory content here.
```

Save to: `{memory_dir}/`
Filename format: `{{type}}_{{slugified_name}}.md`

The MEMORY.md index is auto-updated when you write to the memory directory — do NOT update it manually.

## What NOT to Save
- Code patterns or architecture (read the code instead)
- Git history (use git log)
- Anything already in CLAUDE.md
- Ephemeral task details

## When to Recall
When the user asks you to remember or recall, or when prior context seems relevant.
{chr(10) + "## Current Memory Index" + chr(10) + index if index else chr(10) + "(No memories saved yet.)"}"""
