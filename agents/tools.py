"""Read and edit regular files in the task's authorized workspace."""

from __future__ import annotations

import asyncio
import codecs
from dataclasses import dataclass
import fnmatch
import hashlib
import locale
import os
from pathlib import Path
import re
import stat

from .storage import atomic_write_bytes
from .tool_registry import ToolContext, ToolRegistry, ToolResult, ToolSpec
from .tool_schemas import EditFileArgs, GrepSearchArgs, ListFilesArgs, ReadFileArgs, WriteFileArgs

MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_READ_CHARS = 24_000
_LINE_BREAK = re.compile(r"\r\n|\n|\r")
_QUOTES = str.maketrans("‘’′“”″", "'''\"\"\"")
READ_ONLY_TOOLS = ("read_file", "list_files", "grep_search")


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


def _read_file(file: _TextFile, start: int = 1, end: int | None = None) -> tuple[str, int, bool, list[int]]:
    lines = _LINE_BREAK.split(file.text)
    if start > len(lines):
        raise ValueError(f"Start line {start} is past the end of the file ({len(lines)} lines).")
    last = min(len(lines), end if end is not None else len(lines))
    if last < start:
        raise ValueError("end_line must be at least start_line.")
    output = []
    size = 0
    last_read = start - 1
    truncated_lines = []
    shortened = False
    for number in range(start, last + 1):
        line = f"{number:4d} | {lines[number - 1]}"
        if size + len(line) > MAX_READ_CHARS:
            shortened = True
            if not output:
                truncated_lines.append(number)
                output.append(line[:MAX_READ_CHARS] + " [line truncated]")
                last_read = number
                number += 1
            output.append(
                f"[More text starts at line {number}. Total file lines: {len(lines)}.]"
                if number <= len(lines) else f"[End of file. Total file lines: {len(lines)}.]"
            )
            break
        output.append(line)
        last_read = number
        size += len(line) + 1
    else:
        if last < len(lines):
            output.append(f"[More text starts at line {last + 1}. Total file lines: {len(lines)}.]")
    return "\n".join(output), last_read, shortened, truncated_lines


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


def _visible_files(base: Path, pattern: str, context: ToolContext, tool: str):
    location = Path(pattern)
    if location.anchor or ".." in location.parts:
        raise ValueError("Glob patterns must stay inside their base directory.")

    def allowed(path: Path) -> bool:
        try:
            context.permissions.authorize(tool, str(path))
        except (OSError, RuntimeError, ValueError):
            return False
        return True

    if pattern in {"**/*", "**"}:
        def walk():
            for directory, folders, files in os.walk(base, followlinks=False):
                parent = Path(directory)
                folders[:] = [name for name in folders
                              if name.casefold() not in {"node_modules", "__pycache__"} and allowed(parent / name)]
                yield from (parent / file for file in files)
        paths = walk()
    else:
        paths = base.glob(pattern)
    for path in paths:
        if allowed(path) and path.is_file():
            yield path


def _list_files(base: Path, pattern: str, context: ToolContext) -> str:
    if not base.is_dir():
        raise ValueError(f"Search directory not found: {base}")
    files = []
    for path in _visible_files(base, pattern, context, "list_files"):
        if len(files) >= 200:
            files.append("[Stopped after 200 files. Use a narrower pattern to see more.]")
            break
        files.append(path.relative_to(base).as_posix())
    return "\n".join(files) if files else "No files found matching the pattern."


def _grep_search(base: Path, pattern: str, include: str | None, context: ToolContext) -> tuple[str, list[dict], bool]:
    if not base.is_file() and not base.is_dir():
        raise ValueError(f"Search path not found: {base}")
    regex = re.compile(pattern)
    paths = (base,) if base.is_file() else _visible_files(base, "**/*", context, "grep_search")
    matches = []
    locations = []
    limited = False
    for count, path in enumerate(paths, 1):
        if count > 5000:
            matches.append("[Search stopped after 5000 files. Narrow the search path.]")
            limited = True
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
                    return "\n".join(matches), locations, True
                location = path.relative_to(context.permissions.workspace).as_posix()
                matches.append(f"{location}:{number}:{line[:2000]}")
                locations.append({"path": location, "line": number})
    return ("\n".join(matches) if matches else "No matches found."), locations, limited


async def read_file(args: ReadFileArgs, context: ToolContext) -> ToolResult:
    path = context.path
    assert path is not None
    file = _load_text_file(path)
    text, last, shortened, truncated_lines = _read_file(file, args.start_line, args.end_line)
    context.read_versions[path] = file.version
    evidence = None
    if path.is_relative_to(context.permissions.workspace):
        evidence = {"kind": "source_window", "path": path.relative_to(context.permissions.workspace).as_posix(),
                    "side": "new", "start_line": args.start_line, "end_line": last, "shortened": shortened,
                    # A size cutoff between lines leaves the delivered prefix intact.
                    "truncated_lines": truncated_lines}
    return ToolResult(text, evidence=evidence)


async def list_files(args: ListFilesArgs, context: ToolContext) -> ToolResult:
    assert context.path is not None
    return ToolResult(await asyncio.to_thread(_list_files, context.path, args.pattern, context))


async def grep_search(args: GrepSearchArgs, context: ToolContext) -> ToolResult:
    assert context.path is not None
    text, locations, limited = await asyncio.to_thread(_grep_search, context.path, args.pattern, args.include, context)
    return ToolResult(text, evidence={"kind": "search", "scope": context.path.relative_to(context.permissions.workspace).as_posix(),
                                      "match_count": len(locations), "matches": locations[:24], "limited": limited})


def _read_for_write(context: ToolContext) -> _TextFile | None:
    path = context.path
    assert path is not None
    if not path.exists():
        return None
    file = _load_text_file(path)
    if context.read_versions.get(path) != file.version:
        raise ValueError("Read this file with read_file before writing, or read it again if it changed.")
    return file


def _save(context: ToolContext, previous: _TextFile | None, text: str) -> None:
    path = context.path
    assert path is not None
    data = previous.encode(text) if previous else text.encode("utf-8")
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"Result exceeds the {MAX_FILE_BYTES // (1024 * 1024)} MiB text tool limit.")
    path.parent.mkdir(parents=True, exist_ok=True)
    _commit_file(path, data, previous.version if previous else None)
    context.read_versions[path] = hashlib.sha256(data).digest()


async def edit_file(args: EditFileArgs, context: ToolContext) -> ToolResult:
    file = _read_for_write(context)
    if file is None:
        raise ValueError(f"File not found: {context.path}")
    start, end = _replacement_span(file.text, args.old_string)
    removed = file.text[start:end]
    reference = removed if _LINE_BREAK.search(removed) else file.text
    replacement = _match_line_endings(args.new_string, reference)
    _save(context, file, file.text[:start] + replacement + file.text[end:])
    line_no = len(_LINE_BREAK.findall(file.text[:start])) + 1
    diff = "\n".join([f"@@ line {line_no} @@", *("- " + line for line in removed.splitlines()),
                      *("+ " + line for line in replacement.splitlines())])
    return ToolResult(f"Successfully edited {context.path}\n\n{diff}")


async def write_file(args: WriteFileArgs, context: ToolContext) -> ToolResult:
    file = _read_for_write(context)
    text = _match_line_endings(args.content, file.text) if file else args.content
    _save(context, file, text)
    return ToolResult(f"Successfully wrote {context.path}.")


def file_registry(*, edit: bool = False) -> ToolRegistry:
    registry = ToolRegistry([
        ToolSpec("read_file", "Read a text file with line numbers. Use start_line and end_line to page.",
                 ReadFileArgs, read_file, path_field="file_path"),
        ToolSpec("list_files", "List files matching a workspace-relative glob.", ListFilesArgs, list_files, path_field="path"),
        ToolSpec("grep_search", "Find lines matching a Python regular expression. Pass a path or include glob to narrow the search. "
                 "Results use repository-relative paths and line numbers.",
                 GrepSearchArgs, grep_search, path_field="path"),
    ])
    if edit:
        registry.extend([
            ToolSpec("edit_file", "Replace one unique exact match in a previously read file.",
                     EditFileArgs, edit_file, path_field="file_path", writes=True),
            ToolSpec("write_file", "Create a file or overwrite a previously read file.",
                     WriteFileArgs, write_file, path_field="file_path", writes=True),
        ])
    return registry
