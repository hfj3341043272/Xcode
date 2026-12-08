"""Filesystem access rules shared by tools and repository patch export."""

from __future__ import annotations

from pathlib import Path, PurePosixPath


def protected_path(path: str) -> bool:
    parts = PurePosixPath(path.casefold()).parts
    return any(part in {".git", ".bear", ".venv", ".idea", ".mcp.json"} for part in parts) or any(
        part == ".env" or (part.startswith(".env.") and part not in {".env.example", ".env.sample", ".env.template"})
        for part in parts
    )


def protected_edit(path: str, paths: set[str]) -> bool:
    return protected_path(path) or path.casefold() in paths or PurePosixPath(path).name.casefold() == "conftest.py"


class WorkspacePermissions:
    def __init__(self, workspace: Path, *, edit: bool = False,
                 archives: Path | None = None, protected: set[str] | None = None):
        self.workspace = workspace.resolve()
        self.edit = edit
        self.archives = archives.absolute() if archives is not None else None
        self.protected = {path.casefold() for path in protected or ()}

    def authorize(self, tool: str, raw_path: str | None, *, writes: bool = False) -> Path | None:
        if writes and not self.edit:
            raise PermissionError("This task only permits reading repository files.")
        if raw_path is None:
            return None
        path = Path(raw_path)
        if ".." in path.parts:
            raise PermissionError("Paths must not traverse a parent directory.")
        if path.anchor and not path.is_absolute():
            raise PermissionError("Use a repository-relative path or an absolute path.")
        if any(":" in part or any(ord(char) < 32 for char in part) for part in path.parts if part != path.anchor):
            raise PermissionError("Use a regular filesystem path.")
        candidate = self.workspace / path
        in_workspace = candidate.is_relative_to(self.workspace)
        in_archive = tool == "read_file" and not writes and self.archives and candidate.is_relative_to(self.archives)
        if not (in_workspace or in_archive):
            raise PermissionError("The path must be inside the repository snapshot.")
        resolved = candidate.resolve()
        if candidate != resolved:
            raise PermissionError("Links and redirected paths are not allowed.")
        if in_workspace:
            relative = resolved.relative_to(self.workspace).as_posix()
            if protected_path(relative):
                raise PermissionError("The repository path is protected.")
            if writes and protected_edit(relative, self.protected):
                raise PermissionError("The verification file is read-only.")
        return resolved
