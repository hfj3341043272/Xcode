from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
from tempfile import TemporaryDirectory
from typing import Iterator

from agents.permissions import protected_edit, protected_path
from agents.process import subprocess_environment


class RepositoryError(RuntimeError):
    pass


def git(
    directory: Path, *args: str, data: bytes | None = None, metadata: Path | None = None,
    allowed_codes: tuple[int, ...] = (0,),
) -> bytes:
    command = [
        "git", "--no-optional-locks", "--literal-pathspecs", "-c", "core.autocrlf=false",
        "-c", "core.hooksPath=" + os.devnull, "-C", str(directory),
    ]
    if metadata is not None:
        command.extend(("--git-dir", str(metadata), "--work-tree", str(directory)))
    try:
        result = subprocess.run(
            [*command, *args], input=data, capture_output=True, timeout=90,
            env=subprocess_environment({
                "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C",
            }),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RepositoryError(f"Git operation failed: {exc}") from exc
    if result.returncode not in allowed_codes:
        raise RepositoryError(result.stderr.decode("utf-8", errors="replace").strip() or "Git operation failed.")
    return result.stdout


def path_list(data: bytes) -> list[str]:
    return data.decode("utf-8").rstrip("\0").split("\0") if data else []


def relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if (
        not path.parts or path.is_absolute() or ".." in path.parts
        or "\\" in value or ":" in value or any(ord(char) < 32 for char in value)
    ):
        raise RepositoryError("Use a regular repository-relative path with forward slashes.")
    return path.as_posix()


@dataclass(frozen=True)
class FileChange:
    path: str
    status: str
    old_path: str | None
    new_path: str | None


class Repository:
    def __init__(self, path: Path):
        self.path = Path(os.fsdecode(git(path.resolve(), "rev-parse", "--show-toplevel").rstrip(b"\r\n"))).resolve()

    def commit(self, ref: str) -> str:
        value = git(self.path, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode("ascii").strip()
        if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", value):
            raise RepositoryError("Git did not resolve exactly one commit.")
        return value

    def merge_base(self, base: str, head: str) -> str:
        return git(self.path, "merge-base", base, head).decode("ascii").strip()

    def changed_paths(self, base: str, head: str) -> list[str]:
        return path_list(git(self.path, "diff", "--no-ext-diff", "--no-renames", "--name-only", "-z", base, head, "--"))

    def changes(self, base: str, head: str) -> list[FileChange]:
        entries = iter(path_list(git(self.path, "diff", "--no-ext-diff", "--find-renames",
                                     "--name-status", "-z", base, head, "--")))
        changes = []
        for status in entries:
            path = next(entries)
            if status.startswith("R"):
                renamed = next(entries)
                changes.append(FileChange(renamed, "renamed", path, renamed))
            else:
                kind = {"A": "added", "D": "deleted"}.get(status, "modified")
                changes.append(FileChange(path, kind, None if kind == "added" else path,
                                          None if kind == "deleted" else path))
        return changes

    def diff(self, base: str, head: str, path: str, *, context: int = 3, old_path: str | None = None) -> str:
        paths = (old_path, path) if old_path and old_path != path else (path,)
        result = git(
            self.path, "diff", "--no-ext-diff", "--no-textconv", "--find-renames" if len(paths) > 1 else "--no-renames",
            f"--unified={context}", base, head, "--", *paths,
        )
        return result.decode("utf-8", errors="replace")

    def python_paths_containing(self, commit: str, name: str) -> Iterator[str]:
        data = git(self.path, "grep", "-l", "-z", "-I", "-F", "-e", name, commit, "--", allowed_codes=(0, 1))
        for entry in path_list(data):
            revision, _, path = entry.partition(":")
            if revision == commit and path.endswith(".py") and not protected_path(path):
                yield relative_path(path)

    def source_lines(self, commit: str, path: str, *, max_bytes: int | None = None) -> list[str]:
        location = f"{commit}:{path}"
        if max_bytes is not None and int(git(self.path, "cat-file", "-s", location)) > max_bytes:
            raise RepositoryError(f"{path} exceeds the source preview size limit.")
        data = git(self.path, "cat-file", "blob", location)
        if not data:
            return []
        # Git counts LF-delimited lines, including when a line contains other Unicode separators.
        lines = data.removesuffix(b"\n").decode("utf-8", errors="replace").split("\n")
        return [line.removesuffix("\r") for line in lines]

    def line(self, commit: str, path: str, line: int) -> str:
        lines = self.source_lines(commit, path)
        if line <= 0 or line > len(lines):
            raise RepositoryError(f"The reported line is outside {path}.")
        return lines[line - 1]

    @contextmanager
    def snapshot(self, commit: str, *, exclude_protected: bool = False) -> Iterator[Snapshot]:
        with TemporaryDirectory(prefix="bear-repo-") as temporary:
            root = Path(temporary).resolve()
            snapshot = Snapshot(root, commit)
            modes = git(self.path, "ls-tree", "-r", "-z", commit)
            visible = []
            for entry in path_list(modes):
                header, path = entry.split("\t", 1)
                if exclude_protected and protected_path(path):
                    continue
                if header.split(" ", 1)[0] not in {"100644", "100755"}:
                    raise RepositoryError(f"The snapshot requires regular tracked files, found a link or submodule at {path}.")
                relative_path(path)
                if exclude_protected:
                    visible.append(path.encode("utf-8") + b"\0")
            snapshot.path.mkdir()
            object_format = "sha256" if len(commit) == 64 else "sha1"
            git(root, "init", "--bare", "--template=", f"--object-format={object_format}", str(snapshot.metadata))
            snapshot.git(
                "-c", "protocol.file.allow=always", "fetch", "--depth=1", "--no-tags", "--no-write-fetch-head",
                "--no-recurse-submodules", self.path.as_uri(), commit,
            )
            snapshot.git("read-tree", commit)
            if exclude_protected:
                snapshot.git("checkout-index", "-z", "--stdin", data=b"".join(visible))
            else:
                snapshot.git("checkout-index", "--all", "--index")
            yield snapshot


class Snapshot:
    def __init__(self, root: Path, commit: str):
        self.path = root / "files"
        self.metadata = root / "git"
        self.commit = commit

    def git(self, *args: str, data: bytes | None = None) -> bytes:
        return git(self.path, *args, data=data, metadata=self.metadata)

    def patch(self, protected: set[str]) -> tuple[bytes, list[str]]:
        self.git("add", "--all", "--", ".")
        diff_args = ("diff", "--cached", "--no-renames", "--no-ext-diff", "--no-textconv")
        paths = path_list(self.git(*diff_args, "--name-only", "-z", self.commit, "--"))
        for path in paths:
            if protected_path(path) or protected_edit(path, protected):
                raise RepositoryError(f"The patch changes a protected file: {path}")
        return self.git(*diff_args, "--binary", "--full-index", self.commit, "--"), paths

    def apply(self, patch: bytes) -> None:
        self.git("apply", "--index", "--check", "-", data=patch)
        self.git("apply", "--index", "-", data=patch)
