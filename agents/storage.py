"""Small, shared helpers for committing local state safely."""

from __future__ import annotations

import os
import stat
import tempfile
from collections.abc import Callable
from pathlib import Path


def atomic_write_bytes(
    path: Path, content: bytes, *, verify: Callable[[], None] | None = None, replace: bool = True,
) -> None:
    fd, temporary_name = tempfile.mkstemp(dir=path.parent, prefix=".bear-write-")
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if replace and os.name != "nt" and path.is_file():
            temporary.chmod(stat.S_IMODE(path.stat().st_mode))
        if verify is not None:
            verify()
        if replace:
            os.replace(temporary, path)
        elif os.name == "nt":
            os.rename(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_text(path: Path, text: str, *, replace: bool = True) -> None:
    atomic_write_bytes(path, text.encode("utf-8"), replace=replace)
