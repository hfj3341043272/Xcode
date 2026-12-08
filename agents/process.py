"""Bounded subprocess I/O for host-controlled Git and test runners."""

from __future__ import annotations

import asyncio
import locale
import os
from pathlib import Path
import signal
import subprocess

MAX_PROCESS_BYTES = 512 * 1024


def subprocess_environment(extra: dict[str, str] | None = None) -> dict[str, str]:
    inherited = {
        "PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "TMPDIR",
        "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "LANG", "LC_ALL", "LC_CTYPE", "TERM",
    }
    return {**{k: v for k, v in os.environ.items() if k.upper() in inherited}, **(extra or {})}


async def bounded_output(stream: asyncio.StreamReader) -> str:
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
