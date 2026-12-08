from __future__ import annotations

import asyncio
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4
from xml.etree import ElementTree

from agents.tools import _bounded_output, stop_subprocess, subprocess_environment

from .workspace import RepositoryError, relative_path


def test_file(node: str) -> str:
    file_name, separator, test_name = node.partition("::")
    path = relative_path(file_name)
    if not separator or not test_name or not path.endswith(".py") or any(ord(char) < 32 for char in node):
        raise ValueError(f"Expected a pytest node ID such as tests/test_api.py::test_old_api: {node}")
    return path


@dataclass(frozen=True)
class TestResult:
    node: str
    outcome: str
    return_code: int | None
    log: str


class PytestRunner:
    def __init__(self, *, local: bool, image: str | None, timeout: int):
        if local == bool(image):
            raise ValueError("Select one test environment with --image or --local-tests.")
        self.timeout = timeout
        self.image = None
        if image:
            try:
                result = subprocess.run(
                    ["docker", "image", "inspect", "--format", "{{.Id}}", "--", image],
                    capture_output=True, timeout=15, env=subprocess_environment(),
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise RepositoryError(f"Docker image inspection failed: {exc}") from exc
            if result.returncode:
                raise RepositoryError(result.stderr.decode("utf-8", errors="replace").strip())
            self.image = result.stdout.decode("ascii").strip()
            if not self.image.startswith("sha256:") or len(self.image) != 71:
                raise RepositoryError("Docker did not return one local image ID.")

    def describe(self) -> dict:
        if self.image:
            return {"executor": "docker", "image_id": self.image, "timeout_seconds": self.timeout}
        return {"executor": "local", "python": sys.version.split()[0], "timeout_seconds": self.timeout}

    async def run(self, workspace: Path, node: str, log: Path) -> TestResult:
        test_file(node)
        log.parent.mkdir(parents=True, exist_ok=True)
        code = None
        outcome = "error"
        with TemporaryDirectory(prefix="bear-pytest-") as temporary:
            evidence = Path(temporary).resolve()
            xml = evidence / "pytest.xml"
            name = None
            pytest_args = ["-m", "pytest", "-q", "-p", "no:cacheprovider", "--disable-warnings"]
            env = subprocess_environment({
                "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            })
            if self.image:
                if os.name != "nt":
                    evidence.chmod(0o777)
                name = "bear-test-" + uuid4().hex
                command = [
                    "docker", "run", "--rm", "--name", name, "--pull=never", "--network=none",
                    "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                    "--memory=1g", "--cpus=1", "--pids-limit=128", "--user=65534:65534",
                    "--tmpfs", "/tmp:rw,nosuid,nodev,size=128m", "--workdir", "/workspace",
                    "--env", "PYTHONDONTWRITEBYTECODE=1", "--env", "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
                    "--mount", f"type=bind,source={workspace},target=/workspace,readonly",
                    "--mount", f"type=bind,source={evidence},target=/evidence",
                    "--entrypoint", "python", self.image, *pytest_args, "--junitxml=/evidence/pytest.xml", "--", node,
                ]
            else:
                command = [sys.executable, *pytest_args, f"--junitxml={xml}", "--", node]
            process = None
            try:
                process = await asyncio.create_subprocess_exec(
                    *command, cwd=workspace, env=env, stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                    **({"start_new_session": True} if os.name != "nt" else {}),
                )
                assert process.stdout is not None
                output, code = await asyncio.wait_for(
                    asyncio.gather(_bounded_output(process.stdout), process.wait()), self.timeout,
                )
                outcome = _pytest_outcome(xml, code)
            except asyncio.TimeoutError:
                outcome, output = "timeout", f"pytest exceeded {self.timeout} seconds."
                if process:
                    await stop_subprocess(process)
            except asyncio.CancelledError:
                if process:
                    await stop_subprocess(process)
                raise
            except OSError as exc:
                output = f"Could not run pytest: {exc}"
            finally:
                if name and outcome in {"error", "timeout"}:
                    await _remove_container(name)
        log.write_text(output, encoding="utf-8")
        return TestResult(node, outcome, code, str(log))


async def _remove_container(name: str) -> None:
    cleanup = None
    try:
        cleanup = await asyncio.create_subprocess_exec(
            "docker", "rm", "-f", name, env=subprocess_environment(),
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
        )
        await asyncio.wait_for(cleanup.wait(), 10)
    except asyncio.TimeoutError:
        if cleanup:
            await stop_subprocess(cleanup)
    except OSError:
        pass


def _pytest_outcome(path: Path, exit_code: int) -> str:
    if exit_code not in {0, 1} or not path.is_file() or path.stat().st_size > 4_000_000:
        return "error"
    try:
        cases = ElementTree.parse(path).findall(".//testcase")
    except (OSError, ElementTree.ParseError):
        return "error"
    if len(cases) != 1 or cases[0].find("error") is not None:
        return "error"
    if cases[0].find("skipped") is not None:
        return "skipped"
    if exit_code == 1:
        return "failed" if cases[0].find("failure") is not None else "error"
    return "passed" if cases[0].find("failure") is None else "error"
