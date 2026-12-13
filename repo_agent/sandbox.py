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

from agents.process import bounded_output, stop_subprocess, subprocess_environment

from .workspace import RepositoryError, relative_path


def test_file(node: str, *, allow_module: bool = False) -> str:
    file_name, separator, test_name = node.partition("::")
    path = relative_path(file_name)
    if (not (test_name if separator else allow_module) or not path.endswith(".py")
            or any(ord(char) < 32 for char in node)):
        raise ValueError(f"Expected a pytest node ID such as tests/test_api.py::test_old_api: {node}")
    return path


@dataclass(frozen=True)
class TestResult:
    node: str
    outcome: str
    return_code: int | None
    log: str
    instances: dict[str, str] | None = None
    failures: dict[str, str] | None = None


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

    def _docker(self, name: str, workspace: Path) -> list[str]:
        return [
            "docker", "run", "--rm", "--name", name, "--pull=never", "--network=none",
            "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--memory=1g", "--cpus=1", "--pids-limit=128", "--user=65534:65534",
            "--tmpfs", "/tmp:rw,nosuid,nodev,size=128m", "--workdir", "/workspace",
            "--env", "PYTHONDONTWRITEBYTECODE=1",
            "--mount", f"type=bind,source={workspace},target=/workspace,readonly",
        ]

    async def run_probe(self, workspace: Path, source: str) -> dict:
        if not self.image:
            raise ValueError("Review probes require a Docker image.")
        name = "bear-review-" + uuid4().hex
        command = [
            *self._docker(name, workspace), "--env", "PYTHONPATH=/workspace:/workspace/src",
            "--env", "PYTHONHASHSEED=0", "--entrypoint", "python", self.image, "-c", source,
        ]
        outcome, code, output = await _capture(command, workspace, subprocess_environment(), self.timeout, name)
        if code in {125, 126, 127}:
            outcome = "error"
            await _remove_container(name)
        shortened = len(output) > 3000
        return {"outcome": outcome, "exit_code": code, "shortened": shortened,
                "output": output[:1500] + "\n[...shortened...]\n" + output[-1500:] if shortened else output}

    async def probe_test(self, workspace: Path, node: str) -> dict:
        if not self.image:
            raise ValueError("Review tests require a Docker image.")
        if not (workspace / test_file(node)).is_file():
            return {"outcome": "missing", "exit_code": None, "shortened": False,
                    "output": "The test file is absent on this revision."}
        with TemporaryDirectory(prefix="bear-review-test-") as temporary:
            log = Path(temporary) / "test.log"
            result = await self.run(workspace, node, log)
            output = log.read_text(encoding="utf-8")
        return {"outcome": result.outcome, "exit_code": result.return_code,
                "shortened": len(output) > 3000, "output": output[-3000:]}

    async def run(self, workspace: Path, node: str, log: Path) -> TestResult:
        test_file(node, allow_module=True)
        log.parent.mkdir(parents=True, exist_ok=True)
        code = None
        outcome = "error"
        instances, failures = {}, {}
        with TemporaryDirectory(prefix="bear-pytest-") as temporary:
            evidence = Path(temporary).resolve()
            xml = evidence / "pytest.xml"
            name = None
            pytest_args = ["-m", "pytest", "-q", "-p", "no:cacheprovider", "--disable-warnings", "--color=no"]
            env = subprocess_environment({
                "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            })
            if self.image:
                if os.name != "nt":
                    evidence.chmod(0o777)
                name = "bear-test-" + uuid4().hex
                command = [
                    *self._docker(name, workspace), "--env", "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
                    "--env", "PYTHONPATH=/workspace:/workspace/src",
                    "--mount", f"type=bind,source={evidence},target=/evidence",
                    "--entrypoint", "python", self.image, *pytest_args, "--junitxml=/evidence/pytest.xml", "--", node,
                ]
            else:
                command = [sys.executable, *pytest_args, f"--junitxml={xml}", "--", node]
            outcome, code, output = await _capture(command, workspace, env, self.timeout, name)
            if code is not None:
                outcome, instances, failures = _pytest_results(xml, code)
                if name and outcome == "error":
                    await _remove_container(name)
        log.write_text(output, encoding="utf-8")
        return TestResult(node, outcome, code, str(log), instances, failures)


async def _capture(command: list[str], workspace: Path, env: dict, timeout: int,
                   container: str | None) -> tuple[str, int | None, str]:
    process = None
    completed = False
    try:
        process = await asyncio.create_subprocess_exec(
            *command, cwd=workspace, env=env, stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            **({"start_new_session": True} if os.name != "nt" else {}),
        )
        assert process.stdout is not None
        output, code = await asyncio.wait_for(
            asyncio.gather(bounded_output(process.stdout), process.wait()), timeout,
        )
        completed = True
        return "completed", code, output
    except asyncio.TimeoutError:
        return "timeout", None, f"Process exceeded {timeout} seconds."
    except OSError as exc:
        return "error", None, f"Could not run process: {exc}"
    finally:
        if not completed:
            if process and process.returncode is None:
                await stop_subprocess(process)
            if container:
                await _remove_container(container)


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


def _pytest_results(path: Path, exit_code: int) -> tuple[str, dict[str, str], dict[str, str]]:
    if exit_code not in {0, 1} or not path.is_file() or path.stat().st_size > 4_000_000:
        return "error", {}, {}
    try:
        cases = ElementTree.parse(path).findall(".//testcase")
    except (OSError, ElementTree.ParseError):
        return "error", {}, {}
    instances, failures = {}, {}
    for case in cases:
        name = f"{case.get('classname', '')}::{case.get('name', '')}"
        if not case.get("name") or name in instances or case.find("error") is not None:
            return "error", {}, {}
        failure = case.find("failure")
        if failure is not None:
            message = failure.get("message", "")
            if message.startswith(("ImportError", "ModuleNotFoundError", "SyntaxError")):
                return "error", {}, {}
            instances[name] = "failed"
            failures[name] = message[:2000]
        else:
            instances[name] = "skipped" if case.find("skipped") is not None else "passed"
    outcomes = set(instances.values())
    if not outcomes or (exit_code == 1) != ("failed" in outcomes):
        return "error", {}, {}
    outcome = "skipped" if "skipped" in outcomes else "failed" if "failed" in outcomes else "passed"
    return outcome, instances, failures
