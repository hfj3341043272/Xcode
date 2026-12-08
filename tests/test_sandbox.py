from __future__ import annotations

import asyncio
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from repo_agent import sandbox
from repo_agent.sandbox import PytestRunner


class VerifiedTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        self.workspace = root / "snapshot"
        self.workspace.mkdir()
        self.logs = root / "logs"
        (self.workspace / "test_cases.py").write_text(
            "import time\nimport pytest\n"
            "def test_pass():\n    assert True\n"
            "def test_fail():\n    assert False\n"
            "def test_skip():\n    pytest.skip('fixture')\n"
            "def test_slow():\n    time.sleep(60)\n",
            encoding="utf-8",
        )

    @unittest.skipUnless(find_spec("pytest"), "Local classifier test needs pytest.")
    async def test_pytest_outcomes_distinguish_failed_skipped_and_error(self):
        runner = PytestRunner(local=True, image=None, timeout=15)
        for name, expected in (("test_pass", "passed"), ("test_fail", "failed"), ("test_skip", "skipped"),
                               ("not_a_test", "error")):
            with self.subTest(name=name):
                result = await runner.run(self.workspace, "test_cases.py::" + name, self.logs / (name + ".log"))
                self.assertEqual(result.outcome, expected)

    @unittest.skipUnless(os.environ.get("BEAR_TEST_DOCKER_IMAGE"), "Set BEAR_TEST_DOCKER_IMAGE to exercise the local Docker daemon.")
    async def test_docker_timeout_error_and_cancellation_remove_named_containers(self):
        image = os.environ["BEAR_TEST_DOCKER_IMAGE"]
        runner = PytestRunner(local=False, image=image, timeout=5)
        remove = sandbox._remove_container
        removed = []

        async def record(name):
            await remove(name)
            removed.append(name)

        with patch("repo_agent.sandbox._remove_container", side_effect=record):
            result = await runner.run(self.workspace, "test_cases.py::test_slow", self.logs / "timeout.log")
            self.assertEqual(result.outcome, "timeout")
            self.assertEqual(len(removed), 1)

            runner.timeout = 20
            result = await runner.run(self.workspace, "test_cases.py::not_a_test", self.logs / "missing.log")
            self.assertEqual(result.outcome, "error")
            self.assertEqual(len(removed), 2)

            task = asyncio.create_task(runner.run(self.workspace, "test_cases.py::test_slow", self.logs / "cancel.log"))
            await asyncio.sleep(2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(len(removed), 3)

        for container in removed:
            result = await asyncio.to_thread(
                subprocess.run, ["docker", "container", "inspect", "--", container], capture_output=True, timeout=10,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"No such", result.stderr)
