from __future__ import annotations

from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch

from agents.model_response import ToolCall
from harness_fixtures import ScriptedAdapter
from repo_agent.demo import build_demo
from repo_agent.evaluation import evaluate
from repo_agent.review import DEFAULT_SKILL
from repo_agent.review_judge import judge_directory
from repo_agent.runtime import Model, write_json
from repo_agent.sandbox import PytestRunner
from repo_agent.workspace import Repository, git


def _benchmark_fixture(root: Path) -> tuple[Path, dict]:
    path = build_demo(root)
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(kind="formal", split="benchmark", docker_image="bear-fixture")
    for row in data["reviews"]:
        row.update(repository_url="https://github.com/example/fixture", source="https://github.com/example/fixture/pull/1",
                   basis="Local test fixture for command compatibility.", reproduction={
                       "source": "from commands import should_exit; print(should_exit('exit'))",
                       "base_output": "True", "head_output": str(not row["expected"]),
                   })
    return path, data


class FormalEvaluationTests(unittest.IsolatedAsyncioTestCase):
    async def test_judge_keeps_duplicate_inconclusive_and_unjudged_findings_in_denominator(self):
        class JudgeFixture:
            key, timeout = "offline", 1

            def describe(self):
                return {"model": "scripted"}

            @asynccontextmanager
            async def skill_query(self, workspace, run):
                async def query(system, payload):
                    return json.dumps({"verdicts": [
                        {"finding_id": "R001", "verdict": "correct", "reason": "Confirmed", "introduced_by_change": True},
                        {"finding_id": "R002", "verdict": "duplicate", "reason": "Same issue as R001",
                         "introduced_by_change": True, "duplicate_of": "R001"},
                        {"finding_id": "R003", "verdict": "insufficient_evidence", "reason": "Unverified trigger",
                         "introduced_by_change": None},
                    ]})
                yield query

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, data = _benchmark_fixture(root)
            directory = manifest.parent
            case = data["reviews"][0]
            write_json(directory / "manifest.json", data)
            write_json(directory / "evaluation.json", {
                "status": "partial", "mode": "eval", "split": "benchmark", "model": "scripted",
                "cases": [{"id": case["id"], "mode": "review", "group": "baseline", "status": "complete", "artifact": "r1"}],
                "pending_cases": [{"id": data["reviews"][1]["id"], "mode": "review", "group": "baseline", "status": "not_run"}],
            })
            artifact = directory / "r1"
            artifact.mkdir()
            write_json(artifact / "review.json", {
                "kind": "repository-review", "version": 1, "status": "complete", "model": "scripted",
                "repo": str(directory / case["repo"]), "base": case["base"], "head": case["head"],
                "findings": [{"id": f"R{index:03}", "path": "commands.py", "line": 2, "side": "new",
                              "title": "exit", "evidence": "Observation", "impact": "Incompatible change"}
                             for index in range(1, 5)],
            })
            output, result = await judge_directory(directory, root, model=JudgeFixture())
            self.assertTrue(result["same_model_as_review"])
            self.assertEqual(result["status"], "partial")
            metrics = result["groups"]["baseline"]
            self.assertEqual(metrics["gold"]["tasks"], 2)
            self.assertEqual(metrics["judge"]["precision"], 0.25)
            self.assertEqual(metrics["judge"]["coverage"], 0.75)
            self.assertEqual([metrics["judge"][key] for key in ("duplicate", "insufficient_evidence", "unjudged")], [1, 1, 1])
            self.assertTrue((output / "summary.md").is_file())

    async def test_failed_preflight_blocks_model_and_counts_every_case(self):
        class ProbeFixture(PytestRunner):
            def __init__(self):
                self.image = "fixture-image"
                self.timeout = 15

            async def run_probe(self, workspace, source):
                output = str('"exit"' in (workspace / "commands.py").read_text(encoding="utf-8"))
                return {"outcome": "completed", "exit_code": 0, "shortened": False, "output": output}

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, data = _benchmark_fixture(root)
            data["fixes"] = []
            data["reviews"][0]["expected"][0]["start_line"] = 20
            data["reviews"][0]["expected"][0]["end_line"] = 20
            write_json(manifest, data)
            model = Model("scripted", "anthropic", None, "offline")
            with patch("repo_agent.evaluation.review", new_callable=AsyncMock) as review:
                directory, report = await evaluate(manifest, model=model, output=root, runner=ProbeFixture(),
                                                   baseline_skill=DEFAULT_SKILL, evolved_skill=None)
            review.assert_not_awaited()
            self.assertEqual((report["status"], report["planned_runs"], report["runs"]), ("failed", 2, 0))
            group = report["summary"]["review"]["baseline"]
            self.assertEqual((group["tasks"], group["complete"], group["known_defects"], group["recall"]), (2, 0, 1, 0.0))
            self.assertEqual([row["status"] for row in report["pending_cases"]], ["invalid_dataset", "not_run"])
            self.assertIn("上游验证", (directory / "summary.md").read_text(encoding="utf-8"))
            _, independent = await judge_directory(directory, root, model=None)
            self.assertEqual(independent["groups"]["baseline"]["gold"]["tasks"], 2)
            self.assertIsNone(independent["groups"]["baseline"]["judge"]["precision"])

    @unittest.skipUnless(os.environ.get("BEAR_TEST_DOCKER_IMAGE"), "Formal snapshot test uses the local Docker image.")
    async def test_visible_pass_with_independent_hidden_failures_is_unresolved(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, data = _benchmark_fixture(root)
            data["reviews"] = []
            case, = data["fixes"]
            repo = Repository(manifest.parent / case["repo"])
            git(repo.path, "checkout", "--detach", case["commit"])
            (repo.path / "commands.py").write_text(
                'def should_exit(text):\n    return text.strip() in {"exit", "quit", "/quit"}\n', encoding="utf-8",
            )
            git(repo.path, "commit", "-qam", "Restore exit in the source fixture")
            reference = repo.commit("HEAD")
            case.update(repository_url="https://github.com/example/fixture", source="https://github.com/example/fixture/pull/2",
                        reference_fix=reference, failure_terms=["should_exit"])
            hidden_patch = manifest.parent / case["test_patch"]
            hidden_patch.write_text(
                "diff --git a/tests/test_extra.py b/tests/test_extra.py\nnew file mode 100644\n"
                "--- /dev/null\n+++ b/tests/test_extra.py\n@@ -0,0 +1,9 @@\n"
                "+import pytest\n+from commands import should_exit\n+\n"
                '+@pytest.mark.parametrize("text", [" exit ", "\\texit"])\n'
                "+def test_exit_with_whitespace(text):\n+    assert should_exit(text)\n+\n"
                '+def test_keeps_slash_command():\n+    assert should_exit("/quit")\n', encoding="utf-8", newline="\n",
            )
            write_json(manifest, data)
            runner = PytestRunner(local=False, image=os.environ["BEAR_TEST_DOCKER_IMAGE"], timeout=20)
            adapter = ScriptedAdapter("anthropic", [
                [ToolCall("read", "read_file", {"file_path": "commands.py"})],
                [ToolCall("edit", "edit_file", {"file_path": "commands.py", "old_string": "    return text.strip()",
                                               "new_string": '    if text == "exit":\n        return True\n    return text.strip()'}),
                 ToolCall("verify", "verify_fix_tests", {})],
                "Fixed",
            ])
            with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                directory, result = await evaluate(manifest, model=Model("scripted", "anthropic", None, "offline"),
                                                   output=root, runner=runner, baseline_skill=DEFAULT_SKILL, evolved_skill=None)
            row, = result["cases"]
            self.assertEqual((row["status"], row["reason"]), ("unresolved", "independent_tests_failed"))
            metrics = result["summary"]["fix"]
            self.assertEqual(metrics["fail_to_pass"], {"passed": 1, "total": 1})
            self.assertEqual(metrics["pass_to_pass"], {"passed": 1, "total": 1})
            self.assertEqual(metrics["hidden"], {"passed": 1, "total": 3})
            prompts = json.dumps(adapter.requests)
            self.assertNotIn("test_extra.py", prompts)
            self.assertNotIn(reference, prompts)
            self.assertTrue((directory / row["artifact"] / "patch.diff").is_file())
