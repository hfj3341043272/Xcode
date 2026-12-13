from __future__ import annotations

from contextlib import asynccontextmanager
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agents.model_response import InvalidToolStream, ModelResponse, TokenUsage, ToolCall
from agents.tools import file_registry
from harness_fixtures import ScriptedAdapter
from repo_agent.demo import build_demo
from repo_agent.evaluation import evaluate
from repo_agent.review import DEFAULT_SKILL, review
from repo_agent.review_judge import judge_directory
from repo_agent.runtime import Model, Run
from repo_agent.sandbox import PytestRunner, TestResult
from repo_agent.test_preparation import prepare_tests
from repo_agent.workspace import Repository, git


FINDING = {
    "path": "commands.py", "line": 2, "severity": "medium", "title": "Legacy exit was removed",
    "evidence": "The new command set omits exit.", "impact": "Existing scripts cannot exit using the older command.",
}
BEHAVIOR = {"trigger": "Call should_exit with exit", "old_behavior": "Returns True", "new_behavior": "Returns False"}


def fixture(root: Path):
    manifest = build_demo(root)
    case = json.loads(manifest.read_text(encoding="utf-8"))["reviews"][0]
    return manifest, case, Repository(manifest.parent / case["repo"])


class TaskbookWorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def test_review_repairs_a_citation_then_continues_to_independent_verification(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, case, repo = fixture(root)
            finding = {**FINDING, "behavior": BEHAVIOR, "related_source": [
                {"path": "commands.py", "line": 1},
                {"path": "tests/test_commands.py", "line": 4},
            ]}
            submit = {"summary": "checked", "findings": [finding]}

            async def verify(_, payload):
                evidence = json.loads(payload)[0]["related_source"]
                self.assertIn("def should_exit", evidence[0]["source"])
                self.assertIn("assert should_exit", evidence[1]["source"])
                return '{"verdicts":[{"finding":"R001","status":"confirmed","reason":"The old exit contract regressed."}]}'

            adapter = ScriptedAdapter("anthropic", [
                [ToolCall(f"read-{i}", "review_diff", {"path": "commands.py"})] for i in range(3)
            ] + [
                [ToolCall("draft", "submit_review", submit)],
                [ToolCall("final", "submit_review", submit)],
            ], side=verify)
            with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                _, report = await review(
                    repo, case["base"], case["head"], focus="", skill=None,
                    model=Model("test", "anthropic", None, "offline", max_turns=5), output=root, verify_findings=True,
                )
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["usage"]["tool_batches"], 5)
            self.assertEqual(len(adapter.requests), 5)
            self.assertEqual(len(adapter.side_requests), 1)
            self.assertIn("tests/test_commands.py:4", report["submission_errors"][0])
            self.assertIn("source_excerpts", json.dumps(adapter.requests[-1][1]))

    async def test_required_evidence_is_checked_before_review_terminates(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, case, repo = fixture(root)
            adapter = ScriptedAdapter("anthropic", [
                [ToolCall("draft", "submit_review", {"summary": "checked", "findings": [FINDING]})],
                [ToolCall("final", "submit_review", {"summary": "checked", "findings": [{**FINDING, "behavior": BEHAVIOR}]})],
            ], side=self.confirm)
            with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                _, report = await review(repo, case["base"], case["head"], focus="", skill=None, output=root,
                                         model=Model("test", "anthropic", None, "offline", max_turns=2), verify_findings=True)
            self.assertEqual(report["status"], "complete")
            self.assertIn("old_behavior", report["submission_errors"][0])
            self.assertEqual(len(adapter.side_requests), 1)

    @staticmethod
    async def confirm(_, payload):
        return '{"verdicts":[{"finding":"R001","status":"confirmed","reason":"The old exit contract regressed."}]}'

    async def test_recovery_snapshots_include_actual_inputs_and_meter_unusable_attempts(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            key = "fixture-secret-value"
            run = Run(root, "review")
            adapter = ScriptedAdapter("anthropic", [
                InvalidToolStream("malformed", TokenUsage(9, 0)),
                ModelResponse("truncated", "max_tokens", TokenUsage(12, 10), ended_early=True),
                "completed",
            ])
            with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                result = await Model("test", "anthropic", None, key, record_snapshots=True).run(
                    workspace=root, run=run, registry=file_registry(), edit=False,
                    instructions=f"API key: {key}", prompt=f"Bearer {key}",
                )
            self.assertEqual(result["usage"]["input_tokens"], 28)
            snapshots = sorted([json.loads(path.read_text(encoding="utf-8"))
                                for path in (run.path / "snapshots").glob("*.json")], key=lambda row: row["request_number"])
            self.assertEqual([item["status"] for item in snapshots], ["failed", "complete", "complete"])
            self.assertEqual(snapshots[0]["metering"], "input_only")
            self.assertEqual(snapshots[1]["stop_reason"], "max_tokens")
            self.assertNotIn(key, json.dumps(snapshots))
            trace = [json.loads(line) for line in (run.path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual({item["request_id"] for item in snapshots},
                             {item["request_id"] for item in trace if item["event"] == "model_request"})

    @unittest.skipUnless(os.environ.get("BEAR_TEST_DOCKER_IMAGE"), "Configure a local Docker test image.")
    async def test_prepare_and_freeze_existing_or_generated_pytest(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, case, repo = fixture(root)
            runner = PytestRunner(local=False, image=os.environ["BEAR_TEST_DOCKER_IMAGE"], timeout=20)
            generated = 'from commands import should_exit\n\ndef test_regression():\n    assert should_exit("exit")'
            generated_node = f"tests/test_bear_repro_{hashlib.sha256(generated.encode()).hexdigest()[:16]}.py::test_regression"
            before = git(repo.path, "status", "--porcelain")
            for candidate, node in (({"node": "tests/test_commands.py::test_accepts_exit"}, "tests/test_commands.py::test_accepts_exit"),
                                    ({"source": generated}, generated_node)):
                adapter = ScriptedAdapter("anthropic", [
                    [ToolCall("f2p", "run_tests", candidate),
                     ToolCall("p2p", "run_tests", {"node": "tests/test_commands.py::test_accepts_quit"})],
                    [ToolCall("freeze", "freeze_tests", {"fail_to_pass": node, "pass_to_pass": ["tests/test_commands.py::test_accepts_quit"],
                                                         "failure_evidence": "assert should_exit", "contract": "Keep the older exit spelling."})],
                ])
                with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                    _, report, plan, test_patch = await prepare_tests(
                        repo, case["base"], case["head"], issue="Retain the older exit command.",
                        runner=runner, model=Model("test", "anthropic", None, "offline", max_turns=3), output=root,
                    )
                self.assertEqual(report["status"], "ready", report)
                self.assertEqual(plan.fail_to_pass, (node,))
                self.assertEqual(bool(test_patch), "source" in candidate)
            self.assertEqual(git(repo.path, "status", "--porcelain"), before)

    async def test_judge_rescores_saved_reports_without_exposing_gold_or_group(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, _, _ = fixture(root)
            model = Model("review-model", "anthropic", None, "offline", max_turns=1)
            adapter = ScriptedAdapter("anthropic", [
                [ToolCall("review", "submit_review", {"summary": "checked", "findings": [FINDING]})],
            ])
            with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                directory, _ = await evaluate(manifest, model=model, output=root, runner=None, baseline_skill=DEFAULT_SKILL,
                                              evolved_skill=None, case_ids=("missing-exit",), review_groups=("baseline",))

            class Judge:
                timeout = 1
                key = ""

                def describe(self):
                    return {"model": "separate-judge"}

                @asynccontextmanager
                async def skill_query(self, workspace, run):
                    async def query(system, payload):
                        packet = json.loads(payload)["findings"]
                        assert "group" not in packet[0] and "expected" not in packet[0]
                        assert '"/quit"' in packet[0]["diff"]
                        return '{"verdicts":[{"finding_id":"R001","verdict":"incorrect","reason":"Mock disagreement","introduced_by_change":false}]}'
                    yield query

            _, report = await judge_directory(directory, root, model=Judge())
            group = report["groups"]["baseline"]
            self.assertEqual(group["gold"]["precision"], 1)
            self.assertEqual(group["judge"]["precision"], 0)
            _, offline = await judge_directory(directory, root, model=None)
            self.assertIsNone(offline["groups"]["baseline"]["judge"]["precision"])

    async def test_auto_and_manual_fix_share_hidden_grading(self):
        class FixtureRunner(PytestRunner):
            def __init__(self):
                self.image, self.timeout = "fixture-image", 15

            async def run(self, workspace, node, log):
                commands = (workspace / "commands.py").read_text(encoding="utf-8")
                failed = ("exit" in node or "whitespace" in node) and '"exit"' not in commands
                log.parent.mkdir(parents=True, exist_ok=True)
                log.write_text("AssertionError: assert should_exit" if failed else "passed", encoding="utf-8")
                return TestResult(node, "failed" if failed else "passed", int(failed), str(log))

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, _, _ = fixture(root)
            runner = FixtureRunner()
            for automatic in (False, True):
                preparation = [
                    [ToolCall("f2p", "run_tests", {"node": "tests/test_commands.py::test_accepts_exit"}),
                     ToolCall("p2p", "run_tests", {"node": "tests/test_commands.py::test_accepts_quit"})],
                    [ToolCall("freeze", "freeze_tests", {"fail_to_pass": "tests/test_commands.py::test_accepts_exit",
                                                         "pass_to_pass": ["tests/test_commands.py::test_accepts_quit"],
                                                         "failure_evidence": "assert should_exit",
                                                         "contract": "Keep the older exit spelling."})],
                ]
                edit = [
                    [ToolCall("read", "read_file", {"file_path": "commands.py"})],
                    [ToolCall("edit", "edit_file", {"file_path": "commands.py", "old_string": '{"quit", "/quit"}',
                                                  "new_string": '{"exit", "quit", "/quit"}'}),
                     ToolCall("verify", "verify_fix_tests", {})],
                    "Fixed",
                ]
                adapter = ScriptedAdapter("anthropic", (preparation if automatic else []) + edit)
                with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                    _, report = await evaluate(
                        manifest, model=Model("test", "anthropic", None, "offline", max_turns=5),
                        output=root, runner=runner, baseline_skill=DEFAULT_SKILL, evolved_skill=None,
                        case_ids=("restore-exit",), auto_tests=automatic,
                    )
                row, = report["cases"]
                self.assertEqual((row["status"], row["f2p_passed"], row["p2p_passed"]), ("resolved", 1, 1), row)
                self.assertEqual(row["preparation_status"], "ready" if automatic else None)
                self.assertNotIn("test_extra.py", json.dumps(adapter.requests))
