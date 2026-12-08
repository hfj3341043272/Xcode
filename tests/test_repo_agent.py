from __future__ import annotations

from contextlib import asynccontextmanager
import importlib.util
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agents.agent import Agent
from agents.skill_evolution import ONLINE_PROVENANCE_LOG, USAGE_LOG
from agents.tools import ToolResult

from repo_agent.demo import build_demo
from repo_agent.evaluation import Expected, Manifest, evaluate, grade_review, resume_evaluation, validate_manifest
from repo_agent.feedback import evolve_feedback, propose, publish
from repo_agent.review import DEFAULT_SKILL, Review, review
from repo_agent.runtime import Model, Run, file_tools, path_guard
from repo_agent.sandbox import PytestRunner
from repo_agent.workspace import Repository, git


class ScriptedModel:
    def describe(self) -> dict:
        return {"model": "scripted-test"}

    async def run(self, *, workspace, handlers, edit, **kwargs) -> dict:
        if edit:
            prompt = kwargs["prompt"]
            assert "Visible baseline evidence" in prompt and "assert should_exit" in prompt
            assert "test_extra.py" not in prompt
            path = workspace / "commands.py"
            path.write_text(path.read_text(encoding="utf-8").replace('{"quit", "/quit"}', '{"exit", "quit", "/quit"}'), encoding="utf-8")
            (workspace / "fix_notes.md").write_text("Retain the legacy exit spelling.\n", encoding="utf-8")
        else:
            diff = await handlers["review_diff"]({"path": "commands.py"})
            findings = []
            source = (workspace / "commands.py").read_text(encoding="utf-8")
            if '"exit"' not in source:
                findings.append({
                    "path": "commands.py", "line": 2, "severity": "medium", "title": "Legacy exit is missing",
                    "evidence": "The set now excludes exit.", "impact": "Existing users cannot exit with the documented command.",
                })
            assert diff.ok
            assert (await handlers["submit_review"]({"summary": "Reviewed changed command", "findings": findings})).ok
        return {"text": "done", "tokens": {"input": 0, "output": 0}}


class RepoAgentTests(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(importlib.util.find_spec("pytest"), "The integration test executes pytest in local snapshots.")
    async def test_evaluation_checks_independent_test_patch_and_preserves_repository(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = build_demo(root)
            case = json.loads(manifest.read_text(encoding="utf-8"))["reviews"][0]
            repo = Repository(manifest.parent / case["repo"])
            source = repo.path / "commands.py"
            source.write_text("uncommitted source contents\n", encoding="utf-8")
            initial_status = git(repo.path, "status", "--porcelain")
            initial_head = repo.commit("HEAD")
            location, report = await evaluate(
                manifest, model=ScriptedModel(), output=root, runner=PytestRunner(local=True, image=None, timeout=15),
                baseline_skill=DEFAULT_SKILL, evolved_skill=None,
            )
            self.assertEqual(report["runs"], 5)
            self.assertEqual(report["status"], "complete")
            frozen = Manifest.model_validate_json((location / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue((location / frozen.fixes[0].test_patch).is_file())
            self.assertEqual(report["summary"]["review"]["baseline"]["tp"], 1)
            self.assertEqual(report["summary"]["review"]["baseline"]["fp"], 0)
            self.assertEqual(report["summary"]["fix"]["resolved"], 1)
            fix = next(row for row in report["cases"] if row["mode"] == "fix")
            self.assertIn(b"fix_notes.md", (location / fix["artifact"] / "patch.diff").read_bytes())
            self.assertEqual(fix["grading_baseline"][0]["outcome"], "failed")
            self.assertEqual(fix["grading_verification"][0]["outcome"], "passed")
            self.assertEqual(repo.commit("HEAD"), initial_head)
            self.assertEqual(git(repo.path, "status", "--porcelain"), initial_status)
            self.assertEqual(source.read_text(encoding="utf-8"), "uncommitted source contents\n")

    async def test_review_checks_changed_lines_and_coverage(self):
        with TemporaryDirectory() as temporary:
            manifest = build_demo(Path(temporary))
            case = json.loads(manifest.read_text(encoding="utf-8"))["reviews"][0]
            repo = Repository(manifest.parent / case["repo"])
            review = Review(repo, case["base"], case["head"])
            finding = {
                "title": "Removed exit", "evidence": "exit is missing", "impact": "Cannot exit",
                "severity": "medium", "path": "commands.py", "line": 2,
            }
            self.assertFalse((await review.submit({"summary": "checked", "findings": [finding]})).ok)
            evidence = json.loads((await review.get_diff({"path": "commands.py"})).text)["diff"]
            self.assertIn('-2 |    return text.strip() in {"exit", "quit"}', evidence)
            self.assertIn('+2 |    return text.strip() in {"quit", "/quit"}', evidence)
            correction = await review.submit({"summary": "checked", "findings": [{**finding, "line": 1}, finding]})
            self.assertFalse(correction.ok)
            self.assertIn("Nearby changed lines: 2.", correction.text)
            self.assertEqual([item["line"] for item in review.draft_findings], [2])
            accepted = await review.submit({"summary": "checked", "findings": [finding]})
            self.assertTrue(accepted.ok)
            self.assertTrue(accepted.terminal)
            self.assertEqual(review.submission[1][0]["line_text"].strip(), 'return text.strip() in {"quit", "/quit"}')
            previewed = Review(repo, case["base"], case["head"])
            self.assertIn('{"quit", "/quit"}', previewed.initial_diff())
            self.assertTrue((await previewed.submit({"summary": "checked", "findings": [finding]})).ok)

    async def test_validation_reports_an_anchor_outside_changed_lines(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = build_demo(root)
            manifest = json.loads(path.read_text(encoding="utf-8"))
            valid = manifest["reviews"][0]
            invalid = {**valid, "id": "bad-anchor", "expected": [
                {**valid["expected"][0], "start_line": 1, "end_line": 1},
            ]}
            path.write_text(json.dumps({**manifest, "reviews": [valid, invalid], "fixes": []}), encoding="utf-8")
            directory, report = await validate_manifest(path, runner=None, output=root)
            self.assertEqual((report["status"], report["valid"], report["total"]), ("failed", 1, 2))
            self.assertIn("misses the new diff", report["cases"][1]["reason"])
            self.assertTrue((directory / "validation.json").is_file())

    async def test_registered_tools_obey_the_tool_list_and_path_guard(self):
        with TemporaryDirectory() as temporary:
            workspace = Path(temporary).resolve()

            async def accepted(arguments: dict) -> ToolResult:
                return ToolResult(arguments["body"])

            definition = {"name": "review_submission", "description": "Log test review", "input_schema": {
                "type": "object", "properties": {"body": {"type": "string"}}, "required": ["body"],
            }}
            agent = Agent(
                api_protocol="openai", model="test-model", api_key="test-key", workspace=workspace,
                persist_sessions=False, is_sub_agent=True, custom_system_prompt="Review.", custom_tools=[definition],
                tool_handlers={"review_submission": accepted}, tool_path_guard=path_guard(workspace),
            )
            try:
                self.assertEqual((await agent._run_tool_call("review_submission", {"body": "accepted"})).text, "accepted")
                self.assertFalse((await agent._run_tool_call("review_submission", {"body": 123})).ok)
                self.assertFalse((await agent._run_tool_call("run_shell", {"command": "git status"})).ok)
                self.assertTrue(path_guard(workspace, {"test_example.py"})("edit_file", workspace / "test_example.py"))
            finally:
                await agent.aclose()

    async def test_review_reserves_a_submission_round(self):
        attempts = []

        class FakeAgent:
            def __init__(self, *, max_turns, custom_tools, enable_folding, fold_observer, **kwargs):
                self.max_turns, self.tools, self.current_turns = max_turns, custom_tools, 0
                assert enable_folding
                fold_observer({"trigger": "manual", "agent_session_id": "test", "pre_fold_input_tokens": 30,
                               "memory": {"next_steps": ["Submit findings"]}})

            async def run_once(self, prompt):
                attempts.append((self.max_turns, [tool["name"] for tool in self.tools]))
                self.current_turns = self.max_turns
                return {"text": "done", "tokens": {"input": 2, "output": 1}}

            async def aclose(self):
                pass

        with TemporaryDirectory() as temporary, patch("repo_agent.runtime.Agent", FakeAgent):
            path = Path(temporary)
            run = Run(path, "review")
            result = await Model("test", "anthropic", None, "test-key", max_turns=4).run(
                workspace=path, run=run, instructions="Inspect changes", prompt="Review",
                tools=[{"name": "review_diff"}, {"name": "submit_review"}], handlers={}, path_guard=None,
                edit=False, review_submitted=lambda: False,
            )
            self.assertTrue((run.path / "folded-test.json").is_file())
        self.assertEqual(attempts, [(2, ["review_diff", "submit_review"]), (4, ["submit_review"])])
        self.assertEqual(result["tokens"], {"input": 4, "output": 2})

    async def test_evaluation_preserves_results_and_stops_on_account_error(self):
        class InsufficientBalance(Exception):
            status_code = 402

        class RestartableModel(ScriptedModel):
            def __init__(self, fail_at=None):
                self.calls = 0
                self.fail_at = fail_at

            def describe(self):
                return {"model": "scripted-test", "protocol": "anthropic", "max_tool_batches": 18, "timeout_seconds": 180}

            async def run(self, **kwargs):
                self.calls += 1
                if self.calls == self.fail_at:
                    raise InsufficientBalance()
                return await super().run(**kwargs)

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = build_demo(root)
            data = json.loads(manifest.read_text(encoding="utf-8"))
            data["fixes"] = []
            manifest.write_text(json.dumps(data), encoding="utf-8")
            location, report = await evaluate(
                manifest, model=RestartableModel(fail_at=2), output=root, runner=None,
                baseline_skill=DEFAULT_SKILL, evolved_skill=None,
            )
            self.assertTrue((location / "manifest.json").exists())
            self.assertEqual((report["status"], report["reason"], report["runs"], report["planned_runs"]),
                             ("partial", "model_http_402", 2, 4))
            self.assertEqual(report["summary"]["review"]["baseline"]["provider_errors"], 1)
            self.assertIsNone(report["summary"]["review"]["baseline"]["recall"])

            saved = (location / "evaluation.json").read_bytes()
            recovered = RestartableModel()
            with patch("repo_agent.evaluation.Model.configured", return_value=recovered):
                new_path, resumed = await resume_evaluation(location, output=root)
            self.assertEqual(recovered.calls, 3)
            self.assertEqual((resumed["status"], resumed["runs"], resumed["reused_runs"]), ("complete", 4, 1))
            self.assertEqual(resumed["cases"][0], report["cases"][0])
            self.assertTrue((new_path / report["cases"][0]["artifact"] / "review.json").is_file())
            self.assertEqual((location / "evaluation.json").read_bytes(), saved)

    def test_findings_are_matched_once_and_unmatched_findings_are_visible(self):
        expected = [Expected(path="cli.py", start_line=2, end_line=3), Expected(path="cli.py", start_line=2, end_line=2)]
        base = {"path": "cli.py", "side": "new", "title": "defect", "evidence": "evidence", "impact": "impact"}
        result = grade_review({"findings": [
            {**base, "line": 2, "id": "R001"}, {**base, "line": 3, "id": "R002"}, {**base, "line": 2, "id": "R003"},
        ]}, expected)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (2, 1, 0))

    def test_feedback_requires_matching_rule_version_before_publish(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = "# Code Review\n"
            snapshot = root / "review-skill.md"
            snapshot.write_text(original, encoding="utf-8")
            report = root / "review.json"
            report.write_text(json.dumps({
                "kind": "repository-review", "version": 1, "findings": [], "run_id": "example",
                "skill_sha256": hashlib.sha256(original.encode()).hexdigest(),
            }), encoding="utf-8")
            candidate = propose(report, None, "Former aliases must still work.", "Check compatibility of command aliases.", root)
            target = root / "SKILL.md"
            target.write_text(original, encoding="utf-8")
            publish(candidate, target)
            self.assertIn("Check compatibility of command aliases.", target.read_text(encoding="utf-8"))
            with self.assertRaisesRegex(ValueError, "active checklist has changed"):
                publish(candidate, target)

    async def test_review_feedback_reuses_extraction_merge_and_skill_loading(self):
        note = "以后修改公开命令时要检查旧的别名"
        rule = "Check whether earlier aliases still work when a public command changes."

        class FeedbackModel(ScriptedModel):
            timeout = 10
            scopes = []

            @asynccontextmanager
            async def skill_query(self, workspace, run):
                async def query(system, payload):
                    request = json.loads(payload)
                    if "Extractor" in system:
                        assert request["messages"][-1]["content"] == note
                        return json.dumps({"skills": [{
                            "name": "code_review", "description": "Review CLI changes",
                            "instructions": rule, "evidence": note,
                        }]})
                    self.scopes.append([item["name"] for item in request["existing_skills"]])
                    return json.dumps({"action": "merge", "target_skill": "code_review",
                                       "additional_rules": ["Check code correctness.", rule, rule.upper()]})

                yield query

            async def run(self, **kwargs):
                assert rule in kwargs["instructions"]
                return await super().run(**kwargs)

        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            report_path = root / "review.json"
            original = "---\nname: code_review\ndescription: Check changes\nversion: 0.1.0\n---\n\nCheck code correctness.\n"
            (root / "review-skill.md").write_text(original, encoding="utf-8")
            report_path.write_text(json.dumps({
                "kind": "repository-review", "version": 1, "findings": [{"id": "R001", "title": "Legacy alias missing"}],
                "run_id": "example", "skill_sha256": hashlib.sha256(original.encode()).hexdigest(),
            }), encoding="utf-8")
            active = root / "SKILL.md"
            active.write_text(original, encoding="utf-8")
            model = FeedbackModel()
            candidate, result = await evolve_feedback(report_path, "R001", note, model, root)
            self.assertEqual(result["status"], "ready_for_review")
            self.assertEqual(model.scopes, [["code_review"]])
            self.assertEqual(active.read_text(encoding="utf-8"), original)
            merged = (candidate / "candidate-skill.md").read_text(encoding="utf-8")
            self.assertIn("0.1.1", merged)
            self.assertEqual(merged.count("Check code correctness."), 1)
            self.assertEqual(merged.casefold().count(rule.casefold()), 1)
            self.assertTrue((candidate / "draft" / ".bear" / "skill-evolution" / ONLINE_PROVENANCE_LOG).is_file())

            publish(candidate, active)
            manifest = build_demo(root)
            case = json.loads(manifest.read_text(encoding="utf-8"))["reviews"][0]
            repo = Repository(manifest.parent / case["repo"])
            location, new_review = await review(repo, case["base"], case["head"], focus="", skill=active,
                                                model=model, output=root, explore=True)
            self.assertEqual(new_review["status"], "complete")
            self.assertEqual(new_review["skill_name"], "code_review")
            self.assertTrue((location / ".bear" / "skill-evolution" / USAGE_LOG).is_file())

    async def test_explore_subagent_inherits_repository_boundary(self):
        child_options = []

        class Child:
            def __init__(self, **options):
                child_options.append(options)
                self._aborted = False
                self.total_input_tokens = self.total_output_tokens = 0
                self.side_input_tokens = self.side_output_tokens = self.current_turns = 0

            async def run_once(self, prompt):
                return {"text": "Found the call site."}

            async def aclose(self):
                pass

        with TemporaryDirectory() as temporary:
            workspace = Path(temporary).resolve()
            guard = path_guard(workspace)
            observer = lambda event: None
            parent = Agent(api_protocol="openai", model="test-model", api_key="test-key", workspace=workspace,
                           persist_sessions=False, quiet=True, custom_system_prompt="Review.", custom_tools=file_tools(explore=True),
                           tool_path_guard=guard, run_observer=observer)
            try:
                with patch("agents.agent.Agent", Child):
                    self.assertFalse((await parent._run_tool_call("agent", {"type": "general", "description": "Test", "prompt": "Test"})).ok)
                    result = await parent._run_tool_call("agent", {"type": "explore", "description": "Find callers", "prompt": "Find uses of exit."})
                self.assertTrue(result.ok)
                self.assertEqual({tool["name"] for tool in child_options[0]["custom_tools"]}, {"read_file", "list_files", "grep_search"})
                self.assertIs(child_options[0]["tool_path_guard"], guard)
                self.assertIs(child_options[0]["run_observer"], observer)
            finally:
                await parent.aclose()
