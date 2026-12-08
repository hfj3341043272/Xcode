from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import importlib.util
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agents.model_response import ToolCall
from agents.permissions import WorkspacePermissions
from agents.tool_executor import ToolExecutor
from agents.tool_registry import INLINE_TOOL_RESULT_BYTES, ToolRegistry, ToolResult, ToolSpec
from agents.tool_schemas import VerifyFixTestsArgs
from agents.tools import file_registry

from harness_fixtures import ScriptedAdapter
from agents.skill_evolution import ONLINE_PROVENANCE_LOG, USAGE_LOG

from repo_agent.demo import build_demo
from repo_agent.evaluation import Expected, Manifest, evaluate, grade_review, resume_evaluation, validate_manifest
from repo_agent.feedback import evolve_feedback, propose, publish
from repo_agent.fix import TestPlan as FixTestPlan, fix, fix_from_review
from repo_agent.review import DEFAULT_SKILL, Review, number_diff, review
from repo_agent.runtime import Model, Run
from repo_agent.sandbox import PytestRunner, TestResult as SandboxResult
from repo_agent.workspace import Repository, git


class ScriptedModel:
    def describe(self) -> dict:
        return {"model": "scripted-test"}

    async def run(self, *, workspace, registry, edit, **kwargs) -> dict:
        permissions = WorkspacePermissions(workspace, edit=edit, protected=kwargs.get("protected"))
        executor = ToolExecutor(permissions, agent_id="test", observer=lambda _: None)

        async def call(tool, **args):
            return await executor.execute(ToolCall("model", tool, args), registry)

        if edit:
            prompt = kwargs["prompt"]
            assert "Visible baseline evidence" in prompt and "assert should_exit" in prompt
            assert "test_extra.py" not in prompt
            assert set(registry.names()) == {"read_file", "list_files", "grep_search", "write_file", "edit_file", "verify_fix_tests"}
            assert not (await call("verify_fix_tests")).ok
            assert (await call("read_file", file_path="commands.py")).ok
            assert (await call("edit_file", file_path="commands.py", old_string='{"quit", "/quit"}',
                               new_string='{"exit", "quit", "/quit"}')).ok
            assert (await call("write_file", file_path="fix_notes.md", content="Retain the legacy exit spelling.\n")).ok
            assert (await call("verify_fix_tests")).ok
        else:
            assert set(registry.names()) == {"read_file", "list_files", "grep_search", "review_diff", "submit_review"}
            diff = await call("review_diff", path="commands.py")
            findings = []
            source = (workspace / "commands.py").read_text(encoding="utf-8")
            if '"exit"' not in source:
                findings.append({
                    "path": "commands.py", "line": 2, "severity": "medium", "title": "Legacy exit is missing",
                    "evidence": "The set now excludes exit.", "impact": "Existing users cannot exit with the documented command.",
                })
            assert diff.ok
            assert (await call("submit_review", summary="Reviewed changed command", findings=findings)).ok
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
            executor = ToolExecutor(WorkspacePermissions(repo.path), agent_id="review", observer=lambda _: None)

            async def invoke(handler, name, arguments):
                return await executor.execute(ToolCall("test", name, arguments), ToolRegistry(handler.tools))

            finding = {
                "title": "Removed exit", "evidence": "exit is missing", "impact": "Cannot exit",
                "severity": "medium", "path": "commands.py", "line": 2,
            }
            source_args = {"path": "commands.py", "source_line": 2, "context_lines": 0}
            for side, expected in (("old", '{"exit", "quit"}'), ("new", '{"quit", "/quit"}')):
                source = await invoke(review, "review_diff", {**source_args, "side": side})
                self.assertTrue(source.ok)
                page = json.loads(source.text)
                self.assertEqual((page["start_line"], page["end_line"]), (2, 2))
                self.assertIn(expected, page["source"])
            self.assertFalse((await invoke(review, "review_diff", {**source_args, "offset": 1})).ok)
            self.assertFalse((await invoke(review, "submit_review", {"summary": "checked", "findings": [finding]})).ok)
            diff = await invoke(review, "review_diff", {"path": "commands.py"})
            evidence = json.loads(diff.text)["diff"]
            self.assertIn('-2 |    return text.strip() in {"exit", "quit"}', evidence)
            self.assertIn('+2 |    return text.strip() in {"quit", "/quit"}', evidence)
            different_view = {"path": "commands.py", "context_lines": 20}
            self.assertFalse((await invoke(review, "review_diff", {**different_view, "offset": 1})).ok)
            self.assertFalse((await invoke(review, "review_diff", {**different_view, "context_lines": 41})).ok)
            expanded = await invoke(review, "review_diff", different_view)
            self.assertTrue(expanded.ok)
            self.assertEqual(json.loads(expanded.text)["context_lines"], 20)
            for invalid in ({**finding, "line": True}, {**finding, "severity": "critical"},
                            {**finding, "side": "base"}, {**finding, "extra": "unexpected"}):
                result = await invoke(review, "submit_review", {"summary": "checked", "findings": [invalid]})
                self.assertIn("Invalid tool arguments", result.text)
            self.assertEqual(review.draft_findings, [])
            correction = await invoke(review, "submit_review", {"summary": "checked", "findings": [{**finding, "line": 1}, finding]})
            self.assertFalse(correction.ok)
            self.assertIn("Nearby changed lines: 2.", correction.text)
            self.assertEqual([item["line"] for item in review.draft_findings], [2])
            accepted = await invoke(review, "submit_review", {"summary": "checked", "findings": [finding]})
            self.assertTrue(accepted.ok)
            self.assertTrue(accepted.terminal)
            self.assertEqual(review.submission[1][0]["line_text"].strip(), 'return text.strip() in {"quit", "/quit"}')
            previewed = Review(repo, case["base"], case["head"])
            self.assertIn('{"quit", "/quit"}', previewed.initial_diff())
            self.assertTrue((await invoke(previewed, "submit_review", {"summary": "checked", "findings": [finding]})).ok)

    async def test_large_unicode_diff_stays_inline_until_all_pages_are_read(self):
        with TemporaryDirectory() as temporary:
            manifest = build_demo(Path(temporary))
            case = json.loads(manifest.read_text(encoding="utf-8"))["reviews"][0]
            repo = Repository(manifest.parent / case["repo"])
            handler = Review(repo, case["base"], case["head"])
            registry = ToolRegistry(handler.tools)
            executor = ToolExecutor(WorkspacePermissions(repo.path), agent_id="review", observer=lambda _: None)
            raw_diff = "@@ -1 +1 @@\n-old\n+" + "改" * 21_000 + "\n"
            path = "commands.py"
            offset, pieces = 0, []
            with patch.object(repo, "diff", return_value=raw_diff):
                while offset is not None:
                    result = await executor.execute(
                        ToolCall("page", "review_diff", {"path": path, "offset": offset}), registry,
                    )
                    self.assertTrue(result.ok)
                    self.assertLessEqual(len(result.text.encode("utf-8")), INLINE_TOOL_RESULT_BYTES)
                    page = json.loads(result.text)
                    pieces.append(page["diff"])
                    next_offset = page["next_offset"]
                    if next_offset is not None:
                        self.assertGreater(next_offset, offset)
                        self.assertNotIn(path, handler.covered)
                    offset = next_offset
            self.assertEqual("".join(pieces), number_diff(raw_diff))
            self.assertGreater(len(pieces), 1)
            self.assertIn(path, handler.covered)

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

    async def test_review_and_fix_reserve_finalization_budgets(self):
        async def handler(arguments, context):
            return ToolResult("done")

        async def submit(arguments, context):
            nonlocal submitted
            submitted = True
            return ToolResult("done", terminal=True)

        for mode in ("review", "fix"):
            with self.subTest(mode=mode), TemporaryDirectory() as temporary:
                path = Path(temporary)
                run = Run(path, mode)
                submitted = False
                replies = ["Analysis", "Final"]
                if mode == "review":
                    (path / "example.py").write_text("answer = 42\n", encoding="utf-8")
                    replies = ["Analysis",
                               [ToolCall("read", "read_file", {"file_path": "example.py"})],
                               [ToolCall("submit", "submit_review", {})]]
                adapter = ScriptedAdapter("anthropic", replies)
                registry = file_registry(edit=mode == "fix")
                registry.register(ToolSpec("submit_review", "Submit", VerifyFixTestsArgs, submit))
                registry.register(ToolSpec("verify_fix_tests", "Verify", VerifyFixTestsArgs, handler))
                condition = ("review_submitted" if mode == "review" else "fix_verified")
                with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                    result = await Model("test", "anthropic", None, "offline", max_turns=4).run(
                        workspace=path, run=run, instructions="Inspect changes", prompt="Start", registry=registry,
                        edit=mode == "fix", **{condition: lambda: submitted},
                    )
                trace = [json.loads(line) for line in (run.path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertIn(mode + "_finalization", [event["event"] for event in trace])
                if mode == "review":
                    self.assertIn("review_evidence_recheck", [event["event"] for event in trace])
                    self.assertEqual(set(adapter.requests[1][2]), {"read_file", "grep_search", "submit_review"})
                    self.assertEqual(adapter.requests[-1][2], ["submit_review"])
                    self.assertIn("answer = 42", json.dumps(adapter.requests[-1][1]))
                    self.assertEqual(len(adapter.requests), 3)
                    self.assertEqual(result["stop_reason"], "terminal")
                    self.assertEqual(result["tokens"], {"input": 21, "output": 6})
                else:
                    self.assertEqual(adapter.requests[0][2], adapter.requests[1][2])
                    self.assertEqual(result["tokens"], {"input": 14, "output": 4})

    async def test_fix_restores_a_verified_candidate_after_a_bad_final_edit(self):
        class RegressedModel(ScriptedModel):
            async def run(self, **kwargs):
                result = await super().run(**kwargs)
                (kwargs["workspace"] / "commands.py").write_text(
                    'def should_exit(text):\n    return text.strip() in {"quit"}\n', encoding="utf-8", newline="\n",
                )
                return result

        class CommandRunner(PytestRunner):
            async def run(self, workspace, node, log):
                expected = "exit" if node.endswith("test_accepts_exit") else "quit"
                source = (workspace / "commands.py").read_text(encoding="utf-8")
                passed = f'"{expected}"' in source
                log.parent.mkdir(parents=True, exist_ok=True)
                log.write_text(f'assert should_exit("{expected}")', encoding="utf-8")
                return SandboxResult(node, "passed" if passed else "failed", int(not passed), str(log))

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = build_demo(root)
            case = Manifest.model_validate_json(manifest.read_text(encoding="utf-8")).fixes[0]
            directory, report = await fix(
                Repository(manifest.parent / case.repo), case.commit, issue=case.issue,
                plan=FixTestPlan(case.fail_to_pass, case.pass_to_pass), model=RegressedModel(),
                runner=CommandRunner(local=True, image=None, timeout=15), output=root,
            )
            self.assertEqual((report["status"], report["patch_source"]), ("complete", "verified_candidate"))
            exported = (directory / "patch.diff").read_bytes()
            self.assertIn(b'{"exit", "quit", "/quit"}', exported)
            self.assertEqual(report["patch_sha256"], hashlib.sha256(exported).hexdigest())
            self.assertTrue(report["verification"])
            for observation in report["verification"]:
                self.assertEqual(observation["outcome"], "passed")
                self.assertIn("clean-verify-fallback", observation["log"])

    async def test_model_timeout_closes_adapter_and_keeps_trace(self):
        class SlowAdapter(ScriptedAdapter):
            async def generate(self, *args, **kwargs):
                await asyncio.Event().wait()

        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            adapter = SlowAdapter("openai", [])
            with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                run = Run(path, "review")
                with self.assertRaises(asyncio.TimeoutError):
                    await Model("test", "openai", None, "offline", timeout=0.05).run(
                        workspace=path, run=run, instructions="Inspect changes", prompt="Start",
                        registry=file_registry(), edit=False,
                    )
            self.assertTrue(adapter.closed)
            trace = [json.loads(line) for line in (run.path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertTrue(any(row["event"] == "model_response" and row["status"] == "interrupted" for row in trace))

    async def test_evaluation_preserves_results_and_stops_on_account_error(self):
        class InsufficientBalance(Exception):
            status_code = 402

        class RestartableModel(ScriptedModel):
            def __init__(self, fail_at=None):
                self.calls = 0
                self.fail_at = fail_at

            def describe(self):
                return Model("scripted-test", "anthropic", None, "offline").describe()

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
            skill = location / "baseline-skill.md"
            skill.write_text(skill.read_text(encoding="utf-8") + "\n- changed frozen rules\n", encoding="utf-8")
            with patch("repo_agent.evaluation.Model.configured", return_value=recovered):
                with self.assertRaisesRegex(ValueError, "frozen inputs differ"):
                    await resume_evaluation(location, output=root)
            self.assertEqual(recovered.calls, 3)

    async def test_selected_review_group_is_preserved_on_resume(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = build_demo(root)
            data = json.loads(manifest.read_text(encoding="utf-8"))
            manifest.write_text(json.dumps({**data, "kind": "formal"}), encoding="utf-8")
            model = ScriptedModel()
            settings = Model("scripted-test", "anthropic", None, "offline").describe()
            with patch.object(model, "describe", return_value=settings):
                path, report = await evaluate(
                    manifest, model=model, output=root, runner=None, baseline_skill=DEFAULT_SKILL,
                    evolved_skill=None, case_ids=("missing-exit",), review_groups=("baseline",),
                )
                self.assertEqual(report["planned_runs"], 1)
                self.assertEqual(report["review_groups"], ["baseline"])
                self.assertEqual([(row["id"], row["group"]) for row in report["cases"]], [("missing-exit", "baseline")])
                with patch("repo_agent.evaluation.Model.configured", return_value=model):
                    with patch.object(model, "run", side_effect=AssertionError("The selected review is already complete.")):
                        _, resumed = await resume_evaluation(path, output=root)
                self.assertEqual(resumed["reused_runs"], 1)
                self.assertEqual(resumed["cases"], report["cases"])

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
            source_repo, commit, issue, source = fix_from_review(location / "review.json", "R001")
            self.assertEqual((source_repo.path, commit), (repo.path, new_review["head"]))
            self.assertIn("Legacy exit is missing", issue)
            self.assertEqual(source["finding_id"], "R001")

            class InsufficientBalance(Exception):
                status_code = 402

            class UnavailableAdapter(ScriptedAdapter):
                async def side_query(self, *args, **kwargs):
                    raise InsufficientBalance()

            adapter = UnavailableAdapter("anthropic", [])
            with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                failed, status = await evolve_feedback(report_path, "R001", note,
                                                       Model("test", "anthropic", None, "offline"), root)
            self.assertEqual((status["status"], status["reason"]), ("provider_error", "model_http_402"))
            self.assertFalse((failed / "candidate-skill.md").exists())
            self.assertTrue(adapter.closed)
