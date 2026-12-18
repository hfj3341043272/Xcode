from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
import importlib.util
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agents.agent import RequestBudget
from agents.model_response import TokenUsage, ToolCall
from agents.permissions import WorkspacePermissions
from agents.tool_executor import ToolExecutor
from agents.tool_registry import INLINE_TOOL_RESULT_BYTES, ToolRegistry, ToolResult, ToolSpec
from agents.tool_schemas import VerifyFixTestsArgs
from agents.tools import file_registry

from harness_fixtures import ScriptedAdapter
from agents.skill_evolution import ONLINE_PROVENANCE_LOG, USAGE_LOG, revise_checklist

from repo_agent.demo import build_demo
from repo_agent.evaluation import Expected, Manifest, compare_evaluations, evaluate, grade_review, resume_evaluation, validate_manifest
from repo_agent.feedback import FeedbackAnchor, _code_evidence, evolve_feedback, propose, publish
from repo_agent.fix import TestPlan as FixTestPlan, fix, fix_from_review
from repo_agent.review import (
    DEFAULT_SKILL, Review, _comparison_feedback, _prepare_probe_metadata, _read_review_source, number_diff, review,
)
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
    async def test_renamed_diff_preserves_old_anchors_and_reads_an_unchanged_caller(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            git(root, "init", "--template=")
            git(root, "config", "user.name", "Review exercise")
            git(root, "config", "user.email", "fixture@example.invalid")
            old_path, new_path = root / "contract.py", root / "policy.py"
            old_source = "def allowed(value):\n    return value >= 0\n" + "# Retained module notes.\n" * 20
            old_path.write_text(old_source, encoding="utf-8")
            (root / "client.py").write_text("from contract import allowed as check\n\ndef caller():\n    return check(0)\n", encoding="utf-8")
            git(root, "add", ".")
            git(root, "commit", "-qm", "Base contract")
            repo = Repository(root)
            base = repo.commit("HEAD")
            git(root, "mv", old_path.name, new_path.name)
            new_path.write_text(old_source.replace(">= 0", "> 0"), encoding="utf-8")
            git(root, "add", ".")
            git(root, "commit", "-qm", "Move and change policy")
            handler = Review(repo, base, repo.commit("HEAD"))
            self.assertEqual(handler.paths, ["policy.py"])
            self.assertEqual(handler.changes["policy.py"].old_path, "contract.py")
            self.assertIn("-2 |    return value >= 0", handler.initial_diff())
            self.assertEqual(handler.change_ranges["policy.py"]["old"], [[2, 2]])
            self.assertEqual(handler.change_ranges["policy.py"]["new"], [[2, 2]])
            registry = ToolRegistry(handler.tools)
            executor = ToolExecutor(WorkspacePermissions(root), agent_id="offline", observer=handler.observe)

            async def call(name, **args):
                return await executor.execute(ToolCall(name, name, args), registry)

            definition = await call("review_diff", path="policy.py", side="old", source_line=2, callers=True)
            self.assertTrue(definition.ok, definition.text)
            evidence = json.loads(definition.text)
            self.assertEqual(evidence["path"], "contract.py")
            self.assertEqual(evidence["caller_candidates"][0]["call"], "check")
            self.assertEqual(handler._context_record()["callers_checked"], 0)
            self.assertTrue((await call("review_diff", path="client.py", side="old", source_line=4)).ok)
            self.assertEqual(handler._context_record()["callers_checked"], 1)
            submitted = await call("submit_review", summary="Boundary change", findings=[{
                "path": "contract.py", "side": "old", "line": 2, "severity": "medium",
                "title": "Zero is excluded", "evidence": "The new comparison excludes zero.",
                "impact": "Existing callers may reject zero.",
                "related_source": [{"path": "client.py", "side": "old", "line": 4}],
            }])
            self.assertTrue(submitted.terminal, submitted.text)
            feedback = _code_evidence({"repo": str(repo.path), "base": base, "head": handler.head},
                                      FeedbackAnchor("policy.py", 2, 2))
            self.assertIn(">= 0", feedback["old"])
            self.assertIn("> 0", feedback["new"])
            with self.assertRaisesRegex(ValueError, "overlap a changed line"):
                _code_evidence({"repo": str(repo.path), "base": base, "head": handler.head},
                               FeedbackAnchor("policy.py", 3, 3))

    async def test_repeated_evaluation_counts_the_independent_verifier_in_the_request_budget(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = build_demo(root)
            skill_text, _, changes = revise_checklist(DEFAULT_SKILL.read_text(encoding="utf-8"), action="add",
                                                      rules=["Run the documented exit commands on both revisions."])
            skill = root / "SKILL.md"
            skill.write_text(skill_text, encoding="utf-8")
            rule_id = changes[0]["after"]["id"]
            finding = {"path": "commands.py", "line": 2, "severity": "medium", "title": "Legacy exit missing",
                       "evidence": "The new set omits exit.", "impact": "Users cannot exit through the old spelling.",
                       "rule_ids": [rule_id],
                       "behavior": {"trigger": "should_exit('exit')", "old_behavior": "True", "new_behavior": "False"}}
            wrong = {**finding, "title": "Quit is missing", "behavior": {"trigger": "should_exit('quit')",
                                                                      "old_behavior": "True", "new_behavior": "False"}}
            replies = [[ToolCall(f"run-{index}", "submit_review", {"summary": "checked", "findings": [finding, wrong]})]
                       for index in range(2)]

            async def verify(system, payload):
                candidate, false_alarm = json.loads(payload)
                self.assertIn('{"quit", "/quit"}', candidate["diff"])
                return json.dumps({"verdicts": [
                    {"finding": candidate["finding"]["id"], "status": "confirmed", "reason": "Exit was removed."},
                    {"finding": false_alarm["finding"]["id"], "status": "rejected", "reason": "Quit is still present."},
                ]})

            adapter = ScriptedAdapter("anthropic", replies, side=verify)
            with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                directory, report = await evaluate(
                    manifest, model=Model("offline", "anthropic", None, "offline", max_turns=1), output=root / "out",
                    runner=None, baseline_skill=skill, evolved_skill=None, case_ids=("missing-exit",),
                    review_groups=("baseline",), verify_findings=True, repeat=3, total_requests=4,
                )
            self.assertEqual(report["status"], "partial")
            self.assertEqual(report["aggregate_usage"]["requests"], 4)
            self.assertEqual([row["attempt"] for row in report["cases"]], [1, 2])
            group = report["summary"]["review"]["baseline"]
            self.assertEqual((group["tp"], group["fp"], group["independent_verification"]["rejected"]), (2, 0, 2))
            counts = group["rule_usage"][rule_id]
            self.assertEqual([counts[key] for key in ("loaded", "linked", "matched", "unmatched", "confirmed", "rejected")],
                             [2, 4, 2, 0, 2, 2])
            self.assertGreater(counts["estimated_prompt_tokens"], 0)
            self.assertIsNotNone(counts["last_loaded_at"])
            comparison = compare_evaluations(directory, directory, root / "compare")
            paired = json.loads((comparison / "comparison.json").read_text(encoding="utf-8"))
            self.assertEqual([row["lost"] for row in paired["cases"]], [[], []])

    async def test_inconclusive_verification_preserves_candidate_and_marks_review_partial(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = build_demo(root)
            case = json.loads(manifest.read_text(encoding="utf-8"))["reviews"][0]
            repo = Repository(manifest.parent / case["repo"])
            finding = {"path": "commands.py", "line": 2, "severity": "medium", "title": "Legacy exit missing",
                       "evidence": "The new set omits exit.", "impact": "Users cannot exit through the old spelling.",
                       "behavior": {"trigger": "should_exit('exit')", "old_behavior": "True", "new_behavior": "False"}}

            async def verify(system, payload):
                return '{"verdicts": []}'

            adapter = ScriptedAdapter("anthropic", [
                [ToolCall("review", "submit_review", {"summary": "checked", "findings": [finding]})],
            ], side=verify)
            with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                _, report = await review(repo, case["base"], case["head"], focus="", skill=None, output=root / "out",
                                         model=Model("offline", "anthropic", None, "offline", max_turns=1), verify_findings=True)
            self.assertEqual((report["status"], report["reason"]), ("partial", "incomplete_verification"))
            self.assertEqual(report["findings"], [])
            self.assertEqual(report["unconfirmed_findings"][0]["id"], "R001")
            self.assertFalse(report["context_assessment"]["sufficient"])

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
                baseline_skill=DEFAULT_SKILL, evolved_skill=None, review_groups=("no_skill", "baseline"),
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
            caller = await invoke(review, "review_diff", {"path": "tests/test_commands.py", "source_line": 4, "side": "old"})
            self.assertTrue(caller.ok)
            self.assertIn('assert should_exit("exit")', json.loads(caller.text)["source"])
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

    async def test_review_reserves_tokens_and_accepts_an_empty_report_for_a_clean_change(self):
        class MeteredAdapter(ScriptedAdapter):
            async def generate(self, *args, **kwargs):
                response = await super().generate(*args, **kwargs)
                return replace(response, usage=TokenUsage(6_000, 100))

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = build_demo(root)
            case = next(item for item in Manifest.model_validate_json(manifest.read_text(encoding="utf-8")).reviews
                        if item.id == "preserved-exit")
            repo = Repository(manifest.parent / case.repo)
            report_call = ToolCall("report", "submit_review", {"summary": "The change preserves behavior", "findings": []})
            for adapter, turns, tokens, event in (
                (MeteredAdapter("anthropic", [
                    [ToolCall("read", "read_file", {"file_path": "commands.py"})], [report_call],
                ]), 20, 14_000, "review_submission_reserved"),
                (ScriptedAdapter("anthropic", [[report_call]]), 1, 8, "settle_paid_tool_call"),
            ):
                with self.subTest(event=event), patch("repo_agent.runtime.make_adapter", return_value=adapter):
                    directory, report = await review(repo, case.base, case.head, focus="compatibility", skill=None,
                                                      model=Model("test", "anthropic", None, "offline", max_turns=turns,
                                                                  max_tokens=tokens), output=root)
                    self.assertEqual(report["status"], "complete")
                    self.assertEqual(report["findings"], [])
                    self.assertEqual(adapter.requests[-1][2], ["submit_review"])
                    closing = adapter.requests[-1][1][-1]["content"]
                    self.assertIn("summary (one non-empty sentence)", closing)
                    self.assertIn("findings (an array)", closing)
                    trace = (directory / "trace.jsonl").read_text(encoding="utf-8")
                    self.assertIn(event, trace)
                    self.assertEqual(len(adapter.requests), 2 if turns == 20 else 1)

    async def test_empty_submission_arguments_do_not_count_as_a_clean_review(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = build_demo(root)
            case = next(item for item in Manifest.model_validate_json(manifest.read_text(encoding="utf-8")).reviews
                        if item.id == "preserved-exit")
            adapter = ScriptedAdapter("anthropic", [[ToolCall("report", "submit_review", {})]])
            with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                directory, report = await review(
                    Repository(manifest.parent / case.repo), case.base, case.head,
                    focus="compatibility", skill=None, output=root,
                    model=Model("test", "anthropic", None, "offline", max_turns=1))
            self.assertEqual(len(adapter.requests), 1)
            self.assertEqual(report["status"], "failed")
            trace = [json.loads(line) for line in (directory / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
            rejection = next(e for e in trace if e["event"] == "tool_result" and e["tool"] == "submit_review")
            self.assertFalse(rejection["ok"])
            self.assertIn("summary", rejection["error_detail"])
            self.assertIn("findings", rejection["error_detail"])

    async def test_review_corrects_a_wrong_closing_tool_only_when_budget_allows(self):
        class MeteredAdapter(ScriptedAdapter):
            async def generate(self, *args, **kwargs):
                result = await super().generate(*args, **kwargs)
                return replace(result, usage=TokenUsage(6_000, 100))

        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            for limit, calls, reason in ((26_000, 3, "terminal"), (14_000, 2, "missing_required_tool")):
                reads = []

                async def read(args, context):
                    reads.append("executed")
                    return ToolResult("ok")

                async def submit(args, context):
                    return ToolResult("recorded", terminal=True)

                registry = ToolRegistry((ToolSpec("read_file", "Read", VerifyFixTestsArgs, read),
                                         ToolSpec("submit_review", "Submit", VerifyFixTestsArgs, submit)))
                adapter = MeteredAdapter("anthropic", [[ToolCall("a", "read_file", {})],
                                                        [ToolCall("b", "read_file", {})],
                                                        [ToolCall("c", "submit_review", {})]])
                run = Run(path, "review")
                with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                    result = await Model("test", "anthropic", None, "offline", max_turns=20, max_tokens=limit).run(
                        workspace=path, run=run, prompt="Review", instructions="Review", registry=registry,
                        edit=False, review_submitted=lambda: False,
                        review_evidence=lambda: {"unread_count": 0, "rejected_findings": []})
                self.assertEqual(len(adapter.requests), calls)
                self.assertEqual(adapter.requests[1][2], ["submit_review"])
                self.assertEqual(result["stop_reason"], reason)
                self.assertEqual(len(reads), 1)
                self.assertIn("review_required_tool_missing", (run.path / "trace.jsonl").read_text(encoding="utf-8"))

    async def test_diff_pagination_keeps_an_investigation_when_two_requests_fit(self):
        class MeteredAdapter(ScriptedAdapter):
            async def generate(self, *args, **kwargs):
                result = await super().generate(*args, **kwargs)
                return replace(result, usage=TokenUsage(6_000, 100))

        async def page(args, context):
            return ToolResult("changed code", evidence={"kind": "diff_page"})

        async def probe(args, context):
            return ToolResult("same behavior")

        async def submit(args, context):
            return ToolResult("recorded", terminal=True)

        registry = ToolRegistry((ToolSpec("review_diff", "Read", VerifyFixTestsArgs, page),
                                 ToolSpec("compare_behavior", "Check", VerifyFixTestsArgs, probe),
                                 ToolSpec("submit_review", "Submit", VerifyFixTestsArgs, submit)))
        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            for remaining, allow_probe in ((20_000, True), (8_000, False)):
                replies = [[ToolCall("page", "review_diff", {})]]
                if allow_probe:
                    replies.append([ToolCall("check", "compare_behavior", {})])
                replies.append([ToolCall("report", "submit_review", {})])
                adapter = MeteredAdapter("anthropic", replies)
                shared = RequestBudget(max_tokens=6_100 + remaining)
                model = Model("test", "anthropic", None, "offline", max_turns=20, max_tokens=150_000,
                              request_budget=shared)
                run = Run(path, "review")
                with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                    result = await model.run(
                        workspace=path, run=run, prompt="Review", instructions="Review", registry=registry,
                        edit=False, review_submitted=lambda: False,
                        review_evidence=lambda: {"unread_count": int(not adapter.requests), "rejected_findings": []})
                self.assertEqual(result["stop_reason"], "terminal")
                self.assertEqual(len(adapter.requests), len(replies))
                self.assertEqual("compare_behavior" in adapter.requests[1][2], allow_probe)
                self.assertEqual(adapter.requests[-1][2], ["submit_review"])
                self.assertLessEqual(shared.tokens, shared.max_tokens)

    async def test_review_coverage_checkpoint_is_advisory_and_sent_once(self):
        async def submit(args, context):
            nonlocal submitted
            submitted = True
            return ToolResult("recorded", terminal=True)

        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            (path / "sample.py").write_text("value = 1", encoding="utf-8")
            for unread in (0, 1):
                submitted = False
                registry = file_registry()
                registry.register(ToolSpec("submit_review", "Submit", VerifyFixTestsArgs, submit))
                reads = [[ToolCall(str(i), "read_file", {"file_path": "sample.py"})] for i in range(4)]
                adapter = ScriptedAdapter("anthropic", [*reads, [ToolCall("report", "submit_review", {})]])
                run = Run(path, "review")
                with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                    await Model("test", "anthropic", None, "offline", max_turns=20).run(
                        workspace=path, run=run, prompt="Review", instructions="Review", registry=registry,
                        edit=False, review_submitted=lambda: submitted,
                        review_evidence=lambda: {"unread_count": unread, "rejected_findings": []})
                self.assertEqual(len(adapter.requests), 5)
                self.assertIn("read_file", adapter.requests[3][2])
                self.assertEqual(str(adapter.requests[-1][1]).count("All changed files have been supplied"), 1 - unread)

    async def test_review_source_pages_keep_line_numbers_and_explicit_ranges(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            (root / "long.py").write_text("\n".join(f"value = {i}" for i in range(1, 150)), encoding="utf-8")
            evidence = []
            executor = ToolExecutor(WorkspacePermissions(root), agent_id="test", observer=evidence.append)
            tool = replace(file_registry().get("read_file"), handler=_read_review_source)
            registry = ToolRegistry((tool,))
            for name, bounds, last in (("page", {"start_line": 5}, 84),
                                       ("next", {"start_line": 85}, 149),
                                       ("explicit", {"start_line": 5, "end_line": 109}, 109)):
                call = ToolCall(name, "read_file", {"file_path": "long.py", **bounds})
                result = await executor.execute(call, registry)
                self.assertTrue(result.ok)
                self.assertIn(f"{last} | value = {last}", result.text)
                self.assertEqual(evidence[-1]["call_id"], name)
                self.assertEqual(evidence[-1]["end_line"], last)
                if last < 149:
                    self.assertIn(f"More text starts at line {last + 1}", result.text)
                    self.assertNotIn(f"{last + 1} | value =", result.text)

    @unittest.skipUnless(importlib.util.find_spec("tomllib"), "Hatch metadata detection requires tomllib.")
    def test_probe_version_metadata_requires_matching_declarations_and_two_missing_modules(self):
        config = ('[tool.hatch]\nversion.source = "vcs"\n'
                  'build.hooks.vcs.version-file = "src/example/_version.py"\n')
        with TemporaryDirectory() as temporary:
            base, head = (Path(temporary).resolve() / side for side in ("base", "head"))
            for root in (base, head):
                package = root / "src/example"
                package.mkdir(parents=True)
                (package / "__init__.py").write_text("from ._version import __version__", encoding="utf-8")
                (root / "pyproject.toml").write_text(config, encoding="utf-8")
            for bad in ("not toml", config.replace("vcs", "custom"), config.replace("src/", "../"),
                        config.replace("_version.py", "__init__.py"), config.replace("example", "other")):
                (head / "pyproject.toml").write_text(bad, encoding="utf-8")
                self.assertEqual(_prepare_probe_metadata(base, head), {})
                self.assertFalse((base / "src/example/_version.py").exists())
            alternate = ('[tool.hatch.version]\nsource = "vcs"\n'
                         '[tool.hatch.build.hooks.vcs]\nversion-file = "src/example/_version.py"\n')
            (head / "pyproject.toml").write_text(alternate, encoding="utf-8")
            existing = head / "src/example/_version.py"
            existing.write_text("version = 'tracked'", encoding="utf-8")
            self.assertEqual(_prepare_probe_metadata(base, head), {})
            self.assertEqual(existing.read_text(encoding="utf-8"), "version = 'tracked'")
            self.assertFalse((base / "src/example/_version.py").exists())
            existing.unlink()
            info = _prepare_probe_metadata(base, head)
            self.assertEqual(info["generated_file"], "src/example/_version.py")
            self.assertEqual(existing.read_bytes(), (base / info["generated_file"]).read_bytes())
            self.assertIn(info["synthetic_version"], existing.read_text(encoding="utf-8"))

    async def test_behavior_probe_failure_feedback_and_recovery_are_bounded(self):
        class ProbeRunner:
            image = "test"

            def __init__(self):
                self.calls = 0

            async def run_probe(self, workspace, source):
                self.calls += 1
                if source == "import broken_build":
                    return {"outcome": "completed", "exit_code": 1, "shortened": False,
                            "output": "ModuleNotFoundError: generated metadata"}
                if source == "print(input())":
                    return {"outcome": "timeout", "exit_code": None, "shortened": False, "output": "timeout"}
                return {"outcome": "completed", "exit_code": 0, "shortened": False, "output": "ok"}

        with TemporaryDirectory() as temporary:
            manifest = build_demo(Path(temporary))
            case = Manifest.model_validate_json(manifest.read_text(encoding="utf-8")).reviews[0]
            repo = Repository(manifest.parent / case.repo)
            runner = ProbeRunner()
            handler = Review(repo, case.base, case.head, runner)
            registry = ToolRegistry(handler.tools)
            executor = ToolExecutor(WorkspacePermissions(repo.path), agent_id="offline", observer=lambda _: None)
            for i, (source, ok, detail, remaining) in enumerate((
                ("import broken_build", False, "same import failure", 4),
                ("print(input())", False, "Probe timed out", 3),
                ("import broken_build", False, "same import failure", 3),
                ("print('ok1')", True, "B003", 2),
                ("print('ok2')", True, "B004", 1),
                ("print('ok3')", True, "B005", 0),
                ("print('extra')", False, "Comparison budget used", None),
            )):
                outcome = await executor.execute(ToolCall(str(i), "compare_behavior", {"source": source}), registry)
                self.assertEqual(outcome.ok, ok)
                self.assertIn(detail, outcome.text)
                if remaining is not None:
                    self.assertEqual(json.loads(outcome.text)["remaining_comparisons"], remaining)
            self.assertEqual(runner.calls, 10)
            collection = {"outcome": "error", "exit_code": 4,
                          "output": "test collection\nE   ModuleNotFoundError: generated metadata\n"}
            failures = _comparison_feedback({"base": collection, "head": collection})
            self.assertIn("Avoid tests with the same import", failures["head"])
            # An import exception confined to the new revision can be the regression itself.
            self.assertEqual(_comparison_feedback({
                "base": {"outcome": "completed", "exit_code": 0, "output": "ok"},
                "head": {"outcome": "completed", "exit_code": 1, "output": "ImportError: changed API"},
            }), {})

    @unittest.skipUnless(importlib.util.find_spec("pytest"), "Fix acceptance runs local pytest.")
    async def test_fix_stops_after_the_batch_only_when_the_exported_patch_is_verified(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = build_demo(root)
            case = Manifest.model_validate_json(manifest.read_text(encoding="utf-8")).fixes[0]
            repo = Repository(manifest.parent / case.repo)
            plan = FixTestPlan(case.fail_to_pass, case.pass_to_pass)
            runner = PytestRunner(local=True, image=None, timeout=15)

            for edit_after_verification in (False, True):
                with self.subTest(edit_after_verification=edit_after_verification):
                    verified_batch = [
                        ToolCall("repair", "edit_file", {"file_path": "commands.py", "old_string": '{"quit", "/quit"}',
                                                         "new_string": '{"exit", "quit", "/quit"}'}),
                        ToolCall("verify", "verify_fix_tests", {}),
                    ]
                    replies = [[ToolCall("read", "read_file", {"file_path": "commands.py"})], verified_batch]
                    if edit_after_verification:
                        verified_batch.append(ToolCall("reorder", "edit_file", {
                            "file_path": "commands.py", "old_string": '{"exit", "quit", "/quit"}',
                            "new_string": '{"quit", "/quit", "exit"}',
                        }))
                        replies.append([ToolCall("verify-again", "verify_fix_tests", {})])
                    adapter = ScriptedAdapter("anthropic", replies)
                    case_model = Model("test", "anthropic", None, "offline", max_turns=3 if edit_after_verification else 8)
                    with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                        directory, report = await fix(repo, case.commit, issue=case.issue, plan=plan,
                                                      runner=runner, model=case_model, output=root)
                    self.assertEqual((report["status"], report["patch_source"]), ("complete", "final_candidate"))
                    self.assertEqual(len(adapter.requests), 3 if edit_after_verification else 2)
                    trace = [json.loads(line) for line in (directory / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
                    verified = [row["patch_sha256"] for row in trace if row["event"] == "fix_candidate_verified"]
                    self.assertEqual(len(set(verified)), 2 if edit_after_verification else 1)
                    self.assertEqual(verified[-1], report["patch_sha256"])
                    finished = next(row for row in trace if row["event"] == "model_finished")
                    self.assertEqual(finished["stop_reason"], "task_complete")
                    self.assertEqual(finished["tool_calls"], 5 if edit_after_verification else 3)
                    self.assertTrue(all("clean-verify" in test["log"] for test in report["verification"]))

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

    async def test_review_can_submit_in_first_closing_batch_when_coverage_is_clear(self):
        async def submit(arguments, context):
            return ToolResult("done", terminal=True)

        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            run = Run(path, "review")
            (path / "sample.py").write_text("value = 42\n", encoding="utf-8")
            adapter = ScriptedAdapter("anthropic", [
                [ToolCall("read", "read_file", {"file_path": "sample.py"})],
                [ToolCall("submit", "submit_review", {})],
            ])
            registry = file_registry()
            registry.register(ToolSpec("submit_review", "Submit", VerifyFixTestsArgs, submit))
            with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                result = await Model("test", "anthropic", None, "offline", max_turns=3).run(
                    workspace=path, run=run, instructions="Review changes", prompt="Start", registry=registry,
                    edit=False, review_submitted=lambda: False,
                    review_evidence=lambda: {"unread_count": 0, "unread_files": [], "rejected_findings": []},
                )
            self.assertEqual(result["stop_reason"], "terminal")
            self.assertEqual(len(adapter.requests), 2)
            self.assertEqual(result["usage"]["tool_batches"], 2)
            self.assertIn("read_file", adapter.requests[-1][2])
            self.assertIn("review_evidence_recheck", (run.path / "trace.jsonl").read_text(encoding="utf-8"))

    async def test_review_retries_a_malformed_submission_and_keeps_findings_with_a_long_summary(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            manifest = build_demo(path)
            case = json.loads(manifest.read_text(encoding="utf-8"))["reviews"][0]
            repo = Repository(manifest.parent / case["repo"])
            finding = {
                "path": "commands.py", "line": 2, "severity": "medium", "title": "Legacy command removed",
                "evidence": "The new command set omits exit.", "impact": "Existing users cannot exit.",
            }
            adapter = ScriptedAdapter("anthropic", [
                [ToolCall("read", "review_diff", {"path": "commands.py"})],
                [ToolCall("bad", "submit_review", None, "Tool input must be a complete JSON object.")],
                [ToolCall("good", "submit_review", {"summary": "Long summary. " * 140, "findings": [finding]})],
            ])
            with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                artifact, report = await review(
                    repo, case["base"], case["head"], focus="", skill=None, output=path / "reports",
                    model=Model("test", "anthropic", None, "offline", max_turns=3))
            self.assertEqual(report["status"], "complete")
            self.assertEqual(len(report["findings"]), 1)
            self.assertLessEqual(len(report["summary"]), 1500)
            self.assertEqual(report["usage"]["tool_batches"], 3)
            self.assertIn("review_diff", adapter.requests[1][2])
            self.assertEqual(adapter.requests[-1][2], ["submit_review"])
            self.assertIn("Tool input must be a complete JSON object", json.dumps(adapter.requests[-1][1]))
            trace = (artifact / "trace.jsonl").read_text(encoding="utf-8")
            self.assertIn("review_submission_retry", trace)
            self.assertIn("error_detail", trace)

    @unittest.skipUnless(os.environ.get("BEAR_TEST_DOCKER_IMAGE"), "Configure a local Docker test image.")
    async def test_review_links_a_real_behavior_difference_from_protected_snapshots(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            workspace = path / "repo"
            workspace.mkdir()
            git(workspace, "init", "--template=")
            git(workspace, "config", "user.name", "Review fixture")
            git(workspace, "config", "user.email", "review@example.invalid")
            (workspace / ".env").write_text("FIXTURE_ONLY=masked\n", encoding="utf-8")
            source = workspace / "src" / "fixture_contract.py"
            source.parent.mkdir()
            (workspace / "test_contract.py").write_text(
                "from fixture_contract import calculate\n\ndef test_keeps_result():\n    assert calculate() == 1\n", encoding="utf-8",
            )
            source.write_text("def calculate():\n    return 1\n", encoding="utf-8")
            git(workspace, "add", ".")
            git(workspace, "commit", "-m", "Original contract")
            repo = Repository(workspace)
            base = repo.commit("HEAD")
            source.write_text("def calculate():\n    return 2\n", encoding="utf-8")
            git(workspace, "commit", "-am", "Change result")
            head = repo.commit("HEAD")
            probe = ("from pathlib import Path\nfrom fixture_contract import calculate\n"
                     "print(calculate(), Path('.env').exists())")
            finding = {"path": "src/fixture_contract.py", "line": 2, "title": "Calculate changes result", "severity": "low",
                       "evidence": "calculate() changed from 1 to 2.", "impact": "Callers get a different value."}
            adapter = ScriptedAdapter("anthropic", [
                [ToolCall("different", "compare_behavior", {"source": probe}),
                 ToolCall("same", "compare_behavior", {"source": "print('unchanged')"})],
                [ToolCall("wrong", "submit_review", {"summary": "checked", "findings": [{**finding, "behavior_check": "B002"}]})],
                [ToolCall("supported", "submit_review", {"summary": "checked", "findings": [{**finding, "behavior_check": "B001"}]})],
            ])
            runner = PytestRunner(local=False, image=os.environ["BEAR_TEST_DOCKER_IMAGE"], timeout=15)
            with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                _, report = await review(
                    repo, base, head, focus="", skill=None, output=path / "reports",
                    model=Model("test", "anthropic", None, "offline", max_turns=3), probe_runner=runner)
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["findings"][0]["behavior_check"], "B001")
            observation = report["behavior_checks"]["B001"]["observations"]
            self.assertEqual([observation[side]["output"].strip() for side in ("base", "head")], ["1 False", "2 False"])
            self.assertIn("identical observations", report["submission_errors"][0])
            inspection = Review(repo, base, head, runner)
            executor = ToolExecutor(WorkspacePermissions(workspace), agent_id="pytest-probe", observer=inspection.observe)
            result = await executor.execute(ToolCall("pytest-probe", "compare_behavior", {
                "test_node": "test_contract.py::test_keeps_result",
            }), ToolRegistry(inspection.tools))
            self.assertTrue(result.ok, result.text)
            observations = json.loads(result.text)
            self.assertEqual([observations[side]["outcome"] for side in ("base", "head")], ["passed", "failed"])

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
                baseline_skill=DEFAULT_SKILL, evolved_skill=None, review_groups=("no_skill", "baseline"),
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
                self.assertEqual(resumed["selected_cases"], ["missing-exit"])

    def test_findings_are_matched_once_and_unmatched_findings_are_visible(self):
        expected = [Expected(path="cli.py", start_line=2, end_line=3), Expected(path="cli.py", start_line=2, end_line=2)]
        base = {"path": "cli.py", "side": "new", "title": "defect", "evidence": "evidence", "impact": "impact"}
        result = grade_review({"findings": [
            {**base, "line": 2, "id": "R001"}, {**base, "line": 3, "id": "R002"}, {**base, "line": 2, "id": "R003"},
        ]}, expected)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (2, 1, 0))
        self.assertEqual(result["unmatched_expected"], [])
        self.assertEqual(result["unmatched_findings"][0]["reasons"], ["already_matched"])
        wrong = grade_review({"findings": [{**base, "line": 5, "side": "old", "id": "R004"}]}, expected[:1])
        self.assertEqual(wrong["unmatched_expected"], [0])
        self.assertEqual(wrong["unmatched_findings"][0]["reasons"], ["side", "line"])

    def test_review_requires_a_trigger_and_outcome_when_the_label_defines_both(self):
        expected = [Expected(path="sample.py", start_line=10, end_line=10, any_terms=["len"],
                             required_term_groups=[["sys.maxsize", "platform limit"], ["OverflowError", "溢出"]])]
        common = {"path": "sample.py", "line": 10, "side": "new", "impact": "Hashing changes."}
        unrelated = {**common, "id": "R001", "title": "Empty values hash differently", "evidence": "len is zero."}
        matching = {**common, "id": "R002", "title": "Hashing a huge range raises OverflowError",
                    "evidence": "len overflows when the number of items exceeds sys.maxsize."}
        result = grade_review({"findings": [unrelated, matching]}, expected)
        self.assertEqual(result["matches"], [{"finding": "R002", "expected_index": 0}])
        self.assertEqual(result["unmatched_findings"][0]["reasons"], ["behavior_keywords"])

    def test_feedback_candidate_requires_evaluations_before_publish(self):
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
            with self.assertRaisesRegex(ValueError, "requires development and independent validation"):
                publish(candidate, target)
            self.assertEqual(target.read_text(encoding="utf-8"), original)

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

            manifest = build_demo(root)
            case = json.loads(manifest.read_text(encoding="utf-8"))["reviews"][0]
            repo = Repository(manifest.parent / case["repo"])
            location, new_review = await review(repo, case["base"], case["head"], focus="",
                                                skill=candidate / "candidate-skill.md",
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
