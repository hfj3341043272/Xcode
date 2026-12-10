from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

from agents.model_response import ToolCall
from agents.permissions import WorkspacePermissions
from agents.tool_executor import ToolExecutor
from repo_agent.evaluation import evaluate
from repo_agent.feedback import FeedbackAnchor, feedback_from_evaluation, propose, publish, rollback
from repo_agent.review import review
from repo_agent.runtime import Model, write_json
from repo_agent.workspace import Repository, git


_RULE = "Check whether older action names still reach the shared command handler."
_GROUPS = ("baseline", "evolved")


def _cases(root: Path, name: str, split: str | None = None) -> tuple[Repository, Path, dict, dict]:
    path = root / name
    path.mkdir()
    git(path, "init", "--template=", "--initial-branch=main")
    git(path, "config", "user.name", "Release fixture")
    git(path, "config", "user.email", "fixture@example.invalid")
    repo = Repository(path)

    def commit(value: str) -> str:
        (path / "commands.py").write_text(f"# {name}\n\ndef should_exit(text):\n    return text in {value}\n",
                                         encoding="utf-8", newline="\n")
        git(path, "add", "commands.py")
        git(path, "commit", "-qm", value)
        return repo.commit("HEAD")

    base = commit('{"quit", "exit"}')
    broken = commit('{"quit"}')
    git(path, "checkout", "--detach", base)
    compatible = commit('{"quit", "exit", "/quit"}')
    common = {"repo": str(path), "base": base, "source": f"Local {name} fixture"}
    defect = {**common, "id": f"{name}-defect", "head": broken,
              "expected": [{"path": "commands.py", "start_line": 4, "end_line": 4}]}
    clean = {**common, "id": f"{name}-clean", "head": compatible, "expected": []}
    manifest = path / "cases.json"
    write_json(manifest, {"name": name, "kind": "development", "split": split, "reviews": [defect, clean]})
    return repo, manifest, defect, clean


class ReviewModel:
    def __init__(self, *, regress_validation: bool = False, clean_false_positive: bool = False):
        self.regress_validation = regress_validation
        self.clean_false_positive = clean_false_positive

    def describe(self) -> dict:
        return Model("release-fixture", "anthropic", None, "offline").describe()

    async def run(self, *, workspace, registry, instructions, **kwargs):
        executor = ToolExecutor(WorkspacePermissions(workspace), agent_id="fixture", observer=kwargs["run"].event)
        for side in ("old", "new"):
            evidence = await executor.execute(ToolCall(f"source-{side}", "review_diff", {
                "path": "commands.py", "side": side, "source_line": 4,
            }), registry)
            assert evidence.ok, evidence.text
        source = (workspace / "commands.py").read_text(encoding="utf-8")
        candidate = _RULE in instructions
        report_defect = '"exit"' not in source
        if "# development" in source and not candidate:
            report_defect = False
        if "# independent" in source and candidate and self.regress_validation:
            report_defect = False
        findings = []
        if report_defect or self.clean_false_positive:
            citation = re.search(r"\[([0-9a-f]{12})\] " + re.escape(_RULE), instructions)
            findings.append({"path": "commands.py", "line": 4, "severity": "medium", "title": "Legacy exit is missing",
                             "evidence": "The changed command set drops exit.", "impact": "Existing scripts may stop working.",
                             "rule_ids": [citation[1]] if citation else [],
                             "behavior": {"trigger": 'should_exit("exit")', "old_behavior": "Returns True",
                                          "new_behavior": "Returns False"}})
        result = await executor.execute(ToolCall("submit", "submit_review", {"summary": "Checked commands", "findings": findings}),
                                        registry)
        assert result.ok, result.text
        return {"text": "done", "tokens": {"input": 13, "output": 5},
                "usage": {"input_tokens": 13, "output_tokens": 5, "side_input_tokens": 0,
                          "side_output_tokens": 0, "tool_batches": 3}}


class SkillReleaseTests(unittest.IsolatedAsyncioTestCase):
    async def test_feedback_to_gated_release_with_independent_validation_and_rollback(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            repo, dev_manifest, defect, _ = _cases(root, "development")
            _, validation_manifest, _, _ = _cases(root, "independent", "validation")
            _, holdout_manifest, _, _ = _cases(root, "final", "holdout")
            active = root / "SKILL.md"
            original = "---\nname: code_review\ndescription: Check behavior\n---\n\nRead the changed code.\n"
            active.write_text(original, encoding="utf-8", newline="\n")
            active_hash = hashlib.sha256(original.encode("utf-8")).hexdigest()
            model = ReviewModel()
            missed, review_report = await review(repo, defect["base"], defect["head"], focus="", skill=active,
                                                 model=model, output=root)
            self.assertEqual(review_report["findings"], [])
            with self.assertRaisesRegex(ValueError, "Give the changed file and line"):
                propose(missed / "review.json", None, "The legacy exit command was removed.", _RULE, root,
                        feedback_type="missed_defect")
            candidate = propose(
                missed / "review.json", None, "The legacy exit command was removed.", _RULE, root,
                feedback_type="missed_defect", anchor=FeedbackAnchor("commands.py", 4, 4),
            )
            evidence = json.loads((candidate / "feedback.json").read_text(encoding="utf-8"))
            self.assertEqual(evidence["type"], "missed_defect")
            self.assertIsNone(evidence["finding"])
            self.assertIn('"exit"', evidence["code_evidence"]["old"])
            self.assertNotIn('"exit"', evidence["code_evidence"]["new"])
            self.assertEqual(evidence["source"]["run_id"], review_report["run_id"])
            self.assertEqual([item["side"] for item in evidence["execution"]["related_reads"]], ["old", "new"])

            async def assess(manifest: Path, reviewer: ReviewModel = model) -> Path:
                directory, _ = await evaluate(
                    manifest, model=reviewer, output=root, runner=None, baseline_skill=active,
                    evolved_skill=candidate / "candidate-skill.md", review_groups=_GROUPS,
                )
                return directory

            development = await assess(dev_manifest)
            validation = await assess(validation_manifest)
            holdout = await assess(holdout_manifest)
            dev_report = json.loads((development / "evaluation.json").read_text(encoding="utf-8"))
            evolved_row = next(row for row in dev_report["cases"]
                               if row["id"] == "development-defect" and row["group"] == "evolved")
            accepted = propose(development / evolved_row["artifact"] / "review.json", "R001",
                               "Confirmed that the old exit command was removed.", None, root,
                               feedback_type="confirmed_finding")
            confirmed = json.loads((accepted / "feedback.json").read_text(encoding="utf-8"))
            self.assertEqual(confirmed["rule_feedback"]["verdict"], "confirmed_finding")
            self.assertEqual(len(confirmed["rule_feedback"]["rule_ids"]), 1)
            self.assertFalse((accepted / "candidate-skill.md").exists())
            _, anchor, grading = feedback_from_evaluation(
                development, "development-defect", "baseline", "missed_defect", None, None,
            )
            self.assertEqual(anchor, FeedbackAnchor("commands.py", 4, 4))
            self.assertEqual(grading["unmatched_expected"], [0])
            with self.assertRaisesRegex(ValueError, "reserved for checking"):
                feedback_from_evaluation(validation, "independent-defect", "baseline", "reusable_guidance", None, None)
            val_report = json.loads((validation / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(val_report["summary"]["review"]["baseline"]["usage"]["tool_batches"], 6)
            self.assertEqual(val_report["summary"]["review"]["baseline"]["complete_rate"], 1)
            validation_review = validation / val_report["cases"][0]["artifact"] / "review.json"
            with self.assertRaisesRegex(ValueError, "reserved for checking"):
                propose(validation_review, None, "Do another independent check.", _RULE, root)
            with self.assertRaisesRegex(ValueError, "validation overlaps"):
                publish(candidate, active, development=development, validation=development)

            evaluation_file = validation / "evaluation.json"
            frozen_result = evaluation_file.read_bytes()
            result = json.loads(frozen_result)
            write_json(evaluation_file, {**result, "selected_cases": ["independent-defect"]})
            with self.assertRaisesRegex(ValueError, "complete validation and holdout"):
                publish(candidate, active, development=development, validation=validation, holdout=holdout)
            result["cases"][0]["status"] = "partial"
            write_json(evaluation_file, result)
            with self.assertRaisesRegex(ValueError, "did not complete"):
                publish(candidate, active, development=development, validation=validation)
            evaluation_file.write_bytes(frozen_result)

            evaluated_skill = validation / "evolved-skill.md"
            frozen_skill = evaluated_skill.read_bytes()
            other_skill = frozen_skill + b"\nAnother evaluated rule.\n"
            evaluated_skill.write_bytes(other_skill)
            result = json.loads(frozen_result)
            result["inputs_sha256"]["evolved-skill.md"] = hashlib.sha256(other_skill).hexdigest()
            write_json(evaluation_file, result)
            with self.assertRaisesRegex(ValueError, "evaluated evolved Skill does not match"):
                publish(candidate, active, development=development, validation=validation)
            evaluated_skill.write_bytes(frozen_skill)
            evaluation_file.write_bytes(frozen_result)

            regressed = await assess(validation_manifest, ReviewModel(regress_validation=True))
            with self.assertRaisesRegex(ValueError, "lost baseline findings"):
                publish(candidate, active, development=development, validation=regressed)

            with self.assertRaisesRegex(ValueError, "requires a distinct final --holdout"):
                publish(candidate, active, development=development, validation=validation)
            with self.assertRaisesRegex(ValueError, "final holdout must use"):
                publish(candidate, active, development=development, validation=validation, holdout=validation)
            with self.assertRaisesRegex(ValueError, "reserved for checking"):
                feedback_from_evaluation(holdout, "final-defect", "baseline", "reusable_guidance", None, None)
            digest = publish(candidate, active, development=development, validation=validation, holdout=holdout,
                             check_only=True)
            self.assertEqual(active.read_text(encoding="utf-8"), original)
            assessment = json.loads((candidate / "assessment.json").read_text(encoding="utf-8"))
            self.assertEqual(assessment["candidate_sha256"], digest)
            self.assertEqual(assessment["development"]["scores"]["evolved"]["tp"], 1)
            self.assertEqual(assessment["development"]["scores"]["baseline"]["fn"], 1)
            self.assertEqual(assessment["holdout"]["scores"]["evolved"]["tp"], 1)

            self.assertEqual(publish(candidate, active, development=development, validation=validation,
                                     holdout=holdout), digest)
            publication = json.loads((candidate / "publication.json").read_text(encoding="utf-8"))
            self.assertEqual(publication["active_sha256"], digest)
            self.assertIn(_RULE, active.read_text(encoding="utf-8"))
            with self.assertRaisesRegex(ValueError, "active checklist has changed"):
                publish(candidate, active, development=development, validation=validation)
            self.assertEqual(rollback(active, active_hash), active_hash)
            self.assertEqual(active.read_text(encoding="utf-8"), original)
            self.assertTrue((root / f"SKILL.{digest[:12]}.md").is_file())

    async def test_false_positive_feedback_requires_and_records_existing_finding(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            repo, _, _, clean = _cases(root, "development")
            active = root / "SKILL.md"
            active.write_text("# Review\n", encoding="utf-8")
            directory, report = await review(repo, clean["base"], clean["head"], focus="", skill=active,
                                             model=ReviewModel(clean_false_positive=True), output=root)
            finding = report["findings"][0]
            with self.assertRaisesRegex(ValueError, "requires an existing finding ID"):
                propose(directory / "review.json", None, "The old command is still supported.", _RULE, root,
                        feedback_type="false_positive")
            candidate = propose(directory / "review.json", finding["id"], "The old command is still supported.",
                                _RULE, root, feedback_type="false_positive")
            evidence = json.loads((candidate / "feedback.json").read_text(encoding="utf-8"))
            self.assertEqual(evidence["finding"], finding)
            self.assertEqual(evidence["rule_feedback"]["verdict"], "false_positive")
            self.assertEqual(evidence["anchor"]["start_line"], 4)
            self.assertIn('"/quit"', evidence["code_evidence"]["diff"])
