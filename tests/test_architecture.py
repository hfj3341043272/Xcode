"""Offline checks for contracts between investigation, agents and evaluation."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agents.context import ContextManager, SNIP_PLACEHOLDER
from agents.model_response import ToolCall
from harness_fixtures import ScriptedAdapter
from repo_agent.evaluation import Manifest, evaluate, review_artifact
from repo_agent.fix import TestPlan as FixPlan, fix
from repo_agent.sandbox import PytestRunner
from repo_agent.investigation import review_leads
from repo_agent.observations import paired_outputs, selected_observation
from repo_agent.review import Review, Submission, _UnruledSubmission, review
from repo_agent.review_judge import _evidence
from repo_agent.runtime import Model
from test_review_investigation import Sources
from test_taskbook_workflows import BEHAVIOR, FINDING, fixture


class PaymentError(RuntimeError):
    status_code = 402


async def payment_required(*args, **kwargs):
    raise PaymentError()


def observations():
    return {side: {"outcome": "completed", "shortened": False, "exit_code": 0,
                   "output": "\n".join(f"{n} -> {side}-{n}" for n in range(10))}
            for side in ("base", "head")}


class Architecture(unittest.IsolatedAsyncioTestCase):
    async def test_unavailable_rules_hidden_but_invalid_claim_still_rejected(self):
        self.assertNotIn("rule_ids", json.dumps(_UnruledSubmission.model_json_schema()))
        self.assertIn("rule_ids", json.dumps(Submission.model_json_schema()))
        with TemporaryDirectory() as tmp:
            _, case, repo = fixture(Path(tmp))
            handler = Review(repo, case["base"], case["head"])
            handler.initial_diff()
            handler.behavior_checks["B003"] = {"observations": observations(), "probe_feedback": {}}
            result = json.loads(handler._comparison_result("B003").text)
            self.assertIn('"behavior_check":"B003"', result["citation"])
            invalid = _UnruledSubmission(summary="review", findings=[{**FINDING, "rule_ids": ["unknown"]}])
            self.assertFalse((await handler.submit(invalid, None)).ok)

    def test_owner_identity_preserved_for_same_spelling(self):
        src = """class A:
    def init(self):
        self.x = 2
class B:
    def init(self):
        self.x = 3
    def run(self):
        return self.x
"""
        lead = review_leads(Sources(src), "head", "src.py", [[3, 3], [6, 6]])[0]
        self.assertEqual((lead["line"], lead["read"]["scope"]), (6, "B.run"))

    async def test_preview_is_not_validation_or_judge_limit(self):
        with TemporaryDirectory() as tmp:
            _, case, repo = fixture(Path(tmp))
            handler = Review(repo, case["base"], case["head"])
            handler.initial_diff()
            obs = observations()
            self.assertEqual(len(paired_outputs(obs)), 8)
            handler.behavior_checks["B001"] = {"observations": obs}
            finding = {**FINDING, "behavior_check": "B001", "behavior_input": "9"}
            result = await handler.submit(Submission(summary="review", findings=[finding]), None)
            self.assertTrue(result.ok, result.text)
            evidence = _evidence({**case, "behavior_checks": handler.behavior_checks}, handler.submission[1][0])
            self.assertEqual(evidence["finding"]["behavior_input"], "9")
            self.assertEqual(evidence["selected_observation"], {"input": "9", "base": "base-9", "head": "head-9"})

    def test_ambiguous_and_incomplete_rows_rejected(self):
        obs = observations()
        obs["base"]["output"] += "\n9 -> other"
        self.assertIsNone(selected_observation({"observations": obs}, "9"))
        obs["head"]["shortened"] = True
        self.assertIsNone(selected_observation({"observations": obs}, "3"))

    def test_recent_ranges_and_failed_batch_survive_snipping(self):
        ctx = ContextManager("openai", "offline")
        ctx.last_input = ctx.window
        results = {}
        for ids in (["bad", "peer"], ["old"], ["early"], ["late"], ["last"]):
            calls = []
            for key in ids:
                args = {"file_path": "same.py", "start_line": len(results) + 1}
                calls.append({"id": key, "function": {"name": "read_file", "arguments": json.dumps(args)}})
                results[key] = {"role": "tool", "tool_call_id": key, "content": key}
            ctx.messages.append({"role": "assistant", "tool_calls": calls})
            ctx.messages.extend(results[key] for key in ids)
        ctx.unresolved["failure"] = "bad"
        ctx.compress_results()
        for key in results:
            self.assertEqual(results[key]["content"], SNIP_PLACEHOLDER if key == "old" else key)

    async def test_no_folding_fallback_on_payment_error(self):
        for mode in ("single_json", "three_parallel"):
            ctx = ContextManager("anthropic", "offline", mode=mode)
            with self.assertRaises(PaymentError):
                await ctx._generate_memory("history", payment_required)

    async def test_mixed_submission_requires_fresh_decision(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, case, repo = fixture(root)
            payload = {"summary": "done", "findings": []}
            adapter = ScriptedAdapter("anthropic", [
                [ToolCall("early", "submit_review", payload), ToolCall("read", "review_diff", {"path": "commands.py"})],
                [ToolCall("final", "submit_review", payload)]])
            with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                _, report = await review(repo, case["base"], case["head"], focus="", skill=None, output=root,
                                         model=Model("test", "anthropic", None, "offline"))
            self.assertEqual(report["status"], "complete")
            self.assertEqual(len(adapter.requests), 2)
            self.assertIn("separately", str(adapter.requests[1]))
            self.assertEqual(report["usage"]["tool_calls"], 2)

    async def test_failed_verifier_does_not_confirm_or_hide_provider_error(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, case, repo = fixture(root)
            payload = {"summary": "done", "findings": [{**FINDING, "behavior": BEHAVIOR}]}
            adapter = ScriptedAdapter("anthropic", [[ToolCall("final", "submit_review", payload)]], side=payment_required)
            with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                _, report = await review(repo, case["base"], case["head"], focus="", skill=None, output=root,
                                         model=Model("test", "anthropic", None, "offline"), verify_findings=True)
            self.assertEqual(report["reason"], "model_http_402")
            self.assertEqual(report["status"], "provider_error")
            self.assertEqual(report["findings"], [])
            self.assertEqual(len(report["unconfirmed_findings"]), 1)
            self.assertEqual(report["usage"]["input_tokens"], 7)

    async def test_rate_limit_stops_series_and_preserves_pending_case(self):
        class RateLimit(RuntimeError):
            status_code = 429

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, _, _ = fixture(root)
            adapter = ScriptedAdapter("anthropic", [RateLimit()])
            with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                _, report = await evaluate(
                    manifest, model=Model("test", "anthropic", None, "offline", max_turns=1), output=root / "out",
                    runner=None, baseline_skill=None, evolved_skill=None, case_ids=("missing-exit",),
                    review_groups=("baseline",), repeat=2)
            self.assertEqual((report["status"], report["reason"]), ("partial", "model_http_429"))
            self.assertEqual(len(report["cases"]), 1)
            self.assertEqual(len(report["pending_cases"]), 1)
            self.assertEqual(len(adapter.requests), 1)

    async def test_clean_fix_does_not_erase_earlier_provider_failure(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, _, repo = fixture(root)
            case = Manifest.model_validate_json(manifest.read_text(encoding="utf-8")).fixes[0]
            adapter = ScriptedAdapter("anthropic", [
                [ToolCall("read", "read_file", {"file_path": "commands.py"})],
                [ToolCall("repair", "edit_file", {"file_path": "commands.py", "old_string": '{"quit", "/quit"}',
                                                   "new_string": '{"exit", "quit", "/quit"}'})],
                PaymentError()])
            with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                _, report = await fix(repo, case.commit, issue=case.issue, output=root,
                                      plan=FixPlan(case.fail_to_pass, case.pass_to_pass),
                                      runner=PytestRunner(local=True, image=None, timeout=15),
                                      model=Model("test", "anthropic", None, "offline"))
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["agent_stop_reason"], "model_http_402")
            self.assertEqual(report["usage"]["input_tokens"], 14)
            self.assertTrue(report["verification"])

    def test_digest_mismatch_and_legacy_compatibility(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            path = root / "case" / "review.json"
            path.parent.mkdir()
            path.write_bytes(b"{}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(review_artifact(root, "case", digest), path)
            path.write_bytes(b'{"findings":[]}')
            with self.assertRaisesRegex(ValueError, "digest"):
                review_artifact(root, "case", digest)
            self.assertEqual(review_artifact(root, "case"), path)
