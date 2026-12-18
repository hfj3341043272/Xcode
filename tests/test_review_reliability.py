import asyncio
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import anthropic
import httpx2
from pydantic import ValidationError

from agents.model_adapter import AnthropicAdapter
from agents.model_response import ToolCall
from agents.tool_schemas import ReviewDiffArgs
from harness_fixtures import ScriptedAdapter
from repo_agent.investigation import review_leads
from repo_agent.review import CompareBehaviorArgs, Review, SourceReference, Submission, _comparison_feedback, review
from repo_agent.runtime import Model
from test_model_adapters import anthropic_events, stream_response
from test_review_investigation import Sources
from test_taskbook_workflows import FINDING, fixture


class ReliabilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_probe_title_is_metadata_only(self):
        with TemporaryDirectory() as tmp:
            _, case, repo = fixture(Path(tmp))
            handler = Review(repo, case["base"], case["head"])
            handler.probe_runner = object()
            handler.behavior_checks["B001"] = {
                "title": "first", "source": "print(1)", "observations": {}, "probe_feedback": {}}
            result = await handler.compare_behavior(CompareBehaviorArgs(title="second", source="print(1)"), None)
            self.assertEqual(json.loads(result.text)["id"], "B001")
            with self.assertRaises(ValidationError):
                CompareBehaviorArgs(title="missing both executable inputs")
            with self.assertRaises(ValidationError):
                CompareBehaviorArgs(title="a" * 161, source="print(1)")
            with self.assertRaises(ValidationError):
                CompareBehaviorArgs(title="valid", source="print(1)", arbitrary=True)

    async def test_bad_rule_and_unchanged_row_reported_in_one_retry(self):
        with TemporaryDirectory() as tmp:
            _, case, repo = fixture(Path(tmp))
            handler = Review(repo, case["base"], case["head"])
            handler.initial_diff()
            handler.behavior_checks["B001"] = {"observations": {
                side: dict(outcome="completed", exit_code=0, shortened=False, output="a -> same")
                for side in ("base", "head")}}
            finding = {**FINDING, "behavior_check": "B001", "behavior_input": "a", "rule_ids": ["unknown"]}
            result = await handler.submit(Submission(summary="review", findings=[finding]), None)
            self.assertFalse(result.ok)
            self.assertIn("rule_ids", result.text)
            self.assertIn("not a changed row", result.text)
            self.assertIsNone(handler.submission)

    def test_new_api_import_error_on_base_still_exposes_changed_rows(self):
        from repo_agent.observations import paired_outputs, selected_observation

        obs = {
            "base": {"outcome": "completed", "exit_code": 1, "shortened": False,
                     "output": "Traceback (most recent call last):\nImportError: cannot import name 'new_fn'"},
            "head": {"outcome": "completed", "exit_code": 0, "shortened": False,
                     "output": "control -> [1, 2]\nbug -> [1, 'bad']\n"},
        }
        rows = paired_outputs(obs)
        self.assertEqual(len(rows), 2)
        self.assertEqual(selected_observation({"observations": obs}, "bug"), {
            "input": "bug", "base": "ImportError: cannot import name 'new_fn'", "head": "[1, 'bad']",
        })

    def test_upstream_argument_and_guard_follow_annotated_store(self):
        source = """class Pipeline:
    def setup(self, enabled, transform):
        self.source: object = transform
        if enabled:
            self.action = self.source
    def process(self):
        task = self.action
        if callable(task):
            task()
"""
        lead = review_leads(Sources(source), "head", "src.py", [[5, 5]])[0]
        self.assertEqual(lead["origin"]["candidate_parameter"], "transform")
        self.assertEqual(lead["origin"]["guard"], "enabled")
        self.assertIn("transform", lead["check"])
        rebound = source.replace("self.source: object = transform", "self.source = other()")
        self.assertNotIn("candidate_parameter", review_leads(
            Sources(rebound), "head", "src.py", [[5, 5]])[0]["origin"])

    def test_numeric_lead_exposes_table_without_executing_it_or_crossing_shadow(self):
        source = ("limits = [unknown(i) for i in range(10)]\n"
                  "def classify(x):\n    return x * 2 == limits[0]")
        lead = review_leads(Sources(source), "head", "src.py", [[3, 3]])[0]
        self.assertIn("unknown(i)", lead["table"]["source"])
        shadow = source.replace("classify(x)", "classify(x, limits)")
        self.assertNotIn("table", review_leads(Sources(shadow), "head", "src.py", [[3, 3]])[0])

    def test_iteration_lead_distinguishes_observation_from_consumption(self):
        source = ("class Stream:\n    def reset(self, it):\n        self.data = it\n"
                  "    def __next__(self):\n        return next(self.data)")
        lead = review_leads(Sources(source), "head", "src.py", [[3, 3]])[0]
        self.assertIn("consumed sequence", lead["check"])
        self.assertNotIn("callable", lead["check"])

    def test_leads_link_changed_operations_to_checks(self):
        repo = Sources("try:\n    result = callback()\nexcept LookupError:\n    pass\n"
                       "if ratio * scale == limit:\n    pass")
        leads = review_leads(repo, "new", "src.py", [[2, 2], [5, 5]])
        self.assertEqual(leads[0]["caught"], ["LookupError"])
        self.assertIn("callback()", leads[0]["operations"][0])
        self.assertEqual(leads[1]["kind"], "numeric_boundary")
        self.assertEqual(review_leads(repo, "new", "src.py", [[6, 6]]), [])

    def test_two_crashed_probes_require_recovery(self):
        failed = dict(outcome="completed", exit_code=1, output="error")
        self.assertEqual(len(_comparison_feedback({"base": failed, "head": failed})), 2)
        self.assertFalse(_comparison_feedback({"base": dict(failed, exit_code=0), "head": failed}))

    async def test_probe_row_must_have_changed_and_canonicalizes_behavior(self):
        with TemporaryDirectory() as tmp:
            _, case, repo = fixture(Path(tmp))
            handler = Review(repo, case["base"], case["head"])
            handler.initial_diff()
            handler.behavior_checks["B001"] = {"observations": {
                side: dict(outcome="completed", exit_code=0, shortened=False,
                           output=f"control -> OK\nexample -> {value}")
                for side, value in [("base", "yes"), ("head", "no")]}}
            bad = {**FINDING, "behavior_check": "B001", "behavior_input": "control"}
            self.assertFalse((await handler.submit(Submission(summary="review", findings=[bad]), None)).ok)
            good = {**FINDING, "behavior_check": "B001", "behavior_input": "example",
                    "behavior": {"trigger": "exit", "old_behavior": "paraphrased old", "new_behavior": "paraphrased new"}}
            result = await handler.submit(Submission(summary="review", findings=[good]), None)
            self.assertTrue(result.ok, result.text)
            saved = handler.submission[1][0]["behavior"]
            self.assertEqual((saved["old_behavior"], saved["new_behavior"]), ("yes", "no"))

    def test_only_canonical_line_strings_are_normalized(self):
        raw = {"summary": "checked", "findings": [
            {**FINDING, "line": "2", "related_source": [{"path": "commands.py", "line": "1"}]}]}
        finding = Submission.model_validate(raw).findings[0]
        self.assertEqual((finding.line, finding.related_source[0].line), (2, 1))
        self.assertEqual(raw["findings"][0]["line"], "2")
        for bad in [True, 1.0, "0", "01", "-1", "2e1", " 2", "２", None]:
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                Submission.model_validate({**raw, "findings": [{**FINDING, "line": bad}]})
        with self.assertRaises(ValidationError):
            Submission.model_validate({})

    def test_direct_attribute_use_is_a_candidate(self):
        repo = Sources("class A:\n    def set(self, v): self.fn = v\n    def run(self): return self.fn()")
        lead = review_leads(repo, "head", "src.py", [[2, 2]])[0]
        self.assertTrue(lead["read"]["candidate"])
        self.assertEqual(lead["read"]["line"], 3)

    def test_shortened_window_only_excludes_clipped_lines(self):
        with TemporaryDirectory() as tmp:
            _, case, repo = fixture(Path(tmp))
            handler = Review(repo, case["base"], case["head"])
            with patch.object(repo, "source_lines", return_value=["a", "b", "c" * 5000]):
                result = handler._source_window("commands.py", ReviewDiffArgs(path="commands.py", source_line=2))
            handler.observe({"event": "tool_evidence", "delivery": "inline", **result.evidence})
            for number, side, expected in [(1, "new", True), (3, "new", False), (1, "old", False)]:
                self.assertEqual(handler._read_reference(
                    SourceReference(path="commands.py", line=number, side=side)), expected)

    async def test_unread_citations_return_together_without_auto_acceptance(self):
        with TemporaryDirectory() as tmp:
            _, case, repo = fixture(Path(tmp))
            handler = Review(repo, case["base"], case["head"])
            handler.initial_diff()
            refs = [{"path": "tests/test_commands.py", "line": i} for i in [1, 4]]
            result = await handler.submit(Submission(summary="check", findings=[
                {**FINDING, "related_source": refs}]), None)
            self.assertFalse(result.ok)
            self.assertIsNone(handler.submission)
            self.assertEqual(len(json.loads(result.text)["source_excerpts"]), 2)

    async def test_single_retry_uses_one_request_time_reserve(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, case, repo = fixture(root)
            adapter = ScriptedAdapter("anthropic", [
                [ToolCall("read", "review_diff", {"path": "commands.py"})],
                [ToolCall("bad", "submit_review", {})],
                [ToolCall("ok", "submit_review", {"summary": "checked", "findings": []})]])
            with patch("repo_agent.runtime.make_adapter", return_value=adapter), patch(
                    "agents.agent.monotonic", side_effect=[0, 60, 60, 120, 120, 125]):
                _, report = await review(repo, case["base"], case["head"], focus="", skill=None, output=root,
                                         model=Model("test", "anthropic", None, "offline", timeout=100))
            self.assertEqual(report["status"], "complete")
            self.assertEqual([r[2] for r in adapter.requests[1:]], [["submit_review"]] * 2)

    async def test_timeout_preserves_previous_usage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, case, repo = fixture(root)
            adapter = ScriptedAdapter("anthropic", [
                [ToolCall("read", "review_diff", {"path": "commands.py"})],
                asyncio.TimeoutError(), asyncio.TimeoutError(), asyncio.TimeoutError()])
            with patch("repo_agent.runtime.make_adapter", return_value=adapter):
                _, report = await review(repo, case["base"], case["head"], focus="", skill=None, output=root,
                                         model=Model("test", "anthropic", None, "offline", max_turns=3))
            self.assertEqual(report["reason"], "model_timeout")
            self.assertEqual(report["usage"]["input_tokens"], 7)
            self.assertEqual(report["usage"]["tool_calls"], 1)

    async def test_m4_wire_settings(self):
        requests = []

        def respond(request):
            requests.append(json.loads(request.content))
            return stream_response(anthropic_events([], "end_turn"), anthropic_events=True)

        client = anthropic.AsyncAnthropic(api_key="offline", max_retries=0,
                                          http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)))
        adapter = AnthropicAdapter("MiniMax-M4", "offline", "https://api.minimax.cn/anthropic", client=client)
        self.addAsyncCleanup(adapter.close)
        for name in [None, "submit_review"]:
            await adapter.generate("review", [{"role": "user", "content": "check"}],
                                   [{"name": "submit_review", "input_schema": {"type": "object"}}],
                                   required_tool=name, on_text=lambda _: None, on_retry=lambda _: None)
        self.assertEqual([r["output_config"]["effort"] for r in requests], ["medium", "low"])
        self.assertTrue(all("tool_choice" not in r and "thinking" not in r for r in requests))
