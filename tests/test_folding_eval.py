from __future__ import annotations

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import tempfile
import unittest
from unittest.mock import patch

from agents.context import ContextManager, IDLE_PLACEHOLDER, SNIP_PLACEHOLDER, tool_batches
from agents.eval_folding import _run_case, extract_answer, load_cases, score_answer, summarize
from agents.model_response import TokenUsage, ToolCall

from harness_fixtures import ScriptedAdapter


MEMORY = {
    "episode_memory": {"task_description": "remember BLUE", "key_events": [], "current_progress": ""},
    "working_memory": {"immediate_goal": "answer later", "current_challenges": "", "next_actions": []},
    "tool_memory": {"tools_used": [], "derived_rules": []},
}


class ContextTests(unittest.IsolatedAsyncioTestCase):
    async def test_disabled_and_fold_count_limits(self):
        async def must_not_call(*args, **kwargs):
            self.fail("Disabled folding made an auxiliary request.")

        disabled = ContextManager("openai", "mock", enabled=False, threshold=0.01)
        disabled.add_prompt("Remember BLUE.")
        disabled.messages.extend([{"role": "assistant", "content": "ACK"}, {"role": "user", "content": "Wait"}])
        disabled.record_request(TokenUsage(100_000))
        self.assertFalse(await disabled.fold(must_not_call, lambda _: None, trigger="manual"))
        await disabled.prepare(must_not_call, lambda _: None)
        self.assertEqual(disabled.fold_count, 0)

        enabled = ContextManager("openai", "mock", limit=1)
        enabled.messages[:] = disabled.messages
        enabled.task, enabled.latest_prompt = "Remember BLUE.", "Wait"
        enabled.record_request(TokenUsage(140_000))

        async def query(*args, **kwargs):
            return json.dumps(MEMORY)

        events = []
        await enabled.prepare(query, events.append)
        self.assertEqual(enabled.fold_count, 1)
        self.assertEqual(events[0]["trigger"], "auto")
        self.assertIn("Wait", enabled.messages[0]["content"])
        self.assertIn("Remember BLUE.", enabled.messages[0]["content"])
        self.assertFalse(await enabled.fold(must_not_call, events.append, trigger="manual"))

    async def test_three_components_run_concurrently_and_malformed_result_falls_back(self):
        components = {
            "task_description": "episode_memory", "immediate_goal": "working_memory", "tools_used": "tool_memory",
        }
        entered = []
        ready = asyncio.Event()

        async def query(system, prompt, **kwargs):
            name = next(value for key, value in components.items() if key in system.lower())
            entered.append(name)
            if len(entered) == 3:
                ready.set()
            await asyncio.wait_for(ready.wait(), 2)
            return json.dumps(MEMORY[name])

        context = ContextManager("openai", "mock", mode="three_parallel")
        memory, fallback = await context._generate_memory("Original evidence", query)
        self.assertEqual(memory, MEMORY)
        self.assertFalse(fallback)
        self.assertCountEqual(entered, MEMORY)

        async def bad_reply(*args, **kwargs):
            return "{}"

        for mode in ("three_parallel", "single_json"):
            with self.subTest(mode=mode):
                context = ContextManager("openai", "mock", mode=mode)
                memory, fallback = await context._generate_memory("Original evidence", bad_reply)
                self.assertTrue(fallback)
                self.assertIn("Original evidence", json.dumps(memory))

    async def seed_batches(self, protocol):
        batches = [
            [(ToolCall("old", "read_file", {"file_path": "old.py"}), True)],
            [(ToolCall("failed", "read_file", {"file_path": "missing.py"}), False)],
            [(ToolCall("third", "read_file", {"file_path": "more.py"}), True)],
            [(ToolCall("later", "read_file", {"file_path": "later.py"}), True)],
            [(ToolCall("recent1", "read_file", {"file_path": "a.py"}), True),
             (ToolCall("recent2", "read_file", {"file_path": "b.py"}), True)],
        ]
        adapter = ScriptedAdapter(protocol, [[call for call, _ in batch] for batch in batches])
        context = ContextManager(protocol, "mock")
        context.add_prompt("Keep original constraints.")
        for batch in batches:
            response = await adapter.generate("", context.messages, [], on_text=lambda _: None, on_retry=lambda _: None)
            context.messages.append(response.native_message)
            adapter.append_results(context.messages, [(call, call.id + " " + "x" * 45_000, ok) for call, ok in batch])
            for call, ok in batch:
                context.record_result(call, ok)
        return context

    def contents(self, context):
        return {item.id: item.block["content"] for _, outputs in tool_batches(context.messages, context.protocol) for item in outputs}

    async def test_multilevel_compression_preserves_latest_batch_and_unresolved_error(self):
        for protocol in ("openai", "anthropic"):
            with self.subTest(protocol=protocol):
                context = await self.seed_batches(protocol)
                original = self.contents(context)
                context.last_input = int(context.window * 0.55)
                context.compress_results()
                trimmed = self.contents(context)
                self.assertIn("truncated", trimmed["old"])
                for key in ("failed", "recent1", "recent2"):
                    self.assertEqual(trimmed[key], original[key])

                context.last_input = int(context.window * 0.61)
                context.compress_results()
                self.assertEqual(self.contents(context)["old"], SNIP_PLACEHOLDER)

                context = await self.seed_batches(protocol)
                context.record_request(TokenUsage())
                context.last_request -= 301
                context.compress_results()
                self.assertEqual(self.contents(context)["old"], IDLE_PLACEHOLDER)
                self.assertEqual(self.contents(context)["failed"], original["failed"])

                async def query(*args, **kwargs):
                    return json.dumps(MEMORY)

                self.assertTrue(await context.fold(query, lambda _: None, trigger="manual"))
                self.assertEqual(set(self.contents(context)), {"failed", "recent1", "recent2"})
                self.assertIn("Keep original constraints.", context.messages[0]["content"])

class FoldingResultTests(unittest.TestCase):
    def test_case_loading_scoring_and_pair_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "cases.jsonl"
            path.write_text(json.dumps({"id": "task/1", "prompts": ["one", "two", "three"], "answer": "BLUE"}) + "\n", encoding="utf-8")
            cases = load_cases(path)
        self.assertEqual(cases[0]["task_id"], "task/1")
        self.assertEqual(extract_answer("reason\nFINAL_ANSWER: Blue\n"), "Blue")
        self.assertTrue(score_answer("Blue", ["BLUE"], mode="normalized"))
        self.assertFalse(score_answer("Blue", ["BLUE"], mode="exact"))
        rows = [
            {"task_id": "task/1", "condition": condition, "status": "completed", "correct": condition == "fold_on", "fold_count": int(condition == "fold_on"),
             "main_input_tokens": 10, "main_output_tokens": 2, "side_input_tokens": 3, "side_output_tokens": 1}
            for condition in ("fold_on", "fold_off")
        ]
        summary = summarize(rows)
        self.assertEqual(summary["paired_outcomes"]["fold_only"], 1)
        self.assertEqual(summary["cases_with_fold"], 1)
        self.assertEqual(summary["accuracy_delta_percentage_points"], 100)

    def test_paired_runner_writes_isolated_traces(self):
        case = {"task_id": "task/1", "prompts": ["first", "second", "third"], "answers": ["BLUE"]}
        with TemporaryDirectory() as temporary:
            rows = []
            for condition in ("fold_on", "fold_off"):
                adapter = ScriptedAdapter("openai", ["ACK", "ACK", "FINAL_ANSWER: BLUE"])
                with patch("agents.eval_folding.make_adapter", return_value=adapter):
                    rows.append(asyncio.run(_run_case(
                        case, condition, output_dir=Path(temporary), model="offline", api_base=None,
                        api_key="offline", use_openai=True, fold_threshold=0.7, max_turns=10,
                        max_cost=None, timeout=10, score_mode="normalized", fold_after_turn=2,
                        fold_memory_mode="single_json",
                    )))
                self.assertTrue(adapter.closed)
                self.assertEqual(len(adapter.side_requests), int(condition == "fold_on"))
            self.assertEqual([row["fold_count"] for row in rows], [1, 0])
            self.assertTrue(all(row["correct"] for row in rows))
            self.assertTrue(all(Path(row["trace_file"]).is_file() for row in rows))
            self.assertNotEqual(rows[0]["trace_file"], rows[1]["trace_file"])
            trace = json.loads(Path(rows[0]["trace_file"]).read_text(encoding="utf-8"))
            self.assertEqual(trace["fold_events_with_pre_fold_transcript"][0]["trigger"], "eval_scheduled")
