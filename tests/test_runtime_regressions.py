from __future__ import annotations

import asyncio
import codecs
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import tempfile
import unittest
from unittest.mock import patch

from agents.agent import Agent, Budget, RequestBudget
from agents.config import load_env_file, resolve_api_config
from agents.context import tool_batches
from agents.frontmatter import format_frontmatter, parse_frontmatter
from agents.model_response import ModelProtocolError, ModelResponse, TokenUsage, ToolCall
from agents.permissions import WorkspacePermissions
from agents.process import subprocess_environment
from agents.tool_executor import ToolExecutor
from agents.tool_registry import ToolRegistry, ToolResult, ToolSpec
from agents.tool_schemas import ReadFileArgs, VerifyFixTestsArgs
from agents.tools import file_registry

from harness_fixtures import ScriptedAdapter


class FileToolTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.workspace = Path(directory.name).resolve()
        self.permissions = WorkspacePermissions(self.workspace, edit=True)
        self.executor = ToolExecutor(self.permissions, agent_id="test", observer=lambda _: None)
        self.registry = file_registry(edit=True)
        self.path = self.workspace / "notes.txt"

    async def run_tool(self, name, **arguments):
        return await self.executor.execute(ToolCall("call", name, arguments), self.registry)

    async def test_failed_legacy_encoding_leaves_original_file_intact(self):
        original = "你好，世界\r\n".encode("cp936")
        self.path.write_bytes(original)
        with patch("agents.tools.locale.getpreferredencoding", return_value="cp936"):
            self.assertTrue((await self.run_tool("read_file", file_path=self.path.name)).ok)
            result = await self.run_tool(
                "edit_file", file_path=self.path.name, old_string="你好", new_string="你好 \U0001f43b",
            )
        self.assertFalse(result.ok)
        self.assertEqual(self.path.read_bytes(), original)

    async def test_edit_requires_a_fresh_read_and_preserves_bom_and_newlines(self):
        self.path.write_bytes(codecs.BOM_UTF8 + b"first\r\nsecond\r\n")
        args = {"file_path": self.path.name, "old_string": "second", "new_string": "changed\nadded"}
        self.assertFalse((await self.run_tool("edit_file", **args)).ok)
        self.assertTrue((await self.run_tool("read_file", file_path=self.path.name)).ok)
        previous_stat = self.path.stat()
        self.path.write_bytes(codecs.BOM_UTF8 + b"FIRST\r\nsecond\r\n")
        os.utime(self.path, ns=(previous_stat.st_atime_ns, previous_stat.st_mtime_ns))
        self.assertFalse((await self.run_tool("edit_file", **args)).ok)
        self.assertTrue((await self.run_tool("read_file", file_path=self.path.name)).ok)
        self.assertTrue((await self.run_tool("edit_file", **args)).ok)
        self.assertEqual(self.path.read_bytes(), codecs.BOM_UTF8 + b"FIRST\r\nchanged\r\nadded\r\n")

    async def test_failed_replace_keeps_the_original_and_cleans_temporary_file(self):
        self.path.write_text("original", encoding="utf-8")
        self.assertTrue((await self.run_tool("read_file", file_path=self.path.name)).ok)
        with patch("agents.storage.os.replace", side_effect=PermissionError("file is locked")):
            result = await self.run_tool("write_file", file_path=self.path.name, content="changed")
        self.assertFalse(result.ok)
        self.assertEqual(self.path.read_text(encoding="utf-8"), "original")
        self.assertEqual(list(self.workspace.glob(".bear-write-*")), [])

    async def test_ambiguous_edit_is_refused_and_direct_file_search_works(self):
        source = 'value = "blue"\nvalue = \u201cblue\u201d\n'
        self.path.write_text(source, encoding="utf-8")
        result = await self.run_tool("grep_search", path=self.path.name, pattern="value")
        self.assertTrue(result.ok)
        self.assertIn(":1:value", result.text)
        self.assertIn(":2:value", result.text)
        self.assertTrue((await self.run_tool("read_file", file_path=self.path.name)).ok)
        result = await self.run_tool(
            "edit_file", file_path=self.path.name, old_string="value = \u2033blue\u2033", new_string="changed",
        )
        self.assertFalse(result.ok)
        self.assertIn("more than once", result.text)
        self.assertEqual(self.path.read_text(encoding="utf-8"), source)

    async def test_protected_and_outside_paths_are_denied(self):
        for filename in (".env", ".env.production", "../outside.txt", str(self.workspace.parent / "outside.txt")):
            self.assertFalse((await self.run_tool("read_file", file_path=filename)).ok)
        for filename in ("conftest.py", ".git/config", "../outside.txt"):
            self.assertFalse((await self.run_tool("write_file", file_path=filename, content="changed")).ok)
        self.assertFalse((await self.run_tool("list_files", pattern="../*")).ok)


class ConfigTests(unittest.TestCase):
    def test_yaml_lists_preserve_body_and_reject_duplicate_keys(self):
        body = "\n   example\n\n"
        metadata = {"name": "demo", "description": "line one\nline two: with a colon", "allowed-tools": ["read_file"]}
        result = parse_frontmatter(format_frontmatter(metadata, body))
        self.assertEqual((result.meta, result.body), (metadata, body))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            parse_frontmatter("---\nname: first\nname: second\n---\n")

    def test_explicit_protocol_selects_the_correct_key_and_base(self):
        config = {
            "API": "https://api.example.test/anthropic",
            "APIKEY": "generic-test-key",
            "API_PROTOCOL": "anthropic",
            "OPENAI_API_KEY": "openai-test-key",
            "ANTHROPIC_API_KEY": "anthropic-test-key",
        }
        with patch.dict(os.environ, config, clear=True):
            self.assertEqual(resolve_api_config(None), (config["API"], config["APIKEY"], False))
            self.assertEqual(resolve_api_config(None, "openai"), (None, "openai-test-key", True))
        with patch.dict(os.environ, {"OPENAI_API_KEY": "openai-test-key"}, clear=True):
            self.assertEqual(resolve_api_config(None), (None, "openai-test-key", True))

    def test_workspace_secrets_are_not_read_and_process_environment_excludes_api_key(self):
        with TemporaryDirectory() as temporary, patch("agents.config.load_dotenv") as load:
            workspace = Path(temporary)
            with patch.object(Path, "cwd", return_value=workspace):
                load_env_file()
            self.assertNotEqual(load.call_args.args[0], workspace / ".env")
            self.assertEqual(load.call_args.kwargs, {"override": False})
        with patch.dict(os.environ, {"APIKEY": "offline-secret", "BEAR_TEST_PRIVATE": "private"}):
            self.assertNotIn("APIKEY", subprocess_environment())
            self.assertNotIn("BEAR_TEST_PRIVATE", subprocess_environment())


class AgentLoopTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name).resolve()
        self.workspace = self.directory / "repo"
        self.workspace.mkdir()
        (self.workspace / "notes.txt").write_text("Example source text", encoding="utf-8")

    def agent(self, protocol, responses, **options):
        adapter = ScriptedAdapter(protocol, responses)
        agent = Agent(adapter=adapter, system="Analyze a change", registry=file_registry(),
                      permissions=WorkspacePermissions(self.workspace, archives=self.directory / "archive"), **options)
        self.addAsyncCleanup(agent.aclose)
        return agent, adapter

    async def test_same_loop_runs_native_batches_and_feeds_validation_errors_back(self):
        for protocol in ("openai", "anthropic"):
            with self.subTest(protocol=protocol):
                trace = []
                agent, adapter = self.agent(protocol, [
                    [ToolCall("invalid", "read_file", {"start_line": True}, "Invalid JSON"),
                     ToolCall("read", "read_file", {"file_path": "notes.txt"})],
                    [ToolCall("unknown", "run_shell", {}), ToolCall("search", "grep_search", {"pattern": "Example"})],
                    "Done",
                ], run_observer=trace.append)
                result = await agent.run_once("Review the example.")
                self.assertEqual(result["text"], "Done")
                self.assertEqual(result["tokens"], {"input": 21, "output": 6})
                batches = tool_batches(adapter.requests[-1][1], protocol)
                self.assertEqual([[item.id for item in calls] for _, calls in batches],
                                 [["invalid", "read"], ["unknown", "search"]])
                self.assertIn("Invalid tool arguments", batches[0][1][0].block["content"])
                self.assertIn("Example source text", batches[0][1][1].block["content"])
                requests = {row["request_id"] for row in trace if row["event"] == "model_request"}
                self.assertEqual({row["request_id"] for row in trace if row["event"] == "model_response"}, requests)
                self.assertTrue(all(row["request_id"] in requests for row in trace if row["event"] == "tool_result"))

    async def test_missing_and_duplicate_ids_do_not_enter_history(self):
        for protocol in ("openai", "anthropic"):
            for ids in ([""], ["same", "same"]):
                with self.subTest(protocol=protocol, ids=ids):
                    agent, _ = self.agent(protocol, [[
                        ToolCall(identifier, "read_file", {"file_path": "notes.txt"}) for identifier in ids
                    ]])
                    with self.assertRaisesRegex(ModelProtocolError, "tool call IDs"):
                        await agent.run_once("Inspect.")
                    self.assertEqual(len(agent.context.messages), 1)
                    self.assertFalse(agent.executor.read_versions)

    async def test_terminal_pairs_each_result_and_stops_before_another_request(self):
        async def submit(args, context):
            return ToolResult("accepted", terminal=True)

        for protocol in ("openai", "anthropic"):
            agent, adapter = self.agent(protocol, [[
                ToolCall("terminal", "submit", {}), ToolCall("second", "read_file", {"file_path": "notes.txt"}),
            ]])
            agent.registry.register(ToolSpec("submit", "Submit", VerifyFixTestsArgs, submit))
            result = await agent.run_once("Submit.")
            self.assertEqual(result["stop_reason"], "terminal")
            self.assertEqual(len(adapter.requests), 1)
            self.assertEqual([item.id for item in tool_batches(agent.context.messages, protocol)[0][1]],
                             ["terminal", "second"])

    async def test_budget_blocks_batch_and_does_not_execute_tool(self):
        for budget in (Budget(max_turns=0), Budget(max_tokens=8), Budget(max_cost=0.08, rates=(10_000, 10_000))):
            with self.subTest(budget=budget):
                agent, adapter = self.agent("openai", [[ToolCall("read", "read_file", {"file_path": "notes.txt"})]], budget=budget)
                result = await agent.run_once("Read the source.")
                self.assertEqual(result["stop_reason"], "budget_exceeded")
                self.assertFalse(agent.executor.read_versions)
                self.assertEqual(len(adapter.requests), 1)
                self.assertIn("skipped", agent.context.messages[-1]["content"])
        budget = Budget(max_tokens=12)
        budget.add_usage(TokenUsage(5, 2, cached_input_tokens=8, cache_additional_input_tokens=8), side=True)
        self.assertEqual(budget.exceeded(include_turns=False), "Token limit reached.")

    async def test_settlement_still_obeys_tool_batch_and_tool_call_limits(self):
        async def submit(args, context):
            self.fail("The exhausted tool budget must block the submission")

        for budget in (Budget(max_tokens=8, max_turns=0), Budget(max_tokens=8, max_tools=1, tool_calls=1)):
            agent, adapter = self.agent("anthropic", [[ToolCall("report", "submit", {})]], budget=budget)
            agent.registry.register(ToolSpec("submit", "Submit", VerifyFixTestsArgs, submit))
            result = await agent.run_once("Submit.", settle_tool="submit")
            self.assertEqual(result["stop_reason"], "budget_exceeded")
            self.assertLessEqual(len(adapter.requests), 1)

    async def test_paid_submission_keeps_validation_and_cannot_run_a_mixed_batch(self):
        async def reject(args, context):
            return ToolResult("Missing evidence", ok=False)

        report = ToolCall("report", "submit", {})
        read = ToolCall("read", "read_file", {"file_path": "notes.txt"})
        malformed = ToolCall("bad", "submit", {}, "invalid")
        for calls, expected in (([report], 1), ([report, read], 0), ([malformed], 0)):
            trace = []
            budget = Budget(max_tokens=8, shared=RequestBudget(max_requests=1))
            agent, adapter = self.agent("anthropic", [calls], budget=budget, run_observer=trace.append)
            agent.registry.register(ToolSpec("submit", "Submit", VerifyFixTestsArgs, reject))
            result = await agent.run_once("Submit.", settle_tool="submit")
            self.assertEqual(result["stop_reason"], "budget_exceeded")
            self.assertEqual(len(adapter.requests), 1)
            self.assertEqual(budget.tool_calls, expected)
            self.assertFalse(agent.executor.read_versions)
            self.assertEqual(sum(event["event"] == "settle_paid_tool_call" for event in trace), expected)
            if expected:
                self.assertIn("Missing evidence", str(agent.context.messages[-1]))

    async def test_interruption_keeps_completed_results_and_pairs_unfinished_results(self):
        for protocol in ("openai", "anthropic"):
            with self.subTest(protocol=protocol):
                started = asyncio.Event()

                async def wait(args, context):
                    started.set()
                    await asyncio.Event().wait()

                trace = []
                agent, _ = self.agent(protocol, [[
                    ToolCall("done", "read_file", {"file_path": "notes.txt"}),
                    ToolCall("interrupt", "wait", {}),
                    ToolCall("later", "read_file", {"file_path": "notes.txt"}),
                ]], run_observer=trace.append)
                agent.registry.register(ToolSpec("wait", "Wait", VerifyFixTestsArgs, wait))
                task = asyncio.create_task(agent.run_once("Read two files."))
                await asyncio.wait_for(started.wait(), 2)
                agent.abort()
                result = await asyncio.wait_for(task, 2)
                self.assertEqual(result["stop_reason"], "interrupted")
                outputs = tool_batches(agent.context.messages, protocol)[0][1]
                self.assertEqual([item.id for item in outputs], ["done", "interrupt", "later"])
                self.assertEqual([row["ok"] for row in trace if row["event"] == "tool_result"], [True, False, False])
                self.assertIn("interrupted", outputs[-1].block["content"])

    async def test_incomplete_length_response_discards_all_tool_calls(self):
        agent, _ = self.agent("openai", [
            ModelResponse("part", "length", TokenUsage(3, 2),
                          (ToolCall("bad", "read_file", {"file_path": "notes.txt"}),), ended_early=True),
        ], budget=Budget(max_tokens=5))
        result = await agent.run_once("Inspect.")
        self.assertEqual((result["text"], result["stop_reason"]), ("part", "length"))
        self.assertFalse(agent.executor.read_versions)
        self.assertNotIn("tool_calls", agent.context.messages[-1])

    async def test_explore_uses_only_read_tools_and_shared_counters(self):
        for protocol in ("openai", "anthropic"):
            trace = []
            agent, adapter = self.agent(protocol, [
                [ToolCall("child", "agent", {"type": "explore", "description": "Locate source", "prompt": "Read notes.txt"})],
                [ToolCall("read", "read_file", {"file_path": "notes.txt"}),
                 ToolCall("edit", "write_file", {"file_path": "notes.txt", "content": "Forbidden"}),
                 ToolCall("outside", "read_file", {"file_path": "../outside.txt"})],
                "Child answered", "Parent answered",
            ], explore=True, budget=Budget(max_turns=5), run_observer=trace.append)
            result = await agent.run_once("Inspect.")
            self.assertEqual(result["text"], "Parent answered")
            self.assertEqual(result["tokens"], {"input": 28, "output": 8})
            self.assertEqual(agent.current_turns, 2)
            self.assertEqual(set(adapter.requests[1][2]), {"read_file", "list_files", "grep_search"})
            self.assertIn("agent", adapter.requests[0][2])
            self.assertIn("Tool not available", json.dumps(adapter.requests[2][1]))
            self.assertIn("Action denied", json.dumps(adapter.requests[2][1]))
            self.assertEqual((self.workspace / "notes.txt").read_text(encoding="utf-8"), "Example source text")
            entered = next(row for row in trace if row["event"] == "explore_started")
            child = entered["child_agent_session_id"]
            self.assertTrue(any(row["event"] == "model_request" and row["agent_session_id"] == child for row in trace))

    async def test_single_compact_preserves_pair_and_mixed_batch_is_rejected(self):
        for protocol in ("openai", "anthropic"):
            agent, adapter = self.agent(protocol, [
                [ToolCall("read", "read_file", {"file_path": "notes.txt"})],
                [ToolCall("mixed", "compact_context", {}), ToolCall("list", "list_files", {"pattern": "*.txt"})],
                [ToolCall("fold", "compact_context", {"reason": "Old context"})],
                "Continue",
            ])
            await agent.run_once("Pin the original acceptance condition.")
            self.assertEqual(len(adapter.side_requests), 1)
            self.assertEqual(agent.context.fold_count, 1)
            self.assertIn("Pin the original acceptance condition", adapter.requests[-1][1][0]["content"])
            self.assertIn("separately", json.dumps(adapter.requests[-2][1]))
            self.assertEqual([[item.id for item in batch] for _, batch in tool_batches(adapter.requests[-1][1], protocol)],
                             [["mixed", "list"], ["fold"]])

    async def test_registry_rejects_invalid_parameters_before_dispatch(self):
        agent, _ = self.agent("openai", [])
        dispatched = []

        async def read(args, context):
            dispatched.append((args, context.path))
            return ToolResult("Read.")

        spec = ToolSpec("typed", "Read a bounded range", ReadFileArgs, read, path_field="file_path")
        registry = ToolRegistry([spec])
        with self.assertRaisesRegex(ValueError, "already registered"):
            registry.register(spec)
        schema = registry.schemas()[0]["input_schema"]
        self.assertEqual(schema["required"], ["file_path"])
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(schema["properties"]["start_line"]["minimum"], 1)
        for arguments in ({}, {"file_path": 7}, {"file_path": "notes.txt", "start_line": True},
                          {"file_path": "notes.txt", "start_line": 0}, {"file_path": "notes.txt", "extra": 2},
                          {"file_path": "notes.txt", "start_line": 2, "end_line": 1}):
            with self.subTest(arguments=arguments):
                self.assertFalse((await agent.executor.execute(ToolCall("one", "typed", arguments), registry)).ok)
        self.assertEqual(dispatched, [])
        self.assertTrue((await agent.executor.execute(ToolCall("one", "typed", {"file_path": "notes.txt"}), registry)).ok)
        self.assertEqual(dispatched[0][1], self.workspace / "notes.txt")

    async def test_large_result_archive_is_readable_only_via_scoped_read(self):
        trace = []
        agent, _ = self.agent("openai", [], run_observer=trace.append)

        async def big(args, context):
            return ToolResult("x" * 35_000 + "\narchived line")

        agent.registry.register(ToolSpec("big", "Large result", VerifyFixTestsArgs, big))
        result = await agent.executor.execute(ToolCall("large", "big", {}), agent.registry)
        path = next(row["path"] for row in trace if row["event"] == "tool_archive")
        self.assertLess(len(result.text), 4500)
        self.assertTrue(Path(path).is_relative_to(self.directory / "archive"))
        args = {"file_path": path, "start_line": 2, "end_line": 2}
        read = await agent.executor.execute(ToolCall("read", "read_file", args), agent.registry)
        self.assertIn("archived line", read.text)
        search = await agent.executor.execute(ToolCall("search", "grep_search", {"path": path, "pattern": "archived"}), agent.registry)
        self.assertFalse(search.ok)
        self.assertFalse((await agent.executor.execute(ToolCall("read", "read_file", {
            "file_path": str(self.directory / "archive" / ".." / "outside.txt"),
        }), agent.registry)).ok)

        blocked = WorkspacePermissions(self.workspace, archives=self.directory / "archive" / ".." / "new")
        executor = ToolExecutor(blocked, agent_id="test", observer=trace.append)
        self.assertIn("could not be saved", (await executor.execute(ToolCall("big", "big", {}), agent.registry)).text)
        self.assertFalse((self.directory / "new").exists())
