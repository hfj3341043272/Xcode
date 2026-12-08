import asyncio
import codecs
import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx2
from openai import AsyncOpenAI

from agents import memory, session
from agents.agent import Agent, _with_retry
from agents.frontmatter import format_frontmatter, parse_frontmatter, read_frontmatter_header
from agents.main import _ConsoleInput, _load_env_file, _resolve_api_config
from agents.mcp_client import McpManager
from agents.session_memory import fallback_folded_memory
from agents.tools import ToolResult, check_permission, execute_tool_result, subprocess_environment


class FileToolTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.workspace = Path(directory.name).resolve()
        self.state = {}
        self.path = self.workspace / "notes.txt"

    async def run_tool(self, name, **arguments):
        return await execute_tool_result(name, arguments, self.state, workspace=self.workspace)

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

    async def test_protected_file_and_outside_workspace_are_denied_in_yolo(self):
        for filename in (".env", str(self.workspace.parent / "outside.txt")):
            permission = check_permission(
                "read_file", {"file_path": filename}, "bypassPermissions", workspace=self.workspace,
            )
            self.assertEqual(permission["action"], "deny")


class StateAndConfigTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.home = self.root / "home"
        self.home.mkdir()
        self.workspace = self.root / "project"
        self.workspace.mkdir()

    def test_yaml_lists_and_long_headers_preserve_the_markdown_body(self):
        body = "\n   example\n\n"
        metadata = {"name": "demo", "description": "line one\nline two: with a colon", "allowed-tools": ["read_file"]}
        self.assertEqual(parse_frontmatter(format_frontmatter(metadata, body)).body, body)
        path = self.workspace / "SKILL.md"
        path.write_text("---\n" + "# comment\n" * 35 + format_frontmatter(metadata, body)[4:], encoding="utf-8")
        self.assertEqual(read_frontmatter_header(path), metadata)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            parse_frontmatter("---\nname: first\nname: second\n---\n")

    def test_old_memory_is_copied_and_project_id_survives_a_move(self):
        with patch.object(Path, "home", return_value=self.home):
            legacy = memory.get_memory_dir(self.workspace, create=False)
            legacy.mkdir(parents=True)
            old = legacy / "review.md"
            old.write_text(format_frontmatter({"name": "review", "type": "project"}, "Prefer a short summary."), encoding="utf-8")
            destination = memory.get_memory_dir(self.workspace)
            moved = self.root / "moved-project"
            self.workspace.rename(moved)
            self.assertEqual(memory.get_memory_dir(moved), destination)
            self.assertEqual((destination / old.name).read_bytes(), old.read_bytes())
            self.assertEqual([entry.name for entry in memory.list_memories(moved)], ["review"])

    def test_resume_filters_both_project_and_protocol(self):
        storage = self.root / "sessions"
        with patch.object(session, "SESSION_DIR", storage):
            project_id = memory.get_project_id(self.workspace, create=True)
            rows = [
                ("aaaaaaaa", {"cwd": str(self.workspace), "updatedAt": "2026-01-01T00:00:00Z"}),
                ("bbbbbbbb", {"cwd": str(self.workspace), "protocol": "openai", "updatedAt": "2026-01-04T00:00:00Z"}),
                ("cccccccc", {"cwd": str(self.root / "another"), "updatedAt": "2026-01-06T00:00:00Z"}),
                ("dddddddd", {"cwd": str(self.root / "moved-from"), "projectId": project_id, "updatedAt": "2026-01-02T00:00:00Z"}),
            ]
            for session_id, metadata in rows:
                session.save_session(session_id, {"metadata": metadata})
            self.assertEqual(session.get_latest_session_id(self.workspace, protocol="anthropic"), "dddddddd")
            self.assertEqual(session.get_latest_session_id(self.workspace, protocol="openai"), "bbbbbbbb")
            self.assertIsNone(session.load_session("../invalid"))

    def test_explicit_protocol_selects_the_correct_key_and_base(self):
        config = {
            "API": "https://api.example.test/anthropic",
            "APIKEY": "generic-test-key",
            "API_PROTOCOL": "anthropic",
            "OPENAI_API_KEY": "openai-test-key",
            "ANTHROPIC_API_KEY": "anthropic-test-key",
        }
        with patch.dict(os.environ, config, clear=True):
            self.assertEqual(_resolve_api_config(None), (config["API"], config["APIKEY"], False))
            self.assertEqual(_resolve_api_config(None, "openai"), (None, "openai-test-key", True))
        with patch.dict(os.environ, {"OPENAI_API_KEY": "openai-test-key"}, clear=True):
            self.assertEqual(_resolve_api_config(None), (None, "openai-test-key", True))

    def test_workspace_dotenv_and_mcp_are_loaded_only_when_trusted(self):
        config = self.workspace / ".mcp.json"
        config.write_text(json.dumps({"mcpServers": {"example": {"command": "unused"}}}), encoding="utf-8")
        with patch.object(Path, "home", return_value=self.home):
            self.assertEqual(McpManager(workspace=self.workspace)._load_configs(), {})
            self.assertIn("example", McpManager(workspace=self.workspace, trust_project=True)._load_configs())
        with patch.object(Path, "cwd", return_value=self.workspace), patch("agents.main.load_dotenv") as load:
            _load_env_file()
            self.assertNotEqual(load.call_args.args[0], self.workspace / ".env")
            load.reset_mock()
            _load_env_file(trust_project=True)
            self.assertEqual(load.call_args_list[0].args[0], self.workspace / ".env")
        with patch.dict(os.environ, {"APIKEY": "token-not-for-subprocess", "BEAR_RUNTIME_TEST": "private"}):
            self.assertNotIn("APIKEY", subprocess_environment())
            self.assertNotIn("BEAR_RUNTIME_TEST", subprocess_environment())


class AgentLoopTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.workspace = Path(directory.name).resolve()

    def make_agent(self, *, protocol="openai", **kwargs):
        options = {
            "model": "offline-model",
            "api_key": "offline",
            "api_protocol": protocol,
            "workspace": self.workspace,
            "custom_system_prompt": "Test system",
            "enable_mcp": False,
            "enable_skill_context": False,
            "enable_memory_prefetch": False,
            "persist_sessions": False,
        }
        agent = Agent(**(options | kwargs))
        self.addAsyncCleanup(agent.aclose)
        return agent

    @staticmethod
    def openai_response(tool_calls=None, content=None):
        return {
            "choices": [{
                "message": {"role": "assistant", "content": content, "tool_calls": tool_calls},
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }],
        }

    async def test_openai_folding_never_passes_an_orphan_tool_result_to_model(self):
        agent = self.make_agent()
        agent._openai_messages.extend([
            {"role": "user", "content": "Previously selected BLUE."},
            {"role": "assistant", "content": "Remembered."},
        ])
        history = []

        async def stream():
            history.append([dict(message) for message in agent._openai_messages])
            if len(history) == 1:
                return self.openai_response([{
                    "id": "compact", "type": "function",
                    "function": {"name": "compact_context", "arguments": "{}"},
                }])
            agent._emit_text("BLUE")
            return self.openai_response(content="BLUE")

        with (
            redirect_stdout(StringIO()),
            patch.object(agent, "_call_openai_stream", side_effect=stream),
            patch.object(agent, "_generate_folded_session_memory", side_effect=fallback_folded_memory),
            patch("agents.agent.save_session") as save_session,
            patch("agents.agent.save_folded_session_memory") as save_fold,
        ):
            result = await agent.run_once("Which color?")
        self.assertEqual(result["text"], "BLUE")
        self.assertEqual(agent._fold_count, 1)
        self.assertTrue(any("BLUE" in (message.get("content") or "") for message in history[1]))
        self.assertFalse(any(message["role"] == "tool" for message in history[1]))
        save_session.assert_not_called()
        save_fold.assert_not_called()

    async def test_batch_checks_plan_mode_before_next_tool(self):
        agent = self.make_agent(permission_mode="acceptEdits")
        results = {}
        calls = [
            ("first", "enter_plan_mode", {}),
            ("second", "write_file", {"file_path": "draft.txt", "content": "test"}),
        ]
        with redirect_stdout(StringIO()):
            self.assertTrue((await agent._run_tool_call("tool_search", {"query": "enter_plan_mode"})).ok)
            self.assertTrue(await agent._execute_tool_batch(calls, results))
        self.assertEqual(agent.permission_mode, "plan")
        self.assertTrue(results["first"].ok)
        self.assertFalse(results["second"].ok)
        self.assertFalse((self.workspace / "draft.txt").exists())

    async def test_folding_preserves_latest_tool_batch_and_unresolved_error(self):
        body = "Original evidence\n" * 1500
        recent = [f"recent-{index}" for index in range(5)]
        for protocol in ("openai", "anthropic"):
            with self.subTest(protocol=protocol):
                agent = self.make_agent(protocol=protocol, quiet=True)
                agent._append_message({"role": "user", "content": "Collect evidence."})
                for names, ok in [(["retry"], False), (["retry"], True), (["missing"], False), (recent, True)]:
                    suffix = "ok" if ok else "error"
                    calls = [(f"{name}-{suffix}", "read_file", {"file_path": f"{name}.txt"}) for name in names]
                    if agent.use_openai:
                        agent._append_message({"role": "assistant", "content": None, "tool_calls": [
                            {"id": call_id, "type": "function",
                             "function": {"name": name, "arguments": json.dumps(arguments)}}
                            for call_id, name, arguments in calls
                        ]})
                        finish_batch = agent._finish_openai_tool_batch
                    else:
                        agent._append_message({"role": "assistant", "content": [
                            {"type": "tool_use", "id": call_id, "name": name, "input": arguments}
                            for call_id, name, arguments in calls
                        ]})
                        finish_batch = agent._finish_anthropic_tool_batch
                    results = {}
                    with patch.object(agent, "_run_tool_call", return_value=ToolResult(body, ok=ok)):
                        await agent._execute_tool_batch(calls, results)
                    finish_batch(calls, results)

                agent.last_input_token_count = agent.effective_window
                agent._run_compression_pipeline()
                before = agent._tool_batches()
                self.assertNotIn(json.dumps(body), json.dumps(before[0][0]))
                with (
                    patch.object(agent, "_generate_folded_session_memory", side_effect=fallback_folded_memory),
                    patch.object(agent, "_current_task", asyncio.current_task()),
                ):
                    self.assertTrue(await agent._compact_conversation())
                remaining = agent._tool_batches()
                self.assertEqual([ids for _, ids in remaining],
                                 [{"missing-error"}, {f"{name}-ok" for name in recent}])
                for batch, ids in remaining:
                    self.assertEqual(json.dumps(batch).count(json.dumps(body)), len(ids))

    async def test_mixed_compaction_batch_delivers_results_and_links_request_trace(self):
        events = []
        agent = self.make_agent(run_observer=events.append, quiet=True)
        calls = [
            {"id": "fold", "type": "function", "function": {"name": "compact_context", "arguments": "{}"}},
            {"id": "read", "type": "function", "function": {"name": "read_file", "arguments": '{"file_path":"notes.txt"}'}},
        ]
        usage = {"prompt_tokens": 20, "completion_tokens": 4}
        responses = [{**self.openai_response(calls), "usage": usage}, self.openai_response(content="Done.")]
        with (
            patch.object(agent, "_call_openai_stream", side_effect=responses),
            patch.object(agent, "_run_tool_call", return_value=ToolResult("Note contents")) as run_tool,
        ):
            await agent.run_once("Read then compact.")
        run_tool.assert_awaited_once_with("read_file", {"file_path": "notes.txt"})
        self.assertEqual(len(agent._tool_batches()), 1)
        self.assertEqual([message["tool_call_id"] for message in agent._openai_messages if message["role"] == "tool"],
                         ["fold", "read"])
        start, response, *tools = events[:4]
        self.assertEqual((start["event"], response["event"]), ("model_request", "model_response"))
        self.assertEqual(response["tokens"], {"input": 20, "output": 4})
        self.assertEqual(response["stop_reason"], "tool_calls")
        for event in [response, *tools]:
            self.assertEqual(event["request_id"], start["request_id"])
        self.assertEqual([(event["call_id"], event["ok"]) for event in tools], [("fold", False), ("read", True)])

    async def test_terminal_result_completes_the_batch_without_an_extra_request(self):
        calls = [("submit", "close_review"), ("other", "record_note")]
        tools = [{"name": name, "description": name, "input_schema": {"type": "object"}} for _, name in calls]

        async def close_review(arguments):
            return ToolResult("Recorded", terminal=True)

        async def record_note(arguments):
            return ToolResult("Note")

        for protocol in ("openai", "anthropic"):
            with self.subTest(protocol=protocol):
                agent = self.make_agent(protocol=protocol, quiet=True, custom_tools=tools,
                                        tool_handlers={"close_review": close_review, "record_note": record_note})
                if agent.use_openai:
                    target = "_call_openai_stream"
                    response = self.openai_response([{
                        "id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"},
                    } for call_id, name in calls])
                else:
                    target = "_call_anthropic_stream"
                    response = SimpleNamespace(
                        usage=SimpleNamespace(input_tokens=10, output_tokens=4), stop_reason="tool_use",
                        content=[SimpleNamespace(type="tool_use", id=call_id, name=name, input={})
                                 for call_id, name in calls],
                    )
                with patch.object(agent, target, side_effect=[response]) as stream:
                    await agent.run_once("Complete the review.")
                stream.assert_awaited_once()
                self.assertEqual(agent._turn_status, "completed")
                self.assertEqual([ids for _, ids in agent._tool_batches()], [{"submit", "other"}])

    async def test_connection_read_error_retries_only_before_user_visible_output(self):
        events = []
        request = AsyncMock(side_effect=[httpx2.ReadError("Disconnected"), "Recovered"])
        with patch("agents.agent.asyncio.sleep", new_callable=AsyncMock):
            self.assertEqual(await _with_retry(request, observer=events.append, show_retry=False), "Recovered")
        self.assertEqual(request.await_count, 2)
        self.assertEqual(events[0]["error"], "ReadError")

        request = AsyncMock(side_effect=httpx2.ReadError("Disconnected"))
        with self.assertRaises(httpx2.ReadError):
            await _with_retry(request, can_retry=lambda: False, show_retry=False)
        request.assert_awaited_once()

    async def test_interrupted_anthropic_batch_keeps_completed_results_paired(self):
        agent = self.make_agent(protocol="anthropic")
        second_tool_started = asyncio.Event()

        async def run_tool(name, arguments):
            if arguments["file_path"] == "first.txt":
                return ToolResult("completed")
            second_tool_started.set()
            await asyncio.Event().wait()

        response = SimpleNamespace(
            usage=SimpleNamespace(input_tokens=5, output_tokens=2),
            stop_reason="tool_use",
            content=[
                SimpleNamespace(type="tool_use", id=name, name="read_file", input={"file_path": name + ".txt"})
                for name in ("first", "second")
            ],
        )
        with (
            redirect_stdout(StringIO()),
            patch.object(agent, "_call_anthropic_stream", return_value=response),
            patch.object(agent, "_run_tool_call", side_effect=run_tool),
        ):
            turn = asyncio.create_task(agent.chat("Read two files."))
            await asyncio.wait_for(second_tool_started.wait(), 2)
            agent.abort()
            await asyncio.wait_for(turn, 2)
        results = agent._anthropic_messages[-1]["content"]
        self.assertEqual([(item["tool_use_id"], item["is_error"]) for item in results], [("first", False), ("second", True)])
        self.assertEqual(agent._normalize_anthropic_messages(agent._anthropic_messages), agent._anthropic_messages)

    async def test_restored_same_project_can_read_a_file_using_its_old_absolute_path(self):
        agent = self.make_agent()
        project_id = memory.get_project_id(self.workspace, create=True)
        (self.workspace / "notes.md").write_text("Still in the moved project.", encoding="utf-8")
        old_workspace = self.workspace.parent / "former-project-path"
        with redirect_stdout(StringIO()):
            agent.restore_session({"metadata": {"projectId": project_id, "cwd": str(old_workspace)}})
            result = await agent._run_tool_call("read_file", {"file_path": str(old_workspace / "notes.md")})
        self.assertTrue(result.ok)
        self.assertIn("Still in the moved project.", result.text)

    async def test_deepseek_stream_roundtrips_reasoning_only_when_enabled(self):
        for thinking in (False, True):
            request = {}

            def respond(http_request):
                request.update(json.loads(http_request.content))
                chunks = []
                for delta, reason in (
                    ({"role": "assistant", "reasoning_content": "thought"}, None),
                    ({"content": "answer"}, "stop"),
                ):
                    chunk = {
                        "id": "test-stream", "object": "chat.completion.chunk", "created": 0, "model": "test-model",
                        "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
                    }
                    chunks.append("data: " + json.dumps(chunk))
                stream = "\n\n".join([*chunks, "data: [DONE]", ""])
                return httpx2.Response(200, headers={"Content-Type": "text/event-stream"}, text=stream)

            base_url = "https://api.deepseek.com"
            http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(respond))
            client = AsyncOpenAI(api_key="offline", base_url=base_url, http_client=http_client)
            with patch("agents.agent.openai.AsyncOpenAI", return_value=client):
                agent = self.make_agent(api_base=base_url, thinking=thinking)
            agent._openai_messages.extend([
                {"role": "user", "content": "Previous question"},
                {"role": "assistant", "content": "Previous answer", "reasoning_content": "previous reasoning"},
                {"role": "user", "content": "New question"},
            ])

            console = StringIO()
            with redirect_stdout(console):
                response = await agent._call_openai_stream()
            expected_type = "enabled" if thinking else "disabled"
            self.assertEqual(request["thinking"], {"type": expected_type})
            self.assertEqual("reasoning_content" in request["messages"][2], thinking)
            self.assertEqual("reasoning_content" in response["choices"][0]["message"], thinking)
            self.assertEqual("[thinking]" in console.getvalue(), thinking)

    async def test_chinese_memory_is_in_first_request(self):
        home = self.workspace / "home"
        home.mkdir()
        agent = self.make_agent(enable_memory_prefetch=True)
        request_messages = []

        async def stream():
            request_messages.extend(agent._openai_messages)
            return self.openai_response(content="Okay.")

        with patch.object(Path, "home", return_value=home):
            mem_dir = memory.get_memory_dir(self.workspace)
            (mem_dir / "review.md").write_text(
                format_frontmatter({"name": "review", "description": "代码审查", "type": "feedback"}, "先查边界条件"),
                encoding="utf-8",
            )
            side_query = AsyncMock(return_value='{"selected_memories":["review.md"]}')
            with (
                redirect_stdout(StringIO()),
                patch.object(agent, "_build_side_query", return_value=side_query),
                patch.object(agent, "_call_openai_stream", side_effect=stream),
            ):
                await agent.chat("还记得我上次的代码审查偏好吗")
        side_query.assert_awaited_once()
        self.assertIn("先查边界条件", request_messages[-1]["content"])

    async def test_console_input_does_not_hold_the_event_loop(self):
        reading = threading.Event()
        unblock = threading.Event()

        def console_input():
            reading.set()
            unblock.wait(timeout=3)
            return "hello"

        with patch("builtins.input", side_effect=console_input):
            reader = _ConsoleInput()
            try:
                received = asyncio.create_task(reader.read())
                self.assertTrue(await asyncio.to_thread(reading.wait, 2))
                self.assertFalse(received.done())
                unblock.set()
                self.assertEqual(await asyncio.wait_for(received, 2), "hello")
            finally:
                unblock.set()
                reader.close()
