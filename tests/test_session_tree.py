from __future__ import annotations

import asyncio
import json
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from rich.console import Console

from agents import session
from agents.agent import Agent
from agents.main import _run_repl_session, _run_session_command, parse_args
from agents.session_memory import fallback_folded_memory
from agents.session_tree import SessionStore, SessionTreeError
from agents.tools import ToolResult


class SessionStoreTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.store = SessionStore(self.root / "sessions.sqlite3")
        self.sid = "a" * 32

    def snapshot(self, text="first"):
        return {"metadata": {"cwd": str(self.root), "protocol": "openai"},
                "openaiMessages": [{"role": "user", "content": text}]}

    def complete(self, parent=None, text="first"):
        data = self.snapshot(text)
        turn = self.store.begin_turn(self.sid, parent, data, text)
        self.store.append_message(self.sid, turn, data["openaiMessages"][0])
        self.store.finish_turn(self.sid, turn, data, "completed")
        return turn

    def test_fork_copies_only_ancestor_path_and_survives_reopen(self):
        first = self.complete()
        second = self.complete(first, "original future")
        child = "b" * 32
        data = self.store.fork(self.sid, first, child, self.snapshot()["metadata"])
        copied = data["tree"]["turnId"]
        self.assertNotEqual(copied, first)
        self.assertEqual(len(self.store.list_turns(child)), 1)
        third = self.store.begin_turn(child, copied, self.snapshot("new future"), "new future")
        self.store.finish_turn(child, third, self.snapshot("new future"), "completed")
        reopened = SessionStore(self.store.path)
        self.assertEqual(reopened.load(self.sid)["tree"]["turnId"], second)
        self.assertEqual(reopened.load(child)["openaiMessages"][0]["content"], "new future")
        with reopened._connection(write=True) as db:
            db.execute("DELETE FROM sessions WHERE id = ?", (self.sid,))
        self.assertEqual(len(reopened.history(child, third)), 2)

    def test_failed_fork_rolls_back_all_copied_nodes(self):
        first = self.complete()
        second = self.complete(first)
        with patch("agents.session_tree.uuid.uuid4", return_value=SimpleNamespace(hex="c" * 32)):
            with self.assertRaises(sqlite3.IntegrityError):
                self.store.fork(self.sid, second, "b" * 32, self.snapshot()["metadata"])
        self.assertEqual([row["id"] for row in self.store.list_sessions()], [self.sid])
        self.assertEqual(self.store.list_turns("b" * 32), [])

    def test_concurrent_writer_and_completed_mutation_are_rejected(self):
        data = self.snapshot()
        turn = self.store.begin_turn(self.sid, None, data, "question")
        with self.assertRaises(SessionTreeError):
            SessionStore(self.store.path).begin_turn(self.sid, None, data, "competing")
        self.store.finish_turn(self.sid, turn, data, "completed")
        self.store.finish_turn(self.sid, turn, data, "completed")  # Idempotent retry.
        with self.assertRaises(SessionTreeError):
            self.store.finish_turn(self.sid, turn, self.snapshot("changed"), "completed")
        with self.assertRaises(SessionTreeError):
            self.store.begin_turn(self.sid, None, data, "stale head")

    def test_wal_foreign_keys_and_cycle_detection(self):
        first = self.complete()
        second = self.complete(first)
        with self.store._connection(write=True) as db:
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "wal")
            self.assertEqual(db.execute("PRAGMA foreign_keys").fetchone()[0], 1)
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE turns SET parent_id = ? WHERE id = ?", ("f" * 32, first))
            db.execute("UPDATE turns SET parent_id = ? WHERE id = ?", (second, first))
        with self.assertRaisesRegex(SessionTreeError, "Cycle"):
            self.store.load(self.sid, second)

    def test_interrupted_turn_is_visible_but_resume_uses_completed_parent(self):
        first = self.complete()
        turn = self.store.begin_turn(self.sid, first, self.snapshot(), "interrupted")
        self.store.append_message(self.sid, turn, {"role": "user", "content": "unfinished"})
        self.store.finish_turn(self.sid, turn, self.snapshot(), "interrupted")
        self.assertEqual(self.store.load(self.sid)["tree"]["turnId"], first)
        self.assertEqual(self.store.history(self.sid, turn)[-1]["status"], "interrupted")
        with self.assertRaises(SessionTreeError):
            self.store.load(self.sid, turn)

    def test_legacy_import_is_lazy_and_idempotent(self):
        with patch.object(session, "SESSION_DIR", self.root / "legacy"):
            data = self.snapshot()
            session.SESSION_DIR.mkdir()
            (session.SESSION_DIR / "12345678.json").write_text(json.dumps(data), encoding="utf-8")
            self.assertFalse(session.get_session_store().path.exists())
            loaded = session.load_session("12345678")
            again = session.load_session("12345678")
            self.assertEqual(loaded, again)
            self.assertEqual(len(session.get_session_store().list_turns("12345678")), 1)
            self.assertEqual(session.get_session_store().list_turns("12345678")[0]["kind"], "import")
            self.assertEqual(json.loads((session.SESSION_DIR / "12345678.json").read_text(encoding="utf-8")), data)

    def test_existing_save_load_api_appends_immutable_snapshots(self):
        with patch.object(session, "SESSION_DIR", self.root / "compat"):
            session.save_session(self.sid, self.snapshot("before"))
            first = session.load_session(self.sid)
            session.save_session(self.sid, self.snapshot("after"))
            self.assertEqual(session.load_session(self.sid)["openaiMessages"][0]["content"], "after")
            original = session.get_session_store().load(self.sid, first["tree"]["turnId"])
            self.assertEqual(original["openaiMessages"][0]["content"], "before")


class AgentSessionTreeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.workspace = self.root / "project"
        self.workspace.mkdir()
        patched = patch.object(session, "SESSION_DIR", self.root / "sessions")
        patched.start()
        self.addCleanup(patched.stop)
        self.store = session.get_session_store()

    def agent(self, protocol="openai", **kwargs):
        agent = Agent(
            model="offline", api_key="offline", api_protocol=protocol,
            workspace=self.workspace, custom_system_prompt="Test system",
            enable_mcp=False, enable_skill_context=False, enable_memory_prefetch=False,
            enable_online_evolution=False, **kwargs,
        )
        self.addAsyncCleanup(agent.aclose)
        return agent

    @staticmethod
    def response(content="answer", calls=None):
        return {"choices": [{"message": {"role": "assistant", "content": content, "tool_calls": calls},
                             "finish_reason": "tool_calls" if calls else "stop"}]}

    async def say(self, agent, text, response=None):
        with redirect_stdout(StringIO()), patch.object(agent, "_call_openai_stream", return_value=response or self.response()):
            await agent.chat(text)
        return agent.current_turn_id

    async def test_restore_then_chat_forks_and_drops_future_context_and_file_cache(self):
        agent = self.agent()
        sid = agent.session_id
        first = await self.say(agent, "common question")
        await self.say(agent, "future A")
        agent._read_file_state[self.workspace / "file.txt"] = b"stale"
        with redirect_stdout(StringIO()):
            agent.restore_turn(first[:8])
        self.assertEqual(agent._read_file_state, {})
        await self.say(agent, "future B")
        self.assertNotEqual(agent.session_id, sid)
        serialized = json.dumps(agent._openai_messages)
        self.assertIn("common question", serialized)
        self.assertIn("future B", serialized)
        self.assertNotIn("future A", serialized)
        self.assertEqual(len(self.store.list_turns(sid)), 2)
        self.assertEqual(len(self.store.list_turns(agent.session_id)), 2)
        data = self.store.load(agent.session_id)
        self.assertEqual(data["metadata"]["resumedFrom"], sid)
        self.assertEqual(data["metadata"]["forkedFromTurn"], first)
        restarted = self.agent()
        with redirect_stdout(StringIO()):
            restarted.restore_session(session.load_session(agent.session_id))
        self.assertIn("future B", json.dumps(restarted._openai_messages))
        self.assertEqual(len(self.store.list_turns(restarted.session_id)), 2)

    async def test_compaction_leaves_earlier_checkpoint_and_tool_messages_intact(self):
        agent = self.agent()
        (self.workspace / "notes.txt").write_text("original evidence", encoding="utf-8")
        calls = [{"id": "read", "type": "function", "function": {"name": "read_file", "arguments": '{"file_path":"notes.txt"}'}}]
        with redirect_stdout(StringIO()), patch.object(agent, "_call_openai_stream", side_effect=[self.response(calls=calls), self.response()]):
            await agent.chat("read notes")
        first = agent.current_turn_id
        before = self.store.load(agent.session_id, first)
        with redirect_stdout(StringIO()), patch.object(agent, "_generate_folded_session_memory", side_effect=fallback_folded_memory):
            await agent.compact()
        self.assertNotEqual(agent.current_turn_id, first)
        self.assertEqual(self.store.load(agent.session_id, first)["openaiMessages"], before["openaiMessages"])
        raw = self.store.history(agent.session_id, first)[0]["messages"]
        self.assertEqual(raw[-2]["role"], "tool")
        self.assertIn("original evidence", raw[-2]["content"])
        self.assertEqual(len(agent._openai_messages), 2)

    async def test_tool_triggered_fold_preserves_raw_pairing_within_same_turn(self):
        agent = self.agent()
        await self.say(agent, "earlier")
        calls = [{"id": "fold", "type": "function", "function": {"name": "compact_context", "arguments": "{}"}}]
        with redirect_stdout(StringIO()), patch.object(agent, "_call_openai_stream", side_effect=[self.response(calls=calls), self.response()]), patch.object(agent, "_generate_folded_session_memory", side_effect=fallback_folded_memory):
            await agent.chat("fold now")
        raw = self.store.history(agent.session_id, agent.current_turn_id)[-1]["messages"]
        self.assertEqual(raw[1]["tool_calls"][0]["id"], "fold")
        self.assertEqual(raw[2]["tool_call_id"], "fold")
        self.assertFalse(any(message["role"] == "tool" for message in agent._openai_messages))

    async def test_large_result_is_readable_from_forked_session_archive(self):
        agent = self.agent()
        await self.say(agent, "start")
        text = "long evidence\n" * 4000
        agent._persist_large_result("test", text)
        path = next((self.store.artifacts_dir / agent.session_id).glob("*.txt"))
        # A following checkpoint captures the archive ownership needed by future branches.
        await self.say(agent, "remember archive")
        with redirect_stdout(StringIO()):
            agent.fork_turn(agent.current_turn_id)
            result = await agent._run_tool_call("read_file", {"file_path": str(path), "start_line": 1, "end_line": 1})
        self.assertTrue(result.ok)
        self.assertIn("long evidence", result.text)

    async def test_anthropic_interruption_is_recorded_and_cannot_be_forked(self):
        agent = self.agent("anthropic")
        started = asyncio.Event()

        async def run_tool(name, arguments):
            started.set()
            await asyncio.Event().wait()

        response = SimpleNamespace(usage=SimpleNamespace(input_tokens=1, output_tokens=1), stop_reason="tool_use",
                                   content=[SimpleNamespace(type="tool_use", id="call", name="read_file", input={"file_path": "x"})])
        with redirect_stdout(StringIO()), patch.object(agent, "_call_anthropic_stream", return_value=response), patch.object(agent, "_run_tool_call", side_effect=run_tool):
            task = asyncio.create_task(agent.chat("read"))
            await asyncio.wait_for(started.wait(), 2)
            agent.abort()
            await asyncio.wait_for(task, 2)
        history = self.store.history(agent.session_id, agent.current_turn_id)
        self.assertEqual(history[-1]["status"], "interrupted")
        self.assertEqual(history[-1]["messages"][-1]["content"][0]["tool_use_id"], "call")
        with self.assertRaises(SessionTreeError):
            agent.fork_turn(agent.current_turn_id)

    async def test_clear_preserves_old_tree_and_no_persistence_means_no_database(self):
        agent = self.agent(persist_sessions=False)
        await self.say(agent, "temporary")
        self.assertFalse(self.store.path.exists())
        persistent = self.agent()
        first = await self.say(persistent, "saved")
        sid = persistent.session_id
        with redirect_stdout(StringIO()):
            persistent.clear_history()
        await self.say(persistent, "new")
        self.assertNotEqual(persistent.session_id, sid)
        self.assertIsNone(self.store.list_turns(persistent.session_id)[0]["parent_id"])
        self.assertEqual(self.store.load(sid)["tree"]["turnId"], first)

    async def test_commands_display_branches_and_resume_parser_accepts_id(self):
        agent = self.agent()
        first = await self.say(agent, "first")
        sid = agent.session_id
        output = StringIO()
        with patch("agents.ui.console", Console(file=output, width=160)), redirect_stdout(output):
            self.assertTrue(await _run_session_command(agent, "/fork " + first[:8]))
            await _run_session_command(agent, "/sessions")
            await _run_session_command(agent, "/tree " + sid)
            await _run_session_command(agent, "/history")
            await _run_session_command(agent, "/restore " + first[:8] + " " + sid)
            self.assertFalse(await _run_session_command(agent, "ordinary chat"))
        self.assertIn("Branch", output.getvalue())
        self.assertIn(agent.session_id, output.getvalue())
        self.assertTrue(agent._fork_on_next_turn)
        with patch("sys.argv", ["bear", "--resume", sid]):
            self.assertEqual(parse_args().resume, sid)
        with patch("sys.argv", ["bear", "--resume"]):
            self.assertEqual(parse_args().resume, "latest")

    async def test_resume_rejects_another_project_and_protocol(self):
        agent = self.agent()
        await self.say(agent, "saved")
        data = self.store.load(agent.session_id)
        another = self.agent("anthropic")
        with self.assertRaisesRegex(SessionTreeError, "protocol"):
            another.restore_session(data)
        data["metadata"]["cwd"] = str(self.root / "other")
        with self.assertRaisesRegex(SessionTreeError, "workspace"):
            agent.restore_session(data)

    async def test_history_can_inspect_abandoned_session_without_switching_context(self):
        source = self.agent()
        turn = self.store.begin_turn(source.session_id, None, source._session_data(), "unfinished request")
        self.store.append_message(source.session_id, turn, {"role": "user", "content": "partial evidence"})
        restarted = self.agent()
        await self.say(restarted, "current conversation")
        sid, selected = restarted.session_id, restarted.current_turn_id
        before = json.dumps(restarted._openai_messages)
        output = StringIO()
        with patch("agents.ui.console", Console(file=output, width=160)):
            await _run_session_command(restarted, f"/history {turn[:8]} {source.session_id[:8]}")
        self.assertIn("partial evidence", output.getvalue())
        self.assertIn("running", output.getvalue())
        self.assertEqual((restarted.session_id, restarted.current_turn_id), (sid, selected))
        self.assertEqual(json.dumps(restarted._openai_messages), before)

    async def test_normal_repl_routes_restore_and_saves_new_branch(self):
        agent = self.agent()
        original = agent.session_id
        commands = iter(["question one", "question two", "/tree", "restore", "different future", "/sessions", "exit"])

        async def read(*args):
            value = next(commands)
            if value == "restore":
                return "/restore " + self.store.list_turns(original)[0]["id"]
            return value

        reader = SimpleNamespace(read=read)
        with redirect_stdout(StringIO()), patch.object(agent, "_call_openai_stream", return_value=self.response()):
            await _run_repl_session(agent, reader)
        self.assertNotEqual(agent.session_id, original)
        self.assertEqual(len(self.store.list_turns(original)), 2)
        self.assertEqual(len(self.store.list_turns(agent.session_id)), 2)
        self.assertNotIn("question two", json.dumps(agent._openai_messages))

    async def test_save_failure_can_be_retried_without_repeating_the_model_call(self):
        agent = self.agent()
        with patch("agents.agent.save_session", side_effect=sqlite3.OperationalError("disk unavailable")):
            with self.assertRaises(sqlite3.OperationalError):
                await self.say(agent, "first answer")
        self.assertIsNotNone(agent._active_turn_id)
        with redirect_stdout(StringIO()), patch.object(agent, "_call_openai_stream", return_value=self.response()) as model:
            await agent.chat("next question")
        model.assert_awaited_once()
        turns = self.store.list_turns(agent.session_id)
        self.assertEqual(len(turns), 2)
        self.assertEqual([row["status"] for row in turns], ["completed", "completed"])

    async def test_anthropic_success_restores_native_tool_context(self):
        agent = self.agent("anthropic")
        responses = [
            SimpleNamespace(usage=SimpleNamespace(input_tokens=2, output_tokens=1), stop_reason="tool_use",
                            content=[SimpleNamespace(type="tool_use", id="call", name="read_file", input={"file_path": "x"})]),
            SimpleNamespace(usage=SimpleNamespace(input_tokens=3, output_tokens=1), stop_reason="end_turn",
                            content=[SimpleNamespace(type="text", text="done")]),
        ]
        with redirect_stdout(StringIO()), patch.object(agent, "_call_anthropic_stream", side_effect=responses), patch.object(agent, "_run_tool_call", return_value=ToolResult("file contents")):
            await agent.chat("read")
        before = json.loads(json.dumps(agent._anthropic_messages))
        with redirect_stdout(StringIO()):
            agent.fork_turn(agent.current_turn_id)
        self.assertEqual(agent._anthropic_messages, before)
        self.assertEqual(agent._anthropic_messages[2]["content"][0]["tool_use_id"], "call")

    async def test_latest_resume_skips_session_with_no_completed_turn(self):
        good = self.agent()
        await self.say(good, "complete")
        failed = self.agent()
        with redirect_stdout(StringIO()), patch.object(failed, "_call_openai_stream", side_effect=RuntimeError("request failed")):
            with self.assertRaises(RuntimeError):
                await failed.chat("fail")
        self.assertEqual(session.get_latest_session_id(self.workspace, protocol="openai"), good.session_id)


if __name__ == "__main__":
    unittest.main()
