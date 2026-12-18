from __future__ import annotations

import json
import unittest
from unittest.mock import AsyncMock, patch

import anthropic
import httpx2
import openai

from agents.model_adapter import AnthropicAdapter, OpenAIAdapter, with_retry
from agents.model_response import InvalidToolStream, ModelProtocolError
from agents.tools import file_registry


def openai_chunk(delta=None, stop=None, *, usage=None):
    return {
        "id": "s1", "object": "chat.completion.chunk", "created": 1, "model": "mock",
        "choices": [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": stop}],
        **({"usage": usage} if usage else {}),
    }


def stream_response(events, *, anthropic_events=False, done=True):
    rows = [
        (f"event: {event['type']}\n" if anthropic_events else "") + "data: " + json.dumps(event)
        for event in events
    ]
    if not anthropic_events and done:
        rows.append("data: [DONE]")
    return httpx2.Response(200, headers={"Content-Type": "text/event-stream"}, text="\n\n".join([*rows, "", ""]))


def anthropic_events(blocks, stop="tool_use", *, done=True):
    events = [{"type": "message_start", "message": {
        "id": "m1", "type": "message", "role": "assistant", "content": [], "model": "mock",
        "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 18, "output_tokens": 0, "cache_read_input_tokens": 5, "cache_creation_input_tokens": 2},
    }}]
    for index, (block, deltas) in enumerate(blocks):
        events.append({"type": "content_block_start", "index": index, "content_block": block})
        events.extend({"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas)
        events.append({"type": "content_block_stop", "index": index})
    events.append({"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                   "usage": {"output_tokens": 3}})
    if done:
        events.append({"type": "message_stop"})
    return events


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    def adapter(self, protocol, respond, *, thinking=False):
        transport = httpx2.MockTransport(respond)
        client = httpx2.AsyncClient(transport=transport)
        if protocol == "openai":
            base = "https://api.deepseek.com"
            adapter = OpenAIAdapter("mock", "offline", base, thinking=thinking, client=openai.AsyncOpenAI(
                api_key="offline", base_url=base, http_client=client, max_retries=0))
        else:
            adapter = AnthropicAdapter("mock", "offline", client=anthropic.AsyncAnthropic(
                api_key="offline", http_client=client, max_retries=0))
        self.addAsyncCleanup(adapter.close)
        return adapter

    async def generate(self, adapter, messages=None, *, on_text=lambda _: None, on_retry=lambda _: None):
        return await adapter.generate("Review this", messages or [{"role": "user", "content": "Read the files"}],
                                      file_registry().schemas(), on_text=on_text, on_retry=on_retry)

    async def test_openai_reassembles_interleaved_calls_and_usage_only_chunk(self):
        def fragment(index, text, *, identifier=None, name=None):
            return {"index": index, "id": identifier, "type": "function",
                    "function": {"name": name, "arguments": text}}

        chunks = [
            openai_chunk({"content": "I will ", "reasoning_content": "reason"}),
            openai_chunk({"tool_calls": [fragment(0, '{"file', identifier="a", name="read_"),
                                        fragment(1, '{"patt', identifier="b", name="list_files")]}),
            openai_chunk({"tool_calls": [fragment(1, 'ern":"*.py"}'), fragment(0, '_path":', name="file")]}),
            openai_chunk({"content": "check.", "tool_calls": [fragment(0, '"example.py"}')]}, "tool_calls"),
            openai_chunk(usage={"prompt_tokens": 25, "completion_tokens": 8, "total_tokens": 33,
                                "prompt_tokens_details": {"cached_tokens": 10}}),
        ]
        seen = []
        adapter = self.adapter("openai", lambda _: stream_response(chunks), thinking=True)
        result = await self.generate(adapter, on_text=seen.append)
        self.assertEqual(seen, ["I will ", "check."])
        self.assertEqual(result.text, "I will check.")
        self.assertEqual([(call.id, call.name, call.arguments) for call in result.tool_calls], [
            ("a", "read_file", {"file_path": "example.py"}), ("b", "list_files", {"pattern": "*.py"}),
        ])
        self.assertEqual((result.usage.total_input_tokens, result.usage.output_tokens, result.usage.cached_input_tokens), (25, 8, 10))
        self.assertEqual(result.native_message["reasoning_content"], "reason")
        history = [result.native_message]
        adapter.append_results(history, [(result.tool_calls[0], "source", True), (result.tool_calls[1], "denied", False)])
        self.assertEqual([message["tool_call_id"] for message in history[1:]], ["a", "b"])

    async def test_openai_native_reasoning_is_only_sent_back_when_supported_and_enabled(self):
        for thinking in (False, True):
            with self.subTest(thinking=thinking):
                requests = []

                def respond(request):
                    requests.append(json.loads(request.content))
                    return stream_response([openai_chunk({"content": "answer"}, "stop")])

                adapter = self.adapter("openai", respond, thinking=thinking)
                result = await self.generate(adapter, [
                    {"role": "user", "content": "Previous question"},
                    {"role": "assistant", "content": "Previous answer", "reasoning_content": "previous reasoning"},
                    {"role": "user", "content": "New question"},
                ])
                self.assertEqual(result.text, "answer")
                self.assertEqual(result.stop_reason, "stop")
                self.assertEqual(requests[0]["thinking"]["type"], "enabled" if thinking else "disabled")
                self.assertEqual("reasoning_content" in requests[0]["messages"][2], thinking)

    async def test_openai_invalid_json_and_truncated_tool_call(self):
        call = {"index": 0, "id": "cut", "type": "function",
                "function": {"name": "read_file", "arguments": '{"file_path":'}}
        for stop in ("tool_calls", "length", None):
            with self.subTest(stop=stop):
                adapter = self.adapter("openai", lambda _: stream_response(
                    [openai_chunk({"tool_calls": [call]}, stop)], done=bool(stop)))
                if stop is None:
                    with self.assertRaises(ModelProtocolError):
                        await self.generate(adapter)
                else:
                    result = await self.generate(adapter)
                    if stop == "length":
                        self.assertTrue(result.ended_early)
                        self.assertEqual(result.tool_calls, ())
                    else:
                        self.assertIsNotNone(result.tool_calls[0].parse_error)

    async def test_anthropic_text_thinking_and_two_native_tool_blocks(self):
        requests = []
        blocks = [
            ({"type": "thinking", "thinking": "", "signature": ""}, [
                {"type": "thinking_delta", "thinking": "observation"}, {"type": "signature_delta", "signature": "sig"},
            ]),
            ({"type": "text", "text": ""}, [{"type": "text_delta", "text": t} for t in ("Look ", "here")]),
            ({"type": "tool_use", "id": "first", "name": "read_file", "input": {}}, [
                {"type": "input_json_delta", "partial_json": part} for part in ('{"file_', 'path":"notes.py"}')
            ]),
            ({"type": "tool_use", "id": "second", "name": "list_files", "input": {}}, [
                {"type": "input_json_delta", "partial_json": '{"pattern":"*.py"}'},
            ]),
        ]
        def respond(request):
            requests.append(json.loads(request.content))
            return stream_response(anthropic_events(blocks), anthropic_events=True)

        adapter = self.adapter("anthropic", respond)
        seen = []
        result = await self.generate(adapter, on_text=seen.append)
        self.assertEqual(seen, ["Look ", "here"])
        self.assertEqual(result.native_message["content"][0]["thinking"], "observation")
        self.assertEqual(result.native_message["content"][0]["signature"], "sig")
        self.assertEqual([call.arguments for call in result.tool_calls], [{"file_path": "notes.py"}, {"pattern": "*.py"}])
        self.assertEqual(result.usage.total_input_tokens, 25)
        self.assertEqual(result.usage.output_tokens, 3)
        history = [{"role": "user", "content": "Read the files"}, result.native_message]
        adapter.append_results(history, [(result.tool_calls[0], "file", True), (result.tool_calls[1], "denied", False)])
        self.assertEqual([(row["tool_use_id"], row["is_error"]) for row in history[-1]["content"]],
                         [("first", False), ("second", True)])
        history.append({"role": "user", "content": "Submit your findings"})
        await self.generate(adapter, history)
        messages = requests[-1]["messages"]
        self.assertEqual([message["role"] for message in messages], ["user", "assistant", "user"])
        self.assertEqual(messages[-1]["content"], [
            *history[-2]["content"], {"type": "text", "text": "Submit your findings"},
        ])

    async def test_anthropic_plain_end_turn_and_missing_message_stop(self):
        blocks = [({"type": "text", "text": ""}, [{"type": "text_delta", "text": "answer"}])]
        for done in (False, True):
            with self.subTest(done=done):
                adapter = self.adapter("anthropic", lambda _: stream_response(
                    anthropic_events(blocks, "end_turn", done=done), anthropic_events=True))
                if not done:
                    with self.assertRaises(ModelProtocolError):
                        await self.generate(adapter)
                else:
                    result = await self.generate(adapter)
                    self.assertEqual((result.text, result.stop_reason, result.tool_calls), ("answer", "end_turn", ()))

    async def test_anthropic_partial_json_is_never_dispatched_as_valid_arguments(self):
        blocks = [({"type": "tool_use", "id": "partial", "name": "read_file", "input": {}}, [
            {"type": "input_json_delta", "partial_json": '{"file_path":"notes.txt",'},
        ])]
        adapter = self.adapter("anthropic", lambda _: stream_response(anthropic_events(blocks), anthropic_events=True))
        result = await self.generate(adapter)
        self.assertIsNotNone(result.tool_calls[0].parse_error)
        self.assertIsNone(result.tool_calls[0].arguments)
        self.assertEqual(result.native_message["content"][0]["input"], {})

    async def test_bad_anthropic_stream_is_recoverable_with_a_structured_submission(self):
        requests = []
        malformed = [({"type": "tool_use", "id": "bad", "name": "read_file", "input": {}}, [
            {"type": "input_json_delta", "partial_json": '{"file_path":!}'},
        ])]
        valid = anthropic_events([])[0]["message"]
        valid.update(stop_reason="tool_use", content=[
            {"type": "tool_use", "id": "good", "name": "submit_review",
             "input": {"summary": "checked", "findings": []}},
        ])

        def respond(request):
            payload = json.loads(request.content)
            requests.append(payload)
            if payload.get("stream"):
                return stream_response(anthropic_events(malformed), anthropic_events=True)
            return httpx2.Response(200, json=valid)

        url = "https://api.deepseek.com/anthropic"
        http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(respond))
        client = anthropic.AsyncAnthropic(api_key="offline", base_url=url, http_client=http_client, max_retries=0)
        adapter = AnthropicAdapter("mock", "offline", url, client=client)
        self.addAsyncCleanup(adapter.close)

        with self.assertRaises(InvalidToolStream):
            await self.generate(adapter)
        tools = [{"name": "submit_review", "input_schema": {"type": "object"}}]
        result = await adapter.generate("Submit", [{"role": "user", "content": "Review source"}], tools,
                                        on_text=lambda _: None, on_retry=lambda _: None, required_tool="submit_review")
        self.assertEqual(len(requests), 2)
        self.assertNotIn("stream", requests[1])
        self.assertEqual(requests[1]["tool_choice"], {"type": "tool", "name": "submit_review"})
        self.assertEqual(result.tool_calls[0].arguments, {"summary": "checked", "findings": []})
        self.assertEqual(result.usage.total_input_tokens, 25)

        thinking_adapter = AnthropicAdapter("mock", "offline", url, thinking=True, client=client)
        result = await thinking_adapter.generate("Submit", [{"role": "user", "content": "Review source"}], tools,
                                                 on_text=lambda _: None, on_retry=lambda _: None,
                                                 required_tool="submit_review")
        self.assertNotIn("stream", requests[2])
        self.assertNotIn("tool_choice", requests[2])
        self.assertEqual(requests[2]["max_tokens"], 16384)
        self.assertEqual(result.tool_calls[0].arguments, {"summary": "checked", "findings": []})

    async def test_retry_limit_backoff_and_no_replay_after_visible_text(self):
        request = AsyncMock(side_effect=[httpx2.ReadError("interrupted")] * 4)
        events = []
        with (patch("agents.model_adapter.asyncio.sleep", new_callable=AsyncMock) as sleep,
              patch("agents.model_adapter.random.random", return_value=0)):
            with self.assertRaises(httpx2.ReadError):
                await with_retry(request, on_retry=events.append)
        self.assertEqual(request.await_count, 4)
        self.assertEqual([call.args[0] for call in sleep.await_args_list], [1, 2, 4])
        self.assertEqual([event["error"] for event in events], ["ReadError"] * 3)

        class BrokenStream(httpx2.AsyncByteStream):
            async def __aiter__(self):
                yield ("data: " + json.dumps(openai_chunk({"content": "partial"})) + "\n\n").encode()
                raise httpx2.ReadError("interrupted")

        attempts = []

        def respond(request):
            attempts.append(request)
            return httpx2.Response(200, headers={"Content-Type": "text/event-stream"}, stream=BrokenStream())

        adapter = self.adapter("openai", respond)
        visible = []
        with self.assertRaises(Exception) as caught:
            await self.generate(adapter, on_text=visible.append)
        self.assertIn(type(caught.exception).__name__, {"ReadError", "APIConnectionError"})
        self.assertEqual((visible, len(attempts)), (["partial"], 1))
