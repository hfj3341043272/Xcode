from __future__ import annotations

from copy import deepcopy
import json

from agents.model_adapter import AnthropicAdapter, OpenAIAdapter
from agents.model_response import ModelResponse, TokenUsage


class ScriptedAdapter:
    def __init__(self, protocol, responses, *, side=None):
        self.protocol = protocol
        self.model = "scripted"
        self.responses = iter(responses)
        self.side = side
        self.requests = []
        self.side_requests = []
        self.closed = False
        adapter_type = OpenAIAdapter if protocol == "openai" else AnthropicAdapter
        self.append_results = adapter_type(self.model, "offline", client=object()).append_results

    async def generate(self, system, messages, tools, *, on_text, on_retry, required_tool=None):
        if required_tool:
            assert [tool["name"] for tool in tools] == [required_tool]
        self.requests.append((system, deepcopy(messages), [tool["name"] for tool in tools]))
        reply = next(self.responses)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, ModelResponse):
            if reply.text:
                on_text(reply.text)
            return reply
        if isinstance(reply, str):
            text, calls = reply, ()
            on_text(text)
        else:
            text, calls = "", tuple(reply)
        if self.protocol == "openai":
            native = {"role": "assistant", "content": text or None}
            if calls:
                native["tool_calls"] = [
                    {"id": call.id, "type": "function", "function": {
                        "name": call.name, "arguments": json.dumps(call.arguments),
                    }}
                    for call in calls
                ]
            stop = "tool_calls" if calls else "stop"
        else:
            content = [{"type": "text", "text": text}] if text else []
            content.extend({"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}
                           for call in calls)
            native = {"role": "assistant", "content": content}
            stop = "tool_use" if calls else "end_turn"
        return ModelResponse(text, stop, TokenUsage(7, 2), calls, native)

    async def side_query(self, system, prompt, *, max_tokens, on_retry):
        self.side_requests.append((system, prompt))
        text = await self.side(system, prompt) if self.side else "{}"
        return ModelResponse(text, "stop", TokenUsage(3, 1))

    async def close(self):
        self.closed = True
