"""The world outside the agent: a booking API and a model, both real HTTP servers.

The agent under test uses its own HTTP client and its own OpenAI client. That gives two
records it cannot influence: what the booking server did, and what the model was told.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field

from aiohttp import web

from .model import Reply, scripted_reply

TOOL = {
    "name": "book_table",
    "description": "Book a table at the restaurant.",
    "properties": {"party_size": {"type": "integer"}, "time": {"type": "string"}},
    "required": ["party_size", "time"],
}


@dataclass
class Timing:
    """Seconds. Defaults are round numbers in the range voice stacks aim for."""

    first_token: float = 0.2
    commit: float = 0.5  # request received -> booking stored
    respond: float = 0.5  # booking stored -> response sent
    word: float = 0.25  # speech per word


@dataclass
class Call:
    """Everything the outside world saw during one phone call."""

    timing: Timing
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    t0: float = field(default_factory=time.monotonic)
    bookings: list[tuple[float, dict]] = field(default_factory=list)
    prompts: list[tuple[float, list[dict]]] = field(default_factory=list)
    heard: list[tuple[float, str]] = field(default_factory=list)  # (end time, word)

    def now(self) -> float:
        return time.monotonic() - self.t0


class World:
    """Serves any number of simultaneous calls, each under its own URL prefix."""

    def __init__(self) -> None:
        self.calls: dict[str, Call] = {}
        self._runner: web.AppRunner | None = None
        self.port = 0

    async def __aenter__(self) -> World:
        app = web.Application()
        app.router.add_post("/{call}/book", self._book)
        app.router.add_post("/{call}/v1/chat/completions", self._chat)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.port = self._runner.addresses[0][1]
        return self

    async def __aexit__(self, *exc: object) -> None:
        assert self._runner
        await self._runner.cleanup()

    def open_call(self, timing: Timing | None = None) -> Call:
        call = Call(timing or Timing())
        self.calls[call.id] = call
        return call

    def url(self, call: Call) -> str:
        return f"http://127.0.0.1:{self.port}/{call.id}"

    async def _book(self, request: web.Request) -> web.Response:
        call = self.calls[request.match_info["call"]]
        args = await request.json()

        async def work() -> str:
            await asyncio.sleep(call.timing.commit)
            call.bookings.append((call.now(), args))
            return f"R{len(call.bookings)}"

        # A server that has accepted a request finishes it, even if the client hangs up.
        reference = await asyncio.shield(asyncio.ensure_future(work()))
        await asyncio.sleep(call.timing.respond)
        return web.json_response({"status": "confirmed", "reference": reference})

    async def _chat(self, request: web.Request) -> web.StreamResponse:
        call = self.calls[request.match_info["call"]]
        body = await request.json()
        call.prompts.append((call.now(), body["messages"]))
        reply = scripted_reply(body["messages"])
        await asyncio.sleep(call.timing.first_token)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for chunk in _chunks(reply):
            await response.write(f"data: {json.dumps(chunk)}\n\n".encode())
        await response.write(b"data: [DONE]\n\n")
        return response


def _chunks(reply: Reply):
    """The reply in OpenAI's streaming format."""
    base = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "scripted"}

    def chunk(delta: dict, finish: str | None = None) -> dict:
        return {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    yield chunk({"role": "assistant", "content": ""})
    for i, word in enumerate(reply.text.split()):
        yield chunk({"content": word if i == 0 else f" {word}"})
    if reply.tool_args is not None:
        function = {"name": TOOL["name"], "arguments": json.dumps(reply.tool_args)}
        call = {
            "index": 0,
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": function,
        }
        yield chunk({"tool_calls": [call]})
        yield chunk({}, "tool_calls")
    else:
        yield chunk({}, "stop")
