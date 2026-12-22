"""A minimal voice agent with known behaviour, used to check the checker.

mode "cancel"  cancels the tool when interrupted and tells the model CANCELLED   -> doubles
mode "forget"  lets the tool finish but drops its result                         -> doubles
mode "wait"    lets the tool finish and records its result                       -> correct
"""

from __future__ import annotations

import asyncio
import json

import aiohttp

from ..speech import Decoder, Pacer, encode
from ..world import Call


async def run(call: Call, url: str, caller, *, options: dict) -> list[dict]:
    mode = options["mode"]
    history: list[dict] = []
    decoder = Decoder(call)
    turn: asyncio.Task | None = None

    async def think(http) -> tuple[str, dict | None]:
        text, tool = "", None
        async with http.post(f"{url}/v1/chat/completions", json={"messages": history}) as r:
            async for line in r.content:
                if line.startswith(b"data: {"):
                    delta = json.loads(line[6:])["choices"][0]["delta"]
                    text += delta.get("content") or ""
                    tool = (delta.get("tool_calls") or [tool])[0]
        return text, tool

    async def speak(text: str) -> None:
        pacer, message = Pacer(), {"role": "assistant", "content": ""}
        history.append(message)
        for word, audio in zip(text.split(), encode(text, call.timing.word), strict=True):
            await pacer.play(call.timing.word)
            decoder.feed(audio)
            message["content"] += f" {word}"

    async def book(http, tool: dict) -> str:
        async with http.post(f"{url}/book", json=json.loads(tool["function"]["arguments"])) as r:
            return await r.text()

    async def respond(http) -> None:
        while True:
            text, tool = await think(http)
            if tool is None:
                return await speak(text)
            work = asyncio.create_task(book(http, tool))
            result = {"role": "tool", "tool_call_id": tool["id"], "content": "CANCELLED"}
            try:
                await speak(text)
                result["content"] = await asyncio.shield(work)
            except asyncio.CancelledError:
                if mode == "cancel":
                    work.cancel()
                else:
                    done = await work
                    if mode == "wait":
                        result["content"] = done
                if mode == "forget":
                    raise
                history.extend([{"role": "assistant", "tool_calls": [tool]}, result])
                raise
            history.extend([{"role": "assistant", "tool_calls": [tool]}, result])

    async def interrupt() -> None:
        if turn and not turn.done():
            turn.cancel()
            await asyncio.wait([turn])

    async with aiohttp.ClientSession() as http:

        class Mouth:
            async def start(self):
                await interrupt()

            async def stop(self, text: str):
                nonlocal turn
                history.append({"role": "user", "content": text})
                turn = asyncio.create_task(respond(http))

        await caller(Mouth())
        await interrupt()
    return history
