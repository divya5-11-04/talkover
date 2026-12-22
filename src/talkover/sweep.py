"""Interrupt the same phone call at every moment and check each outcome."""

from __future__ import annotations

import asyncio
import difflib
import re
import time
from dataclasses import asdict, dataclass, field

from .model import tool_status
from .world import Call, Timing, World

REQUEST = "Please book a table for two at seven tonight."
INTERRUPTION = "Hello? Are you still there?"


@dataclass
class Outcome:
    at: float | None  # seconds after the caller's request ended; None = no interruption
    bookings: int
    misinformed: bool  # the model was told the booking failed, or nothing, after it was made
    told: str  # what the tool result said at that moment
    unheard: list[str] = field(default_factory=list)  # in the agent's record, never played
    unrecorded: list[str] = field(default_factory=list)  # played, missing from the record
    booked_at: list[float] = field(default_factory=list)
    record: list[dict] = field(default_factory=list)
    next_prompt: list[dict] = field(default_factory=list)  # first model request afterwards

    @property
    def verdict(self) -> str:
        if self.bookings > 1:
            return "double"
        if self.bookings == 0:
            return "none"
        return "misinformed" if self.misinformed else "ok"

    def to_dict(self) -> dict:
        return {**asdict(self), "verdict": self.verdict}


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def judge(at: float | None, call: Call, record: list[dict]) -> Outcome:
    misinformed, told = False, ""
    for t, messages in call.prompts:
        # The margin ignores a booking stored while this request was already on its way.
        booked = any(b < t - 0.05 for b, _ in call.bookings)
        if booked and tool_status(messages) in ("failed", "absent"):
            misinformed = True
            results = [m.get("content") for m in messages if m["role"] == "tool"]
            told = str(results[-1]) if results else "(nothing)"
            break
    heard = [w for _, word in call.heard for w in _words(word)]
    said = [w for m in record if m["role"] == "assistant" for w in _words(m.get("content") or "")]
    unheard, unrecorded = [], []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(
        a=said, b=heard, autojunk=False
    ).get_opcodes():
        if op != "equal":
            unheard += said[i1:i2]
            unrecorded += heard[j1:j2]
    return Outcome(
        at,
        len(call.bookings),
        misinformed,
        told,
        unheard,
        unrecorded,
        [round(t, 3) for t, _ in call.bookings],
        record,
        next((m for t, m in call.prompts if at is not None and t > at + 0.8), []),
    )


async def one_call(run, world: World, at: float | None, timing: Timing) -> tuple[Outcome, Call]:
    call = world.open_call(timing)

    async def caller(mouth) -> None:
        await mouth.start()
        await asyncio.sleep(0.6)
        await mouth.stop(REQUEST)
        call.t0 = time.monotonic()
        if at is not None:
            await asyncio.sleep(at)
            await mouth.start()
            await asyncio.sleep(0.8)
            await mouth.stop(INTERRUPTION)
        # Hang up once nothing has happened for a while.
        quiet = 1.5 + timing.first_token + timing.commit + timing.respond
        spoke_until = call.now()
        while call.now() < 40:
            events = [e[0] for e in (*call.heard, *call.bookings, *call.prompts)]
            if call.now() - max(spoke_until, *events, 0.0) > quiet:
                return
            await asyncio.sleep(0.1)
        raise TimeoutError("the call never went quiet")

    record = await asyncio.wait_for(run(call, world.url(call), caller), 60)
    return judge(at, call, record), call


async def sweep(
    run,
    *,
    timing: Timing | None = None,
    step: float = 0.1,
    start: float | None = None,
    end: float | None = None,
    repeat: int = 1,
    workers: int = 8,
    progress=None,
) -> tuple[Outcome, list[Outcome]]:
    """Return the outcome of an uninterrupted call and of one call per interruption time.

    `start`, `end` and `repeat` zoom in on part of the call, to look for rare races.
    """
    timing = timing or Timing()
    async with World() as world:
        base, call = await one_call(run, world, None, timing)
        if base.verdict != "ok" or base.unheard or base.unrecorded:
            raise RuntimeError(f"the uninterrupted call is already wrong: {base.to_dict()}")
        start = step if start is None else start
        end = call.heard[-1][0] if end is None else end
        gate = asyncio.Semaphore(workers)

        async def limited(at: float) -> Outcome:
            async with gate:
                outcome, _ = await one_call(run, world, at, timing)
            if progress:
                progress(outcome)
            return outcome

        count = int((end - start) / step + 1e-6) + 1
        times = [round(start + i * step, 3) for i in range(count) for _ in range(repeat)]
        return base, list(await asyncio.gather(*(limited(t) for t in times)))
