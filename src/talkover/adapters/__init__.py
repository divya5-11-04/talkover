"""One entry per agent setup. Frameworks are imported only when used."""

from __future__ import annotations

import functools
import importlib

SETUPS: dict[str, tuple[str, dict, str]] = {
    "pipecat": ("pipecat", {}, "Pipecat, default tool settings"),
    "pipecat-keep": (
        "pipecat",
        {"cancel_on_interruption": False},
        "Pipecat, cancel_on_interruption=False",
    ),
    "livekit": ("livekit", {}, "LiveKit Agents, default tool settings"),
    "livekit-hold": (
        "livekit",
        {"disallow_interruptions": True},
        "LiveKit Agents, disallow_interruptions()",
    ),
    "toy-cancel": ("toy", {"mode": "cancel"}, "Toy agent that cancels its tool"),
    "toy-forget": ("toy", {"mode": "forget"}, "Toy agent that drops the tool result"),
    "toy-wait": ("toy", {"mode": "wait"}, "Toy agent that keeps the tool result"),
}


def load(name: str):
    module, options, _ = SETUPS[name]
    run = importlib.import_module(f"talkover.adapters.{module}").run
    return functools.partial(run, options=options)
