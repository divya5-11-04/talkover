"""Real frameworks, a few interruption times each. The full sweep is `talkover run`."""

import pytest

from talkover.adapters import SETUPS, load
from talkover.sweep import one_call
from talkover.world import Timing, World

PACKAGE = {"pipecat": "pipecat", "livekit": "livekit.agents"}


async def interrupted(setup, at):
    pytest.importorskip(PACKAGE[SETUPS[setup][0]])
    async with World() as world:
        # Slow tool, so that slow test machines still interrupt it while it runs.
        outcome, _ = await one_call(load(setup), world, at, Timing(commit=1.0, respond=1.5))
    return outcome


@pytest.mark.parametrize("setup", ["pipecat", "pipecat-keep", "livekit", "livekit-hold"])
async def test_uninterrupted_call_is_clean(setup):
    o = await interrupted(setup, None)
    assert (o.verdict, o.unheard, o.unrecorded) == ("ok", [], [])


@pytest.mark.parametrize("setup", ["pipecat-keep", "livekit", "livekit-hold"])
async def test_booking_survives_interruption(setup):
    assert (await interrupted(setup, 1.5)).verdict == "ok"


async def test_pipecat_default_books_twice():
    """If this fails, Pipecat has changed its behaviour and the README needs updating."""
    o = await interrupted("pipecat", 1.5)
    assert (o.verdict, o.told) == ("double", "CANCELLED")
