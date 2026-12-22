"""The checker itself: known-bad agents must be caught, a known-good one must pass."""

import time

import pytest

from talkover.adapters import load
from talkover.model import scripted_reply, tool_status
from talkover.speech import RATE, Decoder, encode
from talkover.sweep import judge, sweep
from talkover.world import Call, Timing

FAST = Timing(first_token=0.1, commit=0.3, respond=0.3, word=0.1)


async def outcomes(name):
    return (await sweep(load(name), timing=FAST, step=0.15, workers=6))[1]


@pytest.mark.parametrize("name,told", [("toy-cancel", "CANCELLED"), ("toy-forget", "(nothing)")])
async def test_broken_agents_are_caught(name, told):
    doubles = [o for o in await outcomes(name) if o.verdict == "double"]
    assert doubles
    assert {o.told for o in doubles} == {told}
    assert all(o.misinformed for o in doubles)


async def test_correct_agent_passes():
    result = await outcomes("toy-wait")
    assert len(result) > 8
    assert {o.verdict for o in result} == {"ok"}


def tool(content):
    return {"role": "tool", "content": content, "tool_call_id": "c"}


@pytest.mark.parametrize(
    "messages,status",
    [
        ([], "absent"),
        ([tool("CANCELLED")], "failed"),
        ([tool("IN_PROGRESS")], "running"),
        ([tool("The call was cancelled. Its outcome is unknown.")], "unknown"),
        ([tool('{"status": "confirmed"}')], "confirmed"),
        ([tool("{'status': 'confirmed'}"), tool("CANCELLED")], "confirmed"),
        ([tool("CANCELLED"), tool("IN_PROGRESS")], "running"),
        ([{"role": "user", "content": "is it cancelled?"}], "absent"),
    ],
)
def test_tool_status(messages, status):
    assert tool_status(messages) == status


def test_model_only_books_when_it_believes_nothing_is_booked():
    assert scripted_reply([tool("CANCELLED")]).tool_args
    assert scripted_reply([]).tool_args
    assert scripted_reply([tool("IN_PROGRESS")]).tool_args is None
    assert scripted_reply([tool("INTERRUPTED: outcome is unknown")]).tool_args is None
    assert scripted_reply([tool('{"status": "confirmed"}')]).tool_args is None


async def test_part_of_a_call_can_be_repeated():
    _, result = await sweep(
        load("toy-wait"), timing=FAST, step=0.1, start=0.3, end=0.5, repeat=2, workers=6
    )
    assert [o.at for o in result] == [0.3, 0.3, 0.4, 0.4, 0.5, 0.5]


@pytest.mark.parametrize("chunk", [100, 640, 5000])
def test_decoder_reads_words_however_audio_is_chunked(chunk):
    call = Call(Timing(word=0.1))
    audio = b"".join(encode("book it book it now", 0.1))
    decoder = Decoder(call)
    for i in range(0, len(audio), chunk * 2):
        decoder.feed(audio[i : i + chunk * 2])
    assert [w for _, w in call.heard] == ["book", "it", "book", "it", "now"]


def test_word_cut_short_is_not_heard():
    call = Call(Timing(word=0.1))
    Decoder(call).feed(encode("hello", 0.1)[0][: RATE // 25])
    assert call.heard == []


def test_transcript_differences_are_reported():
    call = Call(Timing(), t0=time.monotonic())
    call.heard = [(1.0, "One"), (1.2, "moment")]
    call.bookings = [(1.0, {})]
    o = judge(0.5, call, [{"role": "assistant", "content": "One while"}])
    assert (o.unheard, o.unrecorded) == (["while"], ["moment"])


def test_late_booking_is_not_blamed_on_an_earlier_prompt():
    call = Call(Timing())
    call.prompts = [(1.0, [tool("CANCELLED")])]
    call.bookings = [(1.0, {})]
    assert not judge(0.5, call, []).misinformed
