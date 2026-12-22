"""LiveKit Agents: its real session, turn handling and OpenAI plugin. Speech is simulated."""

from __future__ import annotations

import asyncio
import time

import aiohttp
from livekit import rtc
from livekit.agents import Agent, AgentSession, RunContext, function_tool, stt, tts, utils, vad
from livekit.agents.voice.io import AudioInput, AudioOutput, AudioOutputCapabilities
from livekit.agents.voice.transcription.synchronizer import TranscriptSynchronizer
from livekit.plugins import openai

from ..speech import RATE, Decoder, Pacer, encode
from ..world import TOOL, Call


class FakeVAD(vad.VAD):
    def __init__(self) -> None:
        super().__init__(capabilities=vad.VADCapabilities(update_interval=0.05))
        self.speaking_since: float | None = None
        self.streams: list[_VADStream] = []

    def stream(self) -> vad.VADStream:
        s = _VADStream(self)
        self.streams.append(s)
        return s

    def emit(self, kind: vad.VADEventType, speech: float, silence: float = 0.0) -> None:
        for s in self.streams:
            s.emit(kind, speech, silence)


class _VADStream(vad.VADStream):
    async def _main_task(self) -> None:
        async for _ in self._input_ch:
            pass

    def emit(self, kind: vad.VADEventType, speech: float, silence: float) -> None:
        self._event_ch.send_nowait(
            vad.VADEvent(
                type=kind,
                samples_index=0,
                timestamp=time.time(),
                speech_duration=speech,
                silence_duration=silence,
                raw_accumulated_speech=0.0 if silence else speech,
                raw_accumulated_silence=silence,
            )
        )


class FakeSTT(stt.STT):
    def __init__(self) -> None:
        super().__init__(capabilities=stt.STTCapabilities(streaming=True, interim_results=False))
        self.streams: list[_STTStream] = []

    async def _recognize_impl(self, *args, **kwargs):
        raise NotImplementedError

    def stream(self, *, conn_options=None, **kwargs) -> stt.RecognizeStream:
        s = _STTStream(stt=self, conn_options=conn_options)
        self.streams.append(s)
        return s


class _STTStream(stt.RecognizeStream):
    async def _run(self) -> None:
        async for _ in self._input_ch:
            pass

    def say(self, text: str) -> None:
        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[stt.SpeechData(text=text, language="en")],
            )
        )


class FakeTTS(tts.TTS):
    def __init__(self, word: float) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False), sample_rate=RATE, num_channels=1
        )
        self.word = word

    def synthesize(self, text: str, *, conn_options=None) -> tts.ChunkedStream:
        return _Speech(tts=self, input_text=text, conn_options=conn_options)


class _Speech(tts.ChunkedStream):
    async def _run(self, out: tts.AudioEmitter) -> None:
        out.initialize(
            request_id=utils.shortuuid(), sample_rate=RATE, num_channels=1, mime_type="audio/pcm"
        )
        for audio in encode(self._input_text, self._tts.word):
            out.push(audio)
            await asyncio.sleep(0)
        out.flush()


class Silence(AudioInput):
    def __init__(self) -> None:
        super().__init__(label="caller")

    async def __anext__(self) -> rtc.AudioFrame:
        await asyncio.sleep(0.05)
        n = RATE // 20
        return rtc.AudioFrame(b"\0\0" * n, sample_rate=RATE, num_channels=1, samples_per_channel=n)


class PhoneLine(AudioOutput):
    """Plays audio in real time and records the words the caller heard."""

    CHUNK = RATE // 50 * 2  # 20 ms of 16-bit audio

    def __init__(self, call: Call) -> None:
        super().__init__(
            label="phone", capabilities=AudioOutputCapabilities(pause=False), sample_rate=RATE
        )
        self._decoder = Decoder(call)
        self._buffer = bytearray()
        self._played = 0.0
        self._flushed = False
        self._task: asyncio.Task | None = None

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        self._buffer += bytes(frame.data)
        if self._task is None:
            self._played = 0.0
            self._task = asyncio.create_task(self._play())
            self.on_playback_started(created_at=time.time())

    async def _play(self) -> None:
        pacer = Pacer()
        while self._buffer or not self._flushed:
            chunk = bytes(self._buffer[: self.CHUNK])
            await pacer.play(0.02)
            if chunk:
                del self._buffer[: len(chunk)]
                self._decoder.feed(chunk)
                self._played += len(chunk) / 2 / RATE
        self._finish(interrupted=False)

    def _finish(self, *, interrupted: bool) -> None:
        self._task, self._flushed = None, False
        self._buffer.clear()
        self.on_playback_finished(playback_position=self._played, interrupted=interrupted)

    def flush(self) -> None:
        super().flush()
        if self._task is not None:
            self._flushed = True

    def clear_buffer(self) -> None:
        if self._task is not None:
            self._task.cancel()
            self._finish(interrupted=True)


class Booker(Agent):
    def __init__(self, url: str, disallow: bool) -> None:
        super().__init__(instructions="You book restaurant tables by phone.")
        self._url, self._disallow = url, disallow

    @function_tool(name=TOOL["name"], description=TOOL["description"])
    async def book_table(self, ctx: RunContext, party_size: int, time: str) -> dict:
        if self._disallow:
            ctx.disallow_interruptions()
        async with (
            aiohttp.ClientSession() as http,
            http.post(
                f"{self._url}/book", json={"party_size": party_size, "time": time}
            ) as response,
        ):
            return await response.json()


async def run(call: Call, url: str, caller, *, options: dict) -> list[dict]:
    ears, words = FakeVAD(), FakeSTT()
    session = AgentSession(
        vad=ears,
        stt=words,
        llm=openai.LLM(model="scripted", api_key="x", base_url=f"{url}/v1"),
        tts=FakeTTS(call.timing.word),
        turn_handling={
            # The default end-of-turn detector is an audio model. This one uses timing only.
            "turn_detection": "vad",
            "endpointing": {"min_delay": 0.2, "max_delay": 1.0},
            "interruption": {"mode": "vad"},
        },
        aec_warmup_duration=None,
    )
    sync = TranscriptSynchronizer(next_in_chain_audio=PhoneLine(call), next_in_chain_text=None)
    session.input.audio = Silence()
    session.output.audio = sync.audio_output
    session.output.transcription = sync.text_output
    agent = Booker(url, options.get("disallow_interruptions", False))
    await session.start(agent, record=False)

    class Mouth:
        _task: asyncio.Task | None = None
        _t = 0.0

        async def start(self):
            self._t = time.monotonic()
            ears.emit(vad.VADEventType.START_OF_SPEECH, 0.05)

            async def keep_talking():
                while True:
                    await asyncio.sleep(0.05)
                    ears.emit(vad.VADEventType.INFERENCE_DONE, time.monotonic() - self._t)

            self._task = asyncio.create_task(keep_talking())

        async def stop(self, text: str):
            assert self._task
            self._task.cancel()
            for s in words.streams:
                s.say(text)
            ears.emit(vad.VADEventType.END_OF_SPEECH, time.monotonic() - self._t, 0.05)

    try:
        await caller(Mouth())
    finally:
        history = session.history.to_dict()["items"]
        await session.aclose()
        await sync.aclose()
    kept = ("message", "function_call", "function_call_output")
    return [_plain(item) for item in history if item["type"] in kept]


def _plain(item: dict) -> dict:
    if item["type"] == "message":
        return {"role": item["role"], "content": " ".join(map(str, item["content"]))}
    if item["type"] == "function_call_output":
        return {"role": "tool", "content": item["output"], "tool_call_id": item["call_id"]}
    return {"role": "assistant", "tool_calls": [item]}
