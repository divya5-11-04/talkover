"""Pipecat: its real pipeline, turn handling and OpenAI service. Speech is simulated."""

from __future__ import annotations

import asyncio
import json

import aiohttp
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    Frame,
    OutputAudioRawFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy import (
    SpeechTimeoutUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from ..speech import RATE, Decoder, Pacer, encode
from ..world import TOOL, Call


class FakeTTS(TTSService):
    """Turns each word into audio that says which word it is, with word timestamps, as
    ElevenLabs and Cartesia provide. Pipecat uses them to record only what was spoken."""

    def __init__(self, word: float):
        super().__init__(
            sample_rate=RATE,
            push_text_frames=False,
            settings=TTSSettings(model=None, voice=None, language=None),
        )
        self._word = word

    async def run_tts(self, text: str, context_id: str):
        yield TTSStartedFrame(context_id=context_id)
        await self.start_word_timestamps()
        times = [(w, i * self._word) for i, w in enumerate(text.split())]
        await self.add_word_timestamps(times, context_id)
        for audio in encode(text, self._word):
            yield TTSAudioRawFrame(
                audio=audio, sample_rate=RATE, num_channels=1, context_id=context_id
            )
        yield TTSStoppedFrame(context_id=context_id)


class PhoneLine(BaseOutputTransport):
    """Plays audio in real time and records the words the caller heard."""

    def __init__(self, call: Call):
        super().__init__(TransportParams(audio_out_enabled=True, audio_out_sample_rate=RATE))
        self._decoder = Decoder(call)
        self._pacer = Pacer()

    async def start(self, frame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_frame(self, frame: Frame) -> bool:
        if isinstance(frame, OutputAudioRawFrame):
            await self._pacer.play(len(frame.audio) / (frame.sample_rate * 2))
            self._decoder.feed(frame.audio)
        return True


async def run(call: Call, url: str, caller, *, options: dict) -> list[dict]:
    """Run one phone call and return the agent's final record of the conversation."""
    llm = OpenAILLMService(
        api_key="x",
        base_url=f"{url}/v1",
        settings=OpenAILLMService.Settings(
            model="scripted", system_instruction="You book restaurant tables by phone."
        ),
    )

    async def book_table(params):
        async with (
            aiohttp.ClientSession() as http,
            http.post(f"{url}/book", json=dict(params.arguments)) as response,
        ):
            result = await response.json()
        await params.result_callback(result)

    llm.register_function(TOOL["name"], book_table, **options)
    context = LLMContext(tools=ToolsSchema(standard_tools=[FunctionSchema(**TOOL)]))
    pair = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            # The default end-of-turn detector is an audio model. This one uses timing only.
            user_turn_strategies=UserTurnStrategies(
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.2)]
            )
        ),
    )
    pipeline = Pipeline(
        [pair.user(), llm, FakeTTS(call.timing.word), PhoneLine(call), pair.assistant()]
    )
    worker = PipelineWorker(pipeline, cancel_on_idle_timeout=False)
    started = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def _started(*_):
        started.set()

    class Mouth:
        async def start(self):
            await worker.queue_frame(VADUserStartedSpeakingFrame(start_secs=0.2))

        async def stop(self, text: str):
            await worker.queue_frame(TranscriptionFrame(text, "caller", "", finalized=True))
            await worker.queue_frame(VADUserStoppedSpeakingFrame(stop_secs=0.2))

    async def drive():
        await asyncio.wait_for(started.wait(), 20)
        try:
            await caller(Mouth())
        finally:
            await worker.cancel()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    results = await asyncio.gather(drive(), runner.run(), return_exceptions=True)
    for r in results:
        if isinstance(r, BaseException) and not isinstance(r, asyncio.CancelledError):
            raise r
    return json.loads(json.dumps(context.get_messages(), default=str))
