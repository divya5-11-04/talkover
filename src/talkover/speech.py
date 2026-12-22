"""Fake speech. Each word becomes audio whose samples spell the word's number, so the phone
line can tell exactly which words were played, however the audio was cut or re-chunked."""

from __future__ import annotations

import array
import asyncio
import time

from .world import Call

RATE = 16000
_WORDS: list[str] = [""]  # sample value -> word; 0 is silence
_IDS: dict[str, int] = {}


def encode(text: str, seconds: float) -> list[bytes]:
    out = []
    for word in text.split():
        if word not in _IDS:
            _IDS[word] = len(_WORDS)
            _WORDS.append(word)
        n = int(RATE * seconds)
        # A short silence separates repeats of the same word.
        gap = n // 10
        out.append(array.array("h", [_IDS[word]] * (n - gap) + [0] * gap).tobytes())
    return out


class Decoder:
    """Records a word as heard once most of its audio has been played."""

    def __init__(self, call: Call) -> None:
        self._call = call
        self._current = 0
        self._count = 0

    def feed(self, audio: bytes) -> None:
        need = int(RATE * self._call.timing.word * 0.6)
        for value in array.array("h", audio):
            if value != self._current:
                self._current, self._count = value, 0
            if value:
                self._count += 1
                if self._count == need:
                    self._call.heard.append((self._call.now(), _WORDS[value]))


class Pacer:
    """Waits as long as audio takes to play. Aims at absolute times, because each sleep
    overshoots a little (up to 15 ms on Windows) and the error would add up."""

    def __init__(self) -> None:
        self._due = 0.0

    async def play(self, seconds: float) -> None:
        self._due = max(self._due, time.monotonic() - 0.05) + seconds
        await asyncio.sleep(max(0.0, self._due - time.monotonic()))
