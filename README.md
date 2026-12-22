# talkover

**A caller asks your voice agent to book a table. While it is booking, they say "Hello? Are you still there?" How many tables get booked?**

With Pipecat's default settings, often two. `talkover` finds out by interrupting the same phone call at every 0.1 s and counting the bookings the server really made.

[![CI](https://github.com/divya5-11-04/talkover/actions/workflows/ci.yml/badge.svg)](https://github.com/divya5-11-04/talkover/actions/workflows/ci.yml)

```
Pipecat default     ....DDDDDDDDDD.................................
Pipecat keep-tool   ...............................................
LiveKit default     .............................................
```

Each mark is one call, interrupted 0.1 s later than the one before. `D` means booked twice. The tool takes 1 s, and "keep-tool" is `cancel_on_interruption=False`.

## What it found

| Setup | 1 s tool: double bookings | 8 s tool: double bookings |
|---|---|---|
| Pipecat 1.19.0, default | **10** of 47 moments | **80** of 107 |
| Pipecat 1.19.0, `cancel_on_interruption=False` | 0 of 47 | 0 of 107 |
| LiveKit Agents 1.9.6, default | 0 of 45 | 0 of 105 |
| LiveKit Agents 1.9.6, `disallow_interruptions()` | 0 of 45 | 0 of 105 |

**Why it happens.** By default, Pipecat cancels a running tool when the caller speaks, and tells the model the result was `CANCELLED`. The request has already left, so the booking still goes through. The model reads "cancelled" and books again. LiveKit lets the tool finish and reports the real result. If that takes more than 5 s, it tells the model the tool is still running.

This is a documented default, not a hidden bug, and it suits lookups. It is risky for anything that books, pays or sends. The false `CANCELLED` was first reported by others: see [credit](#credit).

**A better message is not a reliable fix.** Two open Pipecat pull requests replace `CANCELLED` with a message saying the outcome is unknown. I showed two small open models the exact conversation each version produces, and counted how often they booked again (60 replies each):

| What the model was told | Llama 3.1 8B | Qwen 2.5 7B |
|---|---|---|
| `CANCELLED` (Pipecat 1.19.0) | 47 of 60 | 41 of 60 |
| Outcome unknown, "do not assume it failed" ([PR 6623](https://github.com/pipecat-ai/pipecat/pull/6623)) | 48 of 60 | 41 of 60 |
| Outcome unknown, "do not call it again unless the user asks" ([PR 6693](https://github.com/pipecat-ai/pipecat/pull/6693)) | 45 of 60 | 5 of 60 |
| The real result (LiveKit) | 0 of 60 | 3 of 60 |

PR 6693's direct instruction worked well on Qwen. Neither wording made a clear difference to Llama. Only the real result kept both models from booking again, almost every time. Counts move by several replies between runs, so read small differences as noise. (With the scripted model below, both pull requests gave 0 double bookings, which would have been too kind a verdict.)

**A rare gap remains in both Pipecat settings.** If the caller speaks within about 10 ms of the moment their first sentence is judged finished, the tool can run without the next model request mentioning it. That gave 2 double bookings in 440 tries with each setting, and 0 in 440 with LiveKit. I have not traced the cause.

**Transcripts were accurate.** What each framework recorded the agent as saying was within two words of what the caller actually heard, at every moment tested.

## What to do about it

1. For tools that change something, set `cancel_on_interruption=False` in Pipecat. LiveKit's documentation [recommends `disallow_interruptions()`](https://docs.livekit.io/agents/logic/tools/definition/) for actions that cannot be undone.
2. Give the booking server an idempotency key built from the action itself, such as caller, date and time. It is the only step here that does not depend on timing or on the model. A tool-call id will not do, because the second booking has a new one. ([ackgap](https://github.com/divya5-11-04/ackgap) measures this for crashes.)

## Try it

```bash
git clone https://github.com/divya5-11-04/talkover && cd talkover
pip install -e ".[pipecat,livekit]"
talkover run pipecat livekit            # a few minutes; no API keys, no audio, no GPU
talkover run pipecat --commit 4 --respond 4                               # a slow tool
talkover run pipecat --from 0.19 --to 0.21 --step 0.002 --repeat 40       # hunt a rare race
```

It exits with 1 if it finds a problem, so it can run in CI. To test another framework, add an adapter: one function that runs a call and returns the agent's record ([toy.py](src/talkover/adapters/toy.py) is the shortest example).

## How it works

The frameworks are real: their own pipelines, turn handling, interruption logic and OpenAI clients, over real HTTP. Three things are simulated, so that every call is identical:

- **The model** is a script behind an OpenAI-compatible server. It books only if the conversation says nothing is booked or running.
- **The booking server** finishes a booking once the request arrives, even if the client hangs up, as real servers usually do.
- **Speech** is fake audio in which each word is encoded as a number, played in real time, so the tool knows exactly which words the caller heard.

Each call produces three independent records: what the server did, what the model was told, and what the caller heard. The checker compares them. Three deliberately simple agents test the checker itself: two broken ones must be caught and a correct one must pass.

## Limits

- One task (a single booking), one phrase of interruption, English only.
- End of speech is decided by timing. The frameworks' default audio models for that are not tested, so the moments will shift with real audio.
- "10 of 47 moments" is not a rate for real calls. It depends on how long the tool takes and when people speak.
- The model check uses two small models (7B and 8B), on conversations captured from one moment per setup. Larger models may do better.
- The pull requests were tested at fixed commits: [6623](https://github.com/pipecat-ai/pipecat/pull/6623) at `04042c2`, merged onto 1.19.0, and [6693](https://github.com/pipecat-ai/pipecat/pull/6693) at `bdf1e5f`. They may have changed since.

Every sweep was run twice on GitHub Actions with the same double-booking counts, except that `cancel_on_interruption=False` hit the rare gap once in one of them. Raw data: [`results/`](results), from [this sweep](https://github.com/divya5-11-04/talkover/actions/runs/51066444333) and [this model run](https://github.com/divya5-11-04/talkover/actions/runs/51071042681).

## Credit

- [chrislazar25/stopbench](https://github.com/chrislazar25/stopbench) and [pipecat-ai/pipecat#6383](https://github.com/pipecat-ai/pipecat/issues/6383) reported the false `CANCELLED` first, with a caller who says "stop" during a refund. talkover adds the ordinary case, where the caller only checks in and the action happens twice, along with the full sweep over time and the test of the proposed fixes.
- The fixes are by [vishit18](https://github.com/pipecat-ai/pipecat/pull/6623) and [armaan4658](https://github.com/pipecat-ai/pipecat/pull/6693).

Built with AI assistance (Claude). The results come from running the code in this repository. MIT licence.
