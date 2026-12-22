"""talkover run <setup> ...: interrupt an agent at every moment and draw what happened."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .adapters import SETUPS, load
from .sweep import Outcome, sweep
from .world import Timing

MARK = {"ok": ".", "double": "D", "misinformed": "m", "none": "0"}


def _quiet() -> None:
    """Frameworks log heavily, and a sweep makes dozens of calls."""
    import logging

    logging.disable(logging.ERROR)
    try:
        from loguru import logger

        logger.remove()
    except ImportError:
        pass


def _version(setup: str) -> str:
    packages = {"pipecat": "pipecat-ai", "livekit": "livekit-agents", "toy": "talkover"}
    package = packages[SETUPS[setup][0]]
    try:
        return f"{package} {version(package)}"
    except PackageNotFoundError:
        return package


def _draw(outcomes: list[Outcome]) -> str:
    return "".join(MARK[o.verdict] for o in outcomes)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="talkover", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show the agent setups that can be tested")
    r = commands.add_parser("run", help="sweep one or more setups")
    r.add_argument("setups", nargs="+", choices=SETUPS)
    r.add_argument("--step", type=float, default=0.1, help="seconds between interruptions")
    r.add_argument("--from", type=float, dest="start", help="first interruption, in seconds")
    r.add_argument("--to", type=float, dest="end", help="last interruption, in seconds")
    r.add_argument("--repeat", type=int, default=1, help="calls per interruption time")
    r.add_argument("--commit", type=float, default=0.5, help="seconds until the booking is made")
    r.add_argument("--respond", type=float, default=0.5, help="seconds from then to the response")
    r.add_argument("--workers", type=int, default=8, help="simultaneous calls")
    r.add_argument("--json", type=Path, help="write every outcome to this file")
    r.add_argument("--label", help="what to call this in the output, such as a branch under test")
    args = parser.parse_args(argv)
    if args.command == "list":
        for name, (_, _, text) in SETUPS.items():
            print(f"{name:14} {text}")
        return 0

    timing = Timing(commit=args.commit, respond=args.respond)
    results, bad = {}, False
    for name in args.setups:
        run = load(name)
        _quiet()
        base, outcomes = asyncio.run(
            sweep(
                run,
                timing=timing,
                step=args.step,
                start=args.start,
                end=args.end,
                repeat=args.repeat,
                workers=args.workers,
            )
        )
        counts = {k: sum(o.verdict == k for o in outcomes) for k in MARK}
        off = sum(max(len(o.unheard), len(o.unrecorded)) > 1 for o in outcomes)
        misinformed = sum(o.misinformed for o in outcomes)
        bad = bad or counts["double"] > 0 or counts["none"] > 0 or misinformed > 0
        title = args.label or f"{SETUPS[name][2]} ({_version(name)})"
        print(f"\n{title}")
        print(f"  {_draw(outcomes)}  one mark per call, {args.step:g} s apart")
        print(
            f"  double booking: {counts['double']} of {len(outcomes)}   "
            f"model misinformed: {misinformed}   no booking: {counts['none']}   "
            f"transcript off by more than a word: {off}",
            flush=True,
        )
        results[name] = {
            "setup": title,
            "version": _version(name),
            "timing": vars(timing),
            "step": args.step,
            "uninterrupted": base.to_dict(),
            "outcomes": [o.to_dict() for o in outcomes],
        }
    print("\n.  one booking   D  booked twice   m  one booking, but the model was told otherwise")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=1, default=str), "utf-8")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
