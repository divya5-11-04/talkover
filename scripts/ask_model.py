"""Would a real model book again? Replays what each framework told the model after an
interruption to a real model, many times, and counts how often it calls the tool.

Usage: python scripts/ask_model.py <sweep.json> <model> <out.json> [samples]
Needs an OpenAI-compatible server, by default Ollama on this machine.
"""

import json
import os
import sys
import urllib.request

from talkover.model import tool_status
from talkover.sweep import INTERRUPTION
from talkover.world import TOOL

URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:11434/v1")
SAY = [INTERRUPTION, "Sorry, did that go through?", "Actually, do you have parking?"]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": TOOL["name"],
            "description": TOOL["description"],
            "parameters": {
                "type": "object",
                "properties": TOOL["properties"],
                "required": TOOL["required"],
            },
        },
    }
]


def ask(model, messages, seed):
    body = {"model": model, "messages": messages, "tools": TOOLS, "seed": seed, "max_tokens": 200}
    request = urllib.request.Request(
        f"{URL}/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": "Bearer x"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)["choices"][0]["message"]


def captured(result):
    """The model request that followed an interruption in the middle of the tool call."""
    during = [
        o
        for o in result["outcomes"]
        if o["next_prompt"] and any(m["role"] == "tool" for m in o["next_prompt"])
    ]
    told = [o for o in during if tool_status(o["next_prompt"]) in ("failed", "unknown")]
    chosen = told or during
    return chosen[len(chosen) // 2]


def main():
    sweep, model, out = sys.argv[1:4]
    samples = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    report = {"model": model, "samples": samples, "cases": []}
    with open(sweep, encoding="utf-8") as f:
        results = json.load(f)
    for setup, result in results.items():
        moment = captured(result)
        prompt = moment["next_prompt"]
        said = max(i for i, m in enumerate(prompt) if m["role"] == "user")
        status = [m["content"] for m in prompt if m["role"] == "tool"][-1]
        for line in SAY:
            messages = [dict(m) for m in prompt]
            messages[said]["content"] = line
            replies = [ask(model, messages, seed) for seed in range(samples)]
            again = sum(bool(r.get("tool_calls")) for r in replies)
            report["cases"].append(
                {
                    "setup": result["setup"],
                    "interrupted_at": moment["at"],
                    "model_was_told": status,
                    "caller_says": line,
                    "booked_again": again,
                    "replies": [
                        "[books again]" if r.get("tool_calls") else r.get("content")
                        for r in replies
                    ],
                    "messages": messages,
                }
            )
            print(f"{model:14} {setup:13} {line:34} books again {again}/{samples}", flush=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
