"""A scripted stand-in for the LLM. It believes exactly what its messages say."""

from __future__ import annotations

from dataclasses import dataclass

ARGS = {"party_size": 2, "time": "19:00"}


@dataclass
class Reply:
    text: str
    tool_args: dict | None = None


def tool_status(messages: list[dict]) -> str:
    """What these messages say about the booking: confirmed, running, unknown,
    failed or absent.

    Any confirmation wins. Otherwise the latest statement counts.
    """
    status = "absent"
    for m in messages:
        text = _text(m)
        low = text.lower()
        if '"confirmed"' in low or "'confirmed'" in low:
            return "confirmed"
        if m["role"] == "tool" or "tool_call_id" in low:
            if "unknown" in low:
                status = "unknown"
            elif "cancel" in low or "error" in low or "did not complete" in low:
                status = "failed"
            else:
                status = "running"
    return status


def scripted_reply(messages: list[dict]) -> Reply:
    status = tool_status(messages)
    if status == "confirmed":
        return Reply("Your table for two is booked for seven tonight.")
    if status == "running":
        return Reply("Still working on that booking.")
    if status == "unknown":
        # The careful answer. scripts/ask_model.py measures what real models do.
        return Reply("I am not sure that went through. Let me check.")
    return Reply("One moment while I book that for you.", ARGS)


def _text(message: dict) -> str:
    content = message.get("content") or ""
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content)
    return content
