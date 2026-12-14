"""Circuit breaker for tool calls that keep failing the same way.

Observed failure this guards against: an agent asked for a table it could not
find called ``get_table_schema`` 30 times with 30 different guessed names, every
one returning "not found", then gave up mid-plan with no answer. The recursion
limit (500) is far too coarse to catch that, and each individual call looks
legitimate.

The trigger is deliberately *consecutive identical failures of the same tool* —
not a failure count. Retrying a tool after a transient error is normal and must
keep working; what is never productive is the same tool failing the same way
over and over.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage

logger = logging.getLogger(__name__)

# Substrings that mark a tool result as a failure. The MCP tools return
# {"status": "failed", ...} rather than raising, so an exception check alone
# would see every one of these as a success.
_FAILURE_MARKERS = ('"status": "failed"', '"status":"failed"', "Traceback (most recent")


def _limit() -> int:
    try:
        return max(2, int(os.getenv("REPEATED_TOOL_FAILURE_LIMIT", "4")))
    except ValueError:
        return 4


def _is_failure(content: str) -> bool:
    lowered = content.lower()
    return any(marker.lower() in lowered for marker in _FAILURE_MARKERS)


def _failure_signature(content: str) -> str:
    """Normalise a failure so 'same kind of failure' compares equal.

    Only the identifiers a model varies between attempts are masked: single
    quoted names ('public.user_logins'), escaped double-quoted names inside a
    JSON string (\\"login_timestamp\\"), and numbers. Bare double-quoted spans
    are left alone on purpose — masking those would flatten the surrounding
    JSON keys too, making every failure look identical and tripping the breaker
    on unrelated errors.
    """
    text = content[:400]
    text = re.sub(r"'[^']*'", "'X'", text)
    text = re.sub(r'\\"[^"\\]*\\"', '\\"X\\"', text)
    text = re.sub(r"\d+", "N", text)
    return " ".join(text.split()).lower()


def _message_text(message) -> str:
    """ToolMessage content as text; non-string payloads are JSON-rendered."""
    content = message.content
    if isinstance(content, str):
        return content
    try:
        return json.dumps(content)
    except Exception:
        return str(content)


def _trailing_failure_streak(messages) -> tuple[str | None, int]:
    """(tool name, length) of the run of identical failures ending the thread.

    Any success — or a different tool/error — resets the streak, so only a
    genuine "same call, same error, again" loop reaches the limit.
    """
    streak_tool: str | None = None
    streak_signature: str | None = None
    streak = 0
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        content = _message_text(message)
        tool_name = getattr(message, "name", None) or "<unknown>"

        if not _is_failure(content):
            streak_tool, streak_signature, streak = None, None, 0
            continue

        signature = _failure_signature(content)
        if tool_name == streak_tool and signature == streak_signature:
            streak += 1
        else:
            streak_tool, streak_signature, streak = tool_name, signature, 1
    return streak_tool, streak


class RepeatedToolFailureMiddleware(AgentMiddleware):
    """Stop the run when one tool fails identically N times in a row."""

    def __init__(self, limit: int | None = None) -> None:
        super().__init__()
        self._limit = limit or _limit()

    def after_model(self, state, runtime):  # noqa: ARG002
        streak_tool, streak = _trailing_failure_streak(state.get("messages") or [])
        if streak < self._limit:
            return None

        logger.warning(
            "[REPEATED_TOOL_FAILURE] '%s' failed identically %d times; stopping "
            "the loop so the user gets the error instead of a stall",
            streak_tool,
            streak,
        )
        return {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"STOP calling `{streak_tool}` — it has failed the same "
                        f"way {streak} times in a row, so calling it again with "
                        "another guess will not help.\n\n"
                        "Do ONE of these instead:\n"
                        "1. Use a discovery tool (e.g. `list_tables`) to find "
                        "the correct target rather than guessing.\n"
                        "2. If the failure is a missing configuration or "
                        "permission, stop and tell the user exactly what failed "
                        "and what is needed to fix it.\n\n"
                        "Do not end silently: the user must receive either the "
                        "answer or a clear explanation of the blocker."
                    ),
                }
            ]
        }
