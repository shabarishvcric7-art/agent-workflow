# Source: agentbuilder-be src/engine/tool_artifact_cap.py -- a separate copy
# (logger import differs).
"""Keep an oversized ``ToolMessage.artifact`` out of the graph state.

``langchain-mcp-adapters`` builds every MCP tool as ``content_and_artifact``:
the text goes to the model as ``content`` and the server's
``structuredContent`` rides on ``ToolMessage.artifact`` as
``{"structured_content": ...}``. The model never reads ``artifact``, but the
message stays in the agent's ``messages`` channel and LangGraph writes the
whole list into a new checkpoint at every step. On QA one tool's 9 MB
structured result was copied into 37 checkpoints of ~26 MB in one run.

Nothing in this repo reads ``ToolMessage.artifact``: the ``tool_end`` frame,
metrics spans, the HTML artifact frame and the tool-result store all read
``content``. Those callbacks (``on_tool_end``) fire inside the tool call,
before ``wrap_tool_call`` returns, so they still see the original message.

``TOOL_ARTIFACT_MAX_CHARS`` sets the limit (serialized characters, minimum
1000); ``0`` disables the cap.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from typing import Any

from langchain_core.messages import ToolMessage
from langgraph.types import Command


logger = logging.getLogger(__name__)

ARTIFACT_MAX_CHARS_ENV = "TOOL_ARTIFACT_MAX_CHARS"
DEFAULT_ARTIFACT_MAX_CHARS = 100_000
MIN_ARTIFACT_MAX_CHARS = 1_000
DROPPED_MARKER_KEY = "artifact_dropped"


def artifact_max_chars() -> int:
    """The artifact limit from the environment; 0 means no cap.

    An invalid value logs a warning and uses the default: a typo in a manifest
    must never stop a tool call, nor silently turn the cap off.
    """
    raw = os.getenv(ARTIFACT_MAX_CHARS_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_ARTIFACT_MAX_CHARS
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if value == 0:
        return 0
    if value < 0:
        logger.warning(
            "Invalid %s=%r; using the default of %d",
            ARTIFACT_MAX_CHARS_ENV,
            raw,
            DEFAULT_ARTIFACT_MAX_CHARS,
        )
        return DEFAULT_ARTIFACT_MAX_CHARS
    return max(MIN_ARTIFACT_MAX_CHARS, value)


def _serialized_chars(artifact: Any) -> int:
    if isinstance(artifact, str):
        return len(artifact)
    try:
        return len(json.dumps(artifact, default=str, ensure_ascii=False))
    except Exception:  # circular or exotic objects: measure their text
        return len(str(artifact))


def dropped_marker(original_chars: int, max_chars: int) -> dict[str, Any]:
    """What an oversized artifact is replaced with (small, JSON-safe)."""
    return {
        DROPPED_MARKER_KEY: True,
        "reason": "tool artifact too large to keep in the conversation state",
        "original_chars": original_chars,
        "max_chars": max_chars,
    }


def _capped_message(message: ToolMessage, max_chars: int) -> ToolMessage:
    artifact = getattr(message, "artifact", None)
    if artifact is None:
        return message
    size = _serialized_chars(artifact)
    if size <= max_chars:
        return message
    logger.info(
        "[TOOL_ARTIFACT_CAP] tool=%s artifact of %d chars dropped (limit %d)",
        getattr(message, "name", None),
        size,
        max_chars,
    )
    return message.model_copy(update={"artifact": dropped_marker(size, max_chars)})


def _capped_command(command: Command, max_chars: int) -> Command:
    """A Command whose update carries ToolMessages (handoff-style tools)."""
    update = command.update
    if not isinstance(update, dict):
        return command
    messages = update.get("messages")
    if not isinstance(messages, list):
        return command
    capped = [
        _capped_message(m, max_chars) if isinstance(m, ToolMessage) else m
        for m in messages
    ]
    if all(new is old for new, old in zip(capped, messages)):
        return command
    return dataclasses.replace(command, update={**update, "messages": capped})


def cap_tool_artifact(result: Any, max_chars: int) -> Any:
    """``result`` with any artifact above ``max_chars`` replaced by a marker.

    Returns the same object when nothing is capped (or ``max_chars`` is 0);
    never mutates the original.
    """
    if not max_chars:
        return result
    if isinstance(result, ToolMessage):
        return _capped_message(result, max_chars)
    if isinstance(result, Command):
        return _capped_command(result, max_chars)
    return result
