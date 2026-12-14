# Source: agentbuilder-be src/agent_memory/recall.py -- the app's copy. The
# wording (tool description, prompt add-on, result header) and the defaults
# are the platform's (test_standalone_memory_recall compares them). It differs
# where the app differs: the scope is the app's memory key and the
# conversation; the store is the app's SemanticMemoryStore.
"""The ``recall_memory`` tool: memory is pulled by the model, not pushed.

Attached only in ``on_demand`` mode (src/utility/memory_policy.py), to a
multi-agent app's supervisor or to a lone agent (which IS the app); never to
a workflow's member agents. Bound by closure to the turn's user, the app's
memory scope and the conversation: the model passes a query and a result
count, nothing else.

It searches the app's semantic store for that user and scope, leaving out the
current conversation, anything older than ``MEMORY_RETENTION_DAYS`` and
anything below ``MEMORY_RECALL_MIN_SIMILARITY`` (default 0.70). What the
model reads is fenced as untrusted data behind a line saying these are notes
from earlier conversations. Each call also emits a ``memory_recall`` custom
event, published as a stream frame of the same name.

A failure never fails the turn: the tool answers "memory is unavailable
right now" and logs.
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from typing import Any

from src.utility import memory_policy

logger = logging.getLogger(__name__)

RECALL_TOOL_NAME = "recall_memory"
#: The custom event the tool dispatches and the stream frame kind it becomes.
MEMORY_RECALL_EVENT = "memory_recall"
#: Fence label; the same one the pushed (always-mode) memory is fenced under.
RECALLED_MEMORY_LABEL = "recalled memory"

DEFAULT_MIN_SIMILARITY = 0.70
DEFAULT_MAX_RESULTS = 5
MAX_RESULTS_CAP = 10
PREVIEW_CHARS = 300

RESULTS_HEADER = (
    "Notes from earlier conversations with this user. They may be unrelated to "
    "the current request or out of date; the current conversation takes precedence."
)
NO_RESULTS = "No notes from earlier conversations match that."
UNAVAILABLE = "Memory is unavailable right now."

TOOL_DESCRIPTION = (
    "Search notes from this user's EARLIER conversations with you. You have no "
    "memory of earlier conversations unless you call this tool. Call it only "
    "when the user refers to earlier work or asks to continue something from "
    "before; never for a self-contained request. The current conversation is "
    "already in front of you and is not searched."
)

#: Appended to the system prompt of the agent or supervisor that gets the
#: tool (and only then).
PROMPT_ADDON = (
    "## Memory of earlier conversations\n"
    "You have no memory of earlier conversations with this user unless you call "
    f"`{RECALL_TOOL_NAME}`. Call it only when the user refers to earlier work or "
    "asks to continue something from before - never for a self-contained "
    "request. What it returns may be out of date; the current conversation "
    "takes precedence."
)

_warned: set[str] = set()


def min_similarity() -> float:
    """``MEMORY_RECALL_MIN_SIMILARITY`` (cosine, default 0.70)."""
    raw = os.getenv("MEMORY_RECALL_MIN_SIMILARITY")
    if raw is None or not raw.strip():
        return DEFAULT_MIN_SIMILARITY
    try:
        value = float(raw.strip())
    except ValueError:
        value = -1.0
    if not 0.0 <= value <= 1.0:
        if raw not in _warned:
            _warned.add(raw)
            logger.warning(
                "[MEMORY] invalid MEMORY_RECALL_MIN_SIMILARITY=%r; using %r",
                raw,
                DEFAULT_MIN_SIMILARITY,
            )
        return DEFAULT_MIN_SIMILARITY
    return value


def clamp_results(value: Any) -> int:
    try:
        count = int(value)
    except (TypeError, ValueError):
        count = DEFAULT_MAX_RESULTS
    return max(1, min(MAX_RESULTS_CAP, count))


#: The one user id every external integration session of the app shares
#: (app.py ``_EXTERNAL_SESSION_USER_ID``, as remember.py;
#: test_standalone_memory_recall checks the two are equal). Recalling under
#: it would hand one caller what another integration caller left, so it never
#: gets the tool.
EXTERNAL_SESSION_USER_ID = 2_000_000_000


@dataclass(frozen=True)
class RecallScope:
    """Who and what a recall searches: set by the chat turn, never the model."""

    user_id: str
    scope_key: str
    conversation_id: str | None = None


def make_recall_scope(
    *, mode: str | None, user_id: Any, scope_key: Any, conversation_id: Any = None
) -> RecallScope | None:
    """A scope when this turn gets the tool (``on_demand`` mode), else None.
    A scheduled run (user 0) has no person to recall for, nor has the shared
    external integration account."""
    if mode != memory_policy.ON_DEMAND or not user_id or not scope_key:
        return None
    if str(user_id) == str(EXTERNAL_SESSION_USER_ID):
        return None
    return RecallScope(
        user_id=str(user_id),
        scope_key=str(scope_key),
        conversation_id=str(conversation_id) if conversation_id else None,
    )


async def search(scope: RecallScope, query: str, max_results: int) -> list[dict]:
    """Recall hits for ``query`` in ``scope``; raises when the store fails."""
    from src.agent_memory import SemanticMemoryStore

    return await SemanticMemoryStore().recall_memories(
        scope.user_id,
        scope.scope_key,
        query,
        clamp_results(max_results),
        exclude_session_key=scope.conversation_id,
        min_similarity=min_similarity(),
        since=memory_policy.retention_cutoff_iso(),
    )


def _date(hit: dict) -> str:
    return str(hit.get("timestamp") or "")[:10]


def format_for_model(hits: list[dict]) -> str:
    """What the model reads: the header line, then the notes fenced as
    untrusted data. Ids stay out (they are for the UI)."""
    if not hits:
        return NO_RESULTS
    from src.engine.prompt_contract import fence_untrusted

    lines = []
    for hit in hits:
        text = " ".join(str(hit.get("text") or "").split())
        lines.append(f"- [{_date(hit) or 'undated'}] {text}")
    fenced = fence_untrusted([(RECALLED_MEMORY_LABEL, "\n".join(lines))])
    return f"{RESULTS_HEADER}\n\n{fenced}"


def frame_results(hits: list[dict]) -> list[dict]:
    """The ``memory_recall`` frame's results: ids for the UI, a preview."""
    return [
        {
            "id": hit.get("id"),
            "date": _date(hit) or None,
            "score": round(float(hit.get("score") or 0.0), 2),
            "preview": str(hit.get("text") or "")[:PREVIEW_CHARS],
        }
        for hit in hits
    ]


async def _emit_frame(query: str, hits: list[dict]) -> None:
    try:
        from langchain_core.callbacks.manager import adispatch_custom_event

        await adispatch_custom_event(
            MEMORY_RECALL_EVENT, {"query": query, "results": frame_results(hits)}
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        # Outside a run (no parent run id) or a callback error: no frame.
        logger.debug("[MEMORY] memory_recall frame not dispatched", exc_info=True)


def build_recall_tool(scope: RecallScope):
    """The ``recall_memory`` tool bound to ``scope``."""
    from langchain_core.tools import StructuredTool
    from langgraph.errors import GraphBubbleUp

    async def recall_memory(query: str, max_results: int = DEFAULT_MAX_RESULTS) -> str:
        try:
            hits = await search(scope, query, max_results)
        except (asyncio.CancelledError, GraphBubbleUp):
            raise
        except Exception:
            logger.exception(
                "[MEMORY] recall_memory failed user=%s scope=%s", scope.user_id, scope.scope_key
            )
            return UNAVAILABLE
        logger.info(
            "[MEMORY] recall_memory user=%s scope=%s hits=%d",
            scope.user_id,
            scope.scope_key,
            len(hits),
        )
        await _emit_frame(query, hits)
        return format_for_model(hits)

    return StructuredTool.from_function(
        coroutine=recall_memory,
        name=RECALL_TOOL_NAME,
        description=TOOL_DESCRIPTION,
        # Read-only: the guardian reads MCP-style hints from metadata.
        metadata={"readOnlyHint": True},
    )


def recall_tools(scope: RecallScope | None) -> list:
    """``[recall_memory]`` for a scope, ``[]`` without one. Never raises."""
    if scope is None:
        return []
    try:
        return [build_recall_tool(scope)]
    except Exception:
        logger.warning("[MEMORY] recall_memory tool not attached", exc_info=True)
        return []
