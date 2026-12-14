# Source: agentbuilder-be src/agent_memory/remember.py -- the app's copy. The
# wording (prompt add-on, refusals) and the limits are the platform's
# (test_memory_remember_tool compares them). It differs where the app
# differs: the scope is the app's memory key and the conversation (stored as
# session_key, which the app's recall leaves out); the store is the app's
# SemanticMemoryStore; the app has no test or evaluation runs; and it has no
# memory list or forget route, so SAVED and the tool description do not say
# the user can see or delete a note (a note leaves by the per-scope cap or
# MEMORY_RETENTION_DAYS reads only).
#
# Two app-only rules, both privacy:
# * Opt-in: MEMORY_REMEMBER_TOOL defaults to OFF here (on on the platform),
#   because a person cannot review or remove a note the app saved about them.
#   The deploy never forwards the platform's MEMORY_REMEMBER_TOOL (it is not
#   in BEHAVIOUR_FLAGS_FORWARDED); an operator turns the tool on per app by
#   setting MEMORY_REMEMBER_TOOL=true in that app's own env.
# * Never for the shared external-session user (app.py
#   _EXTERNAL_SESSION_USER_ID): every external integration session has that
#   one id, so a note one caller saved could be recalled for another.
"""The ``remember`` tool: the model saves ONE short note to this user's memory.

Attached with the same reach as ``recall_memory`` (a multi-agent app's
supervisor, or a lone agent, which IS the app; never a member agent), in every
mode that writes long-term memory (``on_demand``, ``always``), only with
``MEMORY_REMEMBER_TOOL`` set on for the app (default OFF in the app) and
never for user 0 or the shared external-session user. A note is one document of the
app's semantic store with ``memory_type = "note"``; dedup and the per-scope
cap apply. The app's recall returns it in LATER conversations.

Limits: 1-600 characters of note, 80 of title, 3 store attempts per turn,
nothing that looks like a credential. The tool never raises into the run.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from src.utility import memory_policy

logger = logging.getLogger(__name__)

REMEMBER_TOOL_NAME = "remember"
MEMORY_SAVED_EVENT = "memory_saved"
NOTE_MEMORY_TYPE = "note"
FLAG = "MEMORY_REMEMBER_TOOL"

MAX_NOTE_CHARS = 600
MAX_TITLE_CHARS = 80
MAX_NOTES_PER_TURN = 3
PREVIEW_CHARS = 120

# The app has no memory list or forget route: unlike the platform, nothing
# here tells the model the user can see or delete a note.
SAVED = "Saved."
DUPLICATE = "Not saved again: this note is already in the user's memory."
UNAVAILABLE = "The note could not be saved right now."
EMPTY = "Not saved: the note is empty."
TOO_LONG = (
    f"Not saved: the note is longer than {MAX_NOTE_CHARS} characters. "
    "Keep one fact per note and write it shorter."
)
TITLE_TOO_LONG = f"Not saved: the title is longer than {MAX_TITLE_CHARS} characters."
LOOKS_LIKE_SECRET = (
    "Not saved: the note looks like it contains a password, token, key or "
    "connection string. Never save credentials to memory."
)
TURN_LIMIT = (
    f"Not saved: at most {MAX_NOTES_PER_TURN} notes can be saved per turn. "
    f"Do not call {REMEMBER_TOOL_NAME} again in this turn."
)

TOOL_DESCRIPTION = (
    "Save ONE short fact to this user's memory so it is available in LATER "
    "conversations with you. Use it only when the user asks you to remember "
    "something, or confirms a decision or preference that will matter later. "
    "Never save passwords, tokens or other secrets, transient task state, or "
    "anything this conversation already holds."
)

PROMPT_ADDON = (
    "## Saving to memory\n"
    f"`{REMEMBER_TOOL_NAME}` saves a note for later conversations with this user. "
    "Save one only when the user asks you to remember something or confirms a "
    "decision or preference that will matter in later conversations; one fact "
    "per note. Never save secrets, transient task state, or what the "
    "conversation already holds."
)


#: The app's default for ``MEMORY_REMEMBER_TOOL``: OFF (the platform's is on).
#: Opt-in per app until the app has a screen where a user can list and forget
#: their notes.
DEFAULT_ENABLED = False

#: The one user id every external integration session of the app shares
#: (app.py ``_EXTERNAL_SESSION_USER_ID``; test_memory_remember_tool checks the
#: two are equal). A note saved under it could be recalled into another
#: caller's conversation, so it never gets the tool.
EXTERNAL_SESSION_USER_ID = 2_000_000_000


def enabled() -> bool:
    """``MEMORY_REMEMBER_TOOL`` (app default false: see DEFAULT_ENABLED)."""
    return memory_policy.env_bool(FLAG, DEFAULT_ENABLED)


@dataclass(frozen=True)
class RememberScope:
    """Where a note is written: set by the chat turn, never the model."""

    user_id: str
    scope_key: str
    conversation_id: str | None = None


def make_remember_scope(
    *, mode: str | None, user_id: Any, scope_key: Any, conversation_id: Any = None
) -> RememberScope | None:
    """A scope when this turn gets the tool (flag on, a mode that writes
    long-term memory, one identifiable person), else None. A scheduled run
    (user 0) has no person to save for; the shared external-session user is
    many people."""
    if not enabled() or mode is None or not memory_policy.writes_semantic(mode):
        return None
    if not user_id or not scope_key:
        return None
    if str(user_id) == str(EXTERNAL_SESSION_USER_ID):
        return None
    return RememberScope(
        user_id=str(user_id),
        scope_key=str(scope_key),
        conversation_id=str(conversation_id) if conversation_id else None,
    )


def note_text(note: str, title: str | None) -> str:
    """What is stored and embedded (and hashed for dedup)."""
    return f"{title}\n{note}" if title else note


def looks_like_secret(text: str) -> bool:
    """True when the app's free-text redactor would change ``text``."""
    from src.utility.security_utils.telemetry_redaction import redact_text

    return redact_text(text) != text


def check(note: Any, title: Any) -> tuple[str, str | None, str | None]:
    """``(note, title, refusal)``: trimmed inputs, or the refusal message."""
    note = str(note or "").strip()
    title = " ".join(str(title).split()) if title else None
    if not note:
        return note, title, EMPTY
    if len(note) > MAX_NOTE_CHARS:
        return note, title, TOO_LONG
    if title and len(title) > MAX_TITLE_CHARS:
        return note, title, TITLE_TOO_LONG
    if looks_like_secret(note) or (title and looks_like_secret(title)):
        return note, title, LOOKS_LIKE_SECRET
    return note, title or None, None


async def save(scope: RememberScope, text: str) -> str:
    """``saved`` / ``duplicate`` / ``failed`` (the store never raises)."""
    from src.agent_memory import SemanticMemoryStore

    return await SemanticMemoryStore().store_note(
        user_id=scope.user_id,
        template_id=scope.scope_key,
        session_key=scope.conversation_id or "",
        text=text,
        conversation_id=scope.conversation_id,
        source="chat",
    )


async def _emit_frame(title: str | None, text: str) -> None:
    try:
        from langchain_core.callbacks.manager import adispatch_custom_event

        await adispatch_custom_event(
            MEMORY_SAVED_EVENT, {"title": title, "preview": text[:PREVIEW_CHARS]}
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.debug("[MEMORY] memory_saved frame not dispatched", exc_info=True)


def build_remember_tool(scope: RememberScope):
    """The ``remember`` tool bound to ``scope``; one per turn."""
    from langchain_core.tools import StructuredTool
    from langgraph.errors import GraphBubbleUp

    attempts = {"count": 0}

    async def remember(note: str, title: str | None = None) -> str:
        try:
            note, title, refusal = check(note, title)
            if refusal:
                return refusal
            if attempts["count"] >= MAX_NOTES_PER_TURN:
                return TURN_LIMIT
            # Reserved before the await: parallel calls cannot pass the limit.
            attempts["count"] += 1
            status = await save(scope, note_text(note, title))
        except (asyncio.CancelledError, GraphBubbleUp):
            raise
        except Exception:
            logger.exception(
                "[MEMORY] remember failed user=%s scope=%s", scope.user_id, scope.scope_key
            )
            return UNAVAILABLE
        logger.info(
            "[MEMORY] remember user=%s scope=%s status=%s",
            scope.user_id,
            scope.scope_key,
            status,
        )
        if status == "saved":
            await _emit_frame(title, note)
            return SAVED
        if status == "duplicate":
            return DUPLICATE
        return UNAVAILABLE

    return StructuredTool.from_function(
        coroutine=remember,
        name=REMEMBER_TOOL_NAME,
        description=TOOL_DESCRIPTION,
    )


def remember_tools(scope: RememberScope | None) -> list:
    """``[remember]`` for a scope, ``[]`` without one. Never raises."""
    if scope is None:
        return []
    try:
        return [build_remember_tool(scope)]
    except Exception:
        logger.warning("[MEMORY] remember tool not attached", exc_info=True)
        return []
