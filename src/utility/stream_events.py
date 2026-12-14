"""Helpers to extract UI-facing signals from LangGraph stream events.

Two deep-thinking signals ride the existing SSE chat stream as dedicated
events so every chat interface can render them distinctly:

- ``todo``     — the plan-then-act checklist from TodoListMiddleware
- ``thinking`` — reasoning-model summary tokens (o-series / gpt-5 family)

Kept dependency-light and pure so it is unit-testable without a live model;
the redaction helpers it imports are pure too.
"""

from __future__ import annotations

import json
from typing import Any

from src.utility.security_utils.secret_response_masking import (
    SECRET_MASK,
    is_secret_field,
)
from src.utility.security_utils.telemetry_redaction import (
    is_identity_field,
    redact,
    redact_text,
    redact_trace_text,
)

# Tool the deep-tier TodoListMiddleware exposes; its calls carry the plan.
TODO_TOOL_NAME = "write_todos"

# SSE frames worth persisting as the run's durable trace. Tokens are
# excluded (the final text lands in agent_response) and usage rides the
# done frame already.
TRACE_EVENTS = {"thinking", "todo", "tool_start", "tool_end"}
TRACE_MAX_EVENTS = 500  # mirror the Redis replay-buffer cap


# Argument names LangGraph injects into a tool call. They are framework
# plumbing, never something the model supplied, and each one is a doorway to
# the whole run: `runtime` carries the checkpointer and the full message
# history, `state` the conversation, `store` the memory backend.
_INJECTED_TOOL_ARGS = frozenset(
    {"runtime", "state", "store", "config", "callbacks", "run_manager"}
)

# The resolved credential set the injector hands code_execution_tool (named
# references rewritten to ``__creds__[...]`` travel their values here). Dropped
# whole: it is nothing but secrets, and the code text beside it is the part a
# reader needs to see.
_CREDENTIAL_TOOL_ARGS = frozenset({"credentials"})

# Wire-frame limits. Size is a UI concern and applies to the published frame
# only: graded runs record the arguments in full, because a judge cannot check
# a claim against evidence it never saw.
_WIRE_TOOL_INPUT_CHARS = 4000
_WIRE_TOOL_INPUT_ITEMS = 50
# Recursion guard, not a privacy control, so it applies to both callers —
# a self-referencing structure would otherwise never bottom out.
_MAX_TOOL_INPUT_DEPTH = 12


def _sanitize_field(key: Any, value: Any, recurse, mask_identity: bool = False) -> Any:
    """One argument of a tool call, masked by name where the name says secret.

    A container under a secret-shaped name is still a container — masking it
    whole would collapse the structure and hide what the tool was asked to do,
    so it recurses and the scalars inside are handled on their own.

    The blankness test is ``is None`` / ``== ""`` rather than
    ``value in (None, "")`` on purpose: the latter runs ``__eq__`` and then
    ``bool()`` on the answer, and a DataFrame, Series or numpy array raises
    "the truth value is ambiguous" there. Tool arguments here carry all three,
    and this runs on every streamed frame.

    ``mask_identity`` also masks identity names (``email``, ``username``):
    on for the published frame, off for the guardian judge and the graded
    evidence, which have to see what the tool was really asked to do.
    """
    if isinstance(value, (dict, list, tuple, set)):
        return recurse(value)
    blank = value is None or (isinstance(value, str) and value == "")
    if blank:
        return recurse(value)
    if is_secret_field(key) or (mask_identity and is_identity_field(key)):
        return SECRET_MASK
    return recurse(value)


def sanitize_tool_input(
    value: Any,
    *,
    max_chars: int | None = None,
    max_items: int | None = None,
    mask_identity: bool = False,
    _depth: int = 0,
) -> Any:
    """Reduce a tool's arguments to JSON-safe data, dropping framework objects.

    A tool_start frame is supposed to carry ``{tool, input}``. It carried far
    more than that: LangGraph injects a ``ToolRuntime`` into the call, the
    frame did ``json.dumps(inp)``, that raised TypeError on the object, and
    the fallback was ``str(inp)`` — which renders the object's repr. The
    2026-08-26 penetration test read Pregel internals, the AsyncRedisSaver
    reference, live memory addresses, thread/checkpoint/task identifiers and
    the entire message history (reasoning content and Anthropic thinking
    signatures included) out of a chat stream.

    So this never falls back to ``str()`` on an arbitrary object. Anything
    that is not plain data becomes a type marker, and the injected argument
    names above are dropped whatever they hold.

    Truncation is off by default: this is the security pass, and it is used on
    the evidence path too, where the arguments are kept whole.

    It also redacts. A tool's arguments are where a connector's resolved
    credential reaches the wire and the stored trace, and only the config API
    read paths had a masker wired into them - so the value the API returns as
    ``__set__`` was published in full on the chat stream and written into
    ``event_chat.trace`` (pentest W3-12). Secret-named fields are masked by
    name; free-text values are matched by shape.
    """

    def _recurse(item: Any) -> Any:
        return sanitize_tool_input(
            item,
            max_chars=max_chars,
            max_items=max_items,
            mask_identity=mask_identity,
            _depth=_depth + 1,
        )

    if isinstance(value, str):
        redacted = redact_trace_text(value) if mask_identity else redact_text(value)
        return redacted[:max_chars] if max_chars else redacted
    if isinstance(value, bool) or value is None or isinstance(value, (int, float)):
        return value
    if _depth >= _MAX_TOOL_INPUT_DEPTH:
        return f"<{type(value).__name__}>"
    if isinstance(value, dict):
        items = list(value.items())
        if max_items:
            items = items[:max_items]
        return {
            str(key): _sanitize_field(key, item, _recurse, mask_identity)
            for key, item in items
            if str(key).lower() not in _INJECTED_TOOL_ARGS
            and str(key).lower() not in _CREDENTIAL_TOOL_ARGS
        }
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        if max_items:
            items = items[:max_items]
        return [_recurse(item) for item in items]
    # Deliberately the type only. repr() is what leaked the run.
    return f"<{type(value).__name__}>"


def serialize_tool_input(value: Any) -> str:
    """``sanitize_tool_input`` rendered, and sized, for the wire.

    json.dumps cannot raise here because the input is already plain data,
    which is the point — the old except-TypeError path was the leak.

    The frame is shown to every reader of the chat and stored in
    ``event_chat.trace``, so identity names are masked here; the tool itself
    is called with the real arguments, which this never touches.
    """
    safe = sanitize_tool_input(
        value,
        max_chars=_WIRE_TOOL_INPUT_CHARS,
        max_items=_WIRE_TOOL_INPUT_ITEMS,
        mask_identity=True,
    )
    if isinstance(safe, str):
        return safe
    return json.dumps(safe)[:_WIRE_TOOL_INPUT_CHARS]


def append_trace_event(trace: list[dict[str, Any]], event: str, data: dict) -> None:
    """Accumulate a durable trace entry for a published SSE frame.

    Consecutive ``thinking`` chunks are coalesced into one entry so the
    stored trace stays one row per reasoning block, not one per token.

    Redacted on the way in rather than on the way out: this list becomes the
    ``event_chat.trace`` JSONB column, and a value that reaches the column is
    readable by anyone with a database connection, whatever the API does with
    it afterwards.
    """
    if event not in TRACE_EVENTS:
        return
    safe = redact(dict(data))
    if event == "thinking" and trace and trace[-1]["event"] == "thinking":
        trace[-1]["data"]["text"] += safe.get("text", "")
        return
    if len(trace) >= TRACE_MAX_EVENTS:
        return
    trace.append({"event": event, "data": safe})

def redact_tool_start_inputs(trace: Any) -> Any:
    """A stored ``event_chat.trace`` with identity names masked in tool inputs.

    For the read path: a trace stored before ``serialize_tool_input`` masked
    identity names still carries them in each ``tool_start`` frame's
    ``input``. Only that field is touched; thinking, plan and tool output are
    the conversation's content and are served as stored. Returns a new list
    and never mutates ``trace`` (it may be a cached row).
    """
    if not isinstance(trace, list):
        return trace
    out = []
    for frame in trace:
        data = frame.get("data") if isinstance(frame, dict) else None
        if (
            isinstance(data, dict)
            and frame.get("event") == "tool_start"
            and data.get("input") is not None
        ):
            value = data["input"]
            if isinstance(value, str):
                value = redact_trace_text(value)
            else:
                value = redact(value, mask_identity=True)
            frame = {**frame, "data": {**data, "input": value}}
        out.append(frame)
    return out


_VALID_STATUS = {"pending", "in_progress", "completed"}
# Content-block types and additional_kwargs keys reasoning models use for
# their thinking summary (varies by provider/version — accept them all).
_REASONING_BLOCK_TYPES = {"reasoning", "thinking", "reasoning_content"}
_REASONING_KWARG_KEYS = ("reasoning_content", "reasoning", "thinking")


def parse_todos(tool_input: Any) -> list[dict[str, str]] | None:
    """Normalise a ``write_todos`` tool input into ``[{content, status}]``.

    Accepts the input as a dict or a JSON string. Returns None when it does
    not look like a todo payload, so callers fall back to a generic chip.
    """
    if isinstance(tool_input, str):
        try:
            tool_input = json.loads(tool_input)
        except (TypeError, ValueError):
            return None
    if not isinstance(tool_input, dict):
        return None
    raw = tool_input.get("todos")
    if not isinstance(raw, list):
        return None

    todos: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        content = item.get("content") or item.get("task") or ""
        status = item.get("status", "pending")
        if status not in _VALID_STATUS:
            status = "pending"
        if content:
            todos.append({"content": str(content), "status": status})
    return todos or None


def _blocks_text(content: Any, wanted_types: set[str]) -> str:
    """Join the text of content blocks whose ``type`` is in wanted_types."""
    if not isinstance(content, list):
        return ""
    parts = []
    for block in content:
        if isinstance(block, dict) and block.get("type") in wanted_types:
            parts.append(block.get("text") or block.get("reasoning") or "")
    return "".join(parts)


def extract_text(chunk: Any) -> str:
    """Assistant-visible text from a streamed chunk (str or block list)."""
    content = getattr(chunk, "content", None)
    if isinstance(content, str):
        return content
    return _blocks_text(content, {"text"})


def extract_reasoning(chunk: Any) -> str:
    """Reasoning/thinking summary text from a streamed chunk, or ''.

    Reasoning models surface their summary either as content blocks or in
    ``additional_kwargs``; both are checked.
    """
    text = _blocks_text(getattr(chunk, "content", None), _REASONING_BLOCK_TYPES)
    if text:
        return text
    kwargs = getattr(chunk, "additional_kwargs", None) or {}
    for key in _REASONING_KWARG_KEYS:
        val = kwargs.get(key)
        if isinstance(val, str) and val:
            return val
    return ""
