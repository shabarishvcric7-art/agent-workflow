"""Platform notes as tool results (harness flag ``notes_as_tool_results``, C-17).

A completion nudge, a wrap-up or a repair note used to reach the model as a
user-role message. That puts platform text in the user's voice, and on the
Responses API the model's earlier reasoning is replayed only after the last
user-role message, so every note threw that reasoning away.

With the flag on, the note answers a call the platform adds to the model's
own reply. The reply is sent again under the same id (``add_messages``
replaces it), with its text and stored reasoning kept and one more tool call,
and the note is that call's ``ToolMessage``. The provider sees a call and its
result, never a result without a call. The call is never run: its name is
:data:`NOTE_TOOL_NAME` and its id starts with :data:`NOTE_ID_PREFIX`, so the
stored thread and the tool lists can leave it out.

A note is worded as the outcome of a check ("these plan items are still
open"), the way a governance denial already comes back as a tool result.

Settling invalid calls (C-10): :class:`InvalidCallSettleMiddleware`, on in
every agent loop, see :func:`settle_invalid_calls`.

Byte-identical copies: agentbuilder-be ``src/engine/platform_notes.py``, the
standalone template's ``src/engine/platform_notes.py`` and the execution
engine's ``app/services/json_to_dag/platform_notes.py``. No project imports,
so one file serves all three.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

logger = logging.getLogger(__name__)

# Same value as state_trimmer.INTERNAL_MESSAGE_KEY: a message the platform
# added, never a user turn.
INTERNAL_MESSAGE_KEY = "aos_internal"

#: Name of the call the platform adds. Never bound as a tool, never run.
NOTE_TOOL_NAME = "aos_platform_check"
#: Every added call's id starts with this.
NOTE_ID_PREFIX = "aos_note_"
#: additional_kwargs key of the Claude client (foundry_anthropic): the
#: reply's raw content blocks, replayed in place of ``tool_calls`` (to keep
#: signed thinking). The added call goes there too, or its result would be a
#: tool_result without its tool_use.
ANTHROPIC_BLOCKS_KEY = "anthropic_content_blocks"
#: additional_kwargs key: the invalid calls :func:`settle_invalid_calls` took
#: off a reply, kept for the readers that ask whether a reply had any.
SETTLED_INVALID_KEY = "aos_settled_invalid_calls"
#: additional_kwargs key on a reply made by a model call with no tools bound
#: (:func:`mark_no_tools`). A note on it is sent the old way: a provider
#: rejects a tool call and its result in a request that defines no tools
#: (Claude: tool_use / tool_result blocks need a tools list).
NO_TOOLS_KEY = "aos_no_tools_bound"
#: Hex characters of the added call's id: prefix + 24 = 33 characters, under
#: the 40 that chat completions allows for ``tool_calls[].id``.
_ID_HEX = 24


def _tool_name(tool: Any) -> Any:
    if isinstance(tool, dict):
        function = tool.get("function")
        return function.get("name") if isinstance(function, dict) else tool.get("name")
    return getattr(tool, "name", None)


def without_reserved_tools(tools: Any) -> list[Any]:
    """``tools`` without one named :data:`NOTE_TOOL_NAME`: that name is the
    platform's own channel, so a builder or MCP tool may never take it (a
    result from such a tool would read as a platform note)."""
    return [tool for tool in tools or [] if _tool_name(tool) != NOTE_TOOL_NAME]


def is_note_call(call: Any) -> bool:
    """A tool call the platform added (name and id prefix both match)."""
    return (
        isinstance(call, dict)
        and call.get("name") == NOTE_TOOL_NAME
        and str(call.get("id") or "").startswith(NOTE_ID_PREFIX)
    )


def is_note_result(message: Any) -> bool:
    """The ``ToolMessage`` that carries a platform note."""
    return isinstance(message, ToolMessage) and str(
        getattr(message, "tool_call_id", "") or ""
    ).startswith(NOTE_ID_PREFIX)


def note_mark(message: Any) -> Any:
    """The note's kind (``completion_nudge``, ``wrap_up``, ...) or None."""
    return (getattr(message, "additional_kwargs", None) or {}).get(INTERNAL_MESSAGE_KEY)


def model_calls(message: Any) -> list[dict[str, Any]]:
    """The tool calls the model itself made (platform notes left out)."""
    return [
        call
        for call in (getattr(message, "tool_calls", None) or [])
        if not is_note_call(call)
    ]


def without_note_calls(message: BaseMessage) -> BaseMessage:
    """``message`` without the calls the platform added (same id)."""
    calls = getattr(message, "tool_calls", None) or []
    if not isinstance(message, AIMessage) or not any(is_note_call(c) for c in calls):
        return message
    update: dict[str, Any] = {"tool_calls": model_calls(message)}
    stashed = (message.additional_kwargs or {}).get(ANTHROPIC_BLOCKS_KEY)
    if isinstance(stashed, list):
        update["additional_kwargs"] = {
            **message.additional_kwargs,
            ANTHROPIC_BLOCKS_KEY: [b for b in stashed if not _is_note_block(b)],
        }
    return message.model_copy(update=update)


def _is_note_block(block: Any) -> bool:
    return (
        isinstance(block, dict)
        and block.get("type") == "tool_use"
        and block.get("name") == NOTE_TOOL_NAME
        and str(block.get("id") or "").startswith(NOTE_ID_PREFIX)
    )


def note_messages(
    reply: Any, text: str, mark: str, *, drop_invalid: bool = False
) -> list[BaseMessage] | None:
    """``[reply with one added call, the note as that call's result]``.

    ``reply`` is the model's message already in state (so it has an id and
    ``add_messages`` replaces it in place). ``drop_invalid`` also clears its
    ``invalid_tool_calls`` (the invalid-call note). ``None`` when ``reply`` is
    not an ``AIMessage`` with an id, or was made with no tools bound
    (:data:`NO_TOOLS_KEY`): the caller then sends the note the old way, as an
    internal human message.
    """
    if not isinstance(reply, AIMessage) or not reply.id:
        return None
    if (reply.additional_kwargs or {}).get(NO_TOOLS_KEY):
        return None
    call_id = f"{NOTE_ID_PREFIX}{uuid.uuid4().hex[:_ID_HEX]}"
    call = {"name": NOTE_TOOL_NAME, "args": {"check": mark}, "id": call_id, "type": "tool_call"}
    update: dict[str, Any] = {"tool_calls": [*(reply.tool_calls or []), call]}
    stashed = (reply.additional_kwargs or {}).get(ANTHROPIC_BLOCKS_KEY)
    if isinstance(stashed, list) and stashed:
        block = {"type": "tool_use", "id": call_id, "name": NOTE_TOOL_NAME, "input": call["args"]}
        update["additional_kwargs"] = {
            **reply.additional_kwargs,
            ANTHROPIC_BLOCKS_KEY: [*stashed, block],
        }
    if drop_invalid:
        update["invalid_tool_calls"] = []
    return [
        reply.model_copy(update=update),
        ToolMessage(
            content=text,
            tool_call_id=call_id,
            name=NOTE_TOOL_NAME,
            additional_kwargs={INTERNAL_MESSAGE_KEY: mark},
        ),
    ]


def mark_no_tools(request: Any, response: Any) -> Any:
    """``response`` (a ``wrap_model_call`` handler's result) with its reply
    marked :data:`NO_TOOLS_KEY` when ``request`` bound no tools; unchanged
    otherwise, and on any error."""
    try:
        if getattr(request, "tools", None):
            return response

        def mark(message: Any) -> Any:
            if not isinstance(message, AIMessage):
                return message
            kwargs = {**(message.additional_kwargs or {}), NO_TOOLS_KEY: True}
            return message.model_copy(update={"additional_kwargs": kwargs})

        if isinstance(response, AIMessage):
            return mark(response)
        inner = getattr(response, "model_response", None)
        target = inner if inner is not None else response
        result = getattr(target, "result", None)
        if isinstance(result, list):
            target.result = [mark(m) for m in result]
    except Exception:  # noqa: BLE001 - an unmarked reply gets today's note
        logger.warning("[PLATFORM_NOTES] could not mark a reply made with no tools", exc_info=True)
    return response


class NoToolsMarkMiddleware(AgentMiddleware):
    """:func:`mark_no_tools` on every model call, for every note sender (the
    completion nudge, the wrap-up, the invalid-call re-ask, the done-check
    gate): a note on a reply made with no tools bound then goes the old way.
    Installed last in the stack (innermost), so it sees the tools the call
    is really made with, after any layer that narrows them. Only where
    notes go as tool results (``notes_as_tool_results``)."""

    def wrap_model_call(self, request, handler):
        return mark_no_tools(request, handler(request))

    async def awrap_model_call(self, request, handler):
        return mark_no_tools(request, await handler(request))


def with_no_tools_mark(middleware: list[Any]) -> list[Any]:
    """``middleware`` with one :class:`NoToolsMarkMiddleware`, last. Never
    raises: on an error the list is returned as it was (logged)."""
    try:
        stack = [m for m in middleware or [] if not isinstance(m, NoToolsMarkMiddleware)]
        return [*stack, NoToolsMarkMiddleware()]
    except Exception:  # noqa: BLE001 - today's stack
        logger.warning("[PLATFORM_NOTES] could not add the no-tools mark", exc_info=True)
        return middleware


def last_reply(messages: list[Any]) -> AIMessage | None:
    """The model reply a note can answer: the last message when it is an
    ``AIMessage`` with no call left unanswered, or the ``AIMessage`` whose
    calls the trailing ``ToolMessage``s answer. ``None`` when a user (or
    internal human) message is last, or a call is still unanswered."""
    index = len(messages) - 1
    while index >= 0 and isinstance(messages[index], ToolMessage):
        index -= 1
    if index < 0 or not isinstance(messages[index], AIMessage):
        return None
    reply = messages[index]
    answered = {
        getattr(m, "tool_call_id", None)
        for m in messages[index + 1:]
        if isinstance(m, ToolMessage)
    }
    if any(c.get("id") not in answered for c in reply.tool_calls or []):
        return None
    return reply


def invalid_calls(message: Any) -> list[Any]:
    """The reply's invalid tool calls, those already settled included."""
    kept = list(getattr(message, "invalid_tool_calls", None) or [])
    settled = (getattr(message, "additional_kwargs", None) or {}).get(SETTLED_INVALID_KEY)
    return kept + list(settled or [])


def settle_invalid_calls(messages: list[Any]) -> list[AIMessage]:
    """Copies (same id) of the replies with an invalid tool call no tool
    result answers, without that call; it moves to
    :data:`SETTLED_INVALID_KEY`.

    The model clients never send an invalid call to the provider. From
    langchain 1.5 the agent loop answers each unanswered one with an error
    tool result before the next model call (and rewrites the stored history
    to add it), so the provider would get a tool result with no call before
    it: an HTTP 400 on chat/completions and on Claude, on that turn and on
    every later one of the thread. Without the call there is nothing to
    answer, and the provider sees what it saw on langchain 1.3. The re-ask
    (or the run's end) has already handled the call by then.
    """
    answered = {
        getattr(m, "tool_call_id", None) for m in messages if isinstance(m, ToolMessage)
    }
    settled = []
    for message in messages:
        if not isinstance(message, AIMessage) or not message.invalid_tool_calls:
            continue
        open_calls = [c for c in message.invalid_tool_calls if c.get("id") not in answered]
        if not open_calls or not message.id:
            continue
        kwargs = dict(message.additional_kwargs or {})
        kwargs[SETTLED_INVALID_KEY] = list(kwargs.get(SETTLED_INVALID_KEY) or []) + open_calls
        settled.append(
            message.model_copy(
                update={
                    "invalid_tool_calls": [c for c in message.invalid_tool_calls if c not in open_calls],
                    "additional_kwargs": kwargs,
                }
            )
        )
    return settled


def with_settled(messages: list[Any], update: dict[str, Any] | None) -> dict[str, Any] | None:
    """``update`` (a ``before_model`` result, or None) plus the settled
    copies of :func:`settle_invalid_calls`, for a hook that already runs
    before every model call: the invalid-call re-ask settles in its own
    ``before_model``, after deciding on its re-ask, so no graph step is
    added. A reply ``update`` already replaces is left to it."""
    replaced = {getattr(m, "id", None) for m in (update or {}).get("messages") or []}
    settled = [m for m in settle_invalid_calls(messages) if m.id not in replaced]
    if not settled:
        return update
    merged = dict(update or {})
    merged["messages"] = [*settled, *(merged.get("messages") or [])]
    return merged


class InvalidCallSettleMiddleware(AgentMiddleware):
    """Before each model call, :func:`settle_invalid_calls` on the thread,
    for a loop with no invalid-call re-ask (the supervisor, an engine step
    without its middleware). Its ``before_model`` comes after any re-ask's
    in the list, so the re-ask still sees the call it answers."""

    def before_model(self, state, runtime):
        return with_settled(list(state.get("messages") or []), None)

    async def abefore_model(self, state, runtime):
        return self.before_model(state, runtime)
