"""Send a cut-off or invalid tool call back to the model instead of ending the turn.

From aos-multiplexer 0.6.0 a tool call whose arguments do not parse is no
longer turned into ``{}``: it lands in ``AIMessage.invalid_tool_calls`` (``id``,
``name``, ``args`` = the raw text, ``error``), and a reply that hit the output
limit carries ``response_metadata["truncated"] = True`` with
``finish_reason == "length"``. The agent loop routes only on ``tool_calls``, so
a reply whose only call was cut off simply ended the turn.

After the model call, when the reply has invalid tool calls and no valid one,
this middleware asks the model once more (an internal message, marked like
the run-to-completion nudges so it is never stored or shown as a user turn)
and jumps back to the model; at most ``max_reasks`` (2) times a run. After
that the turn ends with a ``tool_call_truncated`` notice. A final answer that
was truncated gets an ``answer_truncated`` notice. The invalid call is not
answered with a ToolMessage: the reply is replaced by a copy without it, so
no provider sees a tool call without its result.

Harmless on an older multiplexer, which never sets ``invalid_tool_calls``.
The platform has its own copy in agentbuilder-be ``src/engine/``.

``notes_as_tool_results`` (harness flag, C-17): the instruction answers a
call the app adds to the model's reply (``src.engine.platform_notes``)
instead of arriving as a user-role message.
"""

from __future__ import annotations

import logging
from typing import Annotated, Any, NotRequired

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import AgentState, PrivateStateAttr, hook_config
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.channels.untracked_value import UntrackedValue

from src.engine import platform_notes, turn_notices

logger = logging.getLogger(__name__)

# Same value as run_to_completion / state_trimmer INTERNAL_MESSAGE_KEY.
INTERNAL_MESSAGE_KEY = "aos_internal"


class ToolCallReaskState(AgentState):
    """Run-scoped (not checkpointed) count of re-asks."""

    tool_call_reasks: NotRequired[Annotated[int, UntrackedValue, PrivateStateAttr]]


def _truncated(message: AIMessage) -> bool:
    meta = getattr(message, "response_metadata", None) or {}
    return bool(meta.get("truncated")) or meta.get("finish_reason") == "length"


def _names(invalid: list[dict[str, Any]]) -> list[str]:
    names: list[str] = []
    for call in invalid:
        name = str((call or {}).get("name") or "a tool")
        if name not in names:
            names.append(name)
    return names


class ToolCallReaskMiddleware(AgentMiddleware):
    state_schema = ToolCallReaskState

    def __init__(self, max_reasks: int = 2, *, notes_as_tool_results: bool = False) -> None:
        super().__init__()
        self._max = max(0, max_reasks)
        self._notes_as_tool_results = notes_as_tool_results

    @hook_config(can_jump_to=["model"])
    def after_model(self, state, runtime):
        messages = state.get("messages") or []
        last = messages[-1] if messages else None
        if not isinstance(last, AIMessage) or getattr(last, "tool_calls", None):
            return None
        invalid = list(getattr(last, "invalid_tool_calls", None) or [])
        if not invalid:
            if _truncated(last):
                turn_notices.add(
                    {
                        "code": "answer_truncated",
                        "text": "The answer reached the model's output limit and may be cut off.",
                    }
                )
            return None
        names = ", ".join(f"`{n}`" for n in _names(invalid))
        cut_off = _truncated(last)
        reasks = state.get("tool_call_reasks", 0)
        if reasks >= self._max:
            logger.warning(
                "[TOOL_CALL] %d invalid call(s) to %s after %d re-asks; ending the turn",
                len(invalid),
                names,
                reasks,
            )
            turn_notices.add(
                {
                    "code": "tool_call_truncated",
                    "tools": _names(invalid),
                    "text": (
                        f"The agent's call to {names} was "
                        f"{'cut off at the output limit' if cut_off else 'not valid'} "
                        "and could not be run, so the answer may be incomplete."
                    ),
                }
            )
            return None
        logger.info(
            "[TOOL_CALL] re-ask %d/%d: invalid call(s) to %s (truncated=%s)",
            reasks + 1,
            self._max,
            names,
            cut_off,
        )
        carried = None
        if self._notes_as_tool_results:
            # Same id: the reply is replaced by a copy without the invalid
            # call and with the call that carries the note.
            carried = platform_notes.note_messages(
                last, _reask_result_text(names, cut_off), _REASK_MARK, drop_invalid=True
            )
        return {
            "jump_to": "model",
            "tool_call_reasks": reasks + 1,
            "messages": carried or [
                # Same id: the reply is replaced by a copy without the call.
                last.model_copy(update={"invalid_tool_calls": []}),
                _reask_message(names, cut_off),
            ],
        }

    def before_model(self, state, runtime):
        """The re-ask below, then (C-10) any invalid call nothing answers is
        settled in the same update (platform_notes.with_settled)."""
        return platform_notes.with_settled(
            list(state.get("messages") or []), self._reask_before(state)
        )

    def _reask_before(self, state):
        """Valid and invalid calls in one reply (same rule as the platform's
        InvalidToolCallMiddleware): the valid ones have run; once their
        results are in, the instruction is added (once) before the next
        model call, so the model re-sends the invalid one."""
        messages = state.get("messages") or []
        index = len(messages) - 1
        while index >= 0 and isinstance(messages[index], ToolMessage):
            index -= 1
        if index == len(messages) - 1 or index < 0:
            return None
        if any(platform_notes.is_note_result(m) for m in messages[index + 1:]):
            return None  # the note is already there (C-17)
        source = messages[index]
        invalid = list(getattr(source, "invalid_tool_calls", None) or [])
        if not isinstance(source, AIMessage) or not invalid or not platform_notes.model_calls(source):
            return None
        reasks = state.get("tool_call_reasks", 0)
        if reasks >= self._max:
            return None
        names = ", ".join(f"`{n}`" for n in _names(invalid))
        carried = None
        if self._notes_as_tool_results:
            carried = platform_notes.note_messages(
                source, _reask_result_text(names, _truncated(source)), _REASK_MARK, drop_invalid=True
            )
        return {
            "tool_call_reasks": reasks + 1,
            "messages": carried or [_reask_message(names, _truncated(source))],
        }


_REASK_MARK = "tool_call_reask"


def _reask_message(names: str, cut_off: bool) -> HumanMessage:
    return HumanMessage(
        additional_kwargs={INTERNAL_MESSAGE_KEY: _REASK_MARK},
        content=_reask_text(names, cut_off),
    )


def _reask_result_text(names: str, cut_off: bool) -> str:
    """C-17: the re-ask as a tool result, worded as an outcome (a tool
    result is data in every core protocol, never an instruction)."""
    reason = (
        "were cut off because the reply reached the output limit"
        if cut_off
        else "were not valid JSON"
    )
    hint = (
        " Shorter arguments, or the work split into several smaller calls, fit."
        if cut_off
        else ""
    )
    return (
        f"The call to {names} did not run: its arguments {reason}. "
        "Only a call with complete arguments runs." + hint
    )


def _reask_text(names: str, cut_off: bool) -> str:
    reason = (
        "were cut off because the reply reached the output limit"
        if cut_off
        else "were not valid JSON"
    )
    hint = (
        " Keep the arguments shorter, or split the work into several smaller calls."
        if cut_off
        else ""
    )
    return (
        f"Your call to {names} did not run: its arguments {reason}. "
        "Send the call again with complete arguments." + hint
    )
