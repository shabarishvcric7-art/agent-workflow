"""The forced final step (harness flag ``forced_final_step``, C-166) and the
second firing of a repeat stopper (``repeat_stopper_retry``, C-19).

Today a run that reaches its model-call limit ends with langchain's
"Model call limits exceeded" message (the supervisor with its own limit
text): no answer. With ``forced_final_step`` on:

- a wrap-up note goes in once, when :data:`WRAP_UP_STEPS` model calls are
  left (the forced one included): under ``notes_as_tool_results`` (C-17) as
  the result of a call the platform adds (:mod:`src.engine.platform_notes`),
  else as an internal human message;
- the last allowed model call runs with ``tool_choice="none"``. The tools stay
  bound, so the request's tool block and the cached prompt prefix do not
  change; only the tool choice does. Every model client accepts ``"none"``:
  the multiplexer's chat and Responses paths pass it through, and the Claude
  client maps it to ``{"type": "none"}`` (the turn token budget already sends
  it, see context_budget.TurnTokenBudgetMiddleware);
- that call's reply (marked :data:`FINAL_STEP_KEY` when it is made) ends the
  run (``jump_to: end`` from the limit's own ``after_model``, which runs
  first), so no nudge, repair or re-ask sends it back to the model. A reply
  that still carries tool calls (a provider that ignored the choice) is
  replaced by its text alone. The answer keeps the call-limit cut marker
  (``aos_turn_cut``, reason ``call_limit``): it is still a run the limit
  stopped, so Continue, the auto-resume and a member's ``partial`` result
  work as they do today. A marker the reply already has (a context-limit
  ending) is kept.

A call with a structured response format is never forced: langchain then
sets the tool choice itself (``any`` under a tool strategy), so the limit
ends that run as today.

With ``repeat_stopper_retry`` on, a repeat stopper (tool loop guard, circuit
breaker) firing a second time in one run gets the same forced step: the next
model call runs with tools off and its reply ends the run. A firing is one
model reply with at least one call a stopper refused (several refused calls
of one reply are one firing).

Nothing here adds a graph step: the limit middleware already has its
``before_model`` and ``after_model`` nodes, and the forced call is a
``wrap_model_call`` change. Both flags off: the limit middleware is
langchain's own, as today.

Copies: agentbuilder-be ``src/engine/final_step.py`` and the standalone
template's ``src/engine/final_step.py`` (byte-identical), and the execution
engine's ``app/services/json_to_dag/final_step.py`` (the platform_notes
import differs).
"""

from __future__ import annotations

import logging
from typing import Any

from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.agents.middleware.types import hook_config
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage

from src.engine import platform_notes

logger = logging.getLogger(__name__)

FLAG = "forced_final_step"
RETRY_FLAG = "repeat_stopper_retry"

#: Same value as state_trimmer.INTERNAL_MESSAGE_KEY.
INTERNAL_MESSAGE_KEY = "aos_internal"
#: Same value as turn_scope.TURN_ANCHOR_KEY (the id that opened the turn).
TURN_ANCHOR_KEY = "aos_turn_anchor"
#: Same values as turn_cut.CUT_MARKER_KEY / REASON_CALL_LIMIT.
CUT_MARKER_KEY = "aos_turn_cut"
REASON_CALL_LIMIT = "call_limit"

#: Model calls left (the forced one included) when the wrap-up note goes in.
WRAP_UP_STEPS = 3
WRAP_UP_MARK = "final_step_wrap_up"

#: additional_kwargs key on the answer a forced step ended the run with.
FINAL_STEP_KEY = "aos_final_step"
REASON_STEP_LIMIT = "step_limit"
REASON_REPEAT_STOP = "repeat_stop"

#: response_metadata key a repeat stopper sets on the result it refused a
#: call with (C-19); the tool loop guard's own "blocked" marker counts too.
STOP_MARK_KEY = "aos_repeat_stop"
_REPEAT_GUARD_KEY = "aos_repeat_guard"

#: additional_kwargs keys a forced answer keeps when the reply has them.
_KEPT_KEYS = (CUT_MARKER_KEY, "engine_stop")

FALLBACK_ANSWER = (
    "I reached the limit of steps for this request before finishing. The work "
    "done so far is above; send a follow-up message to continue."
)


def wrap_up_text(left: int) -> str:
    return (
        f"Step limit near: {left} model calls are left in this turn, and the "
        "last of them runs without tools. Use the remaining tool calls for what "
        "matters most, then give your final answer: what is done, what is still "
        "open and why, and the best result so far."
    )


def wrap_up_result_text(left: int) -> str:
    return (
        f"Step limit check: {left} model calls are left in this turn; the last "
        "of them runs without tools. The final answer gives what is done, what "
        "is still open and why, and the best result so far."
    )


# --------------------------------------------------------------- run scope
def run_messages(messages: list[Any], anchor: Any = None) -> list[Any]:
    """The messages of the current run: after the anchor (the id that opened
    the turn) when it is there, else after the last human message that is
    not an internal note."""
    if anchor:
        for index in range(len(messages) - 1, -1, -1):
            if getattr(messages[index], "id", None) == anchor:
                return messages[index + 1:]
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, HumanMessage) and not (
            message.additional_kwargs or {}
        ).get(INTERNAL_MESSAGE_KEY):
            return messages[index + 1:]
    return messages


def is_stopper_result(message: Any) -> bool:
    """A tool result a repeat stopper refused the call with."""
    if not isinstance(message, ToolMessage):
        return False
    metadata = getattr(message, "response_metadata", None) or {}
    return bool(metadata.get(STOP_MARK_KEY)) or metadata.get(_REPEAT_GUARD_KEY) == "blocked"


def stopper_firings(messages: list[Any], anchor: Any = None) -> int:
    """How many model replies of the run had a call a repeat stopper refused."""
    replies: set[Any] = set()
    owner: dict[Any, int] = {}
    scoped = run_messages(list(messages or []), anchor)
    for index, message in enumerate(scoped):
        if isinstance(message, AIMessage):
            for call in message.tool_calls or []:
                owner[call.get("id")] = index
        elif is_stopper_result(message):
            replies.add(owner.get(message.tool_call_id, ("orphan", message.tool_call_id)))
    return len(replies)


def state_firings(state: Any) -> int:
    """:func:`stopper_firings` of a graph state (dict)."""
    state = state or {}
    return stopper_firings(list(state.get("messages") or []), state.get(TURN_ANCHOR_KEY))


# ------------------------------------------------------------------ policy
def _text_content(content: Any) -> Any:
    """``content`` with only its text (no reasoning, no tool_use blocks)."""
    if isinstance(content, str):
        return content
    blocks: list[Any] = []
    for block in content or []:
        if isinstance(block, str):
            blocks.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            blocks.append({k: v for k, v in block.items() if k in ("type", "text", "annotations")})
    return blocks


def _has_text(content: Any) -> bool:
    if isinstance(content, str):
        return bool(content.strip())
    return any(
        (block if isinstance(block, str) else str(block.get("text") or "")).strip()
        for block in content or []
        if isinstance(block, (str, dict))
    )


class FinalStep:
    """When a model call is forced to answer, and what the forced reply
    becomes. ``limit_on``: ``forced_final_step``; ``repeat_on``:
    ``repeat_stopper_retry``. ``count_key``: the state key holding the model
    calls made so far (langchain's ``run_model_call_count``)."""

    def __init__(
        self,
        *,
        run_limit: int,
        limit_on: bool = False,
        repeat_on: bool = False,
        notes_as_tool_results: bool = False,
        wrap_up_steps: int = WRAP_UP_STEPS,
        count_key: str = "run_model_call_count",
    ) -> None:
        self.run_limit = int(run_limit or 0)
        self.limit_on = bool(limit_on)
        self.repeat_on = bool(repeat_on)
        self.notes_as_tool_results = bool(notes_as_tool_results)
        self.wrap_up_steps = max(2, int(wrap_up_steps))
        self.count_key = count_key

    @property
    def active(self) -> bool:
        return self.limit_on or self.repeat_on

    def _count(self, state: Any) -> int:
        try:
            return int((state or {}).get(self.count_key) or 0)
        except (TypeError, ValueError):
            return 0

    def forced_reason(self, state: Any) -> str | None:
        """Why the next model call (made with ``state``) must answer, or None.
        The limit: when it is the last call the limit allows (a limit of 1
        is left alone: its only call keeps its tools)."""
        try:
            if (
                self.limit_on
                and self.run_limit >= 2
                and self._count(state) >= self.run_limit - 1
            ):
                return REASON_STEP_LIMIT
            if self.repeat_on and state_firings(state) >= 2:
                return REASON_REPEAT_STOP
        except Exception:  # noqa: BLE001 - never break a model call
            logger.warning("[FINAL_STEP] could not decide; today's path", exc_info=True)
        return None

    # ---------------------------------------------------------- the call
    def _call_reason(self, request: Any) -> str | None:
        if getattr(request, "response_format", None) is not None:
            return None
        return self.forced_reason(getattr(request, "state", None))

    def _forced(self, request: Any, reason: str) -> Any:
        """``request`` with ``tool_choice="none"`` (tools stay bound; the
        messages are not touched)."""
        if not getattr(request, "tools", None):
            return request
        logger.info(
            "[FINAL_STEP] %s: model call %d of %d runs with tool_choice none",
            reason,
            self._count(request.state) + 1,
            self.run_limit,
        )
        return request.override(tool_choice="none")

    def call(self, request: Any, handler: Any) -> Any:
        """``wrap_model_call``: a forced call runs with tool_choice none and
        its reply is marked; any other call is today's."""
        try:
            reason = self._call_reason(request)
            forced = self._forced(request, reason) if reason else None
        except Exception:  # noqa: BLE001 - never break a model call
            logger.warning("[FINAL_STEP] could not force the call; today's path", exc_info=True)
            reason = forced = None
        if reason is None:
            return handler(request)
        return _marked(handler(forced), reason)

    async def acall(self, request: Any, handler: Any) -> Any:
        try:
            reason = self._call_reason(request)
            forced = self._forced(request, reason) if reason else None
        except Exception:  # noqa: BLE001
            logger.warning("[FINAL_STEP] could not force the call; today's path", exc_info=True)
            reason = forced = None
        if reason is None:
            return await handler(request)
        return _marked(await handler(forced), reason)

    # ------------------------------------------------------- the wrap-up
    def wrap_up_update(self, state: Any) -> dict[str, Any] | None:
        """The wrap-up note, once, when :attr:`wrap_up_steps` or fewer calls
        are left (``>=`` on the count: a step that adds several calls, as a
        resumed supervisor turn does, can pass the exact count), and not when
        the next call is already the forced one."""
        if not self.limit_on or self.run_limit <= self.wrap_up_steps:
            return None
        try:
            count = self._count(state)
            if count < self.run_limit - self.wrap_up_steps or count >= self.run_limit - 1:
                return None
            messages = list((state or {}).get("messages") or [])
            if any(
                (getattr(m, "additional_kwargs", None) or {}).get(INTERNAL_MESSAGE_KEY)
                == WRAP_UP_MARK
                for m in run_messages(messages, (state or {}).get(TURN_ANCHOR_KEY))
            ):
                return None
            left = self.run_limit - count
            carried = None
            if self.notes_as_tool_results:
                carried = platform_notes.note_messages(
                    platform_notes.last_reply(messages), wrap_up_result_text(left), WRAP_UP_MARK
                )
            logger.info("[FINAL_STEP] wrap-up note: %d model calls left", left)
            return {
                "messages": carried
                or [
                    HumanMessage(
                        content=wrap_up_text(left),
                        additional_kwargs={INTERNAL_MESSAGE_KEY: WRAP_UP_MARK},
                    )
                ]
            }
        except Exception:  # noqa: BLE001
            logger.warning("[FINAL_STEP] wrap-up note not sent", exc_info=True)
            return None

    # -------------------------------------------------------- the ending
    def finish(
        self,
        state: Any,
        update: dict[str, Any] | None,
        *,
        fallback: str = FALLBACK_ANSWER,
        extra_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """``update`` (the limit's own after_model result) plus, after a
        forced call (its reply carries :data:`FINAL_STEP_KEY`), the end of
        the run with that reply as its answer."""
        try:
            messages = list((state or {}).get("messages") or [])
            # The reply this call made: the last AI message (an earlier
            # after_model hook may have put a note after it).
            at = next(
                (i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], AIMessage)),
                None,
            )
            reply = messages[at] if at is not None else None
            mark = (getattr(reply, "additional_kwargs", None) or {}).get(FINAL_STEP_KEY)
            if not isinstance(reply, AIMessage) or not isinstance(mark, dict):
                return update
            reason = mark.get("reason")
            merged = dict(update or {})
            merged["jump_to"] = "end"
            kwargs: dict[str, Any] = {FINAL_STEP_KEY: {"reason": reason}}
            if reason == REASON_STEP_LIMIT:
                kwargs[CUT_MARKER_KEY] = {"reason": REASON_CALL_LIMIT}
                kwargs.update(extra_kwargs or {})
            existing = dict(reply.additional_kwargs or {})
            # A marker the reply already has (a context-limit ending) wins.
            kwargs.update({k: existing[k] for k in _KEPT_KEYS if k in existing})
            removed: list[Any] = []
            if reply.tool_calls or not _has_text(reply.content):
                # Results already given to the calls dropped here (a note an
                # earlier hook answered one with) go too: no orphan result.
                call_ids = {c.get("id") for c in reply.tool_calls or []}
                removed = [
                    RemoveMessage(id=m.id)
                    for m in messages[at + 1:]
                    if isinstance(m, ToolMessage) and m.tool_call_id in call_ids and m.id
                ]
                content = _text_content(reply.content)
                answer = AIMessage(
                    content=content if _has_text(content) else fallback,
                    id=reply.id,
                    name=reply.name,
                    response_metadata=reply.response_metadata,
                    usage_metadata=reply.usage_metadata,
                    additional_kwargs=kwargs,
                )
            else:
                answer = reply.model_copy(update={"additional_kwargs": {**existing, **kwargs}})
            merged["messages"] = [*(merged.get("messages") or []), *removed, answer]
            logger.info("[FINAL_STEP] %s: the run ends with the forced answer", reason)
            return merged
        except Exception:  # noqa: BLE001
            logger.warning("[FINAL_STEP] could not end the run; today's path", exc_info=True)
            return update


def _marked(response: Any, reason: str) -> Any:
    """The handler's response with its reply marked as the forced answer."""

    def mark(message: Any) -> Any:
        if not isinstance(message, AIMessage):
            return message
        kwargs = {**(message.additional_kwargs or {}), FINAL_STEP_KEY: {"reason": reason}}
        return message.model_copy(update={"additional_kwargs": kwargs})

    try:
        if isinstance(response, AIMessage):
            return mark(response)
        inner = getattr(response, "model_response", None)
        target = inner if inner is not None else response
        result = getattr(target, "result", None)
        if isinstance(result, list):
            target.result = [mark(m) for m in result]
    except Exception:  # noqa: BLE001 - an unmarked reply ends as today
        logger.warning("[FINAL_STEP] reply not marked", exc_info=True)
    return response


class FinalStepCallLimitMiddleware(ModelCallLimitMiddleware):
    """langchain's ModelCallLimitMiddleware plus :class:`FinalStep`: the
    wrap-up note from its ``before_model``, the forced call in
    ``wrap_model_call`` and the end of the run from its ``after_model``.
    Used in place of ModelCallLimitMiddleware when either flag is on."""

    def __init__(
        self,
        *,
        run_limit: int,
        limit_on: bool = False,
        repeat_on: bool = False,
        notes_as_tool_results: bool = False,
        exit_behavior: str = "end",
    ) -> None:
        super().__init__(run_limit=run_limit, exit_behavior=exit_behavior)
        self.final_step = FinalStep(
            run_limit=run_limit,
            limit_on=limit_on,
            repeat_on=repeat_on,
            notes_as_tool_results=notes_as_tool_results,
        )

    # An override loses the parent's hook_config: re-declared on each.
    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime):
        ended = super().before_model(state, runtime)
        if ended:
            return ended
        return self.final_step.wrap_up_update(state)

    @hook_config(can_jump_to=["end"])
    async def abefore_model(self, state, runtime):
        return self.before_model(state, runtime)

    def wrap_model_call(self, request, handler):
        return self.final_step.call(request, handler)

    async def awrap_model_call(self, request, handler):
        return await self.final_step.acall(request, handler)

    @hook_config(can_jump_to=["end"])
    def after_model(self, state, runtime):
        return self.final_step.finish(state, super().after_model(state, runtime))

    @hook_config(can_jump_to=["end"])
    async def aafter_model(self, state, runtime):
        return self.after_model(state, runtime)


def call_limit_middleware(
    *,
    run_limit: int,
    limit_on: bool,
    repeat_on: bool,
    notes_as_tool_results: bool = False,
) -> ModelCallLimitMiddleware:
    """langchain's limit (both flags off, exactly as today) or
    :class:`FinalStepCallLimitMiddleware`."""
    if not (limit_on or repeat_on):
        return ModelCallLimitMiddleware(run_limit=run_limit, exit_behavior="end")
    return FinalStepCallLimitMiddleware(
        run_limit=run_limit,
        limit_on=limit_on,
        repeat_on=repeat_on,
        notes_as_tool_results=notes_as_tool_results,
    )
