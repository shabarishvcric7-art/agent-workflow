# Source: agentbuilder-be src/engine/supervisor_context_guard.py -- a separate
# copy. Declared difference (test/test_standalone_supervisor_context_guard.py):
# the logger. The store is app.py _supervisor_result_store.
"""The context guard on the workflow supervisor (CONTEXT-MANAGEMENT-GAPS-PLAN BE-3).

A subclass of :class:`~src.engine.context_guard.ContextGuardMiddleware`: the
meter, the size check, overflow recognition, recovery, fail-open and the
readable ending are the guard's. Three things differ on this surface:

* **Where the level lives.** The supervisor sub-graph restarts at every
  hand-off, so the guard's run-scoped channel would start at level 0 on each
  re-entry. The level rides in the per-turn record ``supervisor_turn`` instead,
  as the supervisor's call count does (``SupervisorCallLimitMiddleware``). A new
  user turn resets that record, so a new turn starts at level 0. Only the level
  is kept there; nothing derived from content is, as ``supervisor_turn`` is
  checkpointed.
* **Step 1** also cuts member results. They are the members' final messages,
  not tool results, so the base step 1 does not see them. When the guard
  compacts (``SUPERVISOR_CLEAR_OLD_RESULTS``, default on), the newest
  ``SUPERVISOR_CLEAR_KEEP`` (default 4) stay whole. Each older one is stored,
  then cut to its first 300 characters plus its handle. Under the threshold
  every member result stays whole, exactly as today.
* **Step 2** writes no summary. Hand-offs older than the kept ones collapse to
  one line each, in the guard's untrusted-framed context message. No model
  call is made.

The store is the supervisor's own result store (``_supervisor_result_store``
in the handler: the context behind its ``read_tool_output``). It exists only
when the workflow's ``result_contract`` feature is on. Without it nothing is
readable back, so a cut keeps a note that the rest was not stored.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

from langchain_core.messages import AIMessage

from src.engine.context_guard import (
    ContextGuardMiddleware,
    _SummaryJob,
    _Work,
    turn_start,
)
from src.engine.supervisor_planning import (
    SUPERVISOR_NODE,
    SUPERVISOR_TURN_KEY,
    _flag,
    _int_env,
    message_text,
)
from src.engine import member_report, platform_notes
from src.engine.tool_result_store import READ_TOOL_NAME, ToolResultContext, handle_for
logger = logging.getLogger(__name__)


# Settings live here, not in supervisor_planning: that module must stay
# byte-identical to the standalone app's copy (test_supervisor_planning).
def supervisor_clear_old_results_enabled() -> bool:
    """``SUPERVISOR_CLEAR_OLD_RESULTS`` (default on): when the guard compacts
    a supervisor request, member results older than the newest
    ``SUPERVISOR_CLEAR_KEEP`` are stored and cut. Environment only."""
    return _flag("SUPERVISOR_CLEAR_OLD_RESULTS", True)


def supervisor_clear_keep() -> int:
    """``SUPERVISOR_CLEAR_KEEP`` (default 4, at least 0): member results kept
    whole when the guard compacts a supervisor request."""
    return _int_env("SUPERVISOR_CLEAR_KEEP", 4, 0)

#: supervisor_turn key holding the guard's level for the turn.
TURN_GUARD_KEY = "context_guard"
#: How much of an older member result stays in the request.
MEMBER_RESULT_HEAD_CHARS = 300
#: How much of a collapsed hand-off's result its one line shows.
HANDOFF_LINE_CHARS = 200
_CUT_MARK = "[... member result cut at "


def _pass_on(message: Any) -> str:
    """C-150: a report's cut must not lose the handle its answer is offered
    under; the handle of the cut itself is one no transfer accepts."""
    offered = member_report.offered_handle(message)
    return f' To pass its answer to another agent, use handle "{offered}".' if offered else ""


def _cut_note(total: int, handle: str | None, kept: int, pass_on: str = "") -> str:
    if handle:
        return (
            f"\n{_CUT_MARK}{kept} of {total} characters to fit the "
            f'context window; the full result is stored as handle "{handle}": call '
            f'{READ_TOOL_NAME}(handle="{handle}") to read it.{pass_on}]'
        )
    return (
        f"\n{_CUT_MARK}{kept} of {total} characters to fit the "
        f"context window; the rest was not stored.{pass_on}]"
    )


class SupervisorContextGuardMiddleware(ContextGuardMiddleware):
    """The context guard for the planning supervisor (BE-3)."""

    def __init__(
        self,
        *,
        model_name: str | None = None,
        member_names: Sequence[str] = (),
        result_context: ToolResultContext | None = None,
        clear_old_results: bool = True,
        keep: int = 4,
        **sizing: Any,
    ) -> None:
        # ``sizing``: the context-sizing V2 keywords of ContextGuardMiddleware
        # (room, room_for, summary_max_tokens, primary_model), none by default.
        super().__init__(
            model_name=model_name, result_context=result_context, agent_name=SUPERVISOR_NODE,
            **sizing,
        )
        self._members = frozenset(str(n) for n in member_names if n)
        self._clear_old = bool(clear_old_results)
        self._keep = max(0, int(keep))

    # --------------------------------------------------- the turn record
    def _saved_record(self, state: Any) -> dict:
        turn = (state or {}).get(SUPERVISOR_TURN_KEY)
        record = turn.get(TURN_GUARD_KEY) if isinstance(turn, dict) else None
        level = record.get("level") if isinstance(record, dict) else 0
        return {"level": level if isinstance(level, int) and level > 0 else 0}

    @staticmethod
    def _record(work: _Work) -> dict:
        return {"level": work.level}

    @staticmethod
    def _recorded(saved: dict) -> dict:
        return {"level": int(saved.get("level") or 0)}

    def _record_update(self, state: Any, record: dict) -> dict:
        turn = (state or {}).get(SUPERVISOR_TURN_KEY)
        turn = dict(turn) if isinstance(turn, dict) else {}
        turn[TURN_GUARD_KEY] = dict(record)
        return {SUPERVISOR_TURN_KEY: turn}

    # ------------------------------------------------- member results
    def _is_member_result(self, message: Any) -> bool:
        return (
            isinstance(message, AIMessage)
            and not platform_notes.model_calls(message)
            and getattr(message, "name", None) in self._members
        )

    @staticmethod
    def _member_handle(message: Any, index: int) -> str:
        return handle_for(f"agentres-cut-{getattr(message, 'id', None) or index}")

    def _store_member_result(self, message: Any, index: int, text: str, config: Any) -> str | None:
        if self._context is None:
            return None
        handle = self._member_handle(message, index)
        try:
            scope = self._context.scope(config)
            if self._context.store.get(scope, handle) is None:
                self._context.store.put(scope, handle, text)
        except Exception as exc:  # noqa: BLE001 - cut with the "not stored" note
            logger.warning(
                "[CONTEXT_GUARD] could not store a member result (%s); cutting it unstored",
                type(exc).__name__,
            )
            return None
        return handle

    def _cut_member_results(self, request: Any) -> tuple[Any, int]:
        from src.engine.context_guard import _run_config

        messages = list(request.messages)
        start = turn_start(messages)
        indexes = [
            i for i, m in enumerate(messages)
            if (start is None or i > start) and self._is_member_result(m)
        ]
        older = indexes[: max(0, len(indexes) - self._keep)]
        config = _run_config() if self._context is not None else None
        cut = 0
        for index in older:
            message = messages[index]
            text = message_text(message)
            head, kept = member_report.head(message, text, MEMBER_RESULT_HEAD_CHARS)
            if len(text) <= kept or _CUT_MARK in text:
                continue
            handle = self._store_member_result(message, index, text, config)
            messages[index] = message.model_copy(
                update={"content": head + _cut_note(len(text), handle, kept, _pass_on(message))}
            )
            cut += 1
        if not cut:
            return request, 0
        return request.override(messages=messages), cut

    def _step1(self, request: Any) -> tuple[Any, int]:
        """The guard's own step 1 (the supervisor's tool results: reader
        pages, todo writes), then the member-result cut."""
        request, cleared = super()._step1(request)
        if not self._clear_old:
            return request, cleared
        request, cut = self._cut_member_results(request)
        if cut:
            logger.warning("[CONTEXT_GUARD] supervisor: cut %d older member results", cut)
        return request, cleared + cut

    # ------------------------------------------------------------ step 2
    def _summary_job(self, work: _Work) -> _SummaryJob | None:
        """Hand-offs before the newest kept ones, one line each; no model
        call. None when there is nothing older to collapse."""
        messages = list(work.request.messages)
        start = turn_start(messages)
        if start is None:
            return None
        indexes = [i for i, m in enumerate(messages) if i > start and self._is_member_result(m)]
        keep = max(1, self._keep)  # the newest hand-off always stays whole
        if len(indexes) <= keep:
            return None
        cut = indexes[len(indexes) - keep]
        # Back to the supervisor call that started the oldest kept hand-off,
        # so no tool call is split from its results.
        while cut > start + 1 and not (
            isinstance(messages[cut], AIMessage)
            and messages[cut].tool_calls
            and getattr(messages[cut], "name", None) not in self._members
        ):
            cut -= 1
        old = [(i, messages[i]) for i in range(start + 1, cut) if self._is_member_result(messages[i])]
        if not old:
            return None
        lines = ["Earlier hand-offs this turn, one line each:"]
        for index, message in old:
            first = member_report.one_line(message, message_text(message), HANDOFF_LINE_CHARS)
            handle = (
                self._member_handle(message, index)
                if 'stored as handle "' in message_text(message)
                else None
            )
            stored = f' (full result: handle "{handle}")' if handle else ""
            lines.append(f"- {message.name}: {first}{stored}{_pass_on(message)}")
        return _SummaryJob(
            head=messages[: start + 1],
            tail=messages[cut:],
            boundary=None,
            reuse="\n".join(lines),
        )
