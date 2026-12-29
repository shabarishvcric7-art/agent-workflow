"""Batched clearing of old tool results (C-135, harness flag
``batched_context_clearing``).

Why the clearing before it never fired
    ``context_budget.build_context_editing`` (LangChain's
    ``ContextEditingMiddleware`` + ``ClearToolUsesEdit``, trigger 40k) counts
    only ``request.messages``, four characters per token. The system prompt
    and the tool schemas are not in that list, yet they are most of what the
    provider reports as input: a workflow member that reported 53.5k input
    tokens (18.5k of prompt and tools on its first call) held about 35k in
    messages, and code and diffs run nearer three characters per token than
    four, so the library counted about 26k and never reached 40k. When it did
    fire it logged nothing, so it could not be seen either.
    ``test/test_batched_clearing_c135.py`` reproduces both.

What this does instead
    The size is the whole request as the provider reported it on the run's
    last reply plus an estimate of what was added since
    (``context_guard.measure_request``). Above ``CLEAR_TRIGGER_TOKENS``, and
    only in a run that has already made ``MIN_RUN_CALLS`` model calls, it
    weighs one batch: every older tool result that has a stored handle (the
    newest ``KEEP_RECENT`` are kept). Clearing it frees X tokens on every
    later call but makes the provider write the S tokens after the first
    cleared result to its cache again. The batch is cleared only when X pays
    for that write (``MIN_FREED_OVER_REWRITTEN``); otherwise nothing is
    edited. A cleared result leaves the honest pointer
    (``cleared_placeholder``: what the agent was shown, and the handle).

    The cleared set is kept for the run (run-scoped state, not
    checkpointed) and applied again, byte for byte, on every later call, so
    the cached prefix changes only when a new batch is cleared. The edit is
    request-only: the thread keeps every result.

Any fault is logged and the request goes out as it came (fail open).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Annotated, Any, NotRequired

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import AgentState, ModelResponse, PrivateStateAttr
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.channels.untracked_value import UntrackedValue
from langgraph.types import Command

from src.engine.context_guard import cleared_placeholder, measure_request, turn_start
from src.engine.tool_result_store import (
    HANDLE_METADATA_KEY,
    READ_TOOL_NAME,
    ToolResultContext,
    flatten_content,
    store_tool_message,
)

try:
    from langchain.agents.middleware.types import ExtendedModelResponse
except ImportError:  # pragma: no cover - older langchain: the set is not kept
    ExtendedModelResponse = None

logger = logging.getLogger(__name__)

FLAG = "batched_context_clearing"

#: Clear only above this many tokens of the whole request (prompt, tools,
#: messages): the trigger of the clearing it replaces, now measured right.
CLEAR_TRIGGER_TOKENS = 40_000
#: The newest tool results are never cleared.
KEEP_RECENT = 3
#: Never in a short run: a run (a turn, or a member's hand-off) that has made
#: fewer model calls than this is not edited at all.
MIN_RUN_CALLS = 6
#: A cache write costs about 25 times a cache read (plan C-135).
CACHE_WRITE_OVER_READ = 25
#: Calls over which one clearing must pay for itself: the run is at least
#: MIN_RUN_CALLS long already; a loop that long is taken to run about this
#: many more.
PAYBACK_CALLS = 10
#: Clearing X tokens saves X cache reads on each later call; it costs one
#: write of the S tokens after the first cleared result instead of reading
#: them, (CACHE_WRITE_OVER_READ - 1) x S in read units. It pays within
#: PAYBACK_CALLS calls when X >= (25 - 1) / 10 x S = 2.4 x S. Many small
#: clearings never meet this; one large batch of old results can.
MIN_FREED_OVER_REWRITTEN = (CACHE_WRITE_OVER_READ - 1) / PAYBACK_CALLS
#: And never for less than this many tokens.
MIN_FREED_TOKENS = 10_000
#: A result this short is left: its pointer would be about as long.
MIN_CLEAR_CHARS = 400
EXCLUDE_TOOLS = frozenset({"write_todos", READ_TOOL_NAME})

STATE_KEY = "aos_context_clearing"
_CLEARED_PREFIX = "[Earlier result of "


class ClearingState(AgentState):
    """Run-scoped: ``{"cleared": {tool_call_id: handle}}``."""

    aos_context_clearing: NotRequired[Annotated[dict, UntrackedValue, PrivateStateAttr]]


def _tokens(text: str) -> int:
    return len(text) // 4


def _handle(message: Any) -> str | None:
    handle = (getattr(message, "response_metadata", None) or {}).get(HANDLE_METADATA_KEY)
    return handle if isinstance(handle, str) and handle else None


def _run_config() -> Any:
    try:
        from langgraph.config import get_config

        return get_config()
    except Exception:  # noqa: BLE001 - outside a graph run (tests)
        return None


def _cleared(message: ToolMessage, handle: str) -> ToolMessage:
    metadata = {**(message.response_metadata or {}), HANDLE_METADATA_KEY: handle}
    stub = message.model_copy(update={"response_metadata": metadata})
    return stub.model_copy(update={"content": cleared_placeholder(stub)})


class BatchedClearingMiddleware(AgentMiddleware):
    """Clear old tool results in one large batch, only when it pays (C-135)."""

    state_schema = ClearingState

    def __init__(
        self,
        *,
        result_context: ToolResultContext | None = None,
        agent_name: str | None = None,
        trigger_tokens: int = CLEAR_TRIGGER_TOKENS,
    ) -> None:
        super().__init__()
        self._context = result_context
        self._agent_name = agent_name
        self._trigger = trigger_tokens

    # ------------------------------------------------------------- planning
    def _plan(self, request: Any) -> tuple[Any, dict | None]:
        """(request to send, the run's new cleared set or None if unchanged)."""
        saved = dict(((request.state or {}).get(STATE_KEY) or {}).get("cleared") or {})
        messages = list(request.messages)
        for index, message in enumerate(messages):
            if isinstance(message, ToolMessage) and message.tool_call_id in saved:
                messages[index] = _cleared(message, saved[message.tool_call_id])
        size = measure_request(
            messages, request.system_message, request.tools, agent_name=self._agent_name
        )
        if size.tokens <= self._trigger or self._run_calls(messages) < MIN_RUN_CALLS:
            return self._with(request, messages, saved), None
        batch = self._candidates(messages, saved)
        if not batch:
            return self._with(request, messages, saved), None
        freed = sum(
            _tokens(flatten_content(m.content) or "") - _tokens(cleared_placeholder(m))
            for _, m in batch
        )
        first = batch[0][0]
        rewritten_messages = list(messages[first:])
        positions = {index - first for index, _ in batch}
        rewritten = sum(
            _tokens(cleared_placeholder(m)) if i in positions else _tokens(self._text(m))
            for i, m in enumerate(rewritten_messages)
        )
        if freed < MIN_FREED_TOKENS or freed < MIN_FREED_OVER_REWRITTEN * rewritten:
            logger.info(
                "[CONTEXT_CLEARING] not cleared: %d results would free ~%d tokens and "
                "rewrite ~%d (request ~%d tokens, %s)",
                len(batch), freed, rewritten, size.tokens, size.source,
            )
            return self._with(request, messages, saved), None
        config = _run_config() if self._context is not None else None
        cleared = dict(saved)
        for index, message in batch:
            handle = _handle(message)
            if handle is None:
                # Only a result with no handle is stored (never over one).
                try:
                    text = flatten_content(message.content) or ""
                    handle = store_tool_message(self._context, message, text, config) or None
                except Exception as exc:  # noqa: BLE001 - leave this one
                    logger.warning("[CONTEXT_CLEARING] could not store a result (%s)", type(exc).__name__)
                    handle = None
            if handle is None:
                continue
            messages[index] = _cleared(message, handle)
            cleared[message.tool_call_id] = handle
        if len(cleared) == len(saved):
            return self._with(request, messages, saved), None
        logger.warning(
            "[CONTEXT_CLEARING] cleared %d old tool results in one batch: ~%d tokens freed, "
            "~%d tokens to write to the cache again (request ~%d tokens, %s)",
            len(cleared) - len(saved), freed, rewritten, size.tokens, size.source,
        )
        return request.override(messages=messages), {"cleared": cleared}

    @staticmethod
    def _with(request: Any, messages: list, saved: dict) -> Any:
        return request.override(messages=messages) if saved else request

    @staticmethod
    def _text(message: Any) -> str:
        text = flatten_content(getattr(message, "content", None)) or ""
        if isinstance(message, AIMessage) and message.tool_calls:
            text += str([c.get("args") for c in message.tool_calls])
        return text

    def _run_calls(self, messages: list) -> int:
        start = turn_start(messages)
        return sum(
            1
            for m in messages[(start or 0) :]
            if isinstance(m, AIMessage)
            and (not self._agent_name or not m.name or m.name == self._agent_name)
        )

    def _candidates(self, messages: list, saved: dict) -> list[tuple[int, ToolMessage]]:
        """The older results that can be cleared: not among the newest
        KEEP_RECENT, not excluded or already cleared, long enough, and with a
        handle (or a store to put one in)."""
        results = [(i, m) for i, m in enumerate(messages) if isinstance(m, ToolMessage)]
        older = results[:-KEEP_RECENT] if KEEP_RECENT else results
        batch = []
        for index, message in older:
            if message.tool_call_id in saved or (message.name or "") in EXCLUDE_TOOLS:
                continue
            text = flatten_content(message.content)
            if text is None or text.startswith(_CLEARED_PREFIX) or len(text) <= MIN_CLEAR_CHARS:
                continue
            if _handle(message) is None and self._context is None:
                continue  # never without a handle
            batch.append((index, message))
        return batch

    # ----------------------------------------------------------- the hooks
    def _finish(self, response: Any, record: dict | None) -> Any:
        if record is None or ExtendedModelResponse is None:
            return response
        if isinstance(response, AIMessage):
            response = ModelResponse(result=[response])
        return ExtendedModelResponse(
            model_response=response, command=Command(update={STATE_KEY: record})
        )

    def wrap_model_call(self, request, handler):
        try:
            sent, record = self._plan(request)
        except Exception as exc:  # noqa: BLE001 - fail open
            logger.warning("[CONTEXT_CLEARING] not applied (%s); request sent unchanged", type(exc).__name__)
            return handler(request)
        return self._finish(handler(sent), record)

    async def awrap_model_call(self, request, handler):
        try:
            # Store writes (Redis) must not hold the event loop.
            sent, record = await asyncio.to_thread(self._plan, request)
        except Exception as exc:  # noqa: BLE001 - fail open
            logger.warning("[CONTEXT_CLEARING] not applied (%s); request sent unchanged", type(exc).__name__)
            return await handler(request)
        return self._finish(await handler(sent), record)
