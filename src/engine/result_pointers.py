"""Honest result pointers and one size limit per step (C-167).

Harness flag ``honest_result_pointers``. Two parts:

What the agent was shown
    The tool-output clamp stamps every result it passes on with what the
    model was shown of it (``SHOWN_METADATA_KEY``: shown and total
    characters). When the result is later cut or cleared from the request,
    the pointer left behind says so: "you read it in full" or "you were shown
    N of M characters", plus the handle to read more. An agent that meets a
    bare "cleared" marker decides it never read the result and reads it all
    again (a bare pointer cost 1.09M tokens in one measured run).
    ``context_budget.cleared_placeholder`` reads the stamp; without one (flag
    off) its text is today's, byte for byte.

One size limit per step (``StepResultBudgetMiddleware``)
    The results of one model step (parallel tool calls) share one character
    budget. Before the next model call, a step whose results together exceed
    it has its largest results cut to head + tail + the stored handle, the
    smaller ones kept whole (a deterministic split: every result under the
    fair share passes whole, the rest share what is left). The cut is written
    into the thread once, under the message's own id, so every later call
    sends the same bytes (the prompt cache holds); the full text stays in the
    tool-result store. The budget is never smaller than the single-result
    clamp, so a step with one call is unchanged. A cut whose full text the
    store could not keep as configured (Redis down: only this pod's copy) is
    not written into the thread: it is applied to each model request this
    process sends, and the thread keeps the whole result.

Any fault is logged and the step is left as it was (fail open).
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, ToolMessage

from src.engine.tool_result_store import (
    HANDLE_METADATA_KEY,
    READ_TOOL_NAME,
    ToolResultContext,
    flatten_content,
    handle_for,
)

logger = logging.getLogger(__name__)

FLAG = "honest_result_pointers"

#: response_metadata key: {"shown": characters the model was shown,
#: "total": characters of the whole result}. Read by
#: ``context_budget.cleared_placeholder`` (which spells the key out, so the
#: standalone app's copy of that function needs no import).
SHOWN_METADATA_KEY = "aos_result_shown"

#: The characters all results of one step may take together. 2.5 times the
#: store's 40k clamp: two or three large results of a step still pass whole;
#: ten parallel fetches of 39k each (390k characters, about 100k tokens) no
#: longer enter the context in one step.
STEP_BUDGET_CHARS = 100_000
#: A cut result keeps at least this much, however many results the step had.
MIN_SHARE_CHARS = 2_000
#: Of a cut result's share, the head takes this part and the tail the rest.
HEAD_SHARE = 0.75
#: Cuts applied to requests only (their full text is not kept in Redis),
#: remembered per process by message id: at most this many.
REQUEST_ONLY_CUTS = 512


def shown_stamp(shown: int, total: int) -> dict[str, int]:
    return {"shown": int(max(0, min(shown, total))), "total": int(max(0, total))}


def stamped(metadata: Any) -> tuple[int, int] | None:
    """(shown, total) recorded on a result's response_metadata, or None."""
    value = (metadata or {}).get(SHOWN_METADATA_KEY) if isinstance(metadata, dict) else None
    if not isinstance(value, dict):
        return None
    shown, total = value.get("shown"), value.get("total")
    if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in (shown, total)):
        return None
    return min(shown, total), total


def shown_words(shown: int, total: int) -> str:
    """'read in full (M characters)' or 'shown N of M characters'."""
    if shown >= total:
        return f"read in full ({total} characters)"
    return f"shown {shown} of {total} characters"


def allocate(sizes: Sequence[int], budget: int) -> list[int | None]:
    """Each result's share of ``budget``: None = whole. Results at or under
    the fair share of what is left pass whole, smallest first; the others
    split the rest evenly (at least ``MIN_SHARE_CHARS`` each)."""
    shares: list[int | None] = [None] * len(sizes)
    if sum(sizes) <= budget:
        return shares
    order = sorted(range(len(sizes)), key=lambda i: (sizes[i], i))
    remaining, left = budget, len(sizes)
    for position, index in enumerate(order):
        fair = remaining // left
        if sizes[index] <= fair:
            remaining -= sizes[index]
            left -= 1
            continue
        share = max(MIN_SHARE_CHARS, remaining // left)
        for rest in order[position:]:
            shares[rest] = share if sizes[rest] > share else None
        break
    return shares


def head_and_tail(text: str, share: int) -> tuple[str, str]:
    head = int(share * HEAD_SHARE)
    tail = max(0, share - head)
    return text[:head], (text[len(text) - tail :] if tail else "")


def step_cut_notice(shown: int, total: int, head: int, tail: int, handle: str | None) -> str:
    where = (
        f'The full output is stored as handle "{handle}": call {READ_TOOL_NAME}'
        f'(handle="{handle}", query="text") for the matching lines, or page through '
        "it. Do NOT re-run this tool call to get the rest."
        if handle
        else "The rest was not kept: fetch less at a time (pagination, filters) if you need it."
    )
    return (
        f"[RESULTS OF ONE STEP SHARE ONE SIZE LIMIT: of this result you were "
        f"{shown_words(shown, total)} (the first {head} and the last {tail}). {where}]"
    )


def _text_only(content: Any) -> bool:
    if isinstance(content, str):
        return True
    return isinstance(content, list) and all(
        isinstance(b, str) or (isinstance(b, dict) and isinstance(b.get("text"), str))
        for b in content
    )


def _run_config() -> Any:
    try:
        from langgraph.config import get_config

        return get_config()
    except Exception:  # noqa: BLE001 - outside a graph run (tests)
        return None


class StepResultBudgetMiddleware(AgentMiddleware):
    """One character budget for the results of one model step (C-167)."""

    def __init__(
        self,
        *,
        result_context: ToolResultContext | None = None,
        budget_chars: int = STEP_BUDGET_CHARS,
        min_budget_chars: int = 0,
    ) -> None:
        super().__init__()
        self._context = result_context
        # Never below the single-result clamp: a one-call step is unchanged.
        self._budget = max(int(budget_chars), int(min_budget_chars or 0), MIN_SHARE_CHARS)
        # Message id -> (the thread's full content, the cut sent instead).
        self._request_only: OrderedDict[str, tuple[Any, ToolMessage]] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def budget(self) -> int:
        return self._budget

    def before_model(self, state, runtime):
        try:
            return self._cut_last_step(list((state or {}).get("messages") or []))
        except Exception as exc:  # noqa: BLE001 - fail open: the step goes as it is
            logger.warning("[STEP_BUDGET] not applied (%s); step sent unchanged", type(exc).__name__)
            return None

    async def abefore_model(self, state, runtime):
        import asyncio

        # Store reads and writes (Redis) must not hold the event loop.
        return await asyncio.to_thread(self.before_model, state, runtime)

    def _cut_last_step(self, messages: list) -> dict | None:
        step = self._last_step(messages)
        if len(step) < 2:
            return None
        texts = [flatten_content(m.content) or "" for m in step]
        shares = allocate([len(t) for t in texts], self._budget)
        if all(s is None for s in shares):
            return None
        config = _run_config()
        updated, request_only = [], []
        for message, text, share in zip(step, texts, shares):
            if share is None:
                continue
            cut, kept = self._cut(message, text, share, config)
            if cut is None:
                continue
            if kept:
                updated.append(cut)
            else:
                request_only.append((message, cut))
        if request_only:
            self._remember(request_only)
        if not updated and not request_only:
            return None
        logger.warning(
            "[STEP_BUDGET] %d results of one step over %d characters: %d cut to head and tail"
            "%s",
            len(step),
            self._budget,
            len(updated) + len(request_only),
            f" ({len(request_only)} in the request only: the store did not keep them)"
            if request_only
            else "",
        )
        return {"messages": updated} if updated else None

    # ------------------------------------------------- request-only cuts
    def _remember(self, cuts: list) -> None:
        with self._lock:
            for message, cut in cuts:
                self._request_only[message.id] = (message.content, cut)
                self._request_only.move_to_end(message.id)
            while len(self._request_only) > REQUEST_ONLY_CUTS:
                self._request_only.popitem(last=False)

    def _apply_request_only(self, request):
        """The request with each remembered cut in place of its result, while
        that result still has the content the cut was made from (a later
        layer may have cleared it)."""
        try:
            if not self._request_only:
                return request
            with self._lock:
                cuts = dict(self._request_only)
            changed, messages = False, []
            for message in request.messages or []:
                entry = cuts.get(getattr(message, "id", None)) if isinstance(message, ToolMessage) else None
                if entry is not None and message.content == entry[0]:
                    messages.append(entry[1])
                    changed = True
                else:
                    messages.append(message)
            return request.override(messages=messages) if changed else request
        except Exception as exc:  # noqa: BLE001 - fail open: the request as it is
            logger.warning("[STEP_BUDGET] request-only cut not applied (%s)", type(exc).__name__)
            return request

    def wrap_model_call(self, request, handler):
        return handler(self._apply_request_only(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._apply_request_only(request))

    @staticmethod
    def _last_step(messages: list) -> list[ToolMessage]:
        """The text results answering the newest model reply's tool calls."""
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if isinstance(message, AIMessage):
                ids = {c.get("id") for c in message.tool_calls or []}
                return [
                    m
                    for m in messages[index + 1 :]
                    if isinstance(m, ToolMessage)
                    and m.tool_call_id in ids
                    and m.id
                    and m.name != READ_TOOL_NAME  # a page the agent asked for
                    and _text_only(m.content)
                ]
        return []

    def _cut(
        self, message: ToolMessage, text: str, share: int, config: Any
    ) -> tuple[ToolMessage | None, bool]:
        """(the cut result or None, whether it may be written into the
        thread: False when the full text it points at was stored only in
        this process although Redis is configured)."""
        metadata = dict(message.response_metadata or {})
        handle = metadata.get(HANDLE_METADATA_KEY)
        handle = handle if isinstance(handle, str) and handle else None
        full = text
        kept = True
        if handle and self._context is not None:
            # A clamped result holds a preview: cut from the stored whole.
            scope = self._context.scope(config)
            stored = self._context.store.get(scope, handle)
            if stored is not None:
                full = stored
                # The clamp's write may have reached only this process (Redis
                # down): write it again, and keep the cut out of the thread
                # unless the store now holds it as configured.
                try:
                    kept = self._context.store.put(scope, handle, stored) is not False
                except Exception as exc:  # noqa: BLE001 - request-only cut
                    logger.warning("[STEP_BUDGET] could not store a result (%s)", type(exc).__name__)
                    kept = False
        elif self._context is not None:
            # Only a result with no handle is stored (never a preview over
            # an existing handle's full text).
            try:
                handle = handle_for(getattr(message, "tool_call_id", None))
                # A store whose put returns nothing keeps today's behaviour.
                kept = self._context.store.put(self._context.scope(config), handle, text) is not False
            except Exception as exc:  # noqa: BLE001 - cut without a handle
                logger.warning("[STEP_BUDGET] could not store a result (%s)", type(exc).__name__)
                handle = None
                kept = True
        recorded = stamped(metadata)
        total = len(full) if full is not text or recorded is None else recorded[1]
        if len(full) <= share:
            return None, kept
        head, tail = head_and_tail(full, share)
        omitted = len(full) - len(head) - len(tail)
        shown = len(head) + len(tail)
        if full is text and recorded is not None and recorded[1] > len(text):
            # Cut from a preview whose whole could not be read: the agent
            # still sees at most this many characters of the whole.
            shown = min(shown, recorded[0])
        body = head + (f"\n\n[... {omitted} characters omitted ...]\n\n{tail}" if tail else "")
        notice = step_cut_notice(shown, total, len(head), len(tail), handle)
        if handle:
            metadata[HANDLE_METADATA_KEY] = handle
        metadata[SHOWN_METADATA_KEY] = shown_stamp(shown, total)
        cut = message.model_copy(
            update={"content": f"{body}\n\n{notice}", "response_metadata": metadata}
        )
        return cut, kept
