"""Hand-off spend ledger and limits (ITMLEDSI-9263, harness flag ``turn_spend_block``).

A workflow supervisor keeps, per turn, one ledger record per hand-off in its
turn state (``supervisor_turn["spend"]``), keyed by the hand-off's tool call
id: the member, the result status, whether the result was cut, and the
member's counted tokens. The ledger drives four stops:

- the token block: once the members' counted tokens reach
  :func:`spend_limit` (the member budget x (2 x members + 6), clamped to
  1.5M..6M), further transfers are refused and the supervisor's next model
  call ends the turn through the run limit's own path;
- the repeat stop: a member whose last two results this turn ``failed`` is
  not sent again (:func:`failed_twice`);
- the advice line: a member cut twice in a row is told how to continue
  (:func:`advice_line`);
- a refused transfer closes the plan items that name the member
  (:func:`close_agent_todos`).

Counting. ``wrap_agent_node`` opens a run-scoped counter
(:func:`open_counter`) around a member run; :class:`SpendCountMiddleware`,
placed innermost in the member's stack, adds every real model call the run
makes (retries, the forced final call, helper delegates) with
:func:`input_tokens`, the function the turn budget counts with. Input tokens
only, cache reads weighted as the budget weights them. The library's
call-limit message is not a model call and is not counted. Without an open
counter the middleware passes the call through untouched.

This module imports nothing from the platform: the standalone app ships the
same file (byte for byte).
"""

from __future__ import annotations

import contextvars
import logging
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated, Any, NotRequired

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import AgentState, PrivateStateAttr, hook_config
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.messages.utils import count_tokens_approximately

_log = logging.getLogger(__name__)

FLAG = "turn_spend_block"

#: supervisor_turn key holding this turn's ledger.
LEDGER_KEY = "spend"

#: additional_kwargs key on the message that ends a turn at the token block.
METADATA_KEY_SPEND_LIMIT = "supervisor_spend_limit"

#: Review B-M1 (the block made hard): a member run's share of what is left of
#: the block (its allowance) ends the run the way the member's own turn
#: budget does. The cut marker (turn_cut.CUT_MARKER_KEY, the platform's; this
#: module imports nothing from it) with the budget's reason, plus
#: ``spend_block`` so nothing resumes it automatically.
CUT_MARKER_KEY = "aos_turn_cut"
CUT_REASON_BUDGET = "budget"
SPEND_BLOCK_KEY = "spend_block"
#: The member's own state: the hand-off run's counted tokens so far, kept in
#: its checkpoint so an approval's resume neither restarts the allowance nor
#: drops the earlier calls from the ledger.
SPENT_STATE_KEY = "aos_spend_tokens"
ALLOWANCE_FINAL_INSTRUCTION = (
    "The token budget for this turn is used up. Do not call any more tools. "
    "Answer the user now, in the required output format, with what you have "
    "found so far, and say briefly what is still incomplete."
)
ALLOWANCE_FALLBACK_ANSWER = (
    "I reached this turn's processing budget before finishing. Please narrow "
    "the request or ask me to continue."
)

#: How a call's input is counted (CONTEXT-RESUME-AFTER-CUT-PLAN BE-2, D1).
#: ``weighted``: (input - cache_read) + weight x cache_read. ``legacy``: every
#: input token. A reply whose usage carries no cache split counts all its
#: input under either mode.
BUDGET_MODE_WEIGHTED = "weighted"
BUDGET_MODE_LEGACY = "legacy"
BUDGET_MODES = (BUDGET_MODE_WEIGHTED, BUDGET_MODE_LEGACY)
DEFAULT_CACHED_WEIGHT = 0.25

#: A member's turn token budget when nothing raises it (the platform's
#: token_flags default ``turn_token_budget``; pinned equal by a test).
DEFAULT_MEMBER_BUDGET = 150_000
LIMIT_FLOOR = 1_500_000
LIMIT_CEILING = 6_000_000

STATUS_FAILED = "failed"
STATUS_PARTIAL = "partial"
#: C-157 (harness flag for_each_step): a ledger record of one for-each item's
#: run. It counts toward the turn's total (the block), never toward the repeat
#: stop or the advice line, which read a member's ordinary hand-offs only.
ITEM_KEY = "item"


# ------------------------------------------------------------------ counting
def cache_read(usage: dict, input_tokens: int) -> int:
    """Cached input tokens in ``usage`` (``input_token_details.cache_read``,
    the key the multiplexer's Responses and chat routes and the Foundry Claude
    client all write), at most ``input_tokens``; 0 when there is no split."""
    details = usage.get("input_token_details")
    cached = details.get("cache_read") if isinstance(details, dict) else None
    if not isinstance(cached, int) or isinstance(cached, bool) or cached <= 0:
        return 0
    return min(cached, input_tokens)


def input_tokens(
    message: Any,
    prior_messages: list,
    mode: str = BUDGET_MODE_LEGACY,
    cached_weight: float = DEFAULT_CACHED_WEIGHT,
) -> int:
    """The counted input tokens of the model call that produced ``message``
    (the turn budget's counting; see the module docstring)."""
    usage = getattr(message, "usage_metadata", None) or {}
    tokens = usage.get("input_tokens") if isinstance(usage, dict) else None
    if isinstance(tokens, int) and tokens > 0:
        if mode != BUDGET_MODE_WEIGHTED:
            return tokens
        cached = cache_read(usage, tokens)
        if not cached:
            return tokens
        # Foundry folds cache_creation into input_tokens; it stays at full
        # weight here, inside (input - cache_read).
        return (tokens - cached) + int(round(cached_weight * cached))
    # Streaming paths can omit usage; estimate from what the model was sent.
    try:
        return count_tokens_approximately(prior_messages)
    except Exception:
        return 0


class SpendCounter:
    """One member run's spend: counted input tokens and model calls, plus the
    raw figures for the log line. ``allowance`` (review B-M1; None: none):
    the run's share of what is left of the block; ``carried``: what the run
    had counted before an approval's resume (read from the member's state at
    its first call here); ``cut``: the allowance ended the run; ``last``:
    the counted input of the run's last call of its own (a helper
    delegate's call is added to the total but leaves ``last`` alone, review
    round 3)."""

    __slots__ = (
        "tokens", "calls", "raw_input", "cached", "output", "allowance", "carried", "cut", "last",
    )

    def __init__(self, allowance: int | None = None) -> None:
        self.tokens = 0
        self.calls = 0
        self.raw_input = 0
        self.cached = 0
        self.output = 0
        self.allowance = allowance
        self.carried: int | None = None
        self.cut = False
        self.last = 0

    @property
    def total(self) -> int:
        """Counted tokens of the whole hand-off run (an approval's resume
        included)."""
        return int(self.carried or 0) + self.tokens

    def spent(self) -> bool:
        """The next call would reach the allowance (review round 2 B2-M1): it
        costs at least about the last call's input, the context only grows.
        So in the steady case the closing call goes out instead of the one
        that would cross, and a run ends about one call over its allowance
        (the closing call). It is a guess from the last call, so up to two
        calls over (the crossing call, then the closing call) when the next
        call is much bigger than the last: the run's first call (``last`` is
        0), the first call after an approval's resume (only the total is
        kept, :data:`SPENT_STATE_KEY`; ``last`` is not, by choice), a large
        tool result between calls, a cache miss after a cached call. A share
        that runs out inside a helper costs the helper's closing call and then
        the member's; with N helpers in parallel, N plus one."""
        return self.allowance is not None and self.total + self.last >= self.allowance

    def add(
        self, message: Any, prior_messages: list, mode: str, cached_weight: float,
        own: bool = True,
    ) -> None:
        """``own`` False: a helper delegate's call, counted in the total but
        not taken as the member's ``last`` (its context is not the
        member's)."""
        counted = input_tokens(message, prior_messages, mode, cached_weight)
        self.tokens += counted
        if own:
            self.last = counted
        self.calls += 1
        usage = getattr(message, "usage_metadata", None) or {}
        if isinstance(usage, dict):
            raw = usage.get("input_tokens")
            if isinstance(raw, int) and raw > 0:
                self.raw_input += raw
                self.cached += cache_read(usage, raw)
            out = usage.get("output_tokens")
            if isinstance(out, int) and out > 0:
                self.output += out


_counter: contextvars.ContextVar[SpendCounter | None] = contextvars.ContextVar(
    "aos_turn_spend_counter", default=None
)


@contextmanager
def open_counter(allowance: int | None = None) -> Iterator[SpendCounter]:
    """A counter for the member run inside this block. Work the run starts
    in a child task or a worker thread gets a copy of this context, so it
    adds to the same (shared, mutable) counter. ``allowance``: see
    :class:`SpendCounter` (the caller may also set it once the run's share
    is known)."""
    counter = SpendCounter(allowance)
    token = _counter.set(counter)
    try:
        yield counter
    finally:
        _counter.reset(token)


def current_counter() -> SpendCounter | None:
    return _counter.get()


def _reply_of(response: Any) -> AIMessage | None:
    if isinstance(response, AIMessage):
        return response
    inner = getattr(response, "model_response", None)
    target = inner if inner is not None else response
    result = getattr(target, "result", None)
    if isinstance(result, list):
        for message in reversed(result):
            if isinstance(message, AIMessage):
                return message
    return None


class SpendCountState(AgentState):
    """The member run's counted tokens so far (checkpointed, private)."""

    aos_spend_tokens: NotRequired[Annotated[int, PrivateStateAttr]]


def allowance_cut(message: Any) -> bool:
    """Whether ``message`` ended a member run at its allowance (review B-M1)."""
    marker = (getattr(message, "additional_kwargs", None) or {}).get(CUT_MARKER_KEY)
    return isinstance(marker, dict) and bool(marker.get(SPEND_BLOCK_KEY))


class SpendCountMiddleware(AgentMiddleware):
    """Adds each real model call of a member run to the run's open counter
    (:func:`open_counter`). Place it last in the member's list (innermost
    model-call wrapper), so a retry or fallback inside the stack is counted
    once per call made. No open counter: the call passes through untouched.

    Review B-M1 (the block made hard): with an allowance on the counter, the
    call made once the run's counted tokens reach it is the closing call
    (tool_choice none and the budget's closing instruction; the requests
    before it are unchanged), its reply carries the cut marker with
    ``spend_block``, and ``after_model`` (first of the after_model hooks, so
    nothing loops back) ends the run. ``after_model`` also keeps the run's
    count in the member's state (:data:`SPENT_STATE_KEY`) for an approval's
    resume. With no open counter it returns nothing.

    ``helper`` (review round 3): the member's helper delegate shares the
    member's counter; its calls add to the total but do not set the
    counter's ``last`` (:meth:`SpendCounter.spent` guesses the member's
    next call from its own last one)."""

    state_schema = SpendCountState

    def __init__(
        self, *, mode: str = BUDGET_MODE_WEIGHTED, cached_weight: float = DEFAULT_CACHED_WEIGHT,
        helper: bool = False,
    ) -> None:
        super().__init__()
        self._mode = mode if mode in BUDGET_MODES else BUDGET_MODE_WEIGHTED
        self._cached_weight = cached_weight
        self._helper = bool(helper)

    def _count(self, counter: SpendCounter, request: Any, response: Any) -> None:
        try:
            reply = _reply_of(response)
            if reply is not None:
                counter.add(
                    reply, list(getattr(request, "messages", None) or []),
                    self._mode, self._cached_weight, own=not self._helper,
                )
        except Exception:  # noqa: BLE001 - counting never fails a call
            _log.debug("[TURN_SPEND] model call not counted", exc_info=True)

    @staticmethod
    def _closing(counter: SpendCounter | None, request: Any) -> Any:
        """``request`` as it is, or the closing call when the run's allowance
        is spent (None: not closing)."""
        if counter is None:
            return None
        if counter.carried is None:
            counter.carried = int(((getattr(request, "state", None) or {}).get(SPENT_STATE_KEY)) or 0)
        if not counter.spent():
            return None
        _log.warning(
            "[TURN_SPEND] member allowance reached (%d of %d counted tokens); closing call",
            counter.total,
            counter.allowance,
        )
        return request.override(
            tool_choice="none" if getattr(request, "tools", None) else request.tool_choice,
            messages=[*request.messages, HumanMessage(content=ALLOWANCE_FINAL_INSTRUCTION)],
        )

    @staticmethod
    def _cut_reply(response: Any, counter: SpendCounter) -> Any:
        """The closing call's reply: no tool calls, the cut marker on it."""
        counter.cut = True
        marker = {
            CUT_MARKER_KEY: {
                "reason": CUT_REASON_BUDGET,
                SPEND_BLOCK_KEY: True,
                "allowance": int(counter.allowance or 0),
                "tokens": counter.total,
            }
        }

        def cut(message: Any) -> Any:
            if not isinstance(message, AIMessage):
                return message
            content = message.content
            if isinstance(content, list):
                # Review round 2 B2-L6: only the text blocks. A provider that
                # ignores tool_choice none puts a tool_use block in the list;
                # kept, it would be a call with no result in the thread.
                content = [
                    b for b in content
                    if isinstance(b, str) or (isinstance(b, dict) and b.get("type") == "text")
                ]
            if not content and (message.tool_calls or message.content):
                content = ALLOWANCE_FALLBACK_ANSWER
            return AIMessage(
                content=content,
                id=message.id,
                name=message.name,
                response_metadata=message.response_metadata,
                usage_metadata=message.usage_metadata,
                # Review round 3: no raw tool call kept in the kwargs either
                # (some clients store tool_calls / function_call there).
                additional_kwargs={
                    **{
                        k: v for k, v in (message.additional_kwargs or {}).items()
                        if k not in ("tool_calls", "function_call")
                    },
                    **marker,
                },
            )

        if isinstance(response, AIMessage):
            return cut(response)
        inner = getattr(response, "model_response", None)
        target = inner if inner is not None else response
        result = getattr(target, "result", None)
        if isinstance(result, list):
            target.result = [cut(m) for m in result]
        return response

    def wrap_model_call(self, request, handler):
        counter = _counter.get()
        closing = self._closing(counter, request)
        response = handler(closing if closing is not None else request)
        if counter is not None:
            self._count(counter, request, response)
            if closing is not None:
                response = self._cut_reply(response, counter)
        return response

    async def awrap_model_call(self, request, handler):
        counter = _counter.get()
        closing = self._closing(counter, request)
        response = await handler(closing if closing is not None else request)
        if counter is not None:
            self._count(counter, request, response)
            if closing is not None:
                response = self._cut_reply(response, counter)
        return response

    @hook_config(can_jump_to=["end"])
    def after_model(self, state, runtime):
        counter = _counter.get()
        if counter is None:
            return None
        update: dict[str, Any] = {SPENT_STATE_KEY: counter.total}
        messages = (state or {}).get("messages") or []
        if messages and allowance_cut(messages[-1]):
            update["jump_to"] = "end"
            _log.warning(
                "[TURN_SPEND] member run ended at its allowance (%d of %d counted tokens)",
                counter.total,
                counter.allowance,
            )
        return update

    @hook_config(can_jump_to=["end"])
    async def aafter_model(self, state, runtime):
        return self.after_model(state, runtime)


# -------------------------------------------------------------------- limit
def spend_limit(member_budgets: list[int | None]) -> int:
    """The turn's token block: base x (2 x members + 6), clamped to
    LIMIT_FLOOR..LIMIT_CEILING, where base is the larger of the default
    member budget and the largest budget among the members (a builder who
    raised a member's budget is not blocked after a few passes)."""
    budgets = [int(b) for b in member_budgets if isinstance(b, int) and not isinstance(b, bool)]
    members = max(1, len(member_budgets))
    base = max([DEFAULT_MEMBER_BUDGET, *budgets])
    return max(LIMIT_FLOOR, min(LIMIT_CEILING, base * (2 * members + 6)))


# ------------------------------------------------------------------- ledger
def ledger(turn: Any) -> dict[str, dict]:
    spend = turn.get(LEDGER_KEY) if isinstance(turn, dict) else None
    return dict(spend) if isinstance(spend, dict) else {}


def merge_ledgers(left: Any, right: Any) -> dict[str, dict] | None:
    """Union of two writes' ledgers within one turn (parallel branches each
    write their own records); None when neither write has one."""
    ours = left.get(LEDGER_KEY) if isinstance(left, dict) else None
    theirs = right.get(LEDGER_KEY) if isinstance(right, dict) else None
    if not isinstance(ours, dict) and not isinstance(theirs, dict):
        return None
    merged = dict(ours) if isinstance(ours, dict) else {}
    if isinstance(theirs, dict):
        merged.update(theirs)
    return merged


def record(
    *, agent: str, status: str, reason: str, cut: bool, counter: SpendCounter | None
) -> dict[str, Any]:
    return {
        "agent": agent,
        "status": status,
        "reason": reason,
        "cut": bool(cut),
        "tokens": int(counter.total) if counter is not None else 0,
        "calls": int(counter.calls) if counter is not None else 0,
        "at": time.time(),
        **({SPEND_BLOCK_KEY: True} if counter is not None and counter.cut else {}),
    }


def with_record(turn: dict, call_id: str, entry: dict) -> dict:
    spend = ledger(turn)
    spend[str(call_id)] = entry
    return {**turn, LEDGER_KEY: spend}


def total(turn: Any) -> int:
    return sum(int((r or {}).get("tokens") or 0) for r in ledger(turn).values())


def agent_records(turn: Any, agent: str) -> list[dict]:
    """``agent``'s records this turn, oldest first; for-each item records
    (:data:`ITEM_KEY`) are not among them."""
    return sorted(
        (
            r
            for r in ledger(turn).values()
            if isinstance(r, dict) and r.get("agent") == agent and not r.get(ITEM_KEY)
        ),
        key=lambda r: float(r.get("at") or 0.0),
    )


def failed_twice(turn: Any, agent: str) -> str | None:
    """The reason of ``agent``'s last failure when its last two results this
    turn both failed (any wording), else None. Partial and cut results never
    count."""
    records = agent_records(turn, agent)
    if len(records) < 2:
        return None
    last, before = records[-1], records[-2]
    if last.get("status") == STATUS_FAILED and before.get("status") == STATUS_FAILED:
        return str(last.get("reason") or "it failed")
    return None


def cut_before(turn: Any, agent: str) -> bool:
    """Whether ``agent``'s previous result this turn was cut."""
    records = agent_records(turn, agent)
    return bool(records) and bool(records[-1].get("cut"))


#: C-45 (member_typed_report): a record whose run ended on the member's
#: question (member_report.NEED_CONTEXT_KEY, set only when true).
NEED_CONTEXT_KEY = "need_context"


def asked_before(turn: Any, agent: str) -> bool:
    """C-45: whether ``agent``'s previous result this turn was its question."""
    records = agent_records(turn, agent)
    return bool(records) and bool(records[-1].get(NEED_CONTEXT_KEY))


def asked_twice(turn: Any, agent: str) -> bool:
    """C-45: whether ``agent``'s last two results this turn were both its
    question. Any other result in between (ok, partial, failed, cut) resets
    it; another member's questions do not count; for-each item records are
    not among an agent's records."""
    records = agent_records(turn, agent)
    return len(records) >= 2 and all(r.get(NEED_CONTEXT_KEY) for r in records[-2:])


# -------------------------------------------------------------------- texts
def spend_refusal_text(turn: Any, limit: int) -> str:
    return (
        f"Not transferred: the agents have used {total(turn):,} of the {limit:,} counted "
        "tokens allowed for one message. Do not transfer again in this turn: answer the "
        "user now with what you have and say what is still missing."
    )


def repeat_refusal_text(agent: str, reason: str) -> str:
    return (
        f"Not transferred: {agent} failed twice this turn: {reason}. "
        "Answer with what you have or ask the user."
    )


def asked_refusal_text(agent: str) -> str:
    """C-45: the transfer after a member's second question in a row."""
    return (
        f"Not transferred: {agent} has asked for more context twice in a row this "
        "turn. Do not transfer to it again in this turn: ask the user with ask_user, "
        "or answer with what you have and say what is missing."
    )


def stop_text(turn: Any, limit: int) -> str:
    """The turn's ending at the token block (the run limit's path)."""
    return (
        "I stopped working on this request because the agents used the work budget for "
        f"one message ({total(turn):,} of {limit:,} counted tokens). The work done so far "
        "is above; send a follow-up message to continue."
    )


def advice_line(resumable: bool) -> str:
    """The line a member's second cut result in a row gains."""
    if resumable:
        return (
            "Re-sending the same task unchanged will be cut again. Pass "
            "continue_previous=true (the agent then sees its earlier task and the result "
            "it reported, not its tool outputs) and ask only for what that result says is "
            "missing, split the task, or answer with what you have."
        )
    return (
        "Re-sending the same task unchanged will be cut again. Split the task, or answer "
        "with what you have."
    )


# -------------------------------------------------------------------- todos
_AGENT_PREFIX = re.compile(r"^\s*\[([^\]]+)\]")


def _norm(name: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name or "").lower()).strip("_")


def close_agent_todos(todos: Any, agent: str, why: str) -> list | None:
    """``todos`` with every open item whose ``[Agent Name]`` prefix names
    ``agent`` marked completed with ``why``; None when nothing changes."""
    if not isinstance(todos, list):
        return None
    target = _norm(agent)
    changed = False
    out: list = []
    for item in todos:
        if (
            isinstance(item, dict)
            and item.get("status") != "completed"
            and (match := _AGENT_PREFIX.match(str(item.get("content") or "")))
            and _norm(match.group(1)) == target
        ):
            out.append({**item, "status": "completed",
                        "content": f"{item.get('content')} (not done: {why})",
                        REFUSED_TODO_KEY: True})
            changed = True
        else:
            out.append(item)
    return out if changed else None


#: The text close_agent_todos appends to a plan item a refused transfer
#: closed; reopen_refused_todos takes it off again.
_REFUSED_SUFFIX = re.compile(r" \(not done: [^()]*\)$")
#: The key close_agent_todos sets on an item it closed (review round 2
#: B2-L4): only those are reopened, never a todo the model wrote with the
#: same suffix.
REFUSED_TODO_KEY = "aos_refused"


def reopen_refused_todos(todos: Any) -> list | None:
    """``todos`` with every item a refused transfer closed
    (:func:`close_agent_todos`) back to pending, its text as it was; None
    when there is none. A Continue reopens them (review Low): the person
    asked for the stopped work, and the Continue's fresh ledger can run it."""
    if not isinstance(todos, list):
        return None
    changed = False
    out: list = []
    for item in todos:
        if (
            isinstance(item, dict)
            and item.get("status") == "completed"
            and item.get(REFUSED_TODO_KEY)
        ):
            kept = {k: v for k, v in item.items() if k != REFUSED_TODO_KEY}
            content = str(item.get("content") or "")
            out.append({**kept, "status": "pending", "content": _REFUSED_SUFFIX.sub("", content)})
            changed = True
            continue
        out.append(item)
    return out if changed else None


# ---------------------------------------------------------------------- log
def log_handoff(agent: str, entry: dict, turn: dict, limit: int | None) -> None:
    _log.info(
        "[TURN_SPEND] hand-off agent=%s status=%s cut=%s tokens=%d calls=%d "
        "turn_total=%d limit=%s",
        agent,
        entry.get("status"),
        entry.get("cut"),
        int(entry.get("tokens") or 0),
        int(entry.get("calls") or 0),
        total(turn),
        limit if limit is not None else "-",
    )


def supervisor_usage(
    messages: list, start: int = 0, *, name: str | None = "supervisor"
) -> dict[str, int]:
    """Reported usage of the AI messages since ``start`` (only those named
    ``name``; None: every AI message)."""
    raw = cached = output = 0
    for message in messages[start:]:
        if not isinstance(message, AIMessage):
            continue
        if name is not None and (message.name or "") != name:
            continue
        usage = getattr(message, "usage_metadata", None) or {}
        tokens = usage.get("input_tokens") if isinstance(usage, dict) else None
        if isinstance(tokens, int) and tokens > 0:
            raw += tokens
            cached += cache_read(usage, tokens)
        out = usage.get("output_tokens") if isinstance(usage, dict) else None
        if isinstance(out, int) and out > 0:
            output += out
    return {"input": raw, "cached": cached, "output": output}
