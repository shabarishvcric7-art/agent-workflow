# Source: agentbuilder-be src/engine/run_to_completion.py -- a separate copy
# (imports differ: no platform logger, INTERNAL_MESSAGE_KEY defined here).
"""Run-to-completion enforcement for deep-tier agents (Agent Loop, Phase 1).

The core protocol *instructs* "no final answer while todos remain open", but
the ReAct loop ends the moment the model stops calling tools. This middleware
makes that rule mechanical: an ``after_model`` hook inspects the todo channel
whenever the model attempts a final answer and jumps execution back to the
model with a continuation nudge while open items remain.

Bounded on three axes so it can never spin:
- nudge cap (``max_nudges``, default 2),
- a wrap-up reserve of model calls under the ModelCallLimit budget,
- denial-aware give-up: repeated governance denials stop the nudging so
  enforcement never pressures the model to route around RBAC/guardian.

``RUN_TO_COMPLETION=observe`` logs would-have-nudged without intervening.

Given ``agent_names`` (the workflow supervisor), an open todo whose
``[Agent Name]`` prefix names no agent it can transfer to gets ONE nudge per
turn listing the agents that exist.

After a nudge, a model that only closes the open items (``write_todos``) has
nothing left to add: ``wrap_model_call`` then answers for it with the answer
it gave before the nudge instead of letting it type that answer again
(``RUN_TO_COMPLETION_KEEP_ANSWER``, on by default; ITMLEDSI-8949 H4).

``notes_as_tool_results`` (harness flag, C-17): the nudge, the wrap-up and
the unknown-agent note answer a call the platform adds to the model's reply
(:mod:`src.engine.platform_notes`) instead of arriving as a user-role
message, so the model keeps its reasoning. The carried-over and ask-reply
notes follow a user message and stay as they are.

After a hand-back (R7, ITMLEDSI-9261; supervisor only): once a member
has handed back in the turn, the unknown-agent note is not sent (its reply,
a todo rewrite, used to end the turn instead of the answer); and when a
member's latest hand-back this turn carries a cut (budget or call limit) and
the supervisor ends without handing off again, the wrap-up runs once and its
reply is the answer.

``nudge_no_escape_line`` (harness flag, C-23): the nudge no longer offers
"mark it completed with a note" as a way to finish; an item is completed
when its work is done, and only a truly blocked one is closed early with its
reason (as C-35(b)'s write_todos description says).
"""

from __future__ import annotations

import os
import re
import uuid
from collections.abc import Callable, Iterable
from typing import Annotated, Any, NotRequired

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import AgentState, PrivateStateAttr, hook_config
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.engine import platform_notes

import logging

logger = logging.getLogger(__name__)

# additional_kwargs key marking a message the app injected; the stored thread
# (src/utility/state_trimmer.trim_to_qa) never takes it for a user turn. Same
# value as state_trimmer.INTERNAL_MESSAGE_KEY and supervisor_planning's.
INTERNAL_MESSAGE_KEY = "aos_internal"

# Signatures of governance blocks in ToolMessage content (see
# tool_authorization._deny_message and guardian._gate).
_DENIAL_MARKERS = ("not permitted for your role", "requires human approval")


class RunToCompletionState(AgentState):
    """State extension: private, run-scoped enforcement counters."""

    completion_nudges: NotRequired[Annotated[int, PrivateStateAttr]]
    completion_wrapped: NotRequired[Annotated[bool, PrivateStateAttr]]
    unknown_agent_nudged: NotRequired[Annotated[bool, PrivateStateAttr]]


def enforcement_mode() -> str:
    """'enforce' (default) or 'observe' (log only)."""
    mode = os.getenv("RUN_TO_COMPLETION", "enforce").lower()
    return mode if mode in ("enforce", "observe") else "enforce"


_OFF_WORDS = ("false", "0", "no", "off")


def keep_answer_enabled() -> bool:
    """``RUN_TO_COMPLETION_KEEP_ANSWER`` (default on): after a completion
    nudge answered with ``write_todos`` alone, end the run with the earlier
    answer. Read at call time."""
    raw = os.getenv("RUN_TO_COMPLETION_KEEP_ANSWER", "")
    return raw.strip().lower() not in _OFF_WORDS


_TODO_TOOL_NAME = "write_todos"  # langchain TodoListMiddleware's tool
_NUDGE_MARK = "completion_nudge"


def _text_of(message: Any) -> str:
    """The message's answer text: a str content, or its text blocks (a
    Responses-API block list also carries reasoning blocks, never counted)."""
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text") or ""))
    return "".join(parts)


def _answer_content(content: Any) -> Any:
    """``content`` for the kept copy: the text only. Reasoning blocks and
    provider item ids are dropped, so the copy never repeats an item id a
    later model call would be sent twice."""
    if isinstance(content, str):
        return content
    blocks: list[Any] = []
    for block in content or []:
        if isinstance(block, str):
            blocks.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            blocks.append(
                {k: v for k, v in block.items() if k in ("type", "text", "annotations")}
            )
    return blocks


def kept_answer(state: dict[str, Any]) -> AIMessage | None:
    """The answer the last completion nudge interrupted, when every message
    since that nudge is a ``write_todos``-only call (no text) or its reply.

    The nudge is the last human message, or (C-17) the last platform note
    sent as a tool result.

    ``None`` when the last such message is not a completion nudge, when
    anything else happened after it (another tool, text, an injected message)
    or when the message before the nudge is not a text answer.
    """
    messages = state.get("messages") or []
    nudge_at = None
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage) or platform_notes.is_note_result(
            messages[index]
        ):
            nudge_at = index
            break
    if nudge_at is None or nudge_at == 0:
        return None
    nudge = messages[nudge_at]
    if (nudge.additional_kwargs or {}).get(INTERNAL_MESSAGE_KEY) != _NUDGE_MARK:
        return None
    todo_call_ids: set[Any] = set()
    for msg in messages[nudge_at + 1:]:
        if isinstance(msg, AIMessage):
            calls = getattr(msg, "tool_calls", None) or []
            if (
                not calls
                or platform_notes.invalid_calls(msg)
                or any(c.get("name") != _TODO_TOOL_NAME for c in calls)
                or _text_of(msg).strip()
            ):
                return None
            todo_call_ids.update(c.get("id") for c in calls)
        elif isinstance(msg, ToolMessage):
            if msg.tool_call_id not in todo_call_ids:
                return None
        else:
            return None
    if not todo_call_ids:
        return None
    answer = messages[nudge_at - 1]
    if (
        not isinstance(answer, AIMessage)
        # A nudge sent as a tool result answers a call added to the answer
        # itself (C-17); the model's own calls still disqualify it.
        or platform_notes.model_calls(answer)
        or not _text_of(answer).strip()
    ):
        return None
    return answer


def _open_todos(state: dict[str, Any]) -> list[dict[str, Any]]:
    todos = state.get("todos") or []
    return [t for t in todos if isinstance(t, dict) and t.get("status") != "completed"]


def _is_final_answer_attempt(state: dict[str, Any]) -> bool:
    """True when the last message is an AIMessage without tool calls."""
    messages = state.get("messages") or []
    if not messages:
        return False
    last = messages[-1]
    return isinstance(last, AIMessage) and not getattr(last, "tool_calls", None)


def _count_denials(state: dict[str, Any]) -> int:
    """Governance-denied tool calls in this run's transcript."""
    count = 0
    for msg in state.get("messages") or []:
        if isinstance(msg, ToolMessage):
            content = str(getattr(msg, "content", ""))
            if any(marker in content for marker in _DENIAL_MARKERS):
                count += 1
    return count


def _todo_lines(open_todos: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"- [{t.get('status', 'pending')}] {t.get('content', '')}" for t in open_todos
    )


# C-17: the notes as tool results. A tool result is data in every core
# protocol, so each is the outcome of a check, not an instruction.
def nudge_result_text(
    open_todos: list[dict[str, Any]], *, no_escape_line: bool = False
) -> str:
    if no_escape_line:
        return (
            "Run not finished: these plan items are still open:\n"
            f"{_todo_lines(open_todos)}\n"
            f"{_NO_ESCAPE_RESULT}"
        )
    return (
        "Run not finished: these plan items are still open:\n"
        f"{_todo_lines(open_todos)}\n"
        "The run can end once every item is completed. An item that is "
        "blocked or cannot be done counts as completed when write_todos marks "
        "it so, with the reason in its text."
    )


# C-23 (harness flag nudge_no_escape_line): the nudge no longer offers
# "mark it completed with a note" as a way to finish. An item is completed
# when its work is done; only a truly blocked one is closed early, with the
# reason (the rule C-35(b), todo_blocked_marks_completed, gives write_todos).
_NO_ESCAPE_NUDGE = (
    "Continue working on them now. An item is completed when its work is "
    "done. Only an item that is truly blocked (it cannot be done with the "
    "tools and information available) is marked completed before that, with "
    "the reason in its text."
)
_NO_ESCAPE_RESULT = (
    "The run can end once the work of every item is done. An item that is "
    "truly blocked (it cannot be done with the tools and information "
    "available) counts as completed when write_todos marks it so, with the "
    "reason in its text."
)


def nudge_text(open_todos: list[dict[str, Any]], *, no_escape_line: bool = False) -> str:
    """The completion nudge as an internal human message (notes not sent as
    tool results)."""
    tail = (
        _NO_ESCAPE_NUDGE
        if no_escape_line
        else "Continue working on them now. If an item is "
        "infeasible or blocked, use write_todos to mark it "
        "completed with a note explaining why."
    )
    return (
        "You attempted to finish, but these plan items are "
        f"still open:\n{_todo_lines(open_todos)}\n{tail}"
    )


def wrap_up_result_text(reason: str, open_todos: list[dict[str, Any]]) -> str:
    return (
        f"Run stopped: {reason}. These plan items are still open:\n"
        f"{_todo_lines(open_todos)}\n"
        "No more work runs in this turn. The final answer gives each open "
        "item's status (done, blocked and why, or remaining), then the best "
        "partial result."
    )


def unknown_agent_result_text(unknown: list[str], agent_names: list[str]) -> str:
    return (
        f"Plan check: these agents do not exist: {', '.join(unknown)}. The "
        f"agents that can be transferred to are: {', '.join(agent_names) or 'none'}. "
        "Each plan item names one of them; an item no agent fits counts as "
        "completed when write_todos marks it so, with the reason in its text."
    )


#: C-54 (ITMLEDSI-9263): in the workflow's test chat the unknown-agent check
#: points at ask_user (TEST_CHAT_ASK_FOR_AGENT_ADDON) instead of closing the
#: item. Each pair is (today's words, the test chat's words); the note and the
#: check result are today's text with that one phrase replaced.
_TEST_CHAT_UNKNOWN_NOTE = (
    "if no agent fits an item, mark it completed with a note explaining why.",
    "if no agent fits an item, ask the user with ask_user before any "
    "transfer, as the test-chat rule says.",
)
_TEST_CHAT_UNKNOWN_RESULT = (
    "an item no agent fits counts as completed when write_todos marks it so, "
    "with the reason in its text.",
    "for an item no agent fits, ask the user with ask_user before any "
    "transfer, as the test-chat rule says.",
)


_AGENT_PREFIX = re.compile(r"^\s*\[([^\]]+)\]")


def _name_key(name: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name or "").lower())


def unknown_todo_agents(
    open_todos: list[dict[str, Any]], known: Iterable[str]
) -> list[str]:
    """``[Agent Name]`` prefixes of open todos that match no known agent
    (case, spaces and punctuation ignored), in order, without repeats."""
    keys = {_name_key(n) for n in known if _name_key(n)}
    unknown: list[str] = []
    for todo in open_todos:
        match = _AGENT_PREFIX.match(str(todo.get("content") or ""))
        if not match:
            continue
        name = match.group(1).strip()
        if _name_key(name) not in keys and name not in unknown:
            unknown.append(name)
    return unknown


# ------------------------------------------- after a hand-back (R7, 1c)
# supervisor_planning's literals (this module imports nothing from it; the
# standalone template keeps the same copy): the call a member's hand-back
# adds, and the marker a cut member's final message carries.
_TRANSFER_BACK_PREFIX = "transfer_back_to_"
_TURN_CUT_KEY = "aos_turn_cut"
#: The cuts the wrap-up floor answers. A member failure (also a context
#: cut) comes back as a failure reply without this marker: not one of them.
_FLOOR_CUTS = ("budget", "call_limit")
#: A member without the forced final step (C-166) ends at its call limit
#: with ModelCallLimitMiddleware's own text and no marker
#: (supervisor_planning._CALL_LIMIT_TEXT); the result contract may have put
#: its "[agent result: partial] ..." line first.
_CALL_LIMIT_TEXT = re.compile(
    r"^\s*(?:\[agent result:[^\]]*\][^\n]*\n+\s*)?Model call limits exceeded:"
)
#: Turn-state key: the hand-backs (their call ids) whose cut the wrap-up has
#: answered. Keyed to the hand-back, not the turn: after Continue the
#: supervisor re-enters the same turn, and a member cut again is a new cut.
_CUT_WRAPPED_KEY = "cut_wrapped"


def _is_user_message(message: Any) -> bool:
    return isinstance(message, HumanMessage) and not (
        message.additional_kwargs or {}
    ).get(INTERNAL_MESSAGE_KEY)


def _this_turn(messages: list[Any]) -> list[Any]:
    """The messages after this turn's user message (all when none)."""
    for index in range(len(messages) - 1, -1, -1):
        if _is_user_message(messages[index]):
            return list(messages[index + 1:])
    return list(messages)


def _is_hand_back(message: Any) -> bool:
    return isinstance(message, ToolMessage) and str(
        getattr(message, "name", None) or ""
    ).startswith(_TRANSFER_BACK_PREFIX)


#: C-157 (harness flag for_each_step): additional_kwargs key on the one tool
#: result a finished run_for_each writes (src/engine/supervisor_for_each.py).
FOR_EACH_RESULT_KEY = "aos_for_each_result"


def _is_for_each_result(message: Any) -> bool:
    return isinstance(message, ToolMessage) and isinstance(
        (message.additional_kwargs or {}).get(FOR_EACH_RESULT_KEY), dict
    )


def handed_back_this_turn(messages: list[Any]) -> bool:
    """A member has handed back to the supervisor since the user's message;
    a finished run_for_each (its members' work, C-157) counts as one. Only
    here: :func:`_is_hand_back` (which :func:`_cut_hand_backs` also reads) is
    unchanged, so a for-each result is never read as a member's hand-back."""
    return any(_is_hand_back(m) or _is_for_each_result(m) for m in _this_turn(messages))


def _cut_hand_backs(messages: list[Any]) -> list[tuple[str, str, str]]:
    """``(member, reason, hand-back call id)`` for each member whose latest
    hand-back this turn carries a cut (budget or call limit), in hand-back
    order.

    A hand-back is the member's final message, then the hand-back call and
    its result (``_make_call_agent``; a parallel branch writes the same
    three). A later clean hand-back of the same member clears its cut."""
    turn = _this_turn(messages)
    latest: dict[str, tuple[str | None, str]] = {}
    for index, message in enumerate(turn):
        if index < 2 or not _is_hand_back(message):
            continue
        final = turn[index - 2]
        name = str(getattr(turn[index - 1], "name", None) or getattr(final, "name", None) or "")
        cut = (
            (final.additional_kwargs or {}).get(_TURN_CUT_KEY)
            if isinstance(final, AIMessage)
            else None
        )
        reason = cut.get("reason") if isinstance(cut, dict) else None
        if reason is None and isinstance(final, AIMessage) and _CALL_LIMIT_TEXT.match(_text_of(final)):
            reason = "call_limit"
        latest.pop(name, None)
        latest[name] = (
            str(reason) if reason in _FLOOR_CUTS else None,
            str(getattr(message, "tool_call_id", "") or ""),
        )
    return [(name, reason, call_id) for name, (reason, call_id) in latest.items() if reason]


def cut_members(messages: list[Any]) -> list[tuple[str, str]]:
    """``(member, reason)`` of :func:`_cut_hand_backs`."""
    return [(name, reason) for name, reason, _ in _cut_hand_backs(messages)]


def _cut_reason_text(cuts: list[tuple[str, str]]) -> str:
    return "; ".join(
        f"{name} used its work budget before finishing"
        if reason == "budget"
        else f"{name} stopped at its model-call limit before finishing"
        for name, reason in cuts
    )


def cut_wrap_up_text(cuts: list[tuple[str, str]], open_todos: list[dict[str, Any]]) -> str:
    """The wrap-up after a cut hand-back, as an internal human message."""
    open_part = (
        f" These plan items are still open:\n{_todo_lines(open_todos)}\n"
        if open_todos
        else " "
    )
    return (
        f"Stop working now — {_cut_reason_text(cuts)}.{open_part}"
        "Give your final answer from the agents' results so far: what was "
        "done, what is unfinished and why, then your best partial result."
    )


def cut_wrap_up_result_text(
    cuts: list[tuple[str, str]], open_todos: list[dict[str, Any]]
) -> str:
    """The wrap-up after a cut hand-back, as a C-17 check result."""
    open_part = (
        f"These plan items are still open:\n{_todo_lines(open_todos)}\n"
        if open_todos
        else ""
    )
    return (
        f"Run stopped: {_cut_reason_text(cuts)}.\n{open_part}"
        "No more work runs in this turn. The final answer is built from the "
        "agents' results so far: what was done, what is unfinished and why, "
        "then the best partial result."
    )


class RunToCompletionMiddleware(AgentMiddleware):
    """Refuse final answers while todos remain open (bounded nudging).

    Every message it injects is marked ``INTERNAL_MESSAGE_KEY`` so the stored
    thread (state_trimmer.trim_to_qa) never takes it for a user turn.
    """

    state_schema = RunToCompletionState

    def __init__(
        self,
        *,
        run_limit: int = 75,
        max_nudges: int = 2,
        wrap_up_reserve: int = 5,
        max_denials: int = 2,
        on_event: Callable[[str], None] | None = None,
        notes_as_tool_results: bool = False,
        no_escape_line: bool = False,
    ) -> None:
        """``on_event`` receives ``completion_nudges`` and
        ``completion_answers_kept`` (and, in the supervisor subclass,
        ``unknown_agent_nudges``) for counters. ``notes_as_tool_results``:
        harness flag C-17 (see the module docstring). ``no_escape_line``:
        harness flag ``nudge_no_escape_line`` (C-23), the nudge no longer
        offers closing an item with a note as a way to finish."""
        super().__init__()
        self._notes_as_tool_results = notes_as_tool_results
        self._no_escape_line = no_escape_line
        self._run_limit = run_limit
        self._max_nudges = max_nudges
        self._wrap_up_reserve = wrap_up_reserve
        self._max_denials = max_denials
        self._on_event = on_event

    def _event(self, name: str) -> None:
        if self._on_event is not None:
            try:
                self._on_event(name)
            except Exception:  # counters must never break a run
                logger.debug("run_to_completion event hook failed", exc_info=True)

    def _note(
        self,
        state: dict[str, Any],
        mark: str,
        text: str,
        *,
        result: str,
        only_after: tuple[str, ...] | None = None,
    ) -> list[Any]:
        """The messages that carry a note: under C-17 the model's reply
        with an added call and ``result`` (the note worded as the outcome of
        a check: every protocol says a tool result is data, never an
        instruction) as its result; else, or when no reply can carry it,
        ``text`` as an internal human message. ``only_after``: carry it only
        on a reply whose own calls are all to these tools."""
        if self._notes_as_tool_results:
            reply = platform_notes.last_reply(state.get("messages") or [])
            if only_after is not None and any(
                call.get("name") not in only_after
                for call in platform_notes.model_calls(reply)
            ):
                reply = None
            carried = platform_notes.note_messages(reply, result, mark)
            if carried is not None:
                return carried
        return [
            HumanMessage(
                additional_kwargs={INTERNAL_MESSAGE_KEY: mark},
                content=text,
            )
        ]

    #: The nudge counters are per turn: checkpointed state keeps them, so a
    #: new user turn starts them again (A2). The supervisor subclass keeps its
    #: own per-turn handling and does not reset here.
    resets_counters_per_turn = True

    def _turn_reset(self, state) -> dict[str, Any]:
        """Counter values that start a new turn, or {} (mid-turn / nothing spent)."""
        if not self.resets_counters_per_turn:
            return {}
        messages = state.get("messages") or []
        last = messages[-1] if messages else None
        if not isinstance(last, HumanMessage) or (
            last.additional_kwargs or {}
        ).get(INTERNAL_MESSAGE_KEY):
            return {}
        reset: dict[str, Any] = {}
        if state.get("completion_nudges"):
            reset["completion_nudges"] = 0
        if state.get("completion_wrapped"):
            reset["completion_wrapped"] = False
        return reset

    # ------------------------------------------------------------- resume
    def before_agent(self, state, runtime):
        """Start the turn's counters again and surface todos carried over
        from a previous turn (never force)."""
        reset = self._turn_reset(state)
        open_todos = _open_todos(state)
        if not open_todos:
            return reset or None
        messages = state.get("messages") or []
        if messages and not isinstance(messages[-1], HumanMessage):
            # Re-entered within a turn (after a handoff): nothing carried over.
            return reset or None
        return {
            **reset,
            "messages": [
                HumanMessage(
                    additional_kwargs={INTERNAL_MESSAGE_KEY: "carried_over"},
                    content=(
                        "Context: these plan items were carried over from the "
                        "previous turn and are still open:\n"
                        f"{_todo_lines(open_todos)}\n"
                        "Resume them unless the new request changes the "
                        "objective — in that case update the todo list first."
                    )
                )
            ]
        }

    # -------------------------------------------------------- kept answer
    #: Whether a nudge answered by ``write_todos`` alone ends the run with the
    #: earlier answer (see :meth:`wrap_model_call`). The supervisor subclass
    #: opts out.
    keeps_answer_after_nudge = True

    def _kept_reply(self, state: dict[str, Any]) -> AIMessage | None:
        """The model's next reply when it would only re-type its answer: a
        copy of the answer the completion nudge interrupted, or ``None``.

        Only when a nudge was sent this run, the run is not wrapping up, no
        plan item is open and since the nudge the model only called
        ``write_todos`` (:func:`kept_answer`).
        """
        if not self.keeps_answer_after_nudge or not keep_answer_enabled():
            return None
        if not state.get("completion_nudges") or state.get("completion_wrapped"):
            return None
        if _open_todos(state):
            return None
        answer = kept_answer(state)
        if answer is None:
            return None
        logger.info(
            "[RUN_TO_COMPLETION] answer kept: plan items closed after the nudge; "
            "ending with the earlier answer (%d chars)",
            len(_text_of(answer)),
        )
        self._event("completion_answers_kept")
        # A NEW message (the last one is the todo tool's reply, and callers
        # return the last message), text only and without usage, so nothing
        # counts the answer's tokens twice.
        return AIMessage(
            id=str(uuid.uuid4()),
            content=_answer_content(answer.content),
            name=answer.name,
        )

    def wrap_model_call(self, request, handler):
        """Answer for the model instead of calling it when it has only closed
        the plan items since the completion nudge (it would type its whole
        answer again). The copy then goes through after_model as a final
        answer with nothing open: the clean-finish branch clears the todo
        list and the run ends. A wrapper, not a before_model hook, so the
        loop gains no graph step (LangGraph's recursion limit counts steps).
        """
        reply = self._kept_reply(request.state)
        return reply if reply is not None else handler(request)

    async def awrap_model_call(self, request, handler):
        reply = self._kept_reply(request.state)
        return reply if reply is not None else await handler(request)

    # -------------------------------------------------------- enforcement
    @hook_config(can_jump_to=["model"])
    def after_model(self, state, runtime):
        if not _is_final_answer_attempt(state):
            return None

        open_todos = _open_todos(state)
        if not open_todos:
            # Clean finish: clear the channel so stale items never leak
            # into the next, possibly unrelated, turn.
            return {"todos": []} if state.get("todos") else None

        if enforcement_mode() != "enforce":
            logger.info(
                "[RUN_TO_COMPLETION] observe: would have nudged (%d open todos)",
                len(open_todos),
            )
            return None

        nudges = state.get("completion_nudges", 0)
        wrapped = state.get("completion_wrapped", False)
        calls = state.get("run_model_call_count", 0)
        denials = _count_denials(state)
        budget_left = calls < self._run_limit - self._wrap_up_reserve
        blocked = denials >= self._max_denials

        if wrapped:
            return None  # wrap-up answer delivered; never loop again

        if nudges < self._max_nudges and budget_left and not blocked:
            logger.info(
                "[RUN_TO_COMPLETION] nudge %d/%d: %d open todos",
                nudges + 1,
                self._max_nudges,
                len(open_todos),
            )
            self._event("completion_nudges")
            return {
                "jump_to": "model",
                "completion_nudges": nudges + 1,
                "messages": self._note(
                    state,
                    _NUDGE_MARK,
                    nudge_text(open_todos, no_escape_line=self._no_escape_line),
                    result=nudge_result_text(
                        open_todos, no_escape_line=self._no_escape_line
                    ),
                ),
            }

        # Out of nudges/budget, or governance keeps denying: one wrap-up
        # pass, then the loop is allowed to end.
        reason = (
            "some actions were denied by platform policy"
            if blocked
            else "the work budget for this turn is exhausted"
        )
        logger.info(
            "[RUN_TO_COMPLETION] wrap-up (%s): %d todos left open",
            reason,
            len(open_todos),
        )
        return {
            "jump_to": "model",
            "completion_wrapped": True,
            "messages": self._note(
                state,
                "wrap_up",
                f"Stop working now — {reason}. Give your final answer: "
                "state each open plan item and its status (done, "
                "blocked and why, or remaining), then your best "
                "partial result.",
                result=wrap_up_result_text(reason, open_todos),
            ),
        }


class SupervisorRunToCompletionMiddleware(RunToCompletionMiddleware):
    """The workflow supervisor's run-to-completion, plus one nudge per turn
    when an open todo's ``[Agent Name]`` prefix names no agent it can
    transfer to (the plan would otherwise stall on that item).

    ``agent_names`` are listed in the nudge; ``known_names`` also count as
    existing (node names, the supervisor itself). ``turn_key`` names a state
    dict that outlives one run of the supervisor node (its turn state), so
    the nudge fires once per turn, not once per re-entry after a handoff.

    ``final_step_on`` (harness flag ``forced_final_step``, C-166; fix
    ITMLEDSI-9261 N1): the limit's last allowed call is the forced answer
    with tool_choice none, so the wrap-up after a cut needs two calls left,
    not one. False: today's check.

    ``test_chat`` (C-54, the platform's workflow test chat only): the
    unknown-agent note and check result ask for ask_user instead of closing
    the item (:data:`_TEST_CHAT_UNKNOWN_NOTE`). False: today's text.
    """

    resets_counters_per_turn = False
    #: Not for the supervisor: its counters outlive a turn and it re-enters
    #: after every handoff.
    keeps_answer_after_nudge = False

    def __init__(
        self,
        *,
        agent_names: Iterable[str],
        known_names: Iterable[str] = (),
        turn_key: str | None = None,
        final_step_on: bool = False,
        test_chat: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._agent_names = list(agent_names)
        self._known_names = list(known_names)
        self._turn_key = turn_key
        self._final_step_on = bool(final_step_on)
        self._test_chat = bool(test_chat)

    def _test_chat_words(self, text: str, pair: tuple[str, str]) -> str:
        """``text`` with today's phrase swapped for the test chat's (C-54)."""
        return text.replace(pair[0], pair[1], 1) if self._test_chat else text

    def before_agent(self, state, runtime):
        """The carried-over note, worded for a reply when the previous turn
        ended by asking the user (ask_user, plan 2.16): ``reply_to`` in the
        turn state (supervisor_planning.TURN_REPLY_TO_KEY) is that question."""
        update = super().before_agent(state, runtime)
        turn = state.get(self._turn_key) if self._turn_key else None
        question = turn.get("reply_to") if isinstance(turn, dict) else None
        if not update or not question:
            return update
        return {
            "messages": [
                HumanMessage(
                    additional_kwargs={INTERNAL_MESSAGE_KEY: "ask_reply"},
                    content=(
                        "Context: at the end of the previous turn you asked the "
                        f'user: "{question}". Their new message is the reply. '
                        "These plan items are still open:\n"
                        f"{_todo_lines(_open_todos(state))}\n"
                        "Continue them using the reply. If the reply changes the "
                        "objective, update the todo list first."
                    ),
                )
            ]
        }

    def _unknown_nudged(self, state: dict[str, Any]) -> bool:
        if state.get("unknown_agent_nudged"):
            return True
        turn = state.get(self._turn_key) if self._turn_key else None
        return bool(isinstance(turn, dict) and turn.get("unknown_agent_nudged"))

    def _with_turn_flag(self, state: dict[str, Any], update: dict[str, Any], key: str) -> dict[str, Any]:
        if self._turn_key:
            turn = state.get(self._turn_key)
            turn = dict(turn) if isinstance(turn, dict) else {}
            update[self._turn_key] = {**turn, key: True}
        return update

    # ------------------------------------------ the wrap-up after a cut (1c ii)
    def _wrapped_hand_backs(self, state: dict[str, Any]) -> list[str]:
        turn = state.get(self._turn_key) if self._turn_key else None
        done = turn.get(_CUT_WRAPPED_KEY) if isinstance(turn, dict) else None
        return [str(i) for i in done] if isinstance(done, list) else []

    def _cut_floor_due(self, state: dict[str, Any]) -> list[tuple[str, str, str]]:
        """The cut hand-backs when the wrap-up after a cut is due: enforce
        mode, no wrap-up yet in this run of the supervisor, a model call left
        for the wrap-up's reply (else the call limit would end the turn on
        its own text instead of the draft; with the forced final step on, a
        call that is not the forced one: it runs without tools and ends the
        turn whatever the note asks), and a member's latest hand-back cut
        that no wrap-up has answered."""
        if enforcement_mode() != "enforce" or state.get("completion_wrapped"):
            return []
        last_free_call = self._run_limit - (1 if self._final_step_on else 0)
        if int(state.get("run_model_call_count", 0) or 0) >= last_free_call:
            return []
        cuts = _cut_hand_backs(state.get("messages") or [])
        wrapped = set(self._wrapped_hand_backs(state))
        if all(call_id in wrapped for _, _, call_id in cuts):
            return []
        return cuts

    def _cut_wrap_up(
        self,
        state: dict[str, Any],
        hand_backs: list[tuple[str, str, str]],
        *,
        only_after: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        cuts = [(name, reason) for name, reason, _ in hand_backs]
        open_todos = _open_todos(state)
        logger.info(
            "[RUN_TO_COMPLETION] wrap-up after a cut hand-back: %s; %d plan items open",
            [f"{name} ({reason})" for name, reason in cuts],
            len(open_todos),
        )
        self._event("cut_wrap_ups")
        update: dict[str, Any] = {
            "completion_wrapped": True,
            "messages": self._note(
                state,
                "wrap_up",
                cut_wrap_up_text(cuts, open_todos),
                result=cut_wrap_up_result_text(cuts, open_todos),
                only_after=only_after,
            ),
        }
        if self._turn_key:
            turn = state.get(self._turn_key)
            turn = dict(turn) if isinstance(turn, dict) else {}
            wrapped = [*self._wrapped_hand_backs(state), *(i for _, _, i in hand_backs)]
            update[self._turn_key] = {**turn, _CUT_WRAPPED_KEY: list(dict.fromkeys(wrapped))}
        return update

    def _closes_plan(self, state: dict[str, Any]) -> bool:
        """The last reply only called write_todos (all answered) and every
        todo is now completed: SupervisorCloseWithAnswerMiddleware would end
        the turn on it."""
        messages = state.get("messages") or []
        if not messages or not isinstance(messages[-1], ToolMessage):
            return False
        reply = platform_notes.last_reply(messages)
        calls = platform_notes.model_calls(reply)
        if not calls or any(c.get("name") != _TODO_TOOL_NAME for c in calls):
            return False
        todos = state.get("todos") or []
        return bool(todos) and all(
            isinstance(t, dict) and t.get("status") == "completed" for t in todos
        )

    @hook_config(can_jump_to=["model"])
    def after_model(self, state, runtime):
        """A final answer after a cut hand-back with no plan item open: the
        wrap-up first (once). With items open the completion nudges run as
        today (the supervisor may still hand off to an agent that has not
        run); a closing todo write then gets the wrap-up in before_model."""
        if _is_final_answer_attempt(state) and not _open_todos(state):
            cuts = self._cut_floor_due(state)
            if cuts:
                return {"jump_to": "model", **self._cut_wrap_up(state, cuts)}
        return super().after_model(state, runtime)

    def before_model(self, state, runtime):
        """After a cut hand-back, a todo write that closes the plan gets the
        wrap-up (it would end the turn). Otherwise one nudge per turn when
        an open todo names an agent that has no transfer tool (the plan
        would otherwise stall on it), only before any member has handed
        back this turn."""
        if enforcement_mode() != "enforce":
            return None
        if self._closes_plan(state):
            cuts = self._cut_floor_due(state)
            if cuts:
                return self._cut_wrap_up(state, cuts, only_after=(_TODO_TOOL_NAME,))
        if self._unknown_nudged(state):
            return None
        unknown = unknown_todo_agents(
            _open_todos(state), [*self._agent_names, *self._known_names]
        )
        if not unknown:
            return None
        if handed_back_this_turn(state.get("messages") or []):
            # 1c(i): the reply to the note would end the turn instead of the
            # answer from the members' results. Logged once per turn.
            logger.info(
                "[RUN_TO_COMPLETION] unknown agents in the plan after a hand-back: %s; "
                "no plan check",
                unknown,
            )
            self._event("plan_checks_skipped")
            return self._with_turn_flag(
                state, {"unknown_agent_nudged": True}, "unknown_agent_nudged"
            )
        logger.info("[RUN_TO_COMPLETION] unknown agents in the plan: %s", unknown)
        self._event("unknown_agent_nudges")
        update: dict[str, Any] = {
            "unknown_agent_nudged": True,
            # Carried on the supervisor's own plan write only: after a
            # handoff the last reply is the hand-back pair, not its reply.
            "messages": self._note(
                state,
                "unknown_agent",
                self._test_chat_words(
                    "Your plan names agents that do not exist: "
                    f"{', '.join(unknown)}. The agents you can transfer to "
                    f"are: {', '.join(self._agent_names) or 'none'}. Rewrite "
                    "the todo list with write_todos so every item names one "
                    "of these agents; if no agent fits an item, mark it "
                    "completed with a note explaining why.",
                    _TEST_CHAT_UNKNOWN_NOTE,
                ),
                result=self._test_chat_words(
                    unknown_agent_result_text(unknown, self._agent_names),
                    _TEST_CHAT_UNKNOWN_RESULT,
                ),
                only_after=(_TODO_TOOL_NAME,),
            ),
        }
        if self._turn_key:
            turn = state.get(self._turn_key)
            turn = dict(turn) if isinstance(turn, dict) else {}
            update[self._turn_key] = {**turn, "unknown_agent_nudged": True}
        return update
