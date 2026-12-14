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

    ``None`` when the last human message is not a completion nudge, when
    anything else happened after it (another tool, text, an injected message)
    or when the message before the nudge is not a text answer.
    """
    messages = state.get("messages") or []
    nudge_at = None
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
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
                or getattr(msg, "invalid_tool_calls", None)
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
        or getattr(answer, "tool_calls", None)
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
    ) -> None:
        """``on_event`` receives ``completion_nudges`` and
        ``completion_answers_kept`` (and, in the supervisor subclass,
        ``unknown_agent_nudges``) for counters."""
        super().__init__()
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
                "messages": [
                    HumanMessage(
                        additional_kwargs={INTERNAL_MESSAGE_KEY: "completion_nudge"},
                        content=(
                            "You attempted to finish, but these plan items are "
                            f"still open:\n{_todo_lines(open_todos)}\n"
                            "Continue working on them now. If an item is "
                            "infeasible or blocked, use write_todos to mark it "
                            "completed with a note explaining why."
                        )
                    )
                ],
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
            "messages": [
                HumanMessage(
                    additional_kwargs={INTERNAL_MESSAGE_KEY: "wrap_up"},
                    content=(
                        f"Stop working now — {reason}. Give your final answer: "
                        "state each open plan item and its status (done, "
                        "blocked and why, or remaining), then your best "
                        "partial result."
                    )
                )
            ],
        }


class SupervisorRunToCompletionMiddleware(RunToCompletionMiddleware):
    """The workflow supervisor's run-to-completion, plus one nudge per turn
    when an open todo's ``[Agent Name]`` prefix names no agent it can
    transfer to (the plan would otherwise stall on that item).

    ``agent_names`` are listed in the nudge; ``known_names`` also count as
    existing (node names, the supervisor itself). ``turn_key`` names a state
    dict that outlives one run of the supervisor node (its turn state), so
    the nudge fires once per turn, not once per re-entry after a handoff.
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
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._agent_names = list(agent_names)
        self._known_names = list(known_names)
        self._turn_key = turn_key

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

    def before_model(self, state, runtime):
        """One nudge per turn when an open todo names an agent that has no
        transfer tool (the plan would otherwise stall on it)."""
        if enforcement_mode() != "enforce":
            return None
        if self._unknown_nudged(state):
            return None
        unknown = unknown_todo_agents(
            _open_todos(state), [*self._agent_names, *self._known_names]
        )
        if not unknown:
            return None
        logger.info("[RUN_TO_COMPLETION] unknown agents in the plan: %s", unknown)
        self._event("unknown_agent_nudges")
        update: dict[str, Any] = {
            "unknown_agent_nudged": True,
            "messages": [
                HumanMessage(
                    additional_kwargs={INTERNAL_MESSAGE_KEY: "unknown_agent"},
                    content=(
                        "Your plan names agents that do not exist: "
                        f"{', '.join(unknown)}. The agents you can transfer to "
                        f"are: {', '.join(self._agent_names) or 'none'}. Rewrite "
                        "the todo list with write_todos so every item names one "
                        "of these agents; if no agent fits an item, mark it "
                        "completed with a note explaining why."
                    )
                )
            ],
        }
        if self._turn_key:
            turn = state.get(self._turn_key)
            turn = dict(turn) if isinstance(turn, dict) else {}
            update[self._turn_key] = {**turn, "unknown_agent_nudged": True}
        return update
