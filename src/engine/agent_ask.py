"""C-21: ask-the-user for an ordinary agent (harness flag ``agent_ask_user``,
ITMLEDSI-9261).

The workflow supervisor already has ``ask_user`` (plan 2.16,
``supervisor_planning.SupervisorAskUserMiddleware``); an agent did not, and
was told to ask. This gives a top-level agent the same tool, ended the same
way: the call never runs, the turn ends with the question as its answer, and
the user's next message is the reply. Nothing parks, so it never competes
with an approval pause (chat HIL) for the one resume route.

Who can ask is decided by the chat handler, never by the model: it marks the
agent definition (:func:`attach`) with

- ``chat``: a person is in the conversation. The answer carries the ask
  metadata (``supervisor_planning.METADATA_KEY_ASK_USER``), so the handler's
  tail emits the ``ask`` frame and stores ``ask_user`` on the reply, as for
  the supervisor; the chat panel shows it the same way.
- ``unattended``: nobody can answer now (a test run, a headless caller that
  asked for auto-resume). The run ends with the question as its plain
  answer; there is no ask frame. The answer carries the done checks'
  existing ``incomplete`` record, reason "needs user input"
  (:data:`NEEDS_INPUT_RECORD`), so the done frame's notice says the run
  did not finish (re-review decision 3 / 18d). The record also keeps the
  done-check gate from repairing the question. Chat is unchanged.

An unmarked build (a workflow member, a helper, a plan node, a golden
evaluation run) gets no tool: today's behaviour. With the flag off nothing
here is reached and the agent is built byte for byte as today.

One identical copy lives in agentbuilder-be (``src/engine/agent_ask.py``);
``test/test_agent_ask_user_c21.py`` compares them.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Annotated, Any

from langchain.agents.middleware import AgentMiddleware, ModelCallLimitMiddleware
from langchain.agents.middleware.types import hook_config
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool, tool

from src.engine import member_report
from src.engine.harness_flags import harness_flag
from src.engine.supervisor_planning import (
    ASK_MAX_OPTIONS,
    ASK_QUESTION_MAX_CHARS,
    ASK_USER_TOOL_NAME,
    METADATA_KEY_ASK_USER,
    TODO_TOOL_NAME,
    _clean_text,
    _todo_tool_message,
    ask_answer_text,
    ask_options,
)

logger = logging.getLogger(__name__)

FLAG = "agent_ask_user"
#: The attribute the chat handler sets on the agent definition.
SCOPE_ATTR = "_ask_user_scope"
CHAT = "chat"
UNATTENDED = "unattended"
MODES = (CHAT, UNATTENDED)
#: C-45 (harness flag member_typed_report): a workflow member's question to
#: its supervisor. Not in :data:`MODES`: attach / mode_of / bind never take
#: it; only :func:`bind_member` does.
MEMBER = "member"
#: D-9 (Rahul, 2026-12-21: "For 5 Yes I accept because that makes sense for the
#: supervisor as well"): a member of a several-agent workflow, old agents
#: included, gets ask_user in member mode. :func:`bind_member` still requires
#: the flags member_typed_report and turn_spend_block, so the operator's off
#: switch stays TOKEN_OPT_MEMBER_TYPED_REPORT=false.
MEMBER_MODE_BOUND = True
#: additional_kwargs key on the answer that is a question, in both modes:
#: the done-check gate never stamps it incomplete itself. The same literal
#: as done_checks.ASKED_KEY (this module does not import done_checks).
ASKED_KEY = "aos_asked_user"
#: done_checks.DONE_CHECK_KEY (the same literal): the outcome record on an
#: answer. An unattended question carries :data:`NEEDS_INPUT_RECORD`.
DONE_CHECK_KEY = "aos_done_check"
#: 18d: the run asked a question nobody could answer during it. The done
#: checks' existing ``incomplete`` record (done_checks.STATUS_INCOMPLETE);
#: no new status or field.
NEEDS_INPUT = "needs user input"
NEEDS_INPUT_RECORD: dict[str, Any] = {
    "status": "incomplete",
    "passed": [],
    "failed": [{"check": ASK_USER_TOOL_NAME, "detail": NEEDS_INPUT}],
}

_TOOL_DOC = (
    "Ask the user ONE question and end your turn; their next message is the "
    "answer. Only for a required input that is missing or ambiguous where a "
    "wrong guess would waste real work."
)
_QUESTION_DOC = "The one question to ask, in plain words."
_OPTIONS_DOC = (
    f"The possible answers when they are known: at most {ASK_MAX_OPTIONS}, "
    "each a few words. Omit for an open question."
)

CHAT_SECTION = (
    "## ASKING THE USER\n"
    "You can ask the user ONE question with the ask_user tool. It ends your "
    "turn: the user sees the question and their next message is the answer. "
    "Ask only when a required input is missing or ambiguous and a wrong guess "
    "would waste real work; pass `options` when the possible answers are "
    "known. Never ask for something that is already in this conversation or "
    "that a tool can look up, and do not ask the user to confirm routine "
    "steps. Never call ask_user in the same response as another tool."
)
UNATTENDED_SECTION = (
    "## ASKING THE USER\n"
    "Nobody can answer a question during this run. Call ask_user only when "
    "you cannot go on without an input that is missing or ambiguous: the run "
    "then ends with your question as its answer. Otherwise make a reasonable "
    "assumption, say which, and finish the work."
)
MEMBER_SECTION = (
    "## ASKING FOR MORE CONTEXT\n"
    "You work for a workflow supervisor. Call ask_user only when the task "
    "cannot be done without an input that is missing or ambiguous and a wrong "
    "guess would waste real work: your run then ends with your question, and "
    "the supervisor answers it, asks the user, or finishes without you. Never "
    "ask for something a tool can look up, and never call ask_user in the "
    "same response as another tool."
)


def attach(definition: Any, mode: str | None) -> None:
    """Mark ``definition`` as a run where the agent may ask (``chat``) or
    where nobody can answer (``unattended``). ``None``: no mark. Never
    raises."""
    if mode not in MODES or definition is None:
        return
    try:
        object.__setattr__(definition, SCOPE_ATTR, mode)
    except Exception:
        logger.warning("[ASK_USER] could not mark the agent definition", exc_info=True)


def mode_of(definition: Any) -> str | None:
    """``chat`` / ``unattended`` when the handler marked this build and the
    flag is on for the agent; else None (no tool). Never raises."""
    mode = getattr(definition, SCOPE_ATTR, None)
    if mode not in MODES:
        return None
    try:
        return mode if harness_flag(FLAG, definition) else None
    except Exception:
        logger.warning("[ASK_USER] flag unreadable; no ask_user", exc_info=True)
        return None


def create_tool() -> BaseTool:
    """The agent's ``ask_user(question, options=None)``. Its body runs only if
    :class:`AgentAskUserMiddleware` could not end the turn."""

    @tool(ASK_USER_TOOL_NAME, description=_TOOL_DOC)
    def ask_user(
        question: Annotated[str, _QUESTION_DOC],
        options: Annotated[list[str] | None, _OPTIONS_DOC] = None,
    ) -> str:
        return (
            "Not asked: the question could not be shown to the user. Continue "
            "with a reasonable assumption and say which."
        )

    return ask_user


class AgentAskUserMiddleware(AgentMiddleware):
    """Ends the turn when the agent calls ``ask_user``.

    ``after_model`` on the response that asked: no tool in that response runs
    (the tool node is skipped). Every call is answered so the history stays
    valid: the ask, any other tool ("not run"), and a write_todos call, whose
    list is applied. The turn ends with ``ask_answer_text`` as its answer,
    with the ask metadata only when ``interactive``; otherwise with the
    ``incomplete`` record :data:`NEEDS_INPUT_RECORD`. An empty question
    ends nothing: the calls are answered with an error and the model is
    called again.

    Placed before ModelCallLimitMiddleware in the list (:func:`bind`):
    after_model hooks run last-first, so it runs after the call is counted
    and before the todo, done-check and invalid-call gates, whose notes must
    not refuse this ending. On any error it does nothing (the tool body then
    answers "not asked").
    """

    def __init__(self, *, interactive: bool, member: bool = False) -> None:
        super().__init__()
        self.interactive = interactive
        # C-45: a member's question also carries member_report's key.
        self.member = member

    @hook_config(can_jump_to=["end", "model"])
    def after_model(self, state, runtime):
        try:
            return self._end_with_ask(state)
        except Exception:
            logger.exception("[ASK_USER] the ask could not end the turn")
            return None

    def _end_with_ask(self, state) -> dict[str, Any] | None:
        messages = state.get("messages") or []
        last = messages[-1] if messages else None
        if not isinstance(last, AIMessage) or not last.tool_calls:
            return None
        calls = list(last.tool_calls)
        asks = [c for c in calls if c.get("name") == ASK_USER_TOOL_NAME]
        if not asks:
            return None
        ask = asks[0]
        args = ask.get("args") or {}
        question = _clean_text(args.get("question"), ASK_QUESTION_MAX_CHARS)
        options = ask_options(args.get("options"))
        todo_calls = [c for c in calls if c.get("name") == TODO_TOOL_NAME]
        batched = (todo_calls[-1].get("args") or {}).get("todos") if todo_calls else None
        replies: list[ToolMessage] = []
        for call in calls:
            name = str(call.get("name") or "")
            if name == TODO_TOOL_NAME:
                replies.append(_todo_tool_message(call))
                continue
            if call is ask:
                content = (
                    "Asked the user. Your turn ends here; their reply arrives as "
                    "the next message."
                    if question
                    else "Not asked: the question is empty. Call ask_user again "
                    "with one question, or continue without asking."
                )
            elif name == ASK_USER_TOOL_NAME:
                content = "Not asked: ask only one question per response."
            else:
                content = (
                    "Not run: it was sent with an ask_user call. Call it again on "
                    "its own if it is still needed."
                )
            replies.append(
                ToolMessage(
                    content=content,
                    name=name,
                    tool_call_id=call["id"],
                    status="success" if call is ask and question else "error",
                )
            )
        update: dict[str, Any] = {}
        if isinstance(batched, list):
            update["todos"] = list(batched)
        if not question:
            return {**update, "messages": replies, "jump_to": "model"}
        answer = AIMessage(
            content=ask_answer_text(question, options),
            name=last.name,
            additional_kwargs=(
                {
                    ASKED_KEY: True,
                    METADATA_KEY_ASK_USER: {"question": question, "options": options},
                }
                if self.interactive
                else {ASKED_KEY: True, DONE_CHECK_KEY: _needs_input_record()}
            ),
        )
        if self.member and not self.interactive:
            answer.additional_kwargs[member_report.MEMBER_QUESTION_KEY] = {
                "question": question,
                "options": options,
            }
        logger.info("[ASK_USER] the agent asked the user (interactive=%s)", self.interactive)
        return {**update, "messages": [*replies, answer], "jump_to": "end"}


def _needs_input_record() -> dict[str, Any]:
    """A fresh copy of :data:`NEEDS_INPUT_RECORD` (never the shared dict)."""
    return {
        **NEEDS_INPUT_RECORD,
        "passed": [],
        "failed": [dict(f) for f in NEEDS_INPUT_RECORD["failed"]],
    }


def _insert_before_call_limit(middleware: list, item: Any) -> None:
    for index, existing in enumerate(middleware):
        if isinstance(existing, ModelCallLimitMiddleware):
            middleware.insert(index, item)
            return
    middleware.append(item)


def bind(
    definition: Any,
    tools: list,
    middleware: list,
    prompt: str,
    add_section: Callable[[str, str], str],
    *,
    mode: str | None = None,
) -> str:
    """Give a marked build ``ask_user``: the tool appended to ``tools``, the
    middleware put before the call limit in ``middleware``, the section added
    to ``prompt`` with ``add_section(prompt, section)``. Returns the prompt.

    ``mode``: ``chat`` / ``unattended`` when the caller knows it (the
    template); else the mark on ``definition``. The flag is read from
    ``definition``. Unmarked, flag off, an agent that already has a tool
    named ``ask_user``, or any error: the lists and the prompt are left as
    they were."""
    try:
        if mode is None:
            mode = mode_of(definition)
        elif mode not in MODES or not harness_flag(FLAG, definition):
            mode = None
        if mode is None:
            return prompt
        if any(getattr(t, "name", None) == ASK_USER_TOOL_NAME for t in tools):
            logger.info("[ASK_USER] the agent has its own ask_user; not added")
            return prompt
        section = CHAT_SECTION if mode == CHAT else UNATTENDED_SECTION
        new_prompt = add_section(prompt, section)
        ask_tool = create_tool()
        handler = AgentAskUserMiddleware(interactive=mode == CHAT)
    except Exception:
        logger.exception("[ASK_USER] not bound; the agent runs without it")
        return prompt
    tools.append(ask_tool)
    _insert_before_call_limit(middleware, handler)
    return new_prompt


def member_mode_on() -> bool:
    """C-45: a workflow member may ask its supervisor: :data:`MEMBER_MODE_BOUND`
    (D-9) and the supervisor-level flags member_typed_report and
    turn_spend_block (the bound on questions in a row reads its ledger)."""
    if not MEMBER_MODE_BOUND:
        return False
    try:
        from src.engine.harness_flags import supervisor_flag

        return supervisor_flag(member_report.FLAG) and supervisor_flag("turn_spend_block")
    except Exception:
        logger.warning("[ASK_USER] flags unreadable; no member ask_user", exc_info=True)
        return False


def bind_member(
    tools: list,
    middleware: list,
    prompt: str,
    add_section: Callable[[str, str], str],
    *,
    member: bool,
) -> str:
    """C-45: give a workflow member (``member``) ``ask_user`` in member mode:
    its question ends the run as its answer, with the needs-input record (the
    done-check gate leaves it unrepaired) and the member-question key the
    supervisor's report reads. Not a member, :func:`member_mode_on` false, a
    member with its own ``ask_user``, or any error: the lists and the prompt
    are left as they were."""
    try:
        if not member or not member_mode_on():
            return prompt
        if any(getattr(t, "name", None) == ASK_USER_TOOL_NAME for t in tools):
            logger.info("[ASK_USER] the member has its own ask_user; not added")
            return prompt
        new_prompt = add_section(prompt, MEMBER_SECTION)
        ask_tool = create_tool()
        handler = AgentAskUserMiddleware(interactive=False, member=True)
    except Exception:
        logger.exception("[ASK_USER] member mode not bound; the member runs without it")
        return prompt
    tools.append(ask_tool)
    _insert_before_call_limit(middleware, handler)
    return new_prompt
