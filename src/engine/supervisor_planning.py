"""Planning-supervisor controls: latency, streaming lanes, direct return,
parallel handoffs and brief-only context.

Measured on QA template 213 (AgentOS-Docs
bugfixes/BUG-2026-10-26-decision-board-slow-agent-response.md, plan
plans/WORKFLOW-CHAT-SUPERVISOR-V2-PLAN.md): the supervisor was half of all
LLM time in a multi-agent turn and the UI showed every agent's answer and
then the supervisor restating it. Each control has an env kill switch; a pod
restart applies a change.

- Reasoning effort. The supervisor adopts the strongest agent model, and a
  "Deep Thinking" catalog model resolves to effort ``high``, so 68% of its
  output was hidden reasoning spent picking the next agent.
  ``SUPERVISOR_REASONING_EFFORT`` (default ``medium``) sets its effort;
  ``inherit`` keeps the model's tier default.
- Todo round trips. The planning addon asked for every status change as its
  own response, so each handoff cost a todo-only LLM call followed by a
  transfer-only call. ``SUPERVISOR_BATCH_TODOS`` (default on) asks for the todo
  update in the same response as the transfer, and the handoff tool below
  keeps that two-call message valid.
- Streaming lanes. ``SUPERVISOR_STREAM_NODE_TAGS`` (default on) stamps every
  token/thinking/tool/todo frame with the graph node that produced it
  (``supervisor`` or the agent's node name) so the UI can render one lane per
  agent instead of one bubble that interleaves all of them.
- Direct return. ``SUPERVISOR_DIRECT_RETURN`` (default on) lets the
  supervisor mark a transfer ``return_directly``: the agent's reply ends the
  turn and the supervisor never regenerates it. It is also set automatically
  when the transfer's batched todo update leaves that item as the only open
  one and it is the turn's only delegation (no earlier agent's result would
  be dropped).
- Parallel handoffs. ``SUPERVISOR_PARALLEL_HANDOFFS`` (default on) lets the
  supervisor transfer several independent todos in one response. The handoff
  tool fans out with ``Send``; the branches join and the supervisor runs once.
  ``SUPERVISOR_MAX_PARALLEL`` (default 4) caps the fan-out.
- Brief-only context. ``SUPERVISOR_BRIEF_HANDOFFS`` (default off) makes the
  transfer carry a ``brief`` and gives the agent that brief (plus this turn's
  attachments) instead of the supervisor's whole conversation.
- Turn state (plan phase 2B). The outer graph keeps ``supervisor_turn`` next
  to the messages, so the supervisor's todos and its model-call count survive
  a handoff and completion is enforced after the first one.
  ``SUPERVISOR_RUN_LIMIT`` (default 75) caps the supervisor's model calls per
  turn and ends the turn with a plain message.
- Member failures. ``SUPERVISOR_CATCH_AGENT_ERRORS`` (default on) turns an
  exception in a member agent into a failure reply the supervisor can act on;
  ``SUPERVISOR_AGENT_TIMEOUT_SECONDS`` (default 1800, 0 off) bounds one
  member run.
- Counters. :class:`SupervisorTurnStats` counts what the supervisor did in a
  turn (handoffs, nudges, failures, ...); the chat path starts one per turn.
- Delegation features (plan phase 2C), all default ON (runtime fix plan
  item 7) and switched off per workflow or by env:
  :class:`SupervisorFeatures`, resolved once per app build by
  :func:`resolve_supervisor_features` (``agent_workflow.supervisor_features``,
  then ``SUPERVISOR_<NAME>``, then on). ``task_handoffs``: every
  transfer carries a ``task``; ``brief_context``: the agent gets only that
  task unless the transfer shares the conversation; ``plan_when_needed``:
  todos only for multi-step requests; ``hide_agent_config``: no
  connection-settings block in the supervisor's user turn (read by the
  handler); ``result_contract``: every member result is ``ok``, ``partial``
  or ``failed`` and only ``ok`` may go straight to the user;
  ``acceptance_check``: the supervisor checks each result and may correct
  an agent, at most ``SUPERVISOR_MAX_HANDOFFS_PER_AGENT`` transfers per agent
  per turn; ``resumable_agents``: a follow-up gives an agent its own earlier
  exchanges (``agent_threads`` in the outer state).
- Interaction features (plan phase 2D), default ON, resolved the same way.
  ``ask_user``: the supervisor gets an ``ask_user`` tool; a call ends the
  turn with the question as its answer and keeps the plan open
  (:class:`SupervisorAskUserMiddleware`). ``midrun_messages``: a message the
  user sends while the turn runs is queued (by the chat route) and added to
  the turn at the supervisor's next model call
  (:class:`SupervisorMidrunMessagesMiddleware`). ``history_budget``: the
  post-turn thread trim keeps pairs within ``SUPERVISOR_HISTORY_TOKEN_BUDGET``
  tokens with compact answers (read by the handler).
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import json
import logging
import os
import re
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Annotated, Any, NotRequired, TypedDict

from langchain.agents.middleware import AgentMiddleware, ModelCallLimitMiddleware
from langchain.agents.middleware.types import AgentState, PrivateStateAttr, hook_config
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool, InjectedToolCallId, tool
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import InjectedState
from langgraph.types import Command, Send
from langgraph_supervisor.handoff import (
    METADATA_KEY_HANDOFF_DESTINATION,
    create_handoff_back_messages,
    create_handoff_tool,
)

_log = logging.getLogger(__name__)

TODO_TOOL_NAME = "write_todos"
SUPERVISOR_NODE = "supervisor"
HANDOFF_TOOL_PREFIX = "transfer_to_"
TRANSFER_BACK_PREFIX = "transfer_back_to_"

# ToolMessage.response_metadata keys the handoff tool stamps and the agent
# node reads back (the message history is the only state shared by the
# ``goto`` and the ``Send`` paths, so the handoff rides on it).
METADATA_KEY_DIRECT_RETURN = "direct_return"
METADATA_KEY_BRIEF = "handoff_brief"
METADATA_KEY_PARALLEL = "parallel_handoff"
# Task handoffs (2.10/2.11): the task, its expected output, and whether the
# agent also gets the conversation.
METADATA_KEY_TASK = "handoff_task"
METADATA_KEY_EXPECTED_OUTPUT = "handoff_expected_output"
METADATA_KEY_SHARE_CONVERSATION = "share_conversation"

# additional_kwargs key marking a message the platform injected; the stored
# thread and the turn scope never take it for a user turn. Same value as
# src.utility.state_trimmer.INTERNAL_MESSAGE_KEY (this module is mirrored
# into the standalone app, so it does not import it).
INTERNAL_MESSAGE_KEY = "aos_internal"

# Branch-state key: the supervisor's response and every reply to it, which
# the agent node writes to the parent history. langgraph's ToolNode merges
# parent Commands that fan out with Send into a fresh Command and drops
# their ``update``, so the replies cannot travel on the Command itself.
HANDOFF_PARENT_MESSAGES_KEY = "_handoff_parent_messages"

# Outer-graph key carrying the supervisor's per-turn state across handoffs:
# ``{"todos": [...], "model_calls": int, "unknown_agent_nudged": bool}``.
SUPERVISOR_TURN_KEY = "supervisor_turn"

# additional_kwargs key on the reply a failed member run returns to the
# supervisor: ``{"agent", "error_type", "reason", "timeout"}``.
METADATA_KEY_AGENT_FAILURE = "agent_failure"
AGENT_FAILURE_PREFIX = "[agent failure]"

# additional_kwargs key on the message that ends a turn at the call limit.
METADATA_KEY_RUN_LIMIT = "supervisor_run_limit"
# CONTEXT-RESUME-AFTER-CUT: additional_kwargs key on a member's final message
# when its turn budget ended the run (src/engine/turn_cut.py CUT_MARKER_KEY),
# and the outer-graph channel holding the thread's open cut record. Literal
# here: the standalone app's copy of this module has no turn_cut.
METADATA_KEY_TURN_CUT = "aos_turn_cut"
TURN_CUT_KEY = "turn_cut"

# Result contract (2.12): additional_kwargs key on a member's final message,
# ``{"agent", "status", "reason"}``; a result that is not ``ok`` also starts
# with ``[agent result: <status>] <reason>`` for the supervisor.
METADATA_KEY_AGENT_RESULT = "agent_result"
AGENT_RESULT_PREFIX = "[agent result:"
RESULT_OK = "ok"
RESULT_PARTIAL = "partial"
RESULT_FAILED = "failed"
# The text ModelCallLimitMiddleware(exit_behavior="end") gives the message it
# ends a member run with (langchain's _build_limit_exceeded_message).
_CALL_LIMIT_TEXT = re.compile(r"^\s*Model call limits exceeded:")
_ARTIFACT_ID = re.compile(r"\bart_[0-9A-Z]{20}\b")

# Resumable agents (2.15): the transfer's ``continue_previous`` (in its
# reply's response_metadata), and the outer-graph key holding each agent's
# last exchanges: ``{agent: [{"task", "result", "status", "artifacts"}]}``.
METADATA_KEY_CONTINUE_PREVIOUS = "continue_previous"
AGENT_THREADS_KEY = "agent_threads"

# Ask the user (2.16): the tool, the additional_kwargs key on the answer an
# ask ends the turn with (``{"question", "options"}``), and the
# ``supervisor_turn`` keys for the question this turn ended with and, on the
# next turn, the question the user's message answers.
ASK_USER_TOOL_NAME = "ask_user"
METADATA_KEY_ASK_USER = "ask_user"
TURN_ASKED_KEY = "asked"
TURN_REPLY_TO_KEY = "reply_to"
ASK_MAX_OPTIONS = 6
ASK_OPTION_MAX_CHARS = 120
ASK_QUESTION_MAX_CHARS = 2000

# Messages sent while a turn runs (2.17): the INTERNAL_MESSAGE_KEY value of
# the message that adds one to the turn, the additional_kwargs key holding
# the user's own text (the trimmer appends it to the stored user turn), and
# the custom stream event the handler turns into a ``notice`` frame.
MIDRUN_MESSAGE_KIND = "midrun_message"
MIDRUN_TEXT_KEY = "aos_midrun_text"
MIDRUN_NOTICE_EVENT = "aos_midrun_message"

_VALID_EFFORTS = {"minimal", "low", "medium", "high", "xhigh"}
_DEFAULT_EFFORT = "medium"
_DEFAULT_MAX_PARALLEL = 4
_DEFAULT_RUN_LIMIT = 75
_DEFAULT_AGENT_TIMEOUT = 1800
_FAILURE_REASON_CHARS = 200
_DEFAULT_RESULT_MAX_CHARS = 20000
# A ceiling against a runaway turn, not a loop guard: on QA the old 3 only
# ever refused legitimate work (plan ITMLEDSI-8949, H5a).
_DEFAULT_MAX_HANDOFFS_PER_AGENT = 8
# What the supervisor's own read_tool_output returns per call (T1); member
# agents keep the store's 16,000.
_DEFAULT_RESULT_READ_CHARS = 60000
_DEFAULT_THREAD_EXCHANGES = 3
_DEFAULT_THREAD_RESULT_CHARS = 6000
_DEFAULT_HISTORY_TOKEN_BUDGET = 12000

# A member failure reaches the supervisor as a reply that starts with
# AGENT_FAILURE_PREFIX (see wrap_agent_node).
_FAILURE_RULE = (
    f'\nIf an agent\'s reply starts with "{AGENT_FAILURE_PREFIX}", that agent '
    "did not finish: if the cause is fixable (a wrong or missing input), "
    "transfer to it once more with the corrected instruction; otherwise tell "
    "the user plainly which step failed and why."
)

_PLAN_HEAD = (
    "\n\n## Plan first (required)\n"
    "Before any delegation, write a todo list with the write_todos tool: one "
    "item per task the request contains, each prefixed with the exact agent "
    'that will handle it, e.g. "[Dev Debugger] clone <repo> and fix the '
    'defect". '
)

SUPERVISOR_PLANNING_ADDON = (
    _PLAN_HEAD + "Then execute items ONE at a time via the transfer tools, "
    "marking each todo in_progress/completed as you go. Never call two "
    "transfer tools in the same turn. You cannot give a final answer while "
    "todos are open." + _FAILURE_RULE
)

# The batched add-ons' rule for the closing todo update; with the closing
# answer on (fix plan item 12) it becomes _CLOSE_WITH_ANSWER_RULE.
_LAST_TODO_RULE = (
    "Never send a response that only updates todos, except the last one that "
    "marks the final item completed before you answer."
)
_CLOSE_WITH_ANSWER_RULE = (
    "Never send a response that only updates todos: the response that marks "
    "the last items completed also carries your final answer, in the same "
    "message, and ends your turn."
)

SUPERVISOR_PLANNING_ADDON_BATCHED = (
    _PLAN_HEAD + "Then execute items ONE at a time via the transfer tools.\n"
    "Update the todo list in the SAME response as each transfer: call "
    "write_todos (finished items completed, the item you are starting "
    "in_progress) together with that transfer tool. " + _LAST_TODO_RULE
    + " Never call two transfer tools in the same "
    "turn. You cannot give a final answer while todos are open." + _FAILURE_RULE
)

# "Take one action at a time" (core protocol v1) is about tool steps; the
# rule says transfers are the exception, so the two do not contradict.
_PARALLEL_RULE = (
    "Transfers are the exception to taking one action at a time: transfer "
    "every todo that does not depend on another todo's result in the "
    "SAME response (one transfer tool call per agent, at most {max_parallel} "
    "at once); sequence only the todos that need an earlier result. "
)

SUPERVISOR_PLANNING_ADDON_PARALLEL = (
    _PLAN_HEAD + "Then execute the items via the transfer tools.\n"
    + _PARALLEL_RULE
    + "Update the todo list in the SAME response as the transfers: call "
    "write_todos (finished items completed, the items you are starting "
    "in_progress) together with the transfer tool calls. " + _LAST_TODO_RULE
    + " You cannot give a final answer "
    "while todos are open." + _FAILURE_RULE
)

DIRECT_RETURN_ADDON = (
    "\nWhen one agent's reply will be the complete answer to the user "
    "(typically the last todo, or the only one), pass return_directly=true on "
    "that transfer: the agent answers the user directly and you are not "
    "called again. Do not use it when you still have to combine several "
    "agents' results."
)

BRIEF_ADDON = (
    "\nEvery transfer carries a `brief`: the agent sees ONLY that brief and "
    "this turn's attachments, not this conversation. Put everything it needs "
    "in the brief: the task, every identifier, path, URL or value from the "
    "conversation, the relevant results of earlier agents, and the expected "
    "output format."
)

# --- plan_when_needed (2.13): new add-ons; the ones above stay for the
# feature-off path. Each keeps the execution rules of its flag-off twin
# (same text after the head), for the case where a plan is written.
_PLAN_WHEN_NEEDED_HEAD = (
    "\n\n## When to plan\n"
    "Plan from the current request only; use earlier turns only when the "
    "current request refers to them.\n"
    "- A conversational message, or a question about your previous answer: "
    "answer it directly, with no todo list and no transfer.\n"
    "- A request one agent can do in one step: transfer to that agent "
    "directly, without a todo list.\n"
    "- A request that needs three or more steps or more than one agent: "
    "first write a todo list with the write_todos tool: one item per task, "
    "each prefixed with the exact agent that will handle it, e.g. "
    '"[Dev Debugger] clone <repo> and fix the defect". '
)


def _execution_rules(addon: str) -> str:
    """The flag-off add-on without its "Plan first (required)" head."""
    return addon[len(_PLAN_HEAD) :]


SUPERVISOR_PLANNING_ADDON_WHEN_NEEDED = _PLAN_WHEN_NEEDED_HEAD + _execution_rules(
    SUPERVISOR_PLANNING_ADDON
)
SUPERVISOR_PLANNING_ADDON_WHEN_NEEDED_BATCHED = (
    _PLAN_WHEN_NEEDED_HEAD + _execution_rules(SUPERVISOR_PLANNING_ADDON_BATCHED)
)
SUPERVISOR_PLANNING_ADDON_WHEN_NEEDED_PARALLEL = (
    _PLAN_WHEN_NEEDED_HEAD + _execution_rules(SUPERVISOR_PLANNING_ADDON_PARALLEL)
)

# The supervisor's TodoListMiddleware prompt under plan_when_needed. The
# library's own says "Do not batch up multiple steps before marking them as
# completed", which contradicts updating the todos in the same response as
# the transfers; this one defers to the planning rules.
_TODO_WHEN_NEEDED_HEAD = (
    "## `write_todos`\n\n"
    "You have the `write_todos` tool to plan a multi-step request. Use it only "
    "as the planning rules in this prompt say: for a request that needs three "
    "or more steps or more than one agent. Do not use it for a conversational "
    "message, a question about your previous answer or a single-step request.\n"
    "Update the list when the planning rules say, in the same response as the "
    "transfers where they allow it. Never call `write_todos` more than once in "
    "one response.\n\n"
)
_TODO_FINISHING = (
    "## Finishing\n\n"
    "When all work is done, write your final answer in the message after your "
    "last `write_todos` call. Start it with the content the user asked for, "
    "not a confirmation that the work is done."
)
SUPERVISOR_TODO_SYSTEM_PROMPT = _TODO_WHEN_NEEDED_HEAD + _TODO_FINISHING

# --- the closing answer (fix plan item 12): the response that marks the last
# items completed carries the answer, and SupervisorCloseWithAnswerMiddleware
# ends the turn on it, instead of one more model call that only answers.
_TODO_FINISHING_WITH_ANSWER = (
    "## Finishing\n\n"
    "When all work is done, write your final answer in the same response as "
    "the `write_todos` call that marks the last items completed; that response "
    "ends your turn. Start the answer with the content the user asked for, not "
    "a confirmation that the work is done."
)
SUPERVISOR_TODO_SYSTEM_PROMPT_CLOSING = _TODO_WHEN_NEEDED_HEAD + _TODO_FINISHING_WITH_ANSWER
# Plan-first (plan_when_needed off): the library's todo prompt says "do not
# batch" and "answer after the last write_todos call", against the planning
# rules; this one defers to them.
SUPERVISOR_TODO_SYSTEM_PROMPT_PLAN_FIRST = (
    "## `write_todos`\n\n"
    "You have the `write_todos` tool for the plan the planning rules in this "
    "prompt require. Update the list when the planning rules say, in the same "
    "response as the transfers. Never call `write_todos` more than once in one "
    "response.\n\n" + _TODO_FINISHING_WITH_ANSWER
)

# --- task_handoffs (2.10) / brief_context (2.11)
_TASK_CONTRACT = (
    "a `task` that contains: the objective; every input and identifier the "
    "agent needs from the conversation (ids, names, paths, dates, the "
    "relevant result of an earlier agent); the expected output; and any "
    "limits"
)

TASK_HANDOFF_ADDON = (
    f"\nEvery transfer carries {_TASK_CONTRACT}. Put the expected output in "
    "`expected_output` as well. Write the task so the agent can do the work "
    "from it alone; do not rely on the agent re-reading this conversation. A "
    "transfer without a task is refused and you must call it again with one."
)

BRIEF_CONTEXT_ADDON = (
    "\nThe agent sees ONLY the task and this turn's attachments, not this "
    "conversation. Pass share_conversation=true only when the agent needs "
    "the thread itself, for example to summarise or continue the discussion; "
    "it then gets the conversation as well as the task."
)

# --- result_contract (2.12) / acceptance_check (2.14) / resumable_agents (2.15)
RESULT_CONTRACT_ADDON = (
    f'\nAn agent\'s reply that starts with "{AGENT_RESULT_PREFIX} partial]" is '
    "not the answer: the agent stopped before finishing (the reason follows the "
    "marker). Do not present it as complete. Either transfer to that agent "
    "again with a narrower task for what is missing, or tell the user plainly "
    "what was done and what is missing."
)

ACCEPTANCE_CHECK_ADDON = (
    "\nAfter an agent returns, compare its result with the request and with "
    "the expected output you gave it. If it does not meet them, transfer to "
    "that agent once more with a specific correction: what is wrong and what "
    "you need instead. Do not restate or redo a result that already meets "
    "them. An agent takes at most {max_handoffs} transfers per turn (each new "
    "user message starts a new count); after that, finish with what you have "
    "or explain what is missing."
)

# SUPERVISOR_SPLIT_MIXED_TRANSFER (H1): added only with the switch on, so
# the prompt is unchanged with it off.
SPLIT_TRANSFER_ADDON = (
    "\nCall any other tool in its own response, before or after a transfer, "
    "never in the same response as a transfer (write_todos is the exception "
    "the rules above allow)."
)

RESUMABLE_AGENTS_ADDON = (
    "\nWhen the request follows up on an agent's earlier work in this "
    'conversation (for example "change the second chart"), pass '
    "continue_previous=true on the transfer to that agent: it then gets its "
    "own earlier tasks and results back."
)

# --- ask_user (2.16)
ASK_USER_ADDON = (
    "\nYou can ask the user ONE question with the ask_user tool. It ends your "
    "turn: the user sees the question and their next message is the answer; "
    "open plan items stay open until then. Ask only when a required input is "
    "missing or ambiguous and a wrong guess would waste real work. Ask one "
    "question, and pass `options` when the possible answers are known (at "
    f"most {ASK_MAX_OPTIONS}, each a few words). Never ask for something that "
    "is already in this conversation or that an agent can look up, and do not "
    "ask the user to confirm routine steps. Never call ask_user in the same "
    "response as a transfer: ask first, delegate after the reply."
)


# ----------------------------------------------------------------- env flags
def _flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("false", "0", "no", "off")


def supervisor_reasoning_effort() -> str | None:
    """Effort for the supervisor model, or None to keep its tier default."""
    raw = os.getenv("SUPERVISOR_REASONING_EFFORT", _DEFAULT_EFFORT).strip().lower()
    if raw in ("", "inherit"):
        return None
    return raw if raw in _VALID_EFFORTS else _DEFAULT_EFFORT


def batch_todos_enabled() -> bool:
    """Whether the supervisor batches todo updates with its transfer call."""
    return _flag("SUPERVISOR_BATCH_TODOS", True)


def stream_node_tags_enabled() -> bool:
    """Whether stream frames carry the producing graph node (UI lanes)."""
    return _flag("SUPERVISOR_STREAM_NODE_TAGS", True)


def direct_return_enabled() -> bool:
    """Whether a transfer may end the turn with the agent's own reply.

    Default on (verified on dev 2026-10-28): the supervisor no longer makes a
    final re-answer call when one agent's reply is the complete answer. Set
    ``SUPERVISOR_DIRECT_RETURN=false`` to restore the always-synthesise path.
    """
    return _flag("SUPERVISOR_DIRECT_RETURN", True)


def parallel_handoffs_enabled() -> bool:
    """Whether the supervisor may transfer to several agents in one response.

    Default on (verified on dev 2026-10-28): independent todos fan out with
    ``Send`` and join in one supervisor call. Set
    ``SUPERVISOR_PARALLEL_HANDOFFS=false`` to restore one-transfer-per-turn.
    """
    return _flag("SUPERVISOR_PARALLEL_HANDOFFS", True)


def brief_handoffs_enabled() -> bool:
    """Whether agents receive the transfer brief instead of the whole chat.

    Default OFF: the only control that can make an answer worse (a thin brief
    omits context the agent needed). Opt in per template with
    ``SUPERVISOR_BRIEF_HANDOFFS=true`` once the answer-quality judge (plan
    phase 0b) clears it.
    """
    return _flag("SUPERVISOR_BRIEF_HANDOFFS", False)


def max_parallel_handoffs() -> int:
    """Fan-out cap for one supervisor response (at least 1)."""
    raw = os.getenv("SUPERVISOR_MAX_PARALLEL", "").strip()
    try:
        return max(1, int(raw)) if raw else _DEFAULT_MAX_PARALLEL
    except ValueError:
        return _DEFAULT_MAX_PARALLEL


def _int_env(name: str, default: int, minimum: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        _log.warning("%s=%r is not an integer; using %d", name, raw, default)
        return default
    if value < minimum:
        _log.warning("%s=%r is below %d; using %d", name, raw, minimum, default)
        return default
    return value


def supervisor_run_limit() -> int:
    """Supervisor model calls allowed in one turn (``SUPERVISOR_RUN_LIMIT``)."""
    return _int_env("SUPERVISOR_RUN_LIMIT", _DEFAULT_RUN_LIMIT, 1)


# Graph steps the supervisor sub-graph takes per model call, worst case with
# every feature on (fix plan item 7): five before_model hooks, the model, four
# after_model hooks and the tool node (eight with the features off); plus
# seven per entry (before_agent x3, the before_model hooks of the call the
# limit refuses, after_agent). Measured in test_supervisor_parity_2b (off)
# and test_supervisor_runtime_fix (on).
SUPERVISOR_STEPS_PER_MODEL_CALL = 11
SUPERVISOR_STEPS_PER_ENTRY = 7
# With SUPERVISOR_SPLIT_MIXED_TRANSFER on: its after_model and before_model
# hooks on every call, plus, on a split, the tool node, two before_model
# hooks and the tool node again for the re-issued transfer.
SUPERVISOR_SPLIT_STEPS_PER_MODEL_CALL = 5
_RECURSION_MARGIN = 50
_MIN_RECURSION_LIMIT = 500


def supervisor_recursion_limit(run_limit: int | None = None) -> int:
    """LangGraph recursion limit for a workflow run: high enough that
    ``SUPERVISOR_RUN_LIMIT`` (the graceful stop) always fires first."""
    calls = run_limit if run_limit is not None else supervisor_run_limit()
    per_call = SUPERVISOR_STEPS_PER_MODEL_CALL
    if split_mixed_transfer_enabled():
        per_call += SUPERVISOR_SPLIT_STEPS_PER_MODEL_CALL
    needed = (
        per_call * calls
        + SUPERVISOR_STEPS_PER_ENTRY
        + _RECURSION_MARGIN
    )
    return max(_MIN_RECURSION_LIMIT, needed)


def catch_agent_errors_enabled() -> bool:
    """Whether a member agent's exception returns to the supervisor as a
    failure reply instead of ending the turn (``SUPERVISOR_CATCH_AGENT_ERRORS``)."""
    return _flag("SUPERVISOR_CATCH_AGENT_ERRORS", True)


def agent_timeout_seconds() -> float | None:
    """Wall-clock limit for one member run, or None when disabled (0)."""
    value = _int_env("SUPERVISOR_AGENT_TIMEOUT_SECONDS", _DEFAULT_AGENT_TIMEOUT, 0)
    return float(value) if value > 0 else None


def result_max_chars() -> int:
    """Member result length the supervisor reads inline under the result
    contract (``SUPERVISOR_RESULT_MAX_CHARS``); longer is ``oversized``."""
    return _int_env("SUPERVISOR_RESULT_MAX_CHARS", _DEFAULT_RESULT_MAX_CHARS, 1000)


def max_handoffs_per_agent() -> int:
    """Transfers to one agent allowed per turn under the acceptance check
    (``SUPERVISOR_MAX_HANDOFFS_PER_AGENT``)."""
    return _int_env(
        "SUPERVISOR_MAX_HANDOFFS_PER_AGENT", _DEFAULT_MAX_HANDOFFS_PER_AGENT, 1
    )


def supervisor_result_read_chars() -> int:
    """Characters the supervisor's ``read_tool_output`` returns per call
    (``SUPERVISOR_RESULT_READ_CHARS``), so one read fetches the rest of a cut
    member result; member agents keep the store's own cap."""
    return _int_env("SUPERVISOR_RESULT_READ_CHARS", _DEFAULT_RESULT_READ_CHARS, 1000)


def split_mixed_transfer_enabled() -> bool:
    """Whether a response with a transfer and another tool runs the other
    tool first and then re-issues the transfer (H1,
    :class:`SupervisorSplitTransferMiddleware`).

    Default OFF: the split sends the provider one response as two assistant
    messages, which has not been run against the gateway's Responses API.
    ``SUPERVISOR_SPLIT_MIXED_TRANSFER=true`` turns it on.
    """
    return _flag("SUPERVISOR_SPLIT_MIXED_TRANSFER", False)


def fanout_keeps_step_enabled() -> bool:
    """Whether a parallel hand-off writes the supervisor's whole step (its
    own tool calls and results before the transfers) to the workflow
    history, as a single hand-off does (H2, ``SUPERVISOR_FANOUT_KEEPS_STEP``,
    default on)."""
    return _flag("SUPERVISOR_FANOUT_KEEPS_STEP", True)


def agent_thread_exchanges() -> int:
    """Exchanges kept per agent for resumable agents
    (``SUPERVISOR_AGENT_THREAD_EXCHANGES``)."""
    return _int_env("SUPERVISOR_AGENT_THREAD_EXCHANGES", _DEFAULT_THREAD_EXCHANGES, 1)


def agent_thread_result_chars() -> int:
    """Characters of each kept result (``SUPERVISOR_AGENT_THREAD_RESULT_CHARS``)."""
    return _int_env(
        "SUPERVISOR_AGENT_THREAD_RESULT_CHARS", _DEFAULT_THREAD_RESULT_CHARS, 200
    )


def supervisor_history_token_budget() -> int:
    """Token budget of a workflow's stored thread under ``history_budget``
    (``SUPERVISOR_HISTORY_TOKEN_BUDGET``); the latest pair is always kept."""
    return _int_env(
        "SUPERVISOR_HISTORY_TOKEN_BUDGET", _DEFAULT_HISTORY_TOKEN_BUDGET, 500
    )


# Direct return next to the acceptance check (both default on): a transfer
# that returns directly is never checked.
_DIRECT_WITH_CHECK = (
    " A result that returns directly is not checked by you, so use "
    "return_directly=true only when you would accept that agent's reply as it is."
)


def supervisor_todo_system_prompt(
    features: SupervisorFeatures, *, close_with_answer: bool = False
) -> str | None:
    """The supervisor's TodoListMiddleware prompt, or None for the library's
    own: :data:`SUPERVISOR_TODO_SYSTEM_PROMPT` under plan_when_needed; with
    ``close_with_answer`` (the batched rules, and the caller adds
    :class:`SupervisorCloseWithAnswerMiddleware`) one whose finishing rule
    matches it, for either planning mode."""
    if close_with_answer and (batch_todos_enabled() or parallel_handoffs_enabled()):
        if features.plan_when_needed:
            return SUPERVISOR_TODO_SYSTEM_PROMPT_CLOSING
        return SUPERVISOR_TODO_SYSTEM_PROMPT_PLAN_FIRST
    return SUPERVISOR_TODO_SYSTEM_PROMPT if features.plan_when_needed else None


def supervisor_planning_addon(
    features: SupervisorFeatures | None = None, *, close_with_answer: bool = False
) -> str:
    """The planning addon for the current flag settings and ``features``
    (default: env only, see :func:`resolve_supervisor_features`).

    ``close_with_answer`` (fix plan item 12; the caller adds
    :class:`SupervisorCloseWithAnswerMiddleware`): the batched rules ask for
    the answer in the response that closes the todos, not in one after it."""
    if features is None:
        features = resolve_supervisor_features(None)
    when_needed = features.plan_when_needed
    if parallel_handoffs_enabled():
        addon = (
            SUPERVISOR_PLANNING_ADDON_WHEN_NEEDED_PARALLEL
            if when_needed
            else SUPERVISOR_PLANNING_ADDON_PARALLEL
        ).format(max_parallel=max_parallel_handoffs())
    elif batch_todos_enabled():
        addon = (
            SUPERVISOR_PLANNING_ADDON_WHEN_NEEDED_BATCHED
            if when_needed
            else SUPERVISOR_PLANNING_ADDON_BATCHED
        )
    else:
        addon = (
            SUPERVISOR_PLANNING_ADDON_WHEN_NEEDED
            if when_needed
            else SUPERVISOR_PLANNING_ADDON
        )
    if close_with_answer:
        addon = addon.replace(_LAST_TODO_RULE, _CLOSE_WITH_ANSWER_RULE)
    if direct_return_enabled():
        addon += DIRECT_RETURN_ADDON
        if features.acceptance_check:
            addon += _DIRECT_WITH_CHECK
    if features.task_handoffs:
        addon += TASK_HANDOFF_ADDON
        if features.brief_context:
            addon += BRIEF_CONTEXT_ADDON
    elif features.brief_context:
        addon += BRIEF_ADDON
    if features.result_contract:
        addon += RESULT_CONTRACT_ADDON
    if features.acceptance_check:
        addon += ACCEPTANCE_CHECK_ADDON.format(max_handoffs=max_handoffs_per_agent())
    if features.resumable_agents:
        addon += RESUMABLE_AGENTS_ADDON
    if features.ask_user:
        addon += ASK_USER_ADDON
    if split_mixed_transfer_enabled():
        addon += SPLIT_TRANSFER_ADDON
    return addon


# ------------------------------------------------- delegation features (2C)
@dataclass(frozen=True)
class SupervisorFeatures:
    """Supervisor behaviour switched on per workflow (plan phase 2C).

    Every field of the value type defaults to off (an explicit "all off");
    a workflow's resolved features default to on (see
    :func:`supervisor_feature_sources`). ``brief_context`` with ``task_handoffs``
    off is the legacy brief mode (``SUPERVISOR_BRIEF_HANDOFFS``: a ``brief``
    argument instead of a task).
    """

    task_handoffs: bool = False
    brief_context: bool = False
    plan_when_needed: bool = False
    hide_agent_config: bool = False
    result_contract: bool = False
    acceptance_check: bool = False
    resumable_agents: bool = False
    # Phase 2D.
    ask_user: bool = False
    midrun_messages: bool = False
    history_budget: bool = False

    @property
    def legacy_brief(self) -> bool:
        return self.brief_context and not self.task_handoffs

    def as_dict(self) -> dict[str, bool]:
        return asdict(self)


SUPERVISOR_FEATURE_NAMES = (
    "task_handoffs",
    "brief_context",
    "plan_when_needed",
    "hide_agent_config",
    "result_contract",
    "acceptance_check",
    "resumable_agents",
    "ask_user",
    "midrun_messages",
    "history_budget",
)
SUPERVISOR_FEATURES_KEY = "supervisor_features"
_TRUE_WORDS = ("true", "1", "yes", "on")
_FALSE_WORDS = ("false", "0", "no", "off")
_LOGGED_ONCE: set[str] = set()


def _log_once(key: str, message: str, *args: Any) -> None:
    if key in _LOGGED_ONCE:
        return
    _LOGGED_ONCE.add(key)
    _log.warning(message, *args)


def feature_env_name(name: str) -> str:
    """``task_handoffs`` -> ``SUPERVISOR_TASK_HANDOFFS``."""
    return f"SUPERVISOR_{name.upper()}"


def _feature_env(name: str) -> bool | None:
    """The env value for one feature, or None when unset or invalid."""
    env = feature_env_name(name)
    raw = os.getenv(env)
    if raw is None or not raw.strip():
        return None
    value = raw.strip().lower()
    if value in _TRUE_WORDS:
        return True
    if value in _FALSE_WORDS:
        return False
    _log_once(f"env:{env}:{value}", "%s=%r is not a boolean; ignored", env, raw)
    return None


def _workflow_of(template_data: dict | None) -> dict:
    workflow = (template_data or {}).get("agent_workflow")
    if isinstance(workflow, str):
        try:
            workflow = json.loads(workflow)
        except ValueError:
            return {}
    return workflow if isinstance(workflow, dict) else {}


def workflow_supervisor_features(template_data: dict | None) -> dict[str, bool]:
    """The workflow's own settings, ``agent_workflow.supervisor_features``:
    known names with boolean values only (anything else is ignored with a
    warning, never an error at run time)."""
    raw = _workflow_of(template_data).get(SUPERVISOR_FEATURES_KEY)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        _log_once(f"wf:type:{type(raw).__name__}", "supervisor_features is not an object; ignored")
        return {}
    out: dict[str, bool] = {}
    for name, value in raw.items():
        if name in SUPERVISOR_FEATURE_NAMES and isinstance(value, bool):
            out[name] = value
        else:
            _log_once(f"wf:{name}", "supervisor_features.%s=%r ignored", name, value)
    return out


# Where a feature's effective value came from (the editor shows it, plan 3.0a).
SOURCE_WORKFLOW = "workflow"
SOURCE_ENV = "env"
SOURCE_DEFAULT = "default"
SOURCE_MEMBER = "member"
# A switch neither the workflow nor the env sets is on (fix plan item 7).
_FEATURE_DEFAULT = True


def _legacy_brief_env() -> bool | None:
    """``SUPERVISOR_BRIEF_HANDOFFS`` when it is set, else None."""
    raw = os.getenv("SUPERVISOR_BRIEF_HANDOFFS")
    if raw is None or not raw.strip():
        return None
    return brief_handoffs_enabled()


def supervisor_feature_sources(
    template_data: dict | None = None,
) -> dict[str, tuple[bool, str]]:
    """``{name: (value, source)}`` for every feature, in
    :data:`SUPERVISOR_FEATURE_NAMES` order: ``agent_workflow.supervisor_features.<name>``
    (``workflow``), then ``SUPERVISOR_<NAME>`` (``env``), then on (``default``).

    ``brief_context`` that neither sets falls back to the legacy
    ``SUPERVISOR_BRIEF_HANDOFFS`` when that is set (which keeps its ``brief``
    argument), else follows ``task_handoffs`` (the brief-only context needs a
    task). Set through its own keys it needs ``task_handoffs``, which is then
    treated as on.
    """
    configured = workflow_supervisor_features(template_data)
    out: dict[str, tuple[bool, str]] = {}
    for name in SUPERVISOR_FEATURE_NAMES:
        if name in configured:
            out[name] = (configured[name], SOURCE_WORKFLOW)
            continue
        env = _feature_env(name)
        out[name] = (env, SOURCE_ENV) if env is not None else (_FEATURE_DEFAULT, SOURCE_DEFAULT)
    task_value, task_source = out["task_handoffs"]
    brief_value, brief_source = out["brief_context"]
    if brief_source == SOURCE_DEFAULT:
        legacy = _legacy_brief_env()
        if legacy is not None:
            out["brief_context"] = (legacy, SOURCE_ENV)
        elif not task_value:
            out["brief_context"] = (False, SOURCE_DEFAULT)
    elif brief_value and not task_value:
        _log_once(
            "brief_without_tasks",
            "[SUPERVISOR] brief_context requires task_handoffs; treating "
            "task_handoffs as on",
        )
        out["task_handoffs"] = (True, task_source)
    return out


def resolve_supervisor_features(template_data: dict | None = None) -> SupervisorFeatures:
    """The workflow's features: ``agent_workflow.supervisor_features.<name>``,
    then ``SUPERVISOR_<NAME>``, then on. Resolved once per app build (see
    :func:`supervisor_feature_sources`)."""
    sources = supervisor_feature_sources(template_data)
    return SupervisorFeatures(**{name: value for name, (value, _) in sources.items()})


def validate_supervisor_features(value: Any) -> dict[str, bool | None] | None:
    """The save path's check of ``agent_workflow.supervisor_features``: an
    object of known feature names to booleans or null (null removes that
    name's stored value, see :func:`merge_supervisor_features`), or null
    (no settings). Raises ValueError naming what is wrong."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("supervisor_features must be an object of feature names to true/false")
    unknown = sorted(str(k) for k in value if k not in SUPERVISOR_FEATURE_NAMES)
    if unknown:
        raise ValueError(
            f"Unknown supervisor feature(s): {', '.join(unknown)}. Known: "
            f"{', '.join(SUPERVISOR_FEATURE_NAMES)}"
        )
    bad = sorted(k for k, v in value.items() if v is not None and not isinstance(v, bool))
    if bad:
        raise ValueError(f"supervisor_features.{bad[0]} must be true, false or null")
    return dict(value)


SUPERVISOR_MODEL_KEY = "supervisor_model"
_SUPERVISOR_MODEL_MAX_CHARS = 200
# The supervisor's model when neither the workflow nor SUPERVISOR_DEFAULT_MODEL
# names one: the planner service's model (fix plan item 8). The env set to
# ``member`` (or empty) keeps the strongest member agent's model instead.
SUPERVISOR_DEFAULT_MODEL_FALLBACK = "gpt-5.4"
_MEMBER_MODEL_WORDS = ("", "member")


def supervisor_default_model_setting() -> tuple[str | None, str]:
    """``(model, source)`` from ``SUPERVISOR_DEFAULT_MODEL``: the env value
    (``env``); ``(None, "member")`` when it is ``member`` or empty (the
    strongest member agent's model); unset, :data:`SUPERVISOR_DEFAULT_MODEL_FALLBACK`
    (``default``)."""
    raw = os.getenv("SUPERVISOR_DEFAULT_MODEL")
    if raw is None:
        return SUPERVISOR_DEFAULT_MODEL_FALLBACK, SOURCE_DEFAULT
    value = raw.strip()
    if value.lower() in _MEMBER_MODEL_WORDS:
        return None, SOURCE_MEMBER
    return value, SOURCE_ENV


def supervisor_model_setting(template_data: dict | None) -> tuple[str | None, str]:
    """``(model, source)`` the supervisor asks for: the workflow's
    ``agent_workflow.supervisor_model`` (``workflow``), else
    :func:`supervisor_default_model_setting`. ``None`` with ``member``: the
    strongest member agent's model, known only once the agents are loaded."""
    stored = _workflow_of(template_data).get(SUPERVISOR_MODEL_KEY)
    if isinstance(stored, str) and stored.strip():
        return stored.strip(), SOURCE_WORKFLOW
    return supervisor_default_model_setting()


def supervisor_settings(template_data: dict | None) -> dict[str, Any]:
    """What the workflow's supervisor runs with, for the editor and the chat
    (plan 3.0a): ``{"features": {name: {"value", "source"}}, "model":
    {"value", "source"}}``, every feature name included."""
    model, model_source = supervisor_model_setting(template_data)
    return {
        "features": {
            name: {"value": value, "source": source}
            for name, (value, source) in supervisor_feature_sources(template_data).items()
        },
        "model": {"value": model, "source": model_source},
    }


def carry_supervisor_settings(workflow: Any, current_workflow: Any) -> Any:
    """``workflow`` (an older version being restored) with the current
    ``supervisor_features`` and ``supervisor_model`` in place of its own:
    a restore brings back the graph and the prompt, not the switches (plan
    3.0b). A setting the current workflow does not have is removed."""
    if not isinstance(workflow, dict):
        return workflow
    current = _workflow_of({"agent_workflow": current_workflow})
    out = dict(workflow)
    for key in (SUPERVISOR_FEATURES_KEY, SUPERVISOR_MODEL_KEY):
        if key in current:
            out[key] = current[key]
        else:
            out.pop(key, None)
    return out


def validate_supervisor_model(value: Any) -> str | None:
    """The save path's check of ``agent_workflow.supervisor_model``: a
    model name of at most 200 characters, or None when null or empty (no
    setting). Raises ValueError naming what is wrong."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if not isinstance(value, str):
        raise ValueError("supervisor_model must be a model name (a string) or null")
    if len(value) > _SUPERVISOR_MODEL_MAX_CHARS:
        raise ValueError(
            f"supervisor_model must be at most {_SUPERVISOR_MODEL_MAX_CHARS} characters"
        )
    return value


def _merge_supervisor_model(workflow: dict, stored: Any, *, strict: bool) -> dict:
    """``supervisor_model`` by the ``supervisor_features`` rule: omitted keeps
    the stored value, null or empty removes it, invalid raises (``strict``)
    or keeps the stored value (autosave). The workflow editor's save rebuilds
    ``agent_workflow`` from the canvas, so an omitted key is the usual case."""
    kept = stored if isinstance(stored, str) and stored.strip() else None
    if SUPERVISOR_MODEL_KEY not in workflow:
        return {**workflow, SUPERVISOR_MODEL_KEY: kept} if kept is not None else workflow
    try:
        value = validate_supervisor_model(workflow[SUPERVISOR_MODEL_KEY])
    except ValueError as exc:
        if strict:
            raise
        _log.warning("Autosave: invalid supervisor_model ignored (%s)", exc)
        value = kept
    out = dict(workflow)
    if value is None:
        out.pop(SUPERVISOR_MODEL_KEY)
    else:
        out[SUPERVISOR_MODEL_KEY] = value
    return out


def merge_supervisor_features(workflow: Any, stored_workflow: Any, *, strict: bool = True) -> Any:
    """``agent_workflow`` as a save writes it: ``supervisor_features`` the
    payload carries is validated and merged into the stored one by name (a
    client that knows only some names never drops the others; a name sent as
    null removes its stored value; null for the whole object removes all),
    and a payload that omits it keeps the stored one; ``supervisor_model``
    follows the same rule (see :func:`_merge_supervisor_model`); every other
    key stays as sent. ``strict=False`` (autosave) keeps the stored value
    instead of raising ValueError."""
    if not isinstance(workflow, dict):
        return workflow
    stored_wf = _workflow_of({"agent_workflow": stored_workflow})
    workflow = _merge_supervisor_model(
        workflow, stored_wf.get(SUPERVISOR_MODEL_KEY), strict=strict
    )
    stored = stored_wf.get(SUPERVISOR_FEATURES_KEY)
    if SUPERVISOR_FEATURES_KEY not in workflow:
        if isinstance(stored, dict):
            return {**workflow, SUPERVISOR_FEATURES_KEY: dict(stored)}
        return workflow
    try:
        value = validate_supervisor_features(workflow[SUPERVISOR_FEATURES_KEY])
    except ValueError as exc:
        if strict:
            raise
        _log.warning("Autosave: invalid supervisor_features ignored (%s)", exc)
        value = dict(stored) if isinstance(stored, dict) else None
    if value is not None:
        merged = dict(stored) if isinstance(stored, dict) else {}
        for name, flag in value.items():
            if flag is None:
                merged.pop(name, None)
            else:
                merged[name] = flag
        value = merged or None
    out = dict(workflow)
    if value is None:
        out.pop(SUPERVISOR_FEATURES_KEY)
    else:
        out[SUPERVISOR_FEATURES_KEY] = value
    return out


# ------------------------------------------------------------ stream lanes
def stream_node_of(event: dict[str, Any]) -> str | None:
    """The outer graph node a LangGraph ``astream_events`` event ran under.

    Inside a compiled sub-graph node the event's ``langgraph_node`` is the
    inner node (``model``, ``tools``, a middleware hook), so the owning node
    is the first segment of ``langgraph_checkpoint_ns``
    (``supervisor:<task>|model:<task>`` -> ``supervisor``).
    """
    metadata = event.get("metadata") or {}
    ns = metadata.get("langgraph_checkpoint_ns")
    if isinstance(ns, str) and ns:
        head = ns.split("|", 1)[0]
        return head.split(":", 1)[0] or None
    node = metadata.get("langgraph_node")
    return node if isinstance(node, str) and node else None


def stream_lanes_for(agents_array: list) -> dict[str, str]:
    """``node name -> display label`` for a supervisor graph's lanes."""
    lanes = {SUPERVISOR_NODE: "Supervisor"}
    for agent in agents_array:
        name = getattr(agent, "name", None)
        if name:
            lanes[name] = getattr(agent, "registry_name", None) or name
    return lanes


def frame_node_fields(
    event: dict[str, Any], lanes: dict[str, str] | None
) -> dict[str, str]:
    """``{"node", "node_label"}`` for a stream frame, or ``{}``.

    Empty when lanes are not known (single-agent runs), when tagging is off,
    or when the event's node is not one of the lanes, so every frame a legacy
    client reads is unchanged.
    """
    if not lanes or not stream_node_tags_enabled():
        return {}
    node = stream_node_of(event)
    if node is None or node not in lanes:
        return {}
    return {"node": node, "node_label": lanes[node]}


def is_answer_lane(fields: dict[str, Any]) -> bool:
    """Whether a frame's text belongs in the answer buffer (supervisor lane or
    an untagged stream). Agent lanes stream their own work; the answer comes
    from the graph state after the run."""
    return fields.get("node") in (None, SUPERVISOR_NODE)


# ---------------------------------------------------------------- counters
SUPERVISOR_STAT_NAMES = (
    "handoffs",
    "parallel_fanouts",
    "todo_writes",
    "completion_nudges",
    "unknown_agent_nudges",
    "direct_returns",
    "member_failures",
    "member_timeouts",
    "model_calls",
    "stops",
    # Phase 2C.
    "empty_tasks",
    "shared_conversations",
    "direct_answers",
    "partial_results",
    "oversized_results",
    "handoff_cap_hits",
    "redelegations",
    "resumed_agents",
    # Phase 2D.
    "asks",
    "midrun_messages",
    "queued_followups",
    "history_trimmed_pairs",
    # Plan 2.6: a member agent's approval paused the turn.
    "approvals_requested",
    # ITMLEDSI-8949: a mixed response split before its transfer (H1), and a
    # transfer handed to the library tool, which keeps no sibling result (H3).
    "split_transfers",
    "library_handoffs",
)


class SupervisorTurnStats:
    """What the supervisor did in one workflow turn.

    One object per turn, started by the chat path with :func:`start_turn_stats`
    and bumped from anywhere in the run with :func:`bump_stat` (graph nodes,
    middleware, tools: they run in copies of the turn's context, which share
    this object). Counter names are open: a later stage may bump a name that
    is not in :data:`SUPERVISOR_STAT_NAMES` and it is recorded too.
    """

    def __init__(self) -> None:
        self.counts: dict[str, int] = dict.fromkeys(SUPERVISOR_STAT_NAMES, 0)

    def bump(self, name: str, n: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + n

    def as_dict(self) -> dict[str, int]:
        return dict(self.counts)

    def log_line(self, event_id: Any) -> str:
        """``[SUPERVISOR] event=<id> handoffs=.. ...`` (one INFO line per turn)."""
        fields = " ".join(f"{k}={v}" for k, v in self.counts.items())
        return f"[SUPERVISOR] event={event_id} {fields}"


_TURN_STATS: contextvars.ContextVar[SupervisorTurnStats | None] = (
    contextvars.ContextVar("supervisor_turn_stats", default=None)
)


_PENDING_STATS: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "supervisor_pending_stats", default=()
)


def seed_next_turn_stats(*names: str) -> None:
    """Count ``names`` once on the next turn this context starts (for a
    caller that decides about a turn before the turn exists, e.g. a queued
    follow-up turn)."""
    _PENDING_STATS.set((*_PENDING_STATS.get(), *names))


def start_turn_stats() -> SupervisorTurnStats:
    """Fresh counters for the turn running in the current context (plus any
    :func:`seed_next_turn_stats` names, consumed here)."""
    stats = SupervisorTurnStats()
    pending = _PENDING_STATS.get()
    if pending:
        _PENDING_STATS.set(())
        for name in pending:
            stats.bump(name)
    _TURN_STATS.set(stats)
    return stats


def current_turn_stats() -> SupervisorTurnStats | None:
    return _TURN_STATS.get()


def bump_stat(name: str, n: int = 1) -> None:
    """Count one ``name`` for the current turn; a no-op outside a turn."""
    stats = _TURN_STATS.get()
    if stats is not None:
        stats.bump(name, n)


# -------------------------------------------------------------- turn state
def _keep_last(_left: Any, right: Any) -> Any:
    # Parallel branches each write the same turn state in one superstep.
    return right


# supervisor_turn key naming the turn a turn state belongs to (set when a
# new user message resets it), so the hand-off counts merge only within it.
TURN_ID_KEY = "turn_id"


def _merge_turn_state(left: Any, right: Any) -> Any:
    """``supervisor_turn`` reducer (H3): the last write, except the per-agent
    hand-off counts, which keep the highest count per agent when both writes
    belong to the same turn (parallel branches each write their own turn
    state in one superstep). A write without counts, or one for another turn
    (a new user message, the handler's ``{}`` reset), replaces them."""
    if not isinstance(left, dict) or not isinstance(right, dict):
        return _keep_last(left, right)
    turn_id = right.get(TURN_ID_KEY)
    if turn_id is None or left.get(TURN_ID_KEY) != turn_id:
        return _keep_last(left, right)
    ours = left.get(TURN_HANDOFFS_KEY)
    theirs = right.get(TURN_HANDOFFS_KEY)
    if not isinstance(ours, dict) or not isinstance(theirs, dict):
        return _keep_last(left, right)
    counts = dict(theirs)
    for name, count in ours.items():
        counts[name] = max(int(count or 0), int(counts.get(name) or 0))
    return {**right, TURN_HANDOFFS_KEY: counts}


def _merge_agent_threads(left: Any, right: Any) -> dict:
    # Per agent: parallel branches each write only their own agent's list in
    # one superstep, so a merge keeps every branch's exchange.
    out = dict(left) if isinstance(left, dict) else {}
    if isinstance(right, dict):
        out.update(right)
    return out


class SupervisorGraphState(TypedDict):
    """Outer supervisor graph state: the messages plus the supervisor's turn
    state, so its todos and call count survive a handoff (the library's
    ``_OuterState`` holds messages only), plus each agent's last exchanges
    (resumable agents; kept across turns, the post-turn trim rewrites only
    ``messages``)."""

    messages: Annotated[Sequence[AnyMessage], add_messages]
    supervisor_turn: Annotated[dict, _merge_turn_state]
    agent_threads: Annotated[dict, _merge_agent_threads]
    # The thread's open cut (CONTEXT-RESUME-AFTER-CUT BE-3): written only by
    # the chat handler (aupdate_state); a member's output never carries it.
    turn_cut: Annotated[dict, _keep_last]


# Private keys of the supervisor node (never its input or output): where
# this entry's step starts in ``messages`` (H2) and the transfer calls held
# back from a mixed response (H1).
STEP_START_KEY = "supervisor_step_start"
HELD_TRANSFERS_KEY = "supervisor_held_transfers"


class SupervisorAgentState(AgentState):
    """The supervisor node's own state: ``supervisor_turn`` in and out, and
    ``agent_threads`` in (a parallel ``Send`` payload is built from it)."""

    supervisor_turn: NotRequired[dict]
    agent_threads: NotRequired[dict]
    supervisor_step_start: NotRequired[Annotated[dict | None, PrivateStateAttr]]
    supervisor_held_transfers: NotRequired[Annotated[dict | None, PrivateStateAttr]]


def _turn_of(state: dict) -> dict:
    turn = state.get(SUPERVISOR_TURN_KEY)
    return dict(turn) if isinstance(turn, dict) else {}


def _is_new_turn(state: dict) -> bool:
    """The supervisor is entered for a new user message (not re-entered after
    a handoff, which leaves an agent reply or handoff-back message last)."""
    messages = state.get("messages") or []
    return bool(messages) and isinstance(messages[-1], HumanMessage)


def _is_final_answer(message: Any) -> bool:
    return isinstance(message, AIMessage) and not message.tool_calls


def _step_marker(messages: Sequence[AnyMessage]) -> dict:
    """:data:`STEP_START_KEY`: how many messages the supervisor was entered
    with, and the id of the last of them."""
    return {
        "count": len(messages),
        "last_id": getattr(messages[-1], "id", None) if messages else None,
    }


def _step_messages(state: dict, seed: str) -> list[BaseMessage]:
    """What the supervisor added in this entry before its last response (its
    own tool calls and their results; H2), or ``[]`` without a usable
    :data:`STEP_START_KEY`. A message without an id gets a stable one: each
    parallel branch writes the same copy, and ``add_messages`` keeps one per
    id."""
    marker = state.get(STEP_START_KEY)
    if not fanout_keeps_step_enabled() or not isinstance(marker, dict):
        return []
    messages = list(state.get("messages") or [])[:-1]
    start = marker.get("count")
    if not isinstance(start, int) or start > len(messages):
        return []
    last_id = marker.get("last_id")
    if start and last_id is not None and getattr(messages[start - 1], "id", None) != last_id:
        # The history was rewritten in place: find the entry point by id.
        start = next(
            (i + 1 for i, m in enumerate(messages) if getattr(m, "id", None) == last_id),
            None,
        )
        if start is None:
            return []
    return [
        m if m.id else m.model_copy(update={"id": f"handoff-step-{seed}-{n}"})
        for n, m in enumerate(messages[start:])
    ]


class SupervisorTurnMiddleware(AgentMiddleware):
    """Carries the supervisor's todos through ``supervisor_turn``.

    ``todos`` is input-omitted by TodoListMiddleware, so a re-entered
    supervisor starts with none; this restores them from the turn state and
    keeps the turn state in step. A new turn resets the counters and keeps
    only todos a previous turn left open (it was interrupted mid-plan; the
    run-to-completion middleware then offers to resume them). A final answer
    clears them, except the answer the call limit wrote and a question to the
    user (ask_user, 2.16): the next turn then carries ``reply_to`` (the
    question its user message answers) for the resume note.

    A new turn also gets a fresh :data:`TURN_ID_KEY` (the hand-off counts
    merge only within one turn, see :func:`_merge_turn_state`); with
    ``SUPERVISOR_FANOUT_KEEPS_STEP`` every entry records
    :data:`STEP_START_KEY` for a parallel hand-off.

    Must come before RunToCompletionMiddleware (its before_agent reads todos).
    """

    state_schema = SupervisorAgentState

    def before_agent(self, state, runtime):
        turn = _turn_of(state)
        update: dict[str, Any] = {}
        if _is_new_turn(state):
            asked = turn.get(TURN_ASKED_KEY)
            turn = {"todos": list(turn.get("todos") or []), TURN_ID_KEY: uuid.uuid4().hex}
            if asked:
                turn[TURN_REPLY_TO_KEY] = asked
            update[SUPERVISOR_TURN_KEY] = turn
        todos = turn.get("todos")
        if todos and not state.get("todos"):
            update["todos"] = list(todos)
        if fanout_keeps_step_enabled():
            # Where this entry's step starts (H2): a parallel hand-off writes
            # the messages after it to the workflow history.
            update[STEP_START_KEY] = _step_marker(state.get("messages") or [])
        return update or None

    def before_model(self, state, runtime):
        # Todos written by a tool call since the last model call (the
        # unbatched path, where write_todos is its own response).
        todos = state.get("todos")
        turn = _turn_of(state)
        if todos is None or todos == turn.get("todos"):
            return None
        return {SUPERVISOR_TURN_KEY: {**turn, "todos": list(todos)}}

    def after_agent(self, state, runtime):
        messages = state.get("messages") or []
        if not messages or not _is_final_answer(messages[-1]):
            return None
        if (messages[-1].additional_kwargs or {}).get(METADATA_KEY_RUN_LIMIT):
            return None  # cut off by the limit: the plan stays resumable
        if (messages[-1].additional_kwargs or {}).get(METADATA_KEY_ASK_USER):
            return None  # waiting for the user's answer: the plan stays open
        stats = current_turn_stats()
        if stats is not None and not stats.counts.get("handoffs"):
            # The turn ended without delegating (2.13 counter).
            stats.bump("direct_answers")
        turn = _turn_of(state)
        if not turn.get("todos") and not state.get("todos"):
            return None
        return {SUPERVISOR_TURN_KEY: {**turn, "todos": []}, "todos": []}


class SupervisorCallLimitMiddleware(ModelCallLimitMiddleware):
    """ModelCallLimitMiddleware counted per TURN, not per supervisor entry.

    The library counter restarts each time the supervisor sub-graph is
    entered, so it never reached its limit; this seeds it from
    ``supervisor_turn`` and writes it back after every call. At the limit
    the turn ends with a plain message instead of the library's text.
    Place it last (its after_model then runs first and is never skipped by
    another hook's jump).
    """

    def __init__(self, run_limit: int) -> None:
        super().__init__(run_limit=run_limit, exit_behavior="end")

    def before_agent(self, state, runtime):
        return {"run_model_call_count": int(_turn_of(state).get("model_calls") or 0)}

    def _limit_reached(self, state) -> dict | None:
        result = ModelCallLimitMiddleware.before_model(self, state, None)
        if not result:
            return None
        _log.warning(
            "[SUPERVISOR] run limit reached (%d model calls); ending the turn",
            self.run_limit,
        )
        return {
            **result,
            "messages": [
                AIMessage(
                    content=(
                        "I stopped working on this request because it reached the "
                        f"limit of {self.run_limit} coordination steps for one "
                        "message. The work done so far is above; send a follow-up "
                        "message to continue."
                    ),
                    name=SUPERVISOR_NODE,
                    additional_kwargs={METADATA_KEY_RUN_LIMIT: self.run_limit},
                )
            ],
        }

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime):
        return self._limit_reached(state)

    @hook_config(can_jump_to=["end"])
    async def abefore_model(self, state, runtime):
        return self._limit_reached(state)

    def after_model(self, state, runtime):
        update = dict(super().after_model(state, runtime) or {})
        calls = int(update.get("run_model_call_count") or 0)
        turn = _turn_of(state)
        update[SUPERVISOR_TURN_KEY] = {**turn, "model_calls": calls}
        bump_stat("model_calls")
        messages = state.get("messages") or []
        last = messages[-1] if messages else None
        writes = sum(
            1
            for c in (getattr(last, "tool_calls", None) or [])
            if c.get("name") == TODO_TOOL_NAME
        )
        if writes:
            bump_stat("todo_writes", writes)
        return update

    async def aafter_model(self, state, runtime):
        return self.after_model(state, runtime)


# ------------------------------------------------------- ask the user (2.16)
_ASK_TOOL_DOC = (
    "Ask the user ONE question and end your turn; their next message is the "
    "answer. Only for a required input that is missing or ambiguous where a "
    "wrong guess would waste real work. Never together with a transfer."
)
_ASK_QUESTION_DOC = "The one question to ask, in plain words."
_ASK_OPTIONS_DOC = (
    f"The possible answers when they are known: at most {ASK_MAX_OPTIONS}, "
    "each a few words. Omit for an open question."
)


def create_ask_user_tool() -> BaseTool:
    """The supervisor's ``ask_user(question, options=None)`` tool.

    Its body never runs in a supervisor built with
    :class:`SupervisorAskUserMiddleware`: the middleware ends the turn after
    the model call that asked, before the tool node.
    """

    @tool(ASK_USER_TOOL_NAME, description=_ASK_TOOL_DOC)
    def ask_user(
        question: Annotated[str, _ASK_QUESTION_DOC],
        options: Annotated[list[str] | None, _ASK_OPTIONS_DOC] = None,
    ) -> str:
        return "Not asked: the question could not be shown to the user."

    return ask_user


def _clean_text(value: Any, limit: int) -> str:
    text = re.sub(r"\s+", " ", value).strip() if isinstance(value, str) else ""
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def ask_options(value: Any) -> list[str]:
    """The options an ask shows: non-empty strings, whitespace folded, each
    at most ``ASK_OPTION_MAX_CHARS``, no repeats, at most ``ASK_MAX_OPTIONS``."""
    options: list[str] = []
    for item in value if isinstance(value, list) else []:
        text = _clean_text(item, ASK_OPTION_MAX_CHARS)
        if text and text not in options:
            options.append(text)
    return options[:ASK_MAX_OPTIONS]


def ask_answer_text(question: str, options: list[str]) -> str:
    """The turn's answer for an ask: the question with its options listed,
    as the platform's response envelope (stored and persisted like any
    answer, so the next user message reads as the reply)."""
    text = question
    if options:
        text += "\n\nOptions:\n" + "\n".join(
            f"{number}. {option}" for number, option in enumerate(options, start=1)
        )
    return json.dumps(
        {"text_response": {"format": "markdown", "data": text}}, ensure_ascii=False
    )


def ask_of(messages: list[AnyMessage] | None) -> dict | None:
    """``{"question", "options"}`` when the turn ended with an ask (its last
    message is the ask's answer), else None."""
    last = (messages or [None])[-1]
    if not isinstance(last, AIMessage):
        return None
    ask = (last.additional_kwargs or {}).get(METADATA_KEY_ASK_USER)
    if not isinstance(ask, dict) or not ask.get("question"):
        return None
    return {"question": str(ask["question"]), "options": list(ask.get("options") or [])}


class SupervisorAskUserMiddleware(AgentMiddleware):
    """Ends the turn when the supervisor calls ``ask_user`` (2.16).

    ``after_model`` on the response that asked: no tool in that response
    runs (the tool node is skipped), so a transfer next to the question never
    hands off. Every call is answered (the history stays valid): the ask,
    each transfer ("not transferred"), any other tool ("not run"), and a
    write_todos call, whose list is applied (the plan is not lost). The turn
    then ends with :func:`ask_answer_text` as its answer, marked
    :data:`METADATA_KEY_ASK_USER`; the todos stay open (SupervisorTurnMiddleware
    keeps them) and ``supervisor_turn`` records the question.

    An empty question ends nothing: the calls are answered with an error and
    the model is called again.

    Place it after RunToCompletionMiddleware and before
    SupervisorCallLimitMiddleware in the list: its after_model then runs
    after the call is counted and before the completion check, whose nudge
    must not refuse this ending.
    """

    state_schema = SupervisorAgentState

    @hook_config(can_jump_to=["end", "model"])
    def after_model(self, state, runtime):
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
        replies: list[BaseMessage] = []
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
            elif _is_transfer(call):
                content = (
                    "Not transferred: you asked the user a question in the same "
                    "response. Transfer after their reply if it is still needed."
                    if question
                    else "Not transferred: it was sent with an ask_user call. Call "
                    "the transfer again on its own if it is still needed."
                )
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
        todos = list(state.get("todos") or [])
        if isinstance(batched, list):
            todos = list(batched)
            update["todos"] = todos
        if not question:
            return {**update, "messages": replies, "jump_to": "model"}
        bump_stat("asks")
        turn = _turn_of(state)
        answer = AIMessage(
            content=ask_answer_text(question, options),
            name=SUPERVISOR_NODE,
            additional_kwargs={
                METADATA_KEY_ASK_USER: {"question": question, "options": options}
            },
        )
        return {
            **update,
            "messages": [*replies, answer],
            SUPERVISOR_TURN_KEY: {**turn, "todos": todos, TURN_ASKED_KEY: question},
            "jump_to": "end",
        }


# --------------------------------- the answer with the closing todos (item 12)
METADATA_KEY_CLOSED_WITH_ANSWER = "closed_with_answer"


class SupervisorCloseWithAnswerMiddleware(AgentMiddleware):
    """Ends the turn on the answer written next to the closing todo update
    (fix plan item 12).

    The batched rules used to ask for the last todo update as a response of
    its own, so every planned turn paid one more model call that only wrote
    the answer. With ``close_with_answer`` they ask for the answer in that
    same response. ``before_model`` of the next call: when the last response
    had text, its only tool calls were write_todos (all answered) and every
    todo is now completed, the turn ends with that text as the final answer
    (a copy without the tool calls, marked
    :data:`METADATA_KEY_CLOSED_WITH_ANSWER`) instead of calling the model
    again. The write_todos call itself ran, so the UI got its 'todo' frame.

    Place it last: a message the midrun middleware adds before it (the user
    wrote while the turn ran) leaves no such last response, and the model is
    called as usual.
    """

    state_schema = SupervisorAgentState

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime):
        messages = list(state.get("messages") or [])
        index = len(messages) - 1
        while index >= 0 and isinstance(messages[index], ToolMessage):
            index -= 1
        if index < 0 or index == len(messages) - 1:
            return None
        response = messages[index]
        if not isinstance(response, AIMessage) or not response.tool_calls:
            return None
        if any(c.get("name") != TODO_TOOL_NAME for c in response.tool_calls):
            return None
        answered = {m.tool_call_id for m in messages[index + 1 :]}
        if any(c.get("id") not in answered for c in response.tool_calls):
            return None
        text = message_text(response).strip()
        todos = state.get("todos") or []
        if not text or not todos or any(
            not isinstance(t, dict) or t.get("status") != "completed" for t in todos
        ):
            return None
        bump_stat("closed_with_answer")
        return {
            "messages": [
                AIMessage(
                    content=text,
                    name=response.name or SUPERVISOR_NODE,
                    additional_kwargs={METADATA_KEY_CLOSED_WITH_ANSWER: True},
                )
            ],
            "jump_to": "end",
        }


# ------------------------- a transfer next to another tool (ITMLEDSI-8949 H1)
_CALL_BLOCK_TYPES = ("tool_use", "function_call", "tool_call")


def _without_calls(ai: AIMessage, drop_ids: set[str]) -> AIMessage:
    """``ai`` without the tool calls in ``drop_ids``, in place (same id, so
    ``add_messages`` replaces it): from ``tool_calls``, from provider call
    blocks in a list content and from raw ``additional_kwargs["tool_calls"]``."""
    content = ai.content
    if isinstance(content, list):
        content = [
            block
            for block in content
            if not (
                isinstance(block, dict)
                and block.get("type") in _CALL_BLOCK_TYPES
                and (block.get("id") in drop_ids or block.get("call_id") in drop_ids)
            )
        ]
    kwargs = dict(ai.additional_kwargs or {})
    if isinstance(kwargs.get("tool_calls"), list):
        kwargs["tool_calls"] = [
            c for c in kwargs["tool_calls"] if not (isinstance(c, dict) and c.get("id") in drop_ids)
        ]
    return ai.model_copy(
        update={
            "content": content,
            "tool_calls": [c for c in ai.tool_calls if c.get("id") not in drop_ids],
            "additional_kwargs": kwargs,
        }
    )


class SupervisorSplitTransferMiddleware(AgentMiddleware):
    """Runs the other tools of a mixed response before its transfers (H1).

    All tool calls of one response run together, and a transfer ends the
    supervisor's step with a parent Command: the library hand-off then drops
    whatever the other calls returned, and the supervisor, never seeing it,
    repeats the hand-off. Here ``after_model``, when the response has a
    transfer and another call that is not write_todos, removes the transfers
    from the response (in place) and holds them in
    :data:`HELD_TRANSFERS_KEY`; the other calls (write_todos included) run
    and their results are kept. The next ``before_model`` adds the held
    transfers back as a response of their own and jumps to the tool node
    without a model call, so the normal hand-off path runs on a response
    that holds only transfers.

    Attached only with ``SUPERVISOR_SPLIT_MIXED_TRANSFER`` on, right after
    :class:`SupervisorTurnMiddleware` (its before_model syncs the todos the
    first half wrote; the hooks after it are about model calls and are
    skipped by the jump).
    """

    state_schema = SupervisorAgentState

    def after_model(self, state, runtime):
        messages = state.get("messages") or []
        last = messages[-1] if messages else None
        if not isinstance(last, AIMessage) or not last.tool_calls:
            return None
        transfers = [c for c in last.tool_calls if _is_transfer(c)]
        others = [
            c for c in last.tool_calls if not _is_transfer(c) and c.get("name") != TODO_TOOL_NAME
        ]
        if not transfers or not others:
            return None
        bump_stat("split_transfers")
        _log.info(
            "[SUPERVISOR] split a response: %s first, then %s",
            [c.get("name") for c in others],
            [c.get("name") for c in transfers],
        )
        return {
            "messages": [_without_calls(last, {c["id"] for c in transfers})],
            HELD_TRANSFERS_KEY: {"calls": [dict(c) for c in transfers], "name": last.name},
        }

    @hook_config(can_jump_to=["tools"])
    def before_model(self, state, runtime):
        held = state.get(HELD_TRANSFERS_KEY)
        if not isinstance(held, dict) or not held.get("calls"):
            return None
        calls = list(held["calls"])
        return {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=calls,
                    name=held.get("name") or SUPERVISOR_NODE,
                    id=f"split-{calls[0]['id']}",
                )
            ],
            HELD_TRANSFERS_KEY: None,
            "jump_to": "tools",
        }


# ------------------------------------------ messages sent mid-turn (2.17)
_MIDRUN_HEAD = "The user sent this message while you were working on their request:\n\n"
_MIDRUN_TAIL = (
    "\n\nTake it into account from now on. If it changes or adds to the "
    "request, update the plan (the todo list) before you continue; otherwise "
    "carry on with the plan."
)


def midrun_message(text: str) -> HumanMessage:
    """A queued user message as it joins the running turn: marked internal
    (never a turn of its own in the stored thread or the turn scope), with
    the user's text under :data:`MIDRUN_TEXT_KEY` for the trimmer."""
    return HumanMessage(
        content=f"{_MIDRUN_HEAD}{text}{_MIDRUN_TAIL}",
        additional_kwargs={INTERNAL_MESSAGE_KEY: MIDRUN_MESSAGE_KIND, MIDRUN_TEXT_KEY: text},
    )


class SupervisorMidrunMessagesMiddleware(AgentMiddleware):
    """Adds the messages the user queued while the turn runs (2.17).

    ``abefore_model``: ``take_messages()`` returns (and removes) the texts
    queued for this turn; each joins the turn as :func:`midrun_message` right
    before the model call, a :data:`MIDRUN_NOTICE_EVENT` custom event tells
    the stream they were picked up, and ``midrun_messages`` counts them. A
    failing queue never breaks the run (the messages then run as a follow-up
    turn). The sync path has no queue.

    Place it after SupervisorCallLimitMiddleware: a call the limit refuses
    takes nothing, so the messages stay queued for the follow-up turn.
    """

    def __init__(self, take_messages: Callable[[], Awaitable[list[str]]]) -> None:
        super().__init__()
        self._take = take_messages

    def before_model(self, state, runtime):
        return None

    async def abefore_model(self, state, runtime):
        try:
            taken = await self._take()
        except GraphBubbleUp:
            raise
        except Exception:
            _log.warning("[SUPERVISOR] queued messages not read", exc_info=True)
            return None
        texts = [t.strip() for t in taken or [] if isinstance(t, str) and t.strip()]
        if not texts:
            return None
        bump_stat("midrun_messages", len(texts))
        try:
            from langchain_core.callbacks.manager import adispatch_custom_event

            await adispatch_custom_event(MIDRUN_NOTICE_EVENT, {"texts": texts})
        except Exception:
            _log.debug("midrun notice not dispatched", exc_info=True)
        return {"messages": [midrun_message(text) for text in texts]}


# ------------------------------------------------------------ handoff tool
def _todo_tool_message(call: dict[str, Any]) -> ToolMessage:
    """The reply write_todos would have added (TodoListMiddleware wording)."""
    todos = (call.get("args") or {}).get("todos")
    return ToolMessage(
        content=f"Updated todo list to {todos}",
        name=TODO_TOOL_NAME,
        tool_call_id=call["id"],
        id=f"handoff-{call['id']}",
    )


def _open_todo_count(todo_calls: list[dict[str, Any]]) -> int | None:
    """Open items after the batched todo update, or None without one."""
    if not todo_calls:
        return None
    todos = (todo_calls[-1].get("args") or {}).get("todos")
    if not isinstance(todos, list):
        return None
    return sum(
        1
        for t in todos
        if isinstance(t, dict) and t.get("status") != "completed"
    )


def _is_transfer(call: dict[str, Any]) -> bool:
    return str(call.get("name") or "").startswith(HANDOFF_TOOL_PREFIX)


def _transfer_message(
    *, tool_name: str, agent_name: str, tool_call_id: str, metadata: dict[str, Any]
) -> ToolMessage:
    # Stable id: parallel branches each write the same replies to the parent
    # and add_messages keeps one copy per id.
    return ToolMessage(
        content=f"Successfully transferred to {agent_name}",
        name=tool_name,
        tool_call_id=tool_call_id,
        id=f"handoff-{tool_call_id}",
        response_metadata={METADATA_KEY_HANDOFF_DESTINATION: agent_name, **metadata},
    )


def _trimmed_ai_message(ai: AIMessage, keep_ids: set[str]) -> AIMessage:
    """``ai`` with only the tool calls in ``keep_ids`` (fresh id: a branch's
    own view of the supervisor's response, next to the original)."""
    content = ai.content
    if isinstance(content, list):
        content = [
            block
            for block in content
            if not (isinstance(block, dict) and block.get("type") == "tool_use")
            or block.get("id") in keep_ids
        ]
    return AIMessage(
        content=content,
        tool_calls=[c for c in ai.tool_calls if c.get("id") in keep_ids],
        name=ai.name,
    )


_DIRECT_ARG_DOC = (
    "true when this agent's reply is the complete answer to the user; the "
    "agent then answers directly and you are not called again."
)
_BRIEF_ARG_DOC = (
    "Everything the agent needs: the task, every identifier or value from the "
    "conversation, relevant earlier results and the expected output. The "
    "agent sees only this."
)
_TASK_ARG_DOC = (
    "Required. What the agent must do: the objective; every input and "
    "identifier it needs from the conversation (ids, names, paths, dates, the "
    "relevant result of an earlier agent); the expected output; any limits."
)
_EXPECTED_ARG_DOC = "What the agent should return, e.g. a format or a list of fields."
_SHARE_ARG_DOC = (
    "true only when the agent needs this conversation itself (for example "
    "to summarise or continue the discussion); otherwise it sees only the task."
)
_TASK_TOOL_DOC = f" Every call needs {_TASK_CONTRACT}."
_SHARE_TOOL_DOC = (
    " The agent sees only the task and this turn's attachments unless you pass "
    "share_conversation=true."
)


def _task_of(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _empty_task_reply(tool_name: str, tool_call_id: str, *, stable_id: bool = False) -> ToolMessage:
    """The tool error a transfer without a task returns: no handoff happens."""
    return ToolMessage(
        content=(
            f"Not transferred: the task is empty. Call {tool_name} again with "
            f"{_TASK_CONTRACT}."
        ),
        name=tool_name,
        tool_call_id=tool_call_id,
        status="error",
        **({"id": f"handoff-{tool_call_id}"} if stable_id else {}),
    )


_CONTINUE_ARG_DOC = (
    "true when the request follows up on this agent's earlier work in this "
    "conversation; the agent then gets its earlier tasks and results back."
)
TURN_HANDOFFS_KEY = "handoffs"


def _handoff_count(turn: dict, agent_name: str) -> int:
    """Transfers to ``agent_name`` so far this turn (acceptance check)."""
    counts = turn.get(TURN_HANDOFFS_KEY)
    return int(counts.get(agent_name) or 0) if isinstance(counts, dict) else 0


def _count_handoffs(turn: dict, agent_names: list[str]) -> dict:
    counts = dict(turn.get(TURN_HANDOFFS_KEY) or {})
    for name in agent_names:
        counts[name] = int(counts.get(name) or 0) + 1
    return {**turn, TURN_HANDOFFS_KEY: counts}


def _handoff_cap_reply(
    tool_name: str, agent_name: str, tool_call_id: str, *, stable_id: bool = False
) -> ToolMessage:
    """The tool error a transfer past the per-agent cap returns (2.14)."""
    return ToolMessage(
        content=(
            f"Not transferred: {agent_name} has already had "
            f"{max_handoffs_per_agent()} transfers in this turn, the limit per "
            "turn. Do not transfer to it again in this turn: finish with the "
            "results you have, or tell the user plainly what is missing and why."
        ),
        name=tool_name,
        tool_call_id=tool_call_id,
        status="error",
        **({"id": f"handoff-{tool_call_id}"} if stable_id else {}),
    )


def _task_metadata(args: dict[str, Any], brief_context: bool) -> dict[str, Any]:
    metadata: dict[str, Any] = {METADATA_KEY_TASK: _task_of(args.get("task"))}
    expected = _task_of(args.get("expected_output"))
    if expected:
        metadata[METADATA_KEY_EXPECTED_OUTPUT] = expected
    # Without brief_context the agent always gets the conversation.
    metadata[METADATA_KEY_SHARE_CONVERSATION] = (
        not brief_context or bool(args.get("share_conversation"))
    )
    return metadata


def _stamp_transfer(result: Any, tool_call_id: str, metadata: dict[str, Any]) -> Any:
    """Add ``metadata`` to the library tool's transfer reply (in its update,
    or in its Send payload when it reshaped a mixed response)."""
    if not metadata or not isinstance(result, Command):
        return result
    batches = []
    if isinstance(result.update, dict):
        batches.append(result.update.get("messages") or [])
    goto = result.goto if isinstance(result.goto, (list, tuple)) else [result.goto]
    batches.extend(
        (s.arg or {}).get("messages") or [] for s in goto if isinstance(s, Send) and isinstance(s.arg, dict)
    )
    for messages in batches:
        for message in messages:
            if isinstance(message, ToolMessage) and message.tool_call_id == tool_call_id:
                message.response_metadata = {**(message.response_metadata or {}), **metadata}
    return result


def create_batched_handoff_tool(
    *,
    agent_name: str,
    description: str | None = None,
    features: SupervisorFeatures | None = None,
) -> BaseTool:
    """``create_handoff_tool`` that also handles write_todos siblings,
    parallel transfers, direct return, briefs and tasks.

    langgraph_supervisor treats any second tool call as a parallel handoff:
    it strips the sibling calls from the AI message and hands off via Send
    without answering the calls in the parent history, and a sub-graph can
    raise only one parent Command per step, so with langchain's create_agent
    only the first branch ever ran. Here:

    - A transfer whose only siblings are write_todos keeps the whole AI
      message and answers every call (history stays valid for providers that
      require a reply per tool call).
    - Several transfers (``SUPERVISOR_PARALLEL_HANDOFFS``): the first transfer
      in the response is the leader. It answers every transfer and todo call
      in the parent history and fans out one ``Send`` per agent, each branch
      seeing the history trimmed to its own transfer. The other transfers
      return a plain reply; the leader's parent Command ends the step.
    - The transfer reply carries ``direct_return`` and ``handoff_brief`` (or,
      under ``task_handoffs``, the task) in its metadata for
      :func:`wrap_agent_node`.
    - Under ``task_handoffs`` a transfer with an empty task is a tool error
      back to the supervisor and hands off nothing (in a fan-out the others
      still run).
    - The turn state counts transfers per agent. The automatic direct
      return (one open todo) applies only to the turn's first delegation.
      Under ``acceptance_check`` one past
      ``SUPERVISOR_MAX_HANDOFFS_PER_AGENT`` is a tool error and the automatic
      direct return is off.
    - Under ``resumable_agents`` a ``continue_previous`` argument rides on
      the transfer reply's metadata.

    Any other combination falls through to the library tool unchanged
    (counted as ``library_handoffs``). With ``SUPERVISOR_SPLIT_MIXED_TRANSFER``
    a transfer never shares a response with another tool by the time it
    runs (:class:`SupervisorSplitTransferMiddleware`).
    """
    if features is None:
        features = resolve_supervisor_features(None)
    task_mode = features.task_handoffs
    legacy_brief = features.legacy_brief
    capped = features.acceptance_check
    resumable = features.resumable_agents
    base = create_handoff_tool(agent_name=agent_name, description=description)
    tool_name = base.name

    def _library(
        state: dict, tool_call_id: str, turn: dict, metadata: dict | None = None
    ) -> Command | str:
        # The library hand-off keeps no sibling call's result (H3: observed,
        # not prevented; SUPERVISOR_SPLIT_MIXED_TRANSFER removes the mixed case).
        bump_stat("library_handoffs")
        result = base.func(state=state, tool_call_id=tool_call_id)
        if isinstance(result, Command) and isinstance(result.update, dict):
            result.update[SUPERVISOR_TURN_KEY] = turn
        return _stamp_transfer(result, tool_call_id, metadata or {})

    def _run(
        state: dict,
        tool_call_id: str,
        return_directly: bool = False,
        brief: str | None = None,
        task_args: dict[str, Any] | None = None,
        continue_previous: bool = False,
    ) -> Command | str | ToolMessage:
        if task_mode and not _task_of((task_args or {}).get("task")):
            bump_stat("empty_tasks")
            return _empty_task_reply(tool_name, tool_call_id)
        if capped and _handoff_count(_turn_of(state), agent_name) >= max_handoffs_per_agent():
            bump_stat("handoff_cap_hits")
            return _handoff_cap_reply(tool_name, agent_name, tool_call_id)
        own_task = _task_metadata(task_args or {}, features.brief_context) if task_mode else {}
        if resumable:
            own_task[METADATA_KEY_CONTINUE_PREVIOUS] = bool(continue_previous)
        last = state["messages"][-1]
        calls = list(getattr(last, "tool_calls", None) or [])
        turn = _turn_of(state)
        # Transfers this turn so far, before this one: the automatic direct
        # return must not drop an earlier agent's result (fix plan 1.15).
        delegated_before = bool(turn.get(TURN_HANDOFFS_KEY))
        # The turn state every single-transfer path writes (the acceptance
        # check's cap and the direct-return rule read it; the parallel leader
        # counts every branch).
        own_turn = _count_handoffs(turn, [agent_name])
        if not isinstance(last, AIMessage) or not calls:
            return _library(state, tool_call_id, own_turn, own_task)
        todo_calls = [c for c in calls if c.get("name") == TODO_TOOL_NAME]
        transfers = [c for c in calls if _is_transfer(c)]
        # A write_todos call in this response has not run (the handoff ends
        # the step): the turn state takes its list, or the plan is lost.
        batched = (todo_calls[-1].get("args") or {}).get("todos") if todo_calls else None
        if isinstance(batched, list):
            turn = {**turn, "todos": list(batched)}
            own_turn = {**own_turn, "todos": list(batched)}
        if len(todo_calls) + len(transfers) != len(calls):
            # Something other than todos and transfers: not ours to reshape.
            return _library(state, tool_call_id, own_turn, own_task)
        if len(transfers) > 1 and not parallel_handoffs_enabled():
            return _library(state, tool_call_id, own_turn, own_task)
        if len(transfers) <= 1 and not todo_calls and not (
            direct_return_enabled() or legacy_brief or task_mode or resumable
        ):
            return _library(state, tool_call_id, own_turn)

        metadata: dict[str, Any] = dict(own_task)
        if legacy_brief and brief:
            metadata[METADATA_KEY_BRIEF] = brief

        if len(transfers) <= 1:
            open_after = _open_todo_count(todo_calls)
            # Automatic direct return needs a todo list in this response
            # whose only open item is this transfer, and no agent before it
            # this turn (its result would be dropped: the last step of a
            # sequential plan goes back to the supervisor to combine them);
            # without a list (a direct transfer under plan_when_needed) only
            # return_directly=true. The acceptance check turns the automatic
            # one off: the supervisor sees the result.
            direct = direct_return_enabled() and (
                bool(return_directly)
                or (open_after == 1 and not capped and not delegated_before)
            )
            metadata[METADATA_KEY_DIRECT_RETURN] = direct
            replies: list[BaseMessage] = []
            for call in calls:
                if call.get("id") == tool_call_id:
                    replies.append(
                        _transfer_message(
                            tool_name=tool_name,
                            agent_name=agent_name,
                            tool_call_id=tool_call_id,
                            metadata=metadata,
                        )
                    )
                else:
                    replies.append(_todo_tool_message(call))
            return Command(
                goto=agent_name,
                graph=Command.PARENT,
                update={
                    **state,
                    "messages": [*state["messages"], *replies],
                    SUPERVISOR_TURN_KEY: own_turn,
                },
            )

        # ---- parallel: the leader answers everything and fans out
        if task_mode:
            # A transfer without a task is answered with the error and not run.
            refused = [c for c in transfers if not _task_of((c.get("args") or {}).get("task"))]
            transfers = [c for c in transfers if c not in refused]
        else:
            refused = []
        if capped:
            # A transfer past the per-agent cap is answered with the error
            # (its own call counted the hit) and not run.
            limit = max_handoffs_per_agent()
            at_cap = [
                c for c in transfers
                if _handoff_count(turn, str(c.get("name"))[len(HANDOFF_TOOL_PREFIX) :]) >= limit
            ]
            transfers = [c for c in transfers if c not in at_cap]
        else:
            at_cap = []
        leader = transfers[0]
        if leader.get("id") != tool_call_id:
            return f"Transferring to {agent_name} alongside other agents"
        transfers = transfers[: max_parallel_handoffs()]
        turn = _count_handoffs(
            turn, [str(c.get("name"))[len(HANDOFF_TOOL_PREFIX) :] for c in transfers]
        )
        metadata = {METADATA_KEY_DIRECT_RETURN: False, METADATA_KEY_PARALLEL: True}
        todo_replies = [_todo_tool_message(c) for c in todo_calls]
        history = list(state["messages"][:-1])
        parent_replies: list[BaseMessage] = list(todo_replies)
        sends: list[tuple[str, list[BaseMessage]]] = []
        for call in transfers:
            target = str(call.get("name"))[len(HANDOFF_TOOL_PREFIX) :]
            args = call.get("args") or {}
            branch_metadata = dict(metadata)
            if task_mode:
                # Each branch gets its own task.
                branch_metadata.update(_task_metadata(args, features.brief_context))
            elif legacy_brief and args.get("brief"):
                branch_metadata[METADATA_KEY_BRIEF] = args["brief"]
            if resumable:
                branch_metadata[METADATA_KEY_CONTINUE_PREVIOUS] = bool(
                    args.get("continue_previous")
                )
            reply = _transfer_message(
                tool_name=str(call.get("name")),
                agent_name=target,
                tool_call_id=call["id"],
                metadata=branch_metadata,
            )
            parent_replies.append(reply)
            keep = {call["id"], *(c["id"] for c in todo_calls)}
            branch_messages = [
                *history,
                _trimmed_ai_message(last, keep),
                *todo_replies,
                reply,
            ]
            sends.append((target, branch_messages))
        for call in refused:
            parent_replies.append(
                _empty_task_reply(str(call.get("name")), call["id"], stable_id=True)
            )
        for call in at_cap:
            parent_replies.append(
                _handoff_cap_reply(
                    str(call.get("name")),
                    str(call.get("name"))[len(HANDOFF_TOOL_PREFIX) :],
                    call["id"],
                    stable_id=True,
                )
            )
        # Transfers past the cap are answered (history stays valid) but not run.
        for call in calls:
            if (
                _is_transfer(call)
                and call not in transfers
                and call not in refused
                and call not in at_cap
            ):
                parent_replies.append(
                    ToolMessage(
                        content=(
                            "Not transferred: more than "
                            f"{max_parallel_handoffs()} agents in one response; "
                            "transfer again in a later response."
                        ),
                        name=str(call.get("name")),
                        tool_call_id=call["id"],
                        id=f"handoff-{call['id']}",
                    )
                )
        # The supervisor's response and its replies reach the parent history
        # through every branch (see HANDOFF_PARENT_MESSAGES_KEY); the Command's
        # own update would be dropped by the ToolNode merge. With
        # SUPERVISOR_FANOUT_KEEPS_STEP the step's earlier messages (its own
        # tool calls and results) go first, as the single hand-off writes them.
        parent_prefix = [*_step_messages(state, tool_call_id), last, *parent_replies]
        if len(sends) > 1:
            bump_stat("parallel_fanouts")
        return Command(
            graph=Command.PARENT,
            goto=[
                Send(
                    target,
                    {
                        **state,
                        "messages": branch_messages,
                        HANDOFF_PARENT_MESSAGES_KEY: parent_prefix,
                        # The Send payload is the branch's only input; its
                        # node writes the turn state back to the parent.
                        SUPERVISOR_TURN_KEY: turn,
                    },
                )
                for target, branch_messages in sends
            ],
        )

    # The model-visible arguments follow the flags. ``@tool`` infers the
    # schema from the signature, hides the injected parameters and keeps them
    # injectable, which an explicit args_schema would not.
    direct = direct_return_enabled()
    if resumable:
        return _resumable_handoff_tool(
            tool_name,
            agent_name,
            (base.description or "")
            + (
                _TASK_TOOL_DOC + (_SHARE_TOOL_DOC if features.brief_context else "")
                if task_mode
                else ""
            ),
            _run,
            task_mode=task_mode,
            legacy_brief=legacy_brief,
            direct=direct,
            share=task_mode and features.brief_context,
        )
    if task_mode:
        return _task_handoff_tool(
            tool_name,
            agent_name,
            (base.description or "")
            + _TASK_TOOL_DOC
            + (_SHARE_TOOL_DOC if features.brief_context else ""),
            _run,
            direct=direct,
            share=features.brief_context,
        )
    brief_on = legacy_brief
    if direct and brief_on:

        @tool(tool_name, description=base.description)
        def handoff_to_agent(
            state: Annotated[dict, InjectedState],
            tool_call_id: Annotated[str, InjectedToolCallId],
            brief: Annotated[str, _BRIEF_ARG_DOC],
            return_directly: Annotated[bool, _DIRECT_ARG_DOC] = False,
        ) -> Command | str:
            return _run(state, tool_call_id, return_directly, brief)

    elif brief_on:

        @tool(tool_name, description=base.description)
        def handoff_to_agent(
            state: Annotated[dict, InjectedState],
            tool_call_id: Annotated[str, InjectedToolCallId],
            brief: Annotated[str, _BRIEF_ARG_DOC],
        ) -> Command | str:
            return _run(state, tool_call_id, False, brief)

    elif direct:

        @tool(tool_name, description=base.description)
        def handoff_to_agent(
            state: Annotated[dict, InjectedState],
            tool_call_id: Annotated[str, InjectedToolCallId],
            return_directly: Annotated[bool, _DIRECT_ARG_DOC] = False,
        ) -> Command | str:
            return _run(state, tool_call_id, return_directly, None)

    else:

        @tool(tool_name, description=base.description)
        def handoff_to_agent(
            state: Annotated[dict, InjectedState],
            tool_call_id: Annotated[str, InjectedToolCallId],
        ) -> Command | str:
            return _run(state, tool_call_id, False, None)

    handoff_to_agent.metadata = {METADATA_KEY_HANDOFF_DESTINATION: agent_name}
    return handoff_to_agent


def _task_handoff_tool(
    tool_name: str, agent_name: str, description: str, run: Any, *, direct: bool, share: bool
) -> BaseTool:
    """The transfer tool under ``task_handoffs``: a required ``task``, an
    optional ``expected_output``, plus ``return_directly`` (direct return on)
    and ``share_conversation`` (brief_context on)."""

    def _args(task, expected_output, share_conversation=False):
        return {
            "task": task,
            "expected_output": expected_output,
            "share_conversation": share_conversation,
        }

    if direct and share:

        @tool(tool_name, description=description)
        def handoff_to_agent(
            state: Annotated[dict, InjectedState],
            tool_call_id: Annotated[str, InjectedToolCallId],
            task: Annotated[str, _TASK_ARG_DOC],
            expected_output: Annotated[str | None, _EXPECTED_ARG_DOC] = None,
            share_conversation: Annotated[bool, _SHARE_ARG_DOC] = False,
            return_directly: Annotated[bool, _DIRECT_ARG_DOC] = False,
        ) -> Command | str | ToolMessage:
            return run(
                state, tool_call_id, return_directly, None,
                _args(task, expected_output, share_conversation),
            )

    elif share:

        @tool(tool_name, description=description)
        def handoff_to_agent(
            state: Annotated[dict, InjectedState],
            tool_call_id: Annotated[str, InjectedToolCallId],
            task: Annotated[str, _TASK_ARG_DOC],
            expected_output: Annotated[str | None, _EXPECTED_ARG_DOC] = None,
            share_conversation: Annotated[bool, _SHARE_ARG_DOC] = False,
        ) -> Command | str | ToolMessage:
            return run(
                state, tool_call_id, False, None,
                _args(task, expected_output, share_conversation),
            )

    elif direct:

        @tool(tool_name, description=description)
        def handoff_to_agent(
            state: Annotated[dict, InjectedState],
            tool_call_id: Annotated[str, InjectedToolCallId],
            task: Annotated[str, _TASK_ARG_DOC],
            expected_output: Annotated[str | None, _EXPECTED_ARG_DOC] = None,
            return_directly: Annotated[bool, _DIRECT_ARG_DOC] = False,
        ) -> Command | str | ToolMessage:
            return run(
                state, tool_call_id, return_directly, None, _args(task, expected_output)
            )

    else:

        @tool(tool_name, description=description)
        def handoff_to_agent(
            state: Annotated[dict, InjectedState],
            tool_call_id: Annotated[str, InjectedToolCallId],
            task: Annotated[str, _TASK_ARG_DOC],
            expected_output: Annotated[str | None, _EXPECTED_ARG_DOC] = None,
        ) -> Command | str | ToolMessage:
            return run(state, tool_call_id, False, None, _args(task, expected_output))

    handoff_to_agent.metadata = {METADATA_KEY_HANDOFF_DESTINATION: agent_name}
    return handoff_to_agent


def _resumable_handoff_tool(
    tool_name: str,
    agent_name: str,
    description: str,
    run: Any,
    *,
    task_mode: bool,
    legacy_brief: bool,
    direct: bool,
    share: bool,
) -> BaseTool:
    """The transfer tool under ``resumable_agents``: the arguments the other
    builders give for the same flags, in the same order, plus an optional
    ``continue_previous``. Built from a signature (one function instead of
    a variant per combination); ``@tool`` reads it like a written one, so the
    injected parameters stay hidden and injectable."""
    param = inspect.Parameter
    kind = param.POSITIONAL_OR_KEYWORD
    params = [
        param("state", kind, annotation=Annotated[dict, InjectedState]),
        param("tool_call_id", kind, annotation=Annotated[str, InjectedToolCallId]),
    ]
    if task_mode:
        params += [
            param("task", kind, annotation=Annotated[str, _TASK_ARG_DOC]),
            param(
                "expected_output",
                kind,
                annotation=Annotated[str | None, _EXPECTED_ARG_DOC],
                default=None,
            ),
        ]
        if share:
            params.append(
                param(
                    "share_conversation",
                    kind,
                    annotation=Annotated[bool, _SHARE_ARG_DOC],
                    default=False,
                )
            )
    elif legacy_brief:
        params.append(param("brief", kind, annotation=Annotated[str, _BRIEF_ARG_DOC]))
    if direct:
        params.append(
            param(
                "return_directly", kind, annotation=Annotated[bool, _DIRECT_ARG_DOC], default=False
            )
        )
    params.append(
        param(
            "continue_previous", kind, annotation=Annotated[bool, _CONTINUE_ARG_DOC], default=False
        )
    )

    def handoff_to_agent(state, tool_call_id, **kwargs):
        task_args = (
            {
                "task": kwargs.get("task"),
                "expected_output": kwargs.get("expected_output"),
                "share_conversation": bool(kwargs.get("share_conversation")),
            }
            if task_mode
            else None
        )
        return run(
            state,
            tool_call_id,
            bool(kwargs.get("return_directly")),
            kwargs.get("brief"),
            task_args,
            bool(kwargs.get("continue_previous")),
        )

    handoff_to_agent.__signature__ = inspect.Signature(params)
    handoff_to_agent.__annotations__ = {p.name: p.annotation for p in params}
    built = tool(tool_name, description=description)(handoff_to_agent)
    built.metadata = {METADATA_KEY_HANDOFF_DESTINATION: agent_name}
    return built


def create_supervisor_handoff_tool(
    *,
    agent_name: str,
    description: str | None = None,
    features: SupervisorFeatures | None = None,
) -> BaseTool:
    """The handoff tool for the current flag settings and ``features``
    (default: env only)."""
    if features is None:
        features = resolve_supervisor_features(None)
    if (
        batch_todos_enabled()
        or parallel_handoffs_enabled()
        or direct_return_enabled()
        or features.brief_context
        or features.task_handoffs
        or features.acceptance_check
        or features.resumable_agents
    ):
        return create_batched_handoff_tool(
            agent_name=agent_name, description=description, features=features
        )
    return create_handoff_tool(agent_name=agent_name, description=description)


# --------------------------------------------------------------- agent node
def handoff_for(agent_name: str, messages: list[AnyMessage]) -> ToolMessage | None:
    """The latest transfer reply addressed to ``agent_name``."""
    for message in reversed(messages or []):
        if (
            isinstance(message, ToolMessage)
            and (message.response_metadata or {}).get(METADATA_KEY_HANDOFF_DESTINATION)
            == agent_name
        ):
            return message
    return None


def _attachment_parts(messages: list[AnyMessage]) -> list[Any]:
    """Non-text parts (images, files) of this turn's user message (a note the
    platform injected after it is skipped)."""
    for message in reversed(messages or []):
        if isinstance(message, HumanMessage) and not (
            message.additional_kwargs or {}
        ).get(INTERNAL_MESSAGE_KEY):
            content = message.content
            if isinstance(content, list):
                return [
                    part
                    for part in content
                    if not (isinstance(part, dict) and part.get("type") == "text")
                ]
            return []
    return []


def brief_messages(state: dict, brief: str) -> list[AnyMessage]:
    """The agent's input under brief-only context: the brief plus this turn's
    attachments, nothing else of the supervisor's conversation."""
    parts = _attachment_parts(state.get("messages") or [])
    if parts:
        return [HumanMessage(content=[{"type": "text", "text": brief}, *parts])]
    return [HumanMessage(content=brief)]


def task_text(task: str, expected_output: str | None = None) -> str:
    """What a member agent reads as its task (2.10)."""
    text = f"Task from the workflow supervisor: {task.strip()}"
    if expected_output and expected_output.strip():
        text += f"\n\nExpected output: {expected_output.strip()}"
    return text


def task_message(
    state: dict,
    task: str,
    expected_output: str | None = None,
    *,
    with_attachments: bool = False,
) -> HumanMessage:
    """The task as the last message the member sees: marked internal, so it
    is never stored as a user turn. ``with_attachments`` adds this turn's
    non-text parts (the brief-only input has no other copy of them)."""
    text = task_text(task, expected_output)
    parts = _attachment_parts(state.get("messages") or []) if with_attachments else []
    return HumanMessage(
        content=[{"type": "text", "text": text}, *parts] if parts else text,
        additional_kwargs={INTERNAL_MESSAGE_KEY: "handoff_task"},
    )


def task_messages(state: dict, meta: dict[str, Any]) -> list[AnyMessage] | None:
    """The member's input for a task handoff, or None without a task: the
    conversation plus the task when the transfer shares it, else only the
    task and this turn's attachments."""
    task = meta.get(METADATA_KEY_TASK)
    if not isinstance(task, str) or not task.strip():
        return None
    expected = meta.get(METADATA_KEY_EXPECTED_OUTPUT)
    if meta.get(METADATA_KEY_SHARE_CONVERSATION):
        return [*(state.get("messages") or []), task_message(state, task, expected)]
    return [task_message(state, task, expected, with_attachments=True)]


def _without_handoff_back(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Drop the trailing ``transfer_back_to_<supervisor>`` AI/Tool pair that
    ``_make_call_agent`` appends, so the agent's reply is the last message."""
    out = list(messages)
    if (
        len(out) >= 2
        and isinstance(out[-1], ToolMessage)
        and str(out[-1].name or "").startswith(TRANSFER_BACK_PREFIX)
        and isinstance(out[-2], AIMessage)
        and any(
            str(c.get("name") or "").startswith(TRANSFER_BACK_PREFIX)
            for c in out[-2].tool_calls
        )
    ):
        return out[:-2]
    return out


# ------------------------------------------- result contract (2.12) helpers
def message_text(message: Any) -> str:
    """The text of a message's content (str or blocks)."""
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block if isinstance(block, str) else str(block.get("text") or "")
            for block in content
            if isinstance(block, str) or (isinstance(block, dict) and block.get("type") == "text")
        )
    return ""


def _open_todos_of(output: dict) -> int:
    todos = output.get("todos") if isinstance(output, dict) else None
    return sum(
        1 for t in (todos or []) if isinstance(t, dict) and t.get("status") != "completed"
    )


def agent_result_status(message: Any, output: dict) -> tuple[str, str]:
    """``(status, reason)`` of a member run, from its returned state.

    - ``failed``: the failure reply (:data:`METADATA_KEY_AGENT_FAILURE`).
    - ``partial``: the final message is ModelCallLimitMiddleware's own
      "Model call limits exceeded:" message (exit_behavior="end"); or the
      returned ``todos`` still has open items (run-to-completion wrapped up
      or gave up: a clean finish clears the list); or there is no text.
    - ``ok`` otherwise.
    """
    if message is None:
        return RESULT_PARTIAL, "returned no reply"
    failure = (getattr(message, "additional_kwargs", None) or {}).get(METADATA_KEY_AGENT_FAILURE)
    if isinstance(failure, dict):
        return RESULT_FAILED, str(failure.get("reason") or failure.get("error_type") or "")
    cut = (getattr(message, "additional_kwargs", None) or {}).get(METADATA_KEY_TURN_CUT)
    if isinstance(cut, dict) and cut.get("reason") == "budget":
        # BE-6: a budget-cut result is partial whether or not todos are open
        # (the marker is only set while turn_resume is on).
        return RESULT_PARTIAL, "it used its work budget for this turn before finishing"
    text = message_text(message)
    if isinstance(message, AIMessage) and _CALL_LIMIT_TEXT.match(text):
        return RESULT_PARTIAL, "it stopped at its model-call limit before finishing"
    open_todos = _open_todos_of(output)
    if open_todos:
        return RESULT_PARTIAL, f"it finished with {open_todos} plan item(s) still open"
    if not text.strip():
        return RESULT_PARTIAL, "it returned no text"
    return RESULT_OK, ""


def ok_answer(output: Any) -> str | None:
    """The text of a member's final reply when it finished cleanly (``ok``),
    else None."""
    if not isinstance(output, dict):
        return None
    messages = list(output.get("messages") or [])
    final_index = len(_without_handoff_back(messages)) - 1
    final = messages[final_index] if final_index >= 0 else None
    if agent_result_status(final, output)[0] != RESULT_OK:
        return None
    return message_text(final)


def result_marker(status: str, reason: str) -> str:
    """The line a result that is not ``ok`` starts with."""
    return f"{AGENT_RESULT_PREFIX} {status}] {reason}".rstrip()


def _prefixed(content: Any, line: str) -> Any:
    if isinstance(content, list):
        return [{"type": "text", "text": line}, *content]
    return f"{line}\n\n{content}" if content else line


def _artifact_ids(message: Any, text: str) -> list[str]:
    """Artifact ids the result refers to: ``additional_kwargs["artifacts"]``
    (refs or ids) and every ``art_...`` id in its text, in order."""
    found: list[str] = []
    refs = (getattr(message, "additional_kwargs", None) or {}).get("artifacts")
    for ref in refs if isinstance(refs, list) else []:
        value = ref.get("artifact_id") if isinstance(ref, dict) else ref
        if isinstance(value, str) and value:
            found.append(value)
    found.extend(_ARTIFACT_ID.findall(text or ""))
    return list(dict.fromkeys(found))


# --------------------------------------------- resumable agents (2.15) helpers
def _user_request(messages: list[AnyMessage]) -> str:
    """This turn's user message text (a note the platform injected is skipped)."""
    for message in reversed(messages or []):
        if isinstance(message, HumanMessage) and not (
            message.additional_kwargs or {}
        ).get(INTERNAL_MESSAGE_KEY):
            return message_text(message).strip()
    return ""


def handoffs_this_turn(agent_name: str, messages: list[AnyMessage]) -> int:
    """Transfers to ``agent_name`` since this turn's user message."""
    count = 0
    for message in reversed(messages or []):
        if isinstance(message, HumanMessage) and not (
            message.additional_kwargs or {}
        ).get(INTERNAL_MESSAGE_KEY):
            break
        if (
            isinstance(message, ToolMessage)
            and (message.response_metadata or {}).get(METADATA_KEY_HANDOFF_DESTINATION)
            == agent_name
        ):
            count += 1
    return count


def _capped(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return f"{text[:limit].rstrip()} [... cut at {limit} of {len(text)} characters]"


def agent_exchange(task: str, text: str, status: str, artifacts: list[str]) -> dict:
    """One kept exchange: ``{"task", "result", "status", "artifacts"}``."""
    limit = agent_thread_result_chars()
    return {
        "task": _capped(task, limit),
        "result": _capped(text, limit),
        "status": status,
        "artifacts": list(artifacts),
    }


def earlier_work_message(exchanges: list[dict]) -> HumanMessage:
    """An agent's kept exchanges, oldest first, as internal context."""
    lines = ["Your earlier work in this conversation:"]
    for number, exchange in enumerate(exchanges, start=1):
        lines.append(f"\n{number}. Task: {exchange.get('task') or ''}")
        status = exchange.get("status") or RESULT_OK
        label = "Result" if status == RESULT_OK else f"Result ({status})"
        lines.append(f"{label}: {exchange.get('result') or ''}")
        if exchange.get("artifacts"):
            lines.append("Artifacts: " + ", ".join(str(a) for a in exchange["artifacts"]))
    return HumanMessage(
        content="\n".join(lines),
        additional_kwargs={INTERNAL_MESSAGE_KEY: "agent_thread"},
    )


def _with_earlier_work(
    messages: list[AnyMessage], earlier: HumanMessage, *, before_last: bool
) -> list[AnyMessage]:
    """``earlier`` placed before the member's task: the last message (a task
    or brief) when ``before_last``, else this turn's user message."""
    out = list(messages)
    if before_last and out:
        return [*out[:-1], earlier, out[-1]]
    for index in range(len(out) - 1, -1, -1):
        message = out[index]
        if isinstance(message, HumanMessage) and not (
            message.additional_kwargs or {}
        ).get(INTERNAL_MESSAGE_KEY):
            return [*out[:index], earlier, *out[index:]]
    return [earlier, *out]


# ------------------------------- turn cuts (CONTEXT-RESUME-AFTER-CUT BE-3/BE-6)
def _cut_tracker() -> Any:
    """The turn's cut tracker (src/engine/turn_cut.py), or None: outside a
    chat turn that records cuts, and in the standalone app (no turn_cut)."""
    try:
        from src.engine.turn_cut import current_tracker
    except ImportError:
        return None
    return current_tracker()


def member_cut_reason(message: Any) -> str | None:
    """How a member run's final message says the run was cut: the turn
    budget's marker, or ModelCallLimitMiddleware's ending; None otherwise."""
    if not isinstance(message, AIMessage):
        return None
    cut = (message.additional_kwargs or {}).get(METADATA_KEY_TURN_CUT)
    if isinstance(cut, dict) and cut.get("reason"):
        return str(cut["reason"])
    if _CALL_LIMIT_TEXT.match(message_text(message)):
        return "call_limit"
    return None


def failure_cut(exc: BaseException | None) -> tuple[str | None, int, str | None]:
    """``(reason, guard level, guard summary)`` when a member failure is a
    context cut: the guard's ending (``context_limit``) or a size rejection
    nothing recovered (``gateway_overflow``); ``(None, 0, None)`` otherwise."""
    if exc is None:
        return None, 0, None
    if getattr(exc, "aos_context_final", False):
        return (
            "context_limit",
            int(getattr(exc, "guard_level", 0) or 0),
            getattr(exc, "guard_summary", None),
        )
    try:
        from src.llm_models.context_overflow import is_context_overflow

        if is_context_overflow(exc):
            return "gateway_overflow", 0, None
    except Exception:  # noqa: BLE001 - not importable here, or unreadable
        pass
    return None, 0, None


def wrap_agent_node(
    inner: Any,
    agent_name: str,
    supervisor_name: str = SUPERVISOR_NODE,
    *,
    features: SupervisorFeatures | None = None,
    result_spill: Any = None,
    memory_agent_id: Any = None,
) -> Any:
    """Agent node that honours the transfer's task, brief and direct-return
    flags.

    Wraps the ``_make_call_agent`` node (or its vision-safe wrapper): under
    ``task_handoffs`` the agent gets :func:`task_messages` (the task last,
    after the conversation or instead of it); under a legacy brief it is
    invoked with :func:`brief_messages` instead of the outer history; after
    the run the node routes with a ``Command`` — to the supervisor as the
    static edge did, or to ``END`` when the transfer asked for direct return,
    in which case the handoff-back pair is dropped so the agent's reply is
    the turn's last message.

    ``result_contract``: the final message gets :data:`METADATA_KEY_AGENT_RESULT`;
    a result that is not ``ok`` starts with :func:`result_marker` and always
    goes back to the supervisor. A result longer than
    ``SUPERVISOR_RESULT_MAX_CHARS`` is stored with ``result_spill(text,
    handle_seed, config) -> handle`` (the handler's tool-result store) and the
    supervisor reads its head plus the handle; without ``result_spill`` it
    stays whole. ``resumable_agents``: an ``ok``/``partial`` exchange is kept
    in :data:`AGENT_THREADS_KEY`, and a transfer with ``continue_previous``
    gives the agent its kept exchanges before its task.

    ``memory_agent_id``: the member's registry id. With it the member's async
    runs get their own memory when the run carries a sub-agent memory scope
    (MEM-18, src/agent_memory/sub_agent_memory.py); without a scope the node
    is unchanged.
    """
    try:
        from langgraph.utils.runnable import RunnableCallable
    except ImportError:  # langgraph moved it internal
        from langgraph._internal._runnable import RunnableCallable

    if features is None:
        features = resolve_supervisor_features(None)
    needs_status = features.result_contract or features.resumable_agents
    if memory_agent_id is not None:
        try:
            from src.agent_memory.sub_agent_memory import with_memory
        except ImportError:  # the standalone app does not ship sub-agent memory
            with_memory = None
        if with_memory is not None:
            inner = with_memory(inner, memory_agent_id, _user_request, ok_answer)

    def _prepare(state: dict) -> tuple[dict, bool, list[BaseMessage], Any, dict]:
        state = dict(state)
        parent_prefix = list(state.pop(HANDOFF_PARENT_MESSAGES_KEY, None) or [])
        turn = state.get(SUPERVISOR_TURN_KEY)
        outer = list(state.get("messages") or [])
        handoff = handoff_for(agent_name, outer)
        meta = (handoff.response_metadata or {}) if handoff is not None else {}
        direct = bool(meta.get(METADATA_KEY_DIRECT_RETURN)) and direct_return_enabled()
        tasked = task_messages(state, meta) if features.task_handoffs else None
        replaced = False
        if tasked is not None:
            state["messages"] = tasked
            replaced = True
            if features.brief_context and meta.get(METADATA_KEY_SHARE_CONVERSATION):
                bump_stat("shared_conversations")
        elif features.legacy_brief:
            brief = meta.get(METADATA_KEY_BRIEF)
            if brief:
                state["messages"] = brief_messages(state, str(brief))
                replaced = True
            elif handoff is not None:
                # Legacy brief mode only (task_handoffs refuses an empty task).
                _log.warning(
                    "[SUPERVISOR] empty brief for %s: it gets the full history",
                    agent_name,
                )
        threads = state.get(AGENT_THREADS_KEY)
        earlier = list(threads.get(agent_name) or []) if isinstance(threads, dict) else []
        if (
            features.resumable_agents
            and meta.get(METADATA_KEY_CONTINUE_PREVIOUS)
            and earlier
        ):
            # Its own earlier work, before the task (with brief context the
            # only history it gets besides the task).
            state["messages"] = _with_earlier_work(
                state["messages"], earlier_work_message(earlier), before_last=replaced
            )
            bump_stat("resumed_agents")
        bump_stat("handoffs")
        if handoffs_this_turn(agent_name, outer) > 1:
            bump_stat("redelegations")
        task = meta.get(METADATA_KEY_TASK) or meta.get(METADATA_KEY_BRIEF) or _user_request(outer)
        context = {
            "task": str(task or ""),
            "earlier": earlier,
            "handle_seed": f"agentres-{handoff.tool_call_id}" if handoff is not None else None,
        }
        return state, direct, parent_prefix, turn, context

    def _contract(
        output: dict, messages: list[BaseMessage], direct: bool, context: dict, config: Any
    ) -> tuple[list[BaseMessage], bool]:
        """Status (and marker, store reference, exchange) of the result."""
        final_index = len(_without_handoff_back(messages)) - 1
        final = messages[final_index] if final_index >= 0 else None
        status, reason = agent_result_status(final, output)
        text = message_text(final) if final is not None else ""
        if features.result_contract:
            if status != RESULT_OK:
                direct = False  # never the user's answer
            if status == RESULT_PARTIAL:
                bump_stat("partial_results")
            if final is not None:
                content = final.content
                limit = result_max_chars()
                if len(text) > limit and status != RESULT_FAILED:
                    bump_stat("oversized_results")
                    if not direct and result_spill is not None:
                        content = _spilled(text, limit, context, config, content)
                if status == RESULT_PARTIAL:
                    content = _prefixed(content, result_marker(status, reason))
                messages[final_index] = final.model_copy(
                    update={
                        "content": content,
                        "additional_kwargs": {
                            **(final.additional_kwargs or {}),
                            METADATA_KEY_AGENT_RESULT: {
                                "agent": agent_name,
                                "status": status,
                                "reason": reason,
                            },
                        },
                    }
                )
        if features.resumable_agents and status in (RESULT_OK, RESULT_PARTIAL):
            exchange = agent_exchange(
                context["task"], text, status, _artifact_ids(final, text)
            )
            kept = [*context["earlier"], exchange][-agent_thread_exchanges() :]
            output[AGENT_THREADS_KEY] = {agent_name: kept}
        return messages, direct

    def _spilled(text: str, limit: int, context: dict, config: Any, content: Any) -> Any:
        """Head plus a stored-result reference, or ``content`` unchanged
        when the store fails."""
        try:
            handle = result_spill(text, context.get("handle_seed") or agent_name, config)
        except Exception:
            _log.warning("[SUPERVISOR] oversized result of %s not stored", agent_name, exc_info=True)
            return content
        if not handle:
            return content
        # The length to ask for (T1): the rest, up to what one read returns,
        # so one call fetches it (the tool's own default is far smaller).
        length = min(len(text) - limit, supervisor_result_read_chars())
        return (
            f"{text[:limit]}\n\n[Result cut at {limit} of {len(text)} characters; "
            f'the rest is stored. Read it with read_tool_output(handle="{handle}", '
            f"offset={limit}, length={length}) only if you need it.]"
        )

    def _finish(
        output: Any,
        direct: bool,
        parent_prefix: list[BaseMessage],
        turn: Any,
        context: dict,
        config: Any,
    ) -> Command:
        if isinstance(output, Command):
            return output
        output = dict(output or {})
        # The thread's cut record is the handler's; a member's echo of it
        # (an agent built with the turn_cut channel) must not overwrite it.
        output.pop(TURN_CUT_KEY, None)
        messages = list(output.get("messages") or [])
        if needs_status:
            messages, direct = _contract(output, messages, direct, context, config)
        if direct:
            messages = _without_handoff_back(messages)
            bump_stat("direct_returns")
        # A parallel branch also writes the supervisor's response and its
        # replies; stable ids make the branches' copies one message each.
        output["messages"] = [*parent_prefix, *messages]
        if isinstance(turn, dict):
            # A parallel branch's Send payload is the only carrier of the
            # turn state; a direct return ends the turn with the plan done.
            output[SUPERVISOR_TURN_KEY] = {**turn, "todos": []} if direct else turn
        return Command(update=output, goto=END if direct else supervisor_name)

    def _failed(exc: BaseException | None, timeout: float | None) -> dict:
        bump_stat("member_timeouts" if timeout else "member_failures")
        reply = agent_failure_message(agent_name, exc, timeout=timeout)
        _log.warning(
            "[SUPERVISOR] agent %s failed: %s",
            agent_name,
            reply.additional_kwargs[METADATA_KEY_AGENT_FAILURE],
        )
        return {
            "messages": [
                reply,
                *create_handoff_back_messages(agent_name, supervisor_name),
            ]
        }

    def _enter(state: dict, config: Any) -> tuple[dict, Any]:
        """Report this run to the turn's cut tracker (its checkpoint
        namespace, ``<member>:<task id>``, is where its transcript lives) and
        give a cut member the re-entry input the resume router prepared."""
        tracker = _cut_tracker()
        if tracker is None:
            return state, None
        resumed = tracker.take_resume_input(agent_name)
        if resumed is not None:
            state = {**state, "messages": list(resumed)}
            bump_stat("resumed_cut_members")
        namespace = ((config or {}).get("configurable") or {}).get("checkpoint_ns")
        tracker.started(agent_name, namespace)
        return state, tracker

    def _ended(tracker: Any, output: Any = None, exc: BaseException | None = None) -> None:
        if tracker is None:
            return
        try:
            if exc is not None:
                reason, level, summary = failure_cut(exc)
                tracker.finished(agent_name, reason, guard_level=level, guard_summary=summary)
                return
            messages = (
                _without_handoff_back(list(output.get("messages") or []))
                if isinstance(output, dict)
                else []
            )
            tracker.finished(agent_name, member_cut_reason(messages[-1]) if messages else None)
        except Exception:  # noqa: BLE001 - bookkeeping never fails a member
            _log.debug("[SUPERVISOR] cut tracking failed for %s", agent_name, exc_info=True)

    def _call(state, config):
        # Sync path: no wall-clock limit (SUPERVISOR_AGENT_TIMEOUT_SECONDS
        # applies to _acall only; chat runs the graph async).
        state, direct, prefix, turn, context = _prepare(state)
        state, tracker = _enter(state, config)
        try:
            output = inner.invoke(state, config)
        except GraphBubbleUp:
            raise  # interrupts and parent commands are control flow
        except Exception as exc:
            if not catch_agent_errors_enabled():
                raise
            _ended(tracker, exc=exc)
            # A failure is never the user's answer: back to the supervisor.
            return _finish(_failed(exc, None), False, prefix, turn, context, config)
        _ended(tracker, output)
        return _finish(output, direct, prefix, turn, context, config)

    async def _acall(state, config):
        state, direct, prefix, turn, context = _prepare(state)
        state, tracker = _enter(state, config)
        limit = agent_timeout_seconds()
        try:
            if limit is None:
                output = await inner.ainvoke(state, config)
            else:
                timer = asyncio.timeout(limit)
                try:
                    async with timer:
                        output = await inner.ainvoke(state, config)
                except TimeoutError:
                    if not timer.expired():
                        raise  # the agent's own TimeoutError, not our limit
                    _ended(tracker, {})
                    return _finish(_failed(None, limit), False, prefix, turn, context, config)
        except GraphBubbleUp:
            raise  # interrupts and parent commands are control flow
        except Exception as exc:
            # CancelledError is not an Exception: a stopped turn still stops
            # (the tracker keeps this run in flight: what a Stop cut records).
            if not catch_agent_errors_enabled():
                raise
            _ended(tracker, exc=exc)
            return _finish(_failed(exc, None), False, prefix, turn, context, config)
        _ended(tracker, output)
        return _finish(output, direct, prefix, turn, context, config)

    return RunnableCallable(_call, _acall)


_SECRET_PATTERNS = (
    # key=value / key: value for credential-looking keys
    re.compile(
        r"(?i)\b(api[_-]?key|access[_-]?token|token|secret|password|passwd|pwd|"
        r"authorization|client[_-]?secret|sig|signature)\b(\s*[:=]\s*|\s+bearer\s+)"
        r"([^\s,;'\"]+)"
    ),
    # credentials in a URL
    re.compile(r"(?i)(://)[^/\s:@]+:[^/\s@]+@"),
    # a bare bearer token
    re.compile(r"(?i)\b(bearer)\s+[^\s,;'\"]+"),
)
_LONG_TOKEN = re.compile(r"[A-Za-z0-9+/_\-=]{32,}")


def sanitize_failure_reason(exc: BaseException | None, limit: int = _FAILURE_REASON_CHARS) -> str:
    """One line describing ``exc`` for the supervisor: no traceback, no
    credential-looking values, at most ``limit`` characters."""
    if exc is None:
        return ""
    text = str(exc) or exc.__class__.__name__
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    line = re.sub(r"\s+", " ", line)
    line = _SECRET_PATTERNS[2].sub(r"\1 ***", line)
    line = _SECRET_PATTERNS[0].sub(lambda m: f"{m.group(1)}{m.group(2)}***", line)
    line = _SECRET_PATTERNS[1].sub(r"\1***@", line)
    line = _LONG_TOKEN.sub("***", line)
    if len(line) > limit:
        line = line[: limit - 3].rstrip() + "..."
    return line


def agent_failure_message(
    agent_name: str, exc: BaseException | None, *, timeout: float | None = None
) -> AIMessage:
    """The reply a failed member run returns to the supervisor.

    Content starts with :data:`AGENT_FAILURE_PREFIX` (the planning addon tells
    the supervisor what to do with it); ``additional_kwargs`` carries
    :data:`METADATA_KEY_AGENT_FAILURE` for counters and later stages.
    """
    if timeout:
        error_type, reason = "Timeout", f"did not finish within {int(timeout)} seconds"
    else:
        error_type = exc.__class__.__name__ if exc is not None else "Error"
        reason = sanitize_failure_reason(exc)
    content = f"{AGENT_FAILURE_PREFIX} {agent_name} did not complete the task. {error_type}"
    if reason:
        content += f": {reason}"
    return AIMessage(
        content=content,
        name=agent_name,
        additional_kwargs={
            METADATA_KEY_AGENT_FAILURE: {
                "agent": agent_name,
                "error_type": error_type,
                "reason": reason,
                "timeout": bool(timeout),
            }
        },
    )


def agent_node_destinations(supervisor_name: str = SUPERVISOR_NODE) -> tuple[str, ...]:
    """Where :func:`wrap_agent_node` may route (for graph validation/drawing)."""
    return (supervisor_name, END)


__all__ = [
    "ACCEPTANCE_CHECK_ADDON",
    "AGENT_FAILURE_PREFIX",
    "AGENT_RESULT_PREFIX",
    "AGENT_THREADS_KEY",
    "ASK_MAX_OPTIONS",
    "ASK_OPTION_MAX_CHARS",
    "ASK_QUESTION_MAX_CHARS",
    "ASK_USER_ADDON",
    "ASK_USER_TOOL_NAME",
    "BRIEF_ADDON",
    "BRIEF_CONTEXT_ADDON",
    "DIRECT_RETURN_ADDON",
    "HELD_TRANSFERS_KEY",
    "HANDOFF_PARENT_MESSAGES_KEY",
    "INTERNAL_MESSAGE_KEY",
    "METADATA_KEY_AGENT_FAILURE",
    "METADATA_KEY_AGENT_RESULT",
    "METADATA_KEY_ASK_USER",
    "METADATA_KEY_BRIEF",
    "METADATA_KEY_CLOSED_WITH_ANSWER",
    "METADATA_KEY_CONTINUE_PREVIOUS",
    "METADATA_KEY_DIRECT_RETURN",
    "METADATA_KEY_EXPECTED_OUTPUT",
    "METADATA_KEY_PARALLEL",
    "METADATA_KEY_RUN_LIMIT",
    "METADATA_KEY_TURN_CUT",
    "METADATA_KEY_SHARE_CONVERSATION",
    "METADATA_KEY_TASK",
    "MIDRUN_MESSAGE_KIND",
    "MIDRUN_NOTICE_EVENT",
    "MIDRUN_TEXT_KEY",
    "RESULT_CONTRACT_ADDON",
    "RESULT_FAILED",
    "RESULT_OK",
    "RESULT_PARTIAL",
    "RESUMABLE_AGENTS_ADDON",
    "SUPERVISOR_FEATURES_KEY",
    "SUPERVISOR_FEATURE_NAMES",
    "SUPERVISOR_DEFAULT_MODEL_FALLBACK",
    "SUPERVISOR_MODEL_KEY",
    "SUPERVISOR_NODE",
    "SUPERVISOR_PLANNING_ADDON",
    "SUPERVISOR_PLANNING_ADDON_BATCHED",
    "SUPERVISOR_PLANNING_ADDON_PARALLEL",
    "SUPERVISOR_PLANNING_ADDON_WHEN_NEEDED",
    "SUPERVISOR_PLANNING_ADDON_WHEN_NEEDED_BATCHED",
    "SUPERVISOR_PLANNING_ADDON_WHEN_NEEDED_PARALLEL",
    "SPLIT_TRANSFER_ADDON",
    "STEP_START_KEY",
    "SUPERVISOR_STEPS_PER_ENTRY",
    "SUPERVISOR_STEPS_PER_MODEL_CALL",
    "SUPERVISOR_SPLIT_STEPS_PER_MODEL_CALL",
    "SUPERVISOR_STAT_NAMES",
    "SUPERVISOR_TODO_SYSTEM_PROMPT",
    "SUPERVISOR_TODO_SYSTEM_PROMPT_CLOSING",
    "SUPERVISOR_TODO_SYSTEM_PROMPT_PLAN_FIRST",
    "SUPERVISOR_TURN_KEY",
    "SupervisorAgentState",
    "SupervisorAskUserMiddleware",
    "SupervisorCallLimitMiddleware",
    "SupervisorCloseWithAnswerMiddleware",
    "SupervisorSplitTransferMiddleware",
    "SupervisorFeatures",
    "SupervisorGraphState",
    "TURN_CUT_KEY",
    "SupervisorMidrunMessagesMiddleware",
    "SupervisorTurnMiddleware",
    "SupervisorTurnStats",
    "TASK_HANDOFF_ADDON",
    "TODO_TOOL_NAME",
    "TURN_ASKED_KEY",
    "TURN_HANDOFFS_KEY",
    "TURN_ID_KEY",
    "TURN_REPLY_TO_KEY",
    "agent_exchange",
    "agent_failure_message",
    "agent_node_destinations",
    "agent_result_status",
    "agent_thread_exchanges",
    "agent_thread_result_chars",
    "agent_timeout_seconds",
    "ask_answer_text",
    "ask_of",
    "ask_options",
    "batch_todos_enabled",
    "brief_handoffs_enabled",
    "brief_messages",
    "bump_stat",
    "carry_supervisor_settings",
    "catch_agent_errors_enabled",
    "create_ask_user_tool",
    "create_batched_handoff_tool",
    "create_supervisor_handoff_tool",
    "current_turn_stats",
    "direct_return_enabled",
    "earlier_work_message",
    "fanout_keeps_step_enabled",
    "feature_env_name",
    "frame_node_fields",
    "handoff_for",
    "handoffs_this_turn",
    "is_answer_lane",
    "max_handoffs_per_agent",
    "max_parallel_handoffs",
    "merge_supervisor_features",
    "message_text",
    "midrun_message",
    "parallel_handoffs_enabled",
    "resolve_supervisor_features",
    "result_marker",
    "result_max_chars",
    "sanitize_failure_reason",
    "seed_next_turn_stats",
    "split_mixed_transfer_enabled",
    "start_turn_stats",
    "stream_lanes_for",
    "stream_node_of",
    "stream_node_tags_enabled",
    "supervisor_default_model_setting",
    "supervisor_feature_sources",
    "supervisor_history_token_budget",
    "supervisor_model_setting",
    "supervisor_planning_addon",
    "supervisor_reasoning_effort",
    "supervisor_result_read_chars",
    "supervisor_recursion_limit",
    "supervisor_run_limit",
    "supervisor_settings",
    "supervisor_todo_system_prompt",
    "task_message",
    "task_messages",
    "task_text",
    "validate_supervisor_features",
    "validate_supervisor_model",
    "workflow_supervisor_features",
    "wrap_agent_node",
]
