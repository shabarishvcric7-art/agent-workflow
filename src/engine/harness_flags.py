"""Harness upgrade flags in the exported app (ITMLEDSI-9261..9265).

Same table as the platform's ``src/engine/harness_flags.py``; a platform test
keeps the two identical. Every flag is OFF by default, so an exported app
keeps today's behaviour until a flag is switched on: by the agent's
``additional_conf["token_opt"][<name>]`` (exported with the agent), by what
the builder declared (tasks, done checks), by the harness the agent was
created on (``harness_defaults``, exported with the agent), or by the env var
``TOKEN_OPT_<NAME>``; the env var set to off switches it off everywhere, the
agent's own value included.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from typing import Any

logger = logging.getLogger(__name__)

_TRUE = frozenset({"1", "true", "yes", "on", "enable", "enabled"})
_FALSE = frozenset({"0", "false", "no", "off", "disable", "disabled"})

#: name -> the change it switches on. Off unless switched on.
HARNESS_FLAGS: dict[str, str] = {
    "todos_multi_step_only": (
        "C-03: the todo list (write_todos) only on agents marked additional_conf.multi_step; "
        "today deep-tier agents get it too. The workflow supervisor keeps its own."
    ),
    "supervisor_addon_once": (
        "C-31: the supervisor planning addon is sent once. The contract layout "
        "already composes it in; today it is appended a second time."
    ),
    "drop_agent_calling_addon": (
        "C-34 / C-35(e): the supervisor's 'call the Agent with the User Query' text is "
        "not sent; a member sees only the task it is handed."
    ),
    "core_v2_drop_approval_line": (
        "C-35(a): core protocol v2 no longer says 'ask for approval when the platform "
        "offers it'; agents have no ask or approval tool, and it contradicts 'keep going'."
    ),
    "supervisor_envelope_no_timing": (
        "C-35(d): the supervisor's response format no longer says the answer comes in a "
        "message of its own after the last tool call; its planning rules say when."
    ),
    "todo_blocked_marks_completed": (
        "C-35(b): the write_todos description says a blocked item is marked completed with "
        "the reason, as the completion nudge does; today it says keep it in_progress."
    ),
    "supervisor_todo_description": (
        "C-35(c): the supervisor's write_todos description matches its planning rules "
        "(batch updates with the transfers); today it gets langchain's 'don't batch'."
    ),
    "planning_addendum_v2_text": (
        "C-34 / C-35(i): under core protocol v2 the execution engine's batched planning "
        "addendum no longer cites 'section 7' or 'one-action-at-a-time'; v2 has neither."
    ),
    "notes_as_tool_results": (
        "C-17: completion nudges, wrap-ups and invalid-call notes reach the model as the "
        "result of a call the platform adds (aos_platform_check), not as user-role messages."
    ),
    "done_check_gate": (
        "C-16: the done checks a builder declares (additional_conf.done_checks) are enforced "
        "before the run may end; a failed check returns as a tool result, 3 repairs, then incomplete."
    ),
    "number_check": (
        "C-165: every figure in a final answer must occur in what the run read; in shadow "
        "(R7): no repair, an unverified figure is recorded, no notice."
    ),
    "grounded_answer_check": (
        "C-175: an agent with data tools must answer from a tool result or a reused memory entry; "
        "in shadow (R7): no repair, the verdict is recorded, no notice."
    ),
    "agent_tasks": (
        "C-159 / C-160: an agent's declared tasks (additional_conf.tasks) are an index in the "
        "prompt and load through load_task; a loaded task's tools are offered, and with "
        "done_check_gate on too its done checks join the gate."
    ),
    "delegate": (
        "C-20: the agent gets delegate_to_helper: a helper with its own context, the agent's "
        "tools and middleware, a brief and a typed report; depth 1, parallel, its usage "
        "counted against the agent's run."
    ),
    "task_steps": (
        "C-161: with agent_tasks on and two or more declared tasks, run_tasks runs several "
        "tasks as separate steps in order, each a helper (C-20) scoped to its task's tools; "
        "each task that ran must have a result or a stated reason (one repair), and the answer "
        "gets one part per task."
    ),
    "multi_task_warning": (
        "C-162: an agent save warns when the prompt holds several tasks or a fixed structure "
        "for every reply, and offers the split; Enhance AI is told not to fix a structure "
        "for every reply and can split the prompt into tasks."
    ),
    "nudge_no_escape_line": (
        "C-23: the completion nudge no longer offers 'mark it completed with a note' as a way "
        "to finish; an item is completed only when its work is done or it is truly blocked."
    ),
    "forced_final_step": (
        "C-166: a run that reaches its step limit gets a wrap-up note a few steps before it, "
        "and its last model call runs with tool choice none (tools stay in the request), so "
        "it ends with an answer."
    ),
    "repeat_stopper_retry": (
        "C-19: the repeat stoppers (tool loop guard, circuit breaker) say 'try a different "
        "approach' instead of 'answer now'; a second firing in the run removes the tools and "
        "one answer step follows (C-166). Held from new agents until the dollar cap (C-131)."
    ),
    "member_routing_description": (
        "C-04: a workflow member with a routing description (use when / do not use when) is "
        "handed to the supervisor by that description, without the list of its tool names."
    ),
    "frozen_tool_set": (
        "C-22: the tools offered on the model calls of one turn do not change within the turn "
        "and are sorted by name, so the request prefix stays cacheable."
    ),
    "stable_system_prompt": (
        "C-32: the system prompt carries no per-turn ids (run id, time of day); the date is "
        "the date only, and the builder's objective comes last."
    ),
    "fence_outside_only": (
        "C-33: only content from outside the platform (tool results, uploads, retrieved "
        "documents) is fenced as never instructions; the builder's guidelines are not. A "
        "workflow step's task and SOP stay fenced; the step protocol says the task is the "
        "work to do within the guardrails (C-52)."
    ),
    "core_protocol_v3": (
        "C-30: core protocol v3: shorter, one verification line, no todo choreography."
    ),
    "agent_ask_user": (
        "C-21: an ordinary agent gets ask_user through the existing interrupt; a run with "
        "nobody to ask (scheduled) gets the question back as its answer."
    ),
    "honest_result_pointers": (
        "C-167: results of one step share one size budget; what does not fit arrives as head, "
        "tail and a pointer saying what was shown ('shown N of M characters')."
    ),
    "workspace_offload": (
        "C-13: large tool results and errors go to the run's workspace store, readable in "
        "pages and searchable; the result carries head, tail and the saved handle."
    ),
    "batched_context_clearing": (
        "C-135: old tool results are cleared in one large batch, only when enough is freed to "
        "pay for one cache re-write; a short run is never edited."
    ),
    "checkpoint_compaction": (
        "C-14: near the context limit the history is compacted into a fixed checkpoint "
        "(objective, decisions, work state, next move, files) that is updated, not "
        "re-summarised, keeping about 15k recent tokens word for word."
    ),
    "build_cache": (
        "C-11: the static parts of an agent build (prompt text, tool schemas) are cached by "
        "agent version; nothing that depends on the user is cached."
    ),
    "plain_text_reply": (
        "C-12: the model is no longer asked for the six-key response object; it answers in "
        "plain text and code builds the response."
    ),
    "plan_with_earlier_turns": (
        "C-47: the workflow supervisor's planning rules say to plan from the current request "
        "using earlier turns for its context, instead of 'plan from the current request only'."
    ),
    "planning_text_when_todos_bound": (
        "C-53: an execution-engine step's core protocol carries its planning section only "
        "when write_todos is bound to the step; today it is told to keep a todo list it "
        "may not have (TOKEN_OPT_CONDITIONAL_TODOS)."
    ),
    "supervisor_todo_rules_in_tool": (
        "C-44: with batched or parallel transfers, the workflow supervisor's todo choreography "
        "(when to update the list, the closing answer) is sent once, in a short write_todos "
        "description, instead of in the planning rules, the todo prompt and langchain's description."
    ),
    "handoff_cache_anchor": (
        "C-136: a workflow member's task names its fixed first words; on a Claude member they "
        "become a block with a cache breakpoint after it, so the member's tools and system turn "
        "are cached for its next hand-off, and parallel hand-offs to one Claude member wait "
        "(at most SUPERVISOR_CACHE_WARM_WAIT_SECONDS, 8 s) for the first one's first token, "
        "unless Claude caching is off (FOUNDRY_ANTHROPIC_CACHE) or the member picks its tools "
        "per hand-off or per model call."
    ),
    "handoff_cap_from_budget": (
        "C-42: a workflow supervisor's per-agent transfer cap is taken from the turn's budget, "
        "max(SUPERVISOR_MAX_HANDOFFS_PER_AGENT, SUPERVISOR_RUN_LIMIT // members), instead of the "
        "fixed 8; the planning rules quote the same number."
    ),
    "turn_spend_block": (
        "C-42 hand-off limit: a workflow supervisor keeps a per-turn ledger of each "
        "hand-off's counted member input tokens (cache reads at 0.25; output is not counted) "
        "and status; transfers stop at a token limit scaled by "
        "the members, a member that failed twice in a row is not sent again, a member cut twice "
        "gets advice on continuing, and a refused transfer closes its todo. "
        "handoff_cap_from_budget applies only with it."
    ),
    "for_each_step": (
        "C-157 for each item: a workflow supervisor gets run_for_each, which runs one member "
        "once per item of a typed list (at most 12, 4 at a time) and answers with one row per "
        "item; a cut item is reported, an item with no result runs once more."
    ),
    "handoff_brief_v2": (
        "C-40 brief shape: a workflow supervisor's task transfer also takes use_tools (the "
        "member's own tool names, checked in code) and out_of_scope, and the member's task "
        "message adds the user's own words for this turn, for context only, after the task."
    ),
    "member_typed_report": (
        "C-45 typed member report: a workflow member's result reaches the supervisor as a "
        "report built in code (status from code, the answer, Findings and Next fenced as "
        "data, the tools it ran and their sizes, its counted calls and tokens); a member's "
        "question reads need_context, and a third transfer after two in a row is refused."
    ),
    "handoff_by_reference": (
        "C-150 hand-offs by reference: a workflow member's report shows 1,200 characters of a "
        "longer answer and stores the whole answer; the supervisor may hand that stored answer "
        "to another member by its handle (checked against this turn's reports) instead of "
        "copying it. Needs handoff_brief_v2, member_typed_report and the tool-result store."
    ),
    "member_visual_passthrough": (
        "C-46 visuals by ref: a workflow member's chart, diagram, image, step graph or JSX "
        "component is stored and the supervisor reads a ref it puts in its final answer; the "
        "platform puts the visual back before the answer is shown or saved. Needs "
        "member_typed_report and the tool-result store."
    ),
    "member_brief_only": (
        "C-134 member input: a member of a several-agent workflow answers the supervisor in "
        "Markdown (a 'Findings:' list and an optional 'Next:' line) instead of the response "
        "format block, unless it relies on a visual key; a transfer that shares the "
        "conversation sends the user turns (mid-run messages included) and each earlier "
        "turn's closing answer, without the supervisor's tool calls, members' results or "
        "platform messages."
    ),
    "member_background_build": (
        "C-41 background member build (platform only; the exported app loads its members one "
        "after another and does not read it): a workflow chat turn's members are built while "
        "the supervisor's recall and first model call run; the first response is held until "
        "every member is built, and a refused build puts the thread back and refuses the turn "
        "as before. Off by default until its tests pass on a real Redis."
    ),
    "test_chat_ask_for_agent": (
        "C-54 ask for a missing agent (platform only; the exported app has no test chat and "
        "does not read it): in the workflow's test chat, a request with a task that no "
        "agent's description or tools cover makes the supervisor ask the builder first "
        "(ask_user, no transfer before the answer) instead of answering around the gap."
    ),
}


def _parse(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    return None


#: additional_conf key recording the harness an agent was created on: the
#: flags it runs with unless its own token_opt or the platform switches one
#: off (ITMLEDSI-9261; C-156 will name such sets as harness versions). Only
#: the server writes it, when an agent is created in the builder; a client
#: cannot set or change it.
CREATED_ON_KEY = "harness_defaults"

#: The harness an agent created in the builder from now on runs: all of it.
#: There is no per-agent switch on screen. Agents created before keep today's
#: behaviour until the regression set (C-120) scores them and moves them.
#: Built and switchable per agent or by TOKEN_OPT_<NAME>, but not yet part of
#: the harness a new agent is created on. C-19 ships after the dollar cap
#: (C-131, work item 5): retrying a different approach can spend more. C-33
#: waits on a trust decision: a workflow step's task is written by the planner
#: from the request or ticket, and a marketplace prompt is published by other
#: users and read live, so both can carry outside text.
#: C-162 (multi_task_warning) is held too: its screen and Enhance AI's split
#: were removed (review round 2026-12-16); tasks are derived on the backend
#: after a save (src/services/taskDerivation.py), so its save warning, which
#: offers the split, is not given to new agents.
#: C-42 (handoff_cap_from_budget) is a backstop behind the turn spend block
#: and applies only with turn_spend_block; both are supervisor-level (read
#: with supervisor_flag, on by default through WORKFLOW_SUPERVISOR_ON, D1),
#: so holding it here only keeps it off new agents' stamp.
HELD_FROM_NEW_AGENTS: frozenset[str] = frozenset(
    {
        "repeat_stopper_retry",
        "fence_outside_only",
        "multi_task_warning",
        "handoff_cap_from_budget",
        # Read at supervisor level only (supervisor_flag), never per agent.
        "for_each_step",
        "handoff_brief_v2",
        "member_typed_report",
        "handoff_by_reference",
        "member_visual_passthrough",
        "member_brief_only",
        "member_background_build",
        "test_chat_ask_for_agent",
    }
)
NEW_AGENT_FLAGS: tuple[str, ...] = tuple(n for n in HARNESS_FLAGS if n not in HELD_FROM_NEW_AGENTS)

#: D1 (ITMLEDSI-9263, Rahul 2026-12-18: "all should go"): the workflow
#: supervisor's harness changes are on for every workflow, existing ones
#: included. A supervisor has no agent definition, so these are read with
#: ``supervisor_flag`` and never through a stamp. One set, here and in its
#: twin (the exported app's harness_flags.py); taking a change back out is
#: removing its name. ``TOKEN_OPT_<NAME>=false`` still switches any of them
#: off (the platform's way back), golden-dataset runs included (they follow
#: the default settings, Rahul 2026-12-21). Agents, workflow members and
#: engine steps keep ``harness_flag`` and are not changed by this.
WORKFLOW_SUPERVISOR_ON: frozenset[str] = frozenset(
    {
        "supervisor_addon_once",
        "drop_agent_calling_addon",
        "core_v2_drop_approval_line",
        "supervisor_envelope_no_timing",
        "supervisor_todo_description",
        "todo_blocked_marks_completed",
        "notes_as_tool_results",
        "nudge_no_escape_line",
        "forced_final_step",
        "core_protocol_v3",
        "plan_with_earlier_turns",
        "supervisor_todo_rules_in_tool",
        "handoff_cache_anchor",
        "handoff_cap_from_budget",
        "turn_spend_block",
        "for_each_step",
        # Batch 2 (Rahul 2026-12-18: "all should go").
        "handoff_brief_v2",
        "member_typed_report",
        "handoff_by_reference",
        "member_visual_passthrough",
        "member_brief_only",
        "test_chat_ask_for_agent",
    }
)


def _conf_of(agent_definition: Any) -> Mapping[str, Any] | None:
    if agent_definition is None:
        return None
    conf = (
        agent_definition.get("additional_conf")
        if isinstance(agent_definition, Mapping)
        else getattr(agent_definition, "additional_conf", None)
    )
    return conf if isinstance(conf, Mapping) else None


def _declared_tasks(conf: Mapping[str, Any] | None) -> list[Mapping[str, Any]]:
    tasks = conf.get("tasks") if conf else None
    if not isinstance(tasks, list):
        return []
    return [t for t in tasks if isinstance(t, Mapping) and str(t.get("name") or "").strip()]


def _has_checks(done_checks: Any) -> bool:
    checks = done_checks.get("checks") if isinstance(done_checks, Mapping) else None
    return isinstance(checks, list) and any(isinstance(c, Mapping) for c in checks)


#: additional_conf key of the backend derivation record (agentbuilder-be
#: ``src/services/taskDerivation.DERIVED_KEY``, the same literal).
DERIVED_KEY = "derived"


def without_derived_checks(additional_conf: Any) -> Any:
    """``additional_conf`` as every reader of stored done checks sees it
    (ITMLEDSI-9261 follow-up T1, decision 16: no derived checks): with the
    derivation record (:data:`DERIVED_KEY`) present, the agent's
    ``done_checks.checks`` and each task's ``done_checks`` are left out
    (an agent derived before checks were dropped still has them stored; no
    re-save is needed). ``done_checks.grounded`` and ``limit`` stay. With
    no record (checks declared by hand, an agent created before the
    harness) the same object is returned, unchanged.

    The one rule for the run's checks (``done_checks.run_config``), the
    gate switch (:func:`implied_by_data`), the reply format
    (``plain_text_reply.keeps_envelope``) and a task's checks
    (``agent_tasks.parse_tasks``); the engine's
    ``done_checks.without_derived_checks`` is its twin."""
    if not isinstance(additional_conf, Mapping) or not isinstance(
        additional_conf.get(DERIVED_KEY), Mapping
    ):
        return additional_conf
    out = dict(additional_conf)
    checks = out.get("done_checks")
    if isinstance(checks, Mapping) and "checks" in checks:
        kept = {k: v for k, v in checks.items() if k != "checks"}
        if kept:
            out["done_checks"] = kept
        else:
            out.pop("done_checks")
    tasks = out.get("tasks")
    if isinstance(tasks, list):
        out["tasks"] = [
            {k: v for k, v in t.items() if k != "done_checks"} if isinstance(t, Mapping) else t
            for t in tasks
        ]
    return out


def implied_by_data(name: str, agent_definition: Any) -> bool:
    """Whether what the builder declared turns ``name`` on: declaring is the
    switch. Tasks turn on ``agent_tasks``; two or more also run as checked
    steps (``task_steps``); a declared done check turns on the gate. An agent
    with none declared is not changed by this."""
    conf = _conf_of(agent_definition)
    tasks = _declared_tasks(conf)
    if name == "agent_tasks":
        return bool(tasks)
    if name == "task_steps":
        return len(tasks) >= 2 and harness_flag("agent_tasks", agent_definition)
    if name == "done_check_gate":
        # Checks under a derivation record are not run (T1): they never
        # switch the gate on.
        conf = without_derived_checks(conf)
        return _has_checks(conf.get("done_checks") if conf else None) or any(
            _has_checks(t.get("done_checks")) for t in _declared_tasks(conf)
        )
    return False


def created_on(agent_definition: Any) -> frozenset[str]:
    """The flags the agent was created on (CREATED_ON_KEY); empty for an
    agent created before the new harness."""
    conf = _conf_of(agent_definition)
    names = conf.get(CREATED_ON_KEY) if conf else None
    if not isinstance(names, list):
        return frozenset()
    return frozenset(n for n in names if isinstance(n, str) and n in HARNESS_FLAGS)


def stamp_new_agent(incoming: Any, stored: Any, *, new: bool) -> Any:
    """``incoming`` (an additional_conf being saved) with CREATED_ON_KEY as
    the server decides it: the stored value on every later save, the whole
    new harness (NEW_AGENT_FLAGS) when the agent is being created, and none
    for an agent created before it. What the client sent is never used."""
    if not isinstance(incoming, Mapping):
        return incoming
    out = {k: v for k, v in incoming.items() if k != CREATED_ON_KEY}
    stored_names = stored.get(CREATED_ON_KEY) if isinstance(stored, Mapping) else None
    if isinstance(stored_names, list):
        out[CREATED_ON_KEY] = list(stored_names)
    elif new:
        out[CREATED_ON_KEY] = list(NEW_AGENT_FLAGS)
    return out


def harness_flag(name: str, agent_config: Mapping[str, Any] | None = None) -> bool:
    """Whether the harness change ``name`` is on for this agent; same order
    as the platform's (which also reads a run override first):
    ``TOKEN_OPT_<NAME>`` when it switches the change off; the agent's own
    ``token_opt`` value; what the builder declared; the harness the agent was
    created on; ``TOKEN_OPT_<NAME>`` when it switches it on."""
    if name not in HARNESS_FLAGS:
        raise KeyError(f"unknown harness flag {name!r}")
    platform = _parse(os.getenv(f"TOKEN_OPT_{name.upper()}"))
    if platform is False:
        return False
    conf = _conf_of(agent_config)
    token_opt = conf.get("token_opt") if conf else None
    if isinstance(token_opt, Mapping):
        own = _parse(token_opt.get(name))
        if own is not None:
            return own
    if implied_by_data(name, agent_config) or name in created_on(agent_config):
        return True
    return bool(platform)


def supervisor_flag(name: str) -> bool:
    """Whether the harness change ``name`` is on for the app's supervisor;
    same order as the platform's (which also reads a run override first):
    ``TOKEN_OPT_<NAME>`` when it switches the change off; on when ``name`` is
    in :data:`WORKFLOW_SUPERVISOR_ON`; ``TOKEN_OPT_<NAME>`` when it switches
    it on; off otherwise."""
    if name not in HARNESS_FLAGS:
        raise KeyError(f"unknown harness flag {name!r}")
    raw = os.getenv(f"TOKEN_OPT_{name.upper()}")
    platform = _parse(raw)
    if platform is None:
        _warn_unparsed(name, raw)
    if platform is False:
        return False
    if name in WORKFLOW_SUPERVISOR_ON:
        return True
    return bool(platform)

#: (name, value) pairs already warned about (review round 2 B2-L10).
_UNPARSED_WARNED: set = set()


def _warn_unparsed(name: str, raw: Any) -> None:
    """An operator's TOKEN_OPT_<NAME> that is neither on nor off (``flase``)
    leaves a D1 setting on: say so once per value."""
    if raw is None or not str(raw).strip() or (name, raw) in _UNPARSED_WARNED:
        return
    _UNPARSED_WARNED.add((name, raw))
    logger.warning(
        "[HARNESS] unparseable value %r for TOKEN_OPT_%s; the workflow supervisor "
        "keeps its default (%s)", raw, name.upper(),
        "on" if name in WORKFLOW_SUPERVISOR_ON else "off",
    )
