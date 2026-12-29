"""C-161: several tasks in one request run as separate steps, each checked
(harness flag ``task_steps``, with ``agent_tasks``; ITMLEDSI-9261).

An agent with two or more declared tasks (C-159) gets ``run_tasks(steps)``.
Each step runs as a helper (C-20, ``delegate.run_helper``) in order, with
its own context: the task's instructions, the agent's brief, the reports of
the steps before it, and only the task's tools (a task that declares none
keeps the agent's, as under ``load_task``; one whose declared tools the
agent lacks gets only the step's platform tools). Steps share through those
reports and the stored-result handles they name (the run's result store).
``run_tasks`` is the only helper call in its reply (no ``delegate_to_helper``
beside it), so helpers never run side by side with steps; once steps ran
this turn, one task alone may run again (the repair).

* Code checks, before the run can end, that every task that ran has a
  result or a stated reason (``task_results_check``): a step that ended
  ``incomplete`` or ``failed`` gets one repair, then the answer is marked
  incomplete.
* Code adds nothing to the answer (9261 follow-up T3): the model has every
  step's report and writes the answer, as on any agent. (A code-added part
  per task the answer did not name by its identifier misfired on nearly
  every turn and showed figures from findings it did not show.)
* Steps run in order (plan ruling: no parallel tasks yet). A pause inside a
  step pauses the run; on resume the steps that finished are not run again
  (each step is a LangGraph task, its result kept in the checkpoint).

Shared by the platform (agentBuilder) and the standalone template (app.py):
byte-identical in both.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

from langchain.tools import ToolRuntime
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from src.engine import agent_tasks, delegate, done_checks

logger = logging.getLogger(__name__)

FLAG = "task_steps"
RUN_TASKS_TOOL_NAME = "run_tasks"
CHECK_NAME = "task_results"
#: The gate's key for the check (no task name has angle brackets).
CHECKS_KEY = "<run_tasks>"
#: A step's report carries the task's name under this key.
TASK_KEY = "task"
#: Characters of an earlier step's summary carried into a later brief.
CARRIED_SUMMARY_CHARS = 1_500
#: Tools every step may use besides its task's own.
STEP_PLATFORM_TOOLS = (delegate.REPORT_TOOL_NAME, "read_tool_output")
#: The tools that start helpers: run_tasks runs alone among them.
HELPER_CALLS = (delegate.DELEGATE_TOOL_NAME, RUN_TASKS_TOOL_NAME)
#: Characters of the reports the agent reads back from one run_tasks call.
RESULT_CHARS = 16_000
#: The least each report keeps when the result is cut to size.
MIN_PART_CHARS = 1_500

TASK_STEPS_SECTION = """---
## SEVERAL TASKS IN ONE REQUEST
When a request needs one of your tasks, load it with `load_task` and do it yourself. When it needs two or more, call `run_tasks` once, with one step per task in the order they should run. Each step runs separately with that task's instructions and tools, and sees the reports of the steps before it. Then answer with one part per task, under the task's name. A task whose step did not finish gets one more run; say why when it cannot be done."""

_RUN_TASKS_DESCRIPTION = (
    "Run two or more of this agent's tasks as separate steps, in order. "
    "`steps`: one entry per task: `task` (its name) and `brief` (what this "
    "request needs from it). Returns one report per task."
)
_REPAIR_NOTE = (
    "These tasks have no result yet: {tasks}. Run them again with run_tasks "
    "(one task alone is fine now), or say in your answer why they cannot be done."
)
_NOT_ALONE = (
    "Not run: run_tasks must be the only helper call in its reply (no "
    "delegate_to_helper or second run_tasks beside it). Call it again on its own."
)
_ONE_TASK = (
    "Not run: run_tasks is for two or more tasks. For one task, load it with "
    "load_task and do it yourself."
)


class Step(BaseModel):
    task: str = Field(description="The task's name, from the TASKS list.")
    brief: str = Field(description="What this request needs from the task.")


# ------------------------------------------------------------------ steps
#: The heading over the earlier steps' reports (platform text, outside the fence).
CARRIED_HEADING = "## Reports of the earlier steps"
#: The fence label: the reports are model text written from tool results.
CARRIED_LABEL = "text of the earlier steps' reports"


def _carried(reports: Sequence[dict[str, Any]]) -> str:
    if not reports:
        return ""
    lines = []
    for report in reports:
        summary = str(report.get("summary") or "")
        if len(summary) > CARRIED_SUMMARY_CHARS:
            summary = summary[:CARRIED_SUMMARY_CHARS] + " [cut]"
        line = f"- {report.get(TASK_KEY)} ({report.get('status')}): {summary}"
        handles = report.get("handles") or []
        if handles:
            line += " Handles: " + ", ".join(str(h) for h in handles)
        lines.append(line)
    return "\n".join(lines)


def carried_reports(earlier: Sequence[dict[str, Any]]) -> str:
    """The earlier steps' reports for the next step ("" without any): their
    summaries are model text written from tool results, so they go inside
    the untrusted fence, which also strips any fence marker they forge."""
    try:
        body = _carried(earlier)
        if not body:
            return ""
        from src.engine.prompt_contract import fence_untrusted

        fenced = fence_untrusted([(CARRIED_LABEL, body)])
    except Exception as exc:  # noqa: BLE001 - never carry them unfenced
        logger.warning("[TASK_STEPS] earlier reports not carried (%s)", type(exc).__name__)
        return ""
    return f"{CARRIED_HEADING}\n{fenced}" if fenced else ""


def step_brief(task: Any, brief: str, earlier: Sequence[dict[str, Any]] = ()) -> str:
    """The step's brief; with ``earlier``, followed by :func:`carried_reports`
    as the helper reads them. The tool passes the reports to the helper apart
    from the brief (``delegate.helper_input``'s context), because the brief's
    fence markers are neutralised."""
    parts = [f"# Task: {task.name}", task.instructions, f"## Brief\n{brief.strip()}"]
    carried = carried_reports(earlier)
    if carried:
        parts.append(carried)
    return "\n\n".join(p for p in parts if p)


def _not_run(task: str, why: str) -> dict[str, Any]:
    report = delegate.HelperReport(status=delegate.STATUS_INCOMPLETE, summary=why, structured=False)
    return {**report.as_dict(), TASK_KEY: task}


def _plan(steps: Any, tasks: Sequence[Any]) -> tuple[list[tuple[Any, str]], list[dict[str, Any]]]:
    """(the steps to run, reports for steps that cannot run)."""
    by_name = {t.name: t for t in tasks}
    run: list[tuple[Any, str]] = []
    refused: list[dict[str, Any]] = []
    for raw in list(steps or [])[: delegate.MAX_PER_TURN]:
        item = raw.model_dump() if isinstance(raw, BaseModel) else dict(raw or {})
        name = str(item.get("task") or "")
        task = by_name.get(name)
        if task is None:
            refused.append(_not_run(name, f"Not run: no task named {name!r}. "
                                          f"This agent's tasks: {', '.join(by_name)}."))
            continue
        run.append((task, str(item.get("brief") or "")))
    return run, refused


def _share(used: int, consumed: int, left_steps: int, agent_run_limit: int | None) -> int:
    if not agent_run_limit:
        return delegate.HELPER_RUN_LIMIT
    left = agent_run_limit - used - consumed - delegate.AGENT_RESERVE
    share = min(delegate.HELPER_RUN_LIMIT, left // max(1, left_steps))
    return share if share >= 2 else 0


def _part(report: dict[str, Any]) -> str:
    record = delegate.HelperReport(
        **{k: v for k, v in report.items() if k in delegate.HelperReport.__dataclass_fields__}
    )
    return f"## Task: {report.get(TASK_KEY)}\n{record.as_text()}"


def _content(reports: Sequence[dict[str, Any]]) -> str:
    """The reports as the agent reads them, at most RESULT_CHARS: each part
    is cut to its share and marked (the full reports stay on the result)."""
    parts = [_part(r) for r in reports]
    if sum(len(p) for p in parts) <= RESULT_CHARS:
        return "\n\n".join(parts)
    share = max(MIN_PART_CHARS, RESULT_CHARS // max(1, len(parts)))
    return "\n\n".join(
        p if len(p) <= share
        else f"{p[:share]} [cut by the platform: {len(p) - share} characters left out]"
        for p in parts
    )


def _messages(runtime: Any) -> list[Any]:
    return list((getattr(runtime, "state", None) or {}).get("messages") or [])


def _alone(messages: Sequence[Any]) -> bool:
    """run_tasks is the only helper call in the reply that made it."""
    for message in reversed(list(messages)):
        if isinstance(message, AIMessage):
            calls = [c for c in message.tool_calls or [] if c.get("name") in HELPER_CALLS]
            return len(calls) <= 1
    return True


def _steps_run(messages: Sequence[Any]) -> int:
    return sum(
        len(delegate.helper_reports(m))
        for m in done_checks.turn_messages(list(messages))
        if isinstance(m, ToolMessage) and m.name == RUN_TASKS_TOOL_NAME
    )


def make_run_tasks_tool(
    graph: Any,
    tasks: Sequence[Any],
    task_tools: dict[str, list[str]],
    *,
    agent_run_limit: int | None = None,
    user_request: str | None = None,
    agent_name: str | None = None,
) -> StructuredTool:
    """``run_tasks`` over a compiled helper ``graph`` (delegate's).
    ``agent_name``: named on the log line of each use (R7 logging)."""
    from langgraph.func import task as lg_task

    tasks = list(tasks)
    declared = {t.name: tuple(getattr(t, "tools", ()) or ()) for t in tasks}

    def _scope(name: str) -> list[str] | None:
        own = list(task_tools.get(name) or [])
        if own:
            return [*own, *STEP_PLATFORM_TOOLS]
        if declared.get(name):
            # A task narrows the tools, never widens them: it declared tools
            # and the agent has none of them, so its step gets only its own.
            logger.warning(
                "[TASK_STEPS] task %r declares tools %s and the agent has none of "
                "them; its step gets only %s", name, list(declared[name]),
                list(STEP_PLATFORM_TOOLS),
            )
            return list(STEP_PLATFORM_TOOLS)
        # A task that declares no tools keeps the agent's, as under load_task.
        return None

    @lg_task
    async def run_step(name: str, text: str, context: str, request: str, call_id: str,
                       share: int, scope: list[str] | None,
                       tokens: tuple[int, int] | None = None) -> dict[str, Any]:
        report = await delegate.run_helper(
            graph, text, user_request=request, tool_call_id=call_id,
            run_limit=share, tools=scope, context=context, tokens=tokens,
        )
        return {**report.as_dict(), TASK_KEY: name}

    @lg_task
    def run_step_sync(name: str, text: str, context: str, request: str, call_id: str,
                      share: int, scope: list[str] | None,
                      tokens: tuple[int, int] | None = None) -> dict[str, Any]:
        report = delegate.run_helper_sync(
            graph, text, user_request=request, tool_call_id=call_id,
            run_limit=share, tools=scope, context=context, tokens=tokens,
        )
        return {**report.as_dict(), TASK_KEY: name}

    def _request(messages: list[Any]) -> str:
        if isinstance(user_request, str) and user_request.strip():
            from src.engine.guardian import original_user_request

            return original_user_request(user_request)
        return delegate.user_words(messages)

    def _prepare(steps: Any, runtime: Any):
        """(a refusal, or None and the plan)."""
        messages = _messages(runtime)
        if not _alone(messages):
            return _NOT_ALONE, None
        earlier = _latest(messages)
        planned, refused = _plan(steps, tasks)
        if len(planned) + len(refused) < 2 and not earlier:
            return _ONE_TASK, None
        room = max(0, delegate.MAX_PER_TURN - _steps_run(messages))
        refused += [
            _not_run(task.name, "Not run: this turn has run its most task steps.")
            for task, _ in planned[room:]
        ]
        planned = planned[:room]
        names = {task.name for task, _ in planned}
        carried = [r for name, r in earlier.items() if name not in names]
        used = int((getattr(runtime, "state", None) or {}).get("run_model_call_count") or 0)
        return None, (planned, refused, carried, used, _request(messages))

    def _step_args(runtime, index, task, brief, before, share, request, done, left):
        # The earlier reports go apart from the brief, inside the untrusted
        # fence (the brief's own fence markers are neutralised). The step's
        # share of the turn token budget: what is left after the steps of
        # this call so far (not yet added to the agent's count), split among
        # the steps still to run, this one included (re-review R9).
        spent = sum(int(r.get("input_tokens") or 0) for r in done)
        return (task.name, step_brief(task, brief), carried_reports(before), request,
                f"{runtime.tool_call_id}:{index}", share, _scope(task.name),
                delegate.turn_tokens(getattr(runtime, "state", None), spent, left))

    def _log_use(planned, refused):
        # Names and counts only (R7 logging).
        logger.info(
            "[TASK_STEPS] %s: run_tasks with %d step(s), %d refused",
            agent_name or "agent", len(planned), len(refused),
        )

    def _finish(done, refused):
        reports = [*done, *refused]
        return _content(reports), {delegate.REPORTS_KEY: reports}

    async def arun_tasks(steps: list[Step], runtime: ToolRuntime) -> tuple[str, dict[str, Any]]:
        refusal, plan = _prepare(steps, runtime)
        if refusal:
            return refusal, {}
        planned, refused, carried, used, request = plan
        _log_use(planned, refused)
        consumed, done = 0, []
        for index, (task, brief) in enumerate(planned):
            share = _share(used, consumed, len(planned) - index, agent_run_limit)
            if not share:
                done.append(_not_run(task.name, "Not run: too little of this run's budget was left."))
                continue
            report = await run_step(
                *_step_args(runtime, index, task, brief, [*carried, *done], share, request,
                           done, len(planned) - index)
            )
            consumed += int(report.get("model_calls") or 0)
            done.append(report)
        return _finish(done, refused)

    def run_tasks(steps: list[Step], runtime: ToolRuntime) -> tuple[str, dict[str, Any]]:
        refusal, plan = _prepare(steps, runtime)
        if refusal:
            return refusal, {}
        planned, refused, carried, used, request = plan
        _log_use(planned, refused)
        consumed, done = 0, []
        for index, (task, brief) in enumerate(planned):
            share = _share(used, consumed, len(planned) - index, agent_run_limit)
            if not share:
                done.append(_not_run(task.name, "Not run: too little of this run's budget was left."))
                continue
            report = run_step_sync(
                *_step_args(runtime, index, task, brief, [*carried, *done], share, request,
                           done, len(planned) - index)
            ).result()
            consumed += int(report.get("model_calls") or 0)
            done.append(report)
        return _finish(done, refused)

    return StructuredTool.from_function(
        func=run_tasks,
        coroutine=arun_tasks,
        name=RUN_TASKS_TOOL_NAME,
        description=_RUN_TASKS_DESCRIPTION,
        response_format="content_and_artifact",
    )


# ------------------------------------------------------------ the checks
def _latest(messages: Sequence[Any]) -> dict[str, dict[str, Any]]:
    """Each task's latest step report in this turn."""
    latest: dict[str, dict[str, Any]] = {}
    for message in done_checks.turn_messages(list(messages or [])):
        if isinstance(message, ToolMessage) and message.name == RUN_TASKS_TOOL_NAME:
            for report in delegate.helper_reports(message):
                name = str(report.get(TASK_KEY) or "")
                if name:
                    latest[name] = report
    return latest


def _has_result(report: dict[str, Any]) -> bool:
    status = report.get("status")
    if status == delegate.STATUS_DONE:
        return True
    # blocked / need_context is a stated reason when the helper gave one.
    return status in (delegate.STATUS_BLOCKED, delegate.STATUS_NEED_CONTEXT) and bool(
        str(report.get("summary") or "").strip()
    )


def ran_tasks(messages: Sequence[Any]) -> list[str]:
    """The tasks run as steps this turn."""
    return list(_latest(messages))


def enabled(tasks: Sequence[Any], agent_definition: Any) -> bool:
    """run_tasks is offered: the flag, and two or more declared tasks."""
    from src.engine.harness_flags import harness_flag

    return len(list(tasks or [])) >= 2 and harness_flag(FLAG, agent_definition)


def gate_checks(task_checks: dict[str, list[Any]]) -> dict[str, list[Any]]:
    """The gate's per-task checks plus this one, active in a turn that ran steps."""
    return {**(task_checks or {}), CHECKS_KEY: [task_results_check()]}


def chosen(messages: Sequence[Any], tasks: Sequence[Any]) -> list[str]:
    """The tasks loaded or run as steps this turn, and the check's key when
    steps ran (DoneCheckMiddleware's ``chosen_tasks``)."""
    names = list(agent_tasks.chosen_tasks(messages, tasks))
    ran = ran_tasks(messages)
    names += [n for n in ran if n not in names]
    return [*names, CHECKS_KEY] if ran else names


def task_results_check(max_repairs: int = 1) -> done_checks.Check:
    """Every task that ran this turn has a result or a stated reason."""

    def run(ctx: done_checks.CheckContext) -> done_checks.Result:
        missing = [name for name, report in _latest(ctx.turn).items() if not _has_result(report)]
        if not missing:
            return done_checks.Result(CHECK_NAME, True, builder=True)
        listed = ", ".join(missing)
        return done_checks.Result(
            CHECK_NAME, False, builder=True,
            detail=f"no result or stated reason for: {listed}",
            note=_REPAIR_NOTE.format(tasks=listed),
        )

    # kind: a platform check about steps, not one the builder declared, so
    # a budget or limit ending is not read as "your done checks did not
    # run" (DoneCheckMiddleware.stamp_unchecked; 9261 follow-up T2a).
    return done_checks.Check(
        CHECK_NAME, max_repairs, run, builder=True, kind=done_checks.TASK_RESULTS_KIND
    )
