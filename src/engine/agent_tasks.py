"""Tasks on an agent (C-159) and tools picked per task (C-160).

Harness flag ``agent_tasks`` (off by default, ITMLEDSI-9261).

An agent whose prompt holds several jobs gets every job's instructions on
every call, and tool retrieval keeps only the tools that match the user's
message, so the tools of a second job are hidden. A task fixes both. A task
is a skill with two additions, its own tools and its own done check. The
builder declares tasks in ``additional_conf.tasks``::

    {"name": "weekly_report",
     "when": "The user asks for the weekly status report",
     "instructions": "...",
     "tools": ["search_issues", "list_sprints"],
     "done_checks": {"checks": [{"type": "evidence", "tools": ["search_issues"]}]}}

The prompt holds a short index (name and when to use it). The agent calls
``load_task`` with the task or tasks the request needs and gets only their
instructions. Loading every task is an explicit choice (the name ``all``).
From then on in the turn:

* the chosen tasks' tools are offered on every model call, whatever tool
  retrieval picked for the message (:func:`tools_for_chosen`, read by
  ``ToolRetrievalMiddleware``);
* with the done-check gate on too (harness flag ``done_check_gate``), the
  chosen tasks' done checks join the agent's own
  (:func:`task_done_checks`, read by ``DoneCheckMiddleware``).

A task names tools the agent already has; a name the agent does not have is
left out (and logged), never attached on the task's behalf.

Byte-identical copies: agentbuilder-be ``src/engine/agent_tasks.py`` and the
standalone template's ``src/engine/agent_tasks.py``.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool

from src.engine import done_checks

logger = logging.getLogger(__name__)

#: Harness flag name (harness_flags.py).
FLAG = "agent_tasks"
LOAD_TASK_TOOL_NAME = "load_task"
#: The name that loads every task (an explicit choice, never a default).
ALL_TASKS = "all"
#: More tasks than this are not read (an index this long is a prompt again).
MAX_TASKS = 20

_LOAD_TASK_DESCRIPTION = (
    "Load the instructions of one or more of this agent's tasks (see TASKS in "
    "your instructions). Argument: the exact names of the tasks this request "
    f"needs. The name \"{ALL_TASKS}\" loads every task; use it only when the "
    "request asks for all of them."
)


@dataclass(frozen=True)
class Task:
    name: str
    when: str
    instructions: str
    tools: tuple[str, ...] = ()
    done_checks: dict[str, Any] | None = field(default=None, compare=False)


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def parse_tasks(additional_conf: Any) -> list[Task]:
    """The tasks a builder declared; an entry that is not a usable task is
    skipped (and logged), never an error. A task's done checks under the
    derivation record are left out (9261 follow-up T1:
    ``harness_flags.without_derived_checks``)."""
    from src.engine.harness_flags import without_derived_checks  # src.config first (import order)

    additional_conf = without_derived_checks(additional_conf)
    raw = (additional_conf or {}).get("tasks") if isinstance(additional_conf, dict) else None
    if not isinstance(raw, list):
        return []
    tasks: list[Task] = []
    seen: set[str] = set()
    for index, entry in enumerate(raw):
        if not isinstance(entry, dict):
            logger.warning("[TASKS] entry %d is not an object; skipped", index)
            continue
        name, instructions = _text(entry.get("name")), _text(entry.get("instructions"))
        if not name or not instructions or name.lower() in seen or name.lower() == ALL_TASKS:
            logger.warning("[TASKS] entry %d has no usable name or instructions; skipped", index)
            continue
        if len(tasks) >= MAX_TASKS:
            logger.warning("[TASKS] more than %d tasks; the rest are not read", MAX_TASKS)
            break
        seen.add(name.lower())
        tools = tuple(t.strip() for t in entry.get("tools") or [] if isinstance(t, str) and t.strip())
        checks = entry.get("done_checks")
        tasks.append(
            Task(
                name=name,
                when=_text(entry.get("when")),
                instructions=instructions,
                tools=tools,
                done_checks=checks if isinstance(checks, dict) else None,
            )
        )
    return tasks


def tasks_prompt_section(tasks: Sequence[Task]) -> str:
    """The TASKS index for the system prompt ("" without tasks)."""
    if not tasks:
        return ""
    lines = [
        "---",
        "## TASKS",
        "This agent has the tasks below. Before acting on a request, call "
        f"`{LOAD_TASK_TOOL_NAME}` with the name of each task the request needs "
        "and follow the instructions it returns. Load only those tasks; "
        f"load \"{ALL_TASKS}\" only when the request asks for every task.",
        "",
    ]
    lines.extend(f"- **{t.name}**" + (f": {t.when}" if t.when else "") for t in tasks)
    return "\n".join(lines)


def resolve_task_tools(tasks: Sequence[Task], tools: Sequence[Any]) -> dict[str, list[str]]:
    """Each task's tools as the names they are bound under: a task may name a
    tool by its bound name or its MCP name. Names the agent does not have are
    left out."""
    by_name: dict[str, str] = {}
    for tool in tools or []:
        bound = getattr(tool, "name", None)
        if not isinstance(bound, str):
            continue
        by_name.setdefault(bound, bound)
        bare = (getattr(tool, "metadata", None) or {}).get("mcp_tool_name")
        if isinstance(bare, str) and bare:
            by_name.setdefault(bare, bound)
    resolved: dict[str, list[str]] = {}
    for task in tasks:
        names: list[str] = []
        for wanted in task.tools:
            bound = by_name.get(wanted)
            if bound is None:
                logger.warning("[TASKS] task %r names tool %r, which the agent does not have", task.name, wanted)
            elif bound not in names:
                names.append(bound)
        if task.tools and not names:
            # Never "all tools": load_task adds none to retrieval's pick, and
            # a task step gets only its platform tools (task_steps).
            logger.warning("[TASKS] task %r declares tools and the agent has none of them", task.name)
        resolved[task.name] = names
    return resolved


def _requested(call: dict[str, Any]) -> list[str]:
    names = (call.get("args") or {}).get("names")
    if isinstance(names, str):
        names = [names]
    return [n.strip() for n in names or [] if isinstance(n, str) and n.strip()]


def _select(requested: Sequence[str], tasks: Sequence[Task]) -> tuple[list[Task], list[str]]:
    by_key = {t.name.lower(): t for t in tasks}
    if any(name.lower() == ALL_TASKS for name in requested):
        return list(tasks), []
    chosen: list[Task] = []
    unknown: list[str] = []
    for name in requested:
        task = by_key.get(name.lower())
        if task is None:
            unknown.append(name)
        elif task not in chosen:
            chosen.append(task)
    return chosen, unknown


def chosen_tasks(messages: Sequence[Any], tasks: Sequence[Task]) -> list[str]:
    """The tasks loaded in this turn, in the order first loaded: a
    ``load_task`` call since the user's message that a result (not an error,
    not a denial) answered. A call still running, refused or failed chose
    nothing."""
    names: list[str] = []
    if not tasks:
        return names
    turn = done_checks.turn_messages(list(messages or []))
    delivered = {
        m.tool_call_id
        for m in turn
        if isinstance(m, ToolMessage)
        and (m.name in (None, "", LOAD_TASK_TOOL_NAME))
        and getattr(m, "status", "success") != "error"
    }
    for message in turn:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls or []:
            if call.get("name") != LOAD_TASK_TOOL_NAME or call.get("id") not in delivered:
                continue
            for task in _select(_requested(call), tasks)[0]:
                if task.name not in names:
                    names.append(task.name)
    return names


def tools_for_chosen(
    messages: Sequence[Any], tasks: Sequence[Task], task_tools: dict[str, list[str]]
) -> set[str]:
    """C-160: the bound names of the tools of the tasks loaded this turn."""
    names: set[str] = set()
    for task in chosen_tasks(messages, tasks):
        names.update(task_tools.get(task, ()))
    return names


def task_done_checks(tasks: Sequence[Task]) -> dict[str, list[done_checks.Check]]:
    """Each task's builder checks (``done_checks`` on the task, the same shape
    as ``additional_conf.done_checks``), named ``<task>: <check>``."""
    out: dict[str, list[done_checks.Check]] = {}
    for task in tasks:
        checks = done_checks.builder_checks(task.done_checks, prefix=f"{task.name}: ")
        if checks:
            out[task.name] = checks
    return out


def _check_summary(task: Task) -> str:
    specs = [s for s in (task.done_checks or {}).get("checks") or [] if isinstance(s, dict)]
    if not specs:
        return ""
    parts = []
    for spec in specs:
        kind = spec.get("type", "check")
        if kind == "evidence" and spec.get("tools"):
            parts.append(f"these tools have run: {', '.join(map(str, spec['tools']))}")
        elif kind == "output_shape":
            parts.append("the answer matches the required output shape")
        else:
            parts.append(str(spec.get("name") or kind))
    return "Checked before the run can end: " + "; ".join(parts) + "."


def make_load_task_tool(
    tasks: Sequence[Task], task_tools: dict[str, list[str]], *, checks_on: bool = False
) -> StructuredTool:
    """The ``load_task`` tool over the agent's tasks. ``checks_on``: the
    done-check gate runs the tasks' checks (harness flag ``done_check_gate``),
    so the instructions say what is checked."""
    tasks = list(tasks)

    def load_task(names: list[str]) -> str:
        chosen, unknown = _select([n for n in names or [] if isinstance(n, str)], tasks)
        parts = []
        for task in chosen:
            body = f"# Task: {task.name}\n\n{task.instructions}"
            tools = task_tools.get(task.name) or []
            if tools:
                body += f"\n\nTools for this task: {', '.join(tools)}"
            summary = _check_summary(task) if checks_on else ""
            if summary:
                body += f"\n\n{summary}"
            parts.append(body)
        if unknown or not chosen:
            available = ", ".join(t.name for t in tasks) or "none"
            missing = ", ".join(unknown) or "no task name given"
            parts.append(f"Unknown task: {missing}. This agent's tasks: {available}.")
        return "\n\n".join(parts)

    return StructuredTool.from_function(
        func=load_task,
        name=LOAD_TASK_TOOL_NAME,
        description=_LOAD_TASK_DESCRIPTION,
    )
