"""Several tasks in one prompt, found by string rules (ITMLEDSI-9261).

Shared by the builder's warning (C-162, ``prompt_split``) and the todo-list
rule (C-03): an agent created on the new harness loses the todo list unless
its prompt still holds several tasks it has not declared. The standalone app
template carries an identical copy (``src/engine/prompt_tasks.py``).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

#: The least number of separate tasks the warning names.
MIN_TASKS = 3
#: The least number of sections a fixed reply structure has to be named.
MIN_SECTIONS = 4

_TASK_HEADING = re.compile(
    r"responsibilit|\btasks?\b|capabilit|\bduties\b|\bfunctions\b|use[\s-]cases?"
    r"|what\s+you\s+(can\s+)?do|you\s+(can|will)\s+(help|assist)",
    re.IGNORECASE,
)
_HEADING = re.compile(
    r"^\s*(#{1,6}\s+\S.*|\*\*[^*\n]{1,80}\*\*:?\s*|[A-Z][^\n.!?]{0,80}:\s*)$"
)
_ITEM = re.compile(r"^(\s*)(?:[-*•]|\d+[.)])\s+(\S.*)$")
_TASK_LINE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:\d+[.)]\s*)?(?:task|mode|workflow|scenario|use\s+case)"
    r"\s*(?:\d+|[A-Z])?\s*[:.\-–]\s*(\S.*)$",
    re.IGNORECASE,
)
_WHEN_ASKS = re.compile(
    r"^\s*(?:[-*•]|\d+[.)])?\s*(?:\*\*)?(?:when|if)\s+(?:the\s+)?user\s+"
    r"(?:asks|requests|wants|needs)\b(.*)$",
    re.IGNORECASE,
)
_EVERY_REPLY = re.compile(
    r"\b(?:for|in)\s+(?:every|each|all)\s+(?:of\s+your\s+)?"
    r"(?:reply|replies|response|responses|answer|answers|analysis|analyses|report|reports"
    r"|output|outputs|request|requests)\b"
    r"|\b(?:every|each|all)\s+(?:of\s+your\s+)?"
    r"(?:reply|replies|response|responses|answer|answers|analysis|analyses|report|reports"
    r"|output|outputs)\s+(?:must|should|shall|will)\s+(?:include|contain|follow|have|use"
    r"|be\s+structured)\b"
    r"|\balways\s+(?:use|follow|include|return|respond\s+(?:with|using))\s+(?:the\s+)?"
    r"(?:following|this|these|below)\b",
    re.IGNORECASE,
)
_SECTION = re.compile(r"^\s*(?:#{1,6}\s+\S|\d+[.)]\s+\S|\*\*[^*\n]{1,80}\*\*)")


def _name(text: str) -> str:
    text = re.sub(r"[*_`#]", "", text).strip().rstrip(":").strip()
    for stop in (":", " - ", " – ", ". "):
        if stop in text:
            text = text.split(stop, 1)[0]
    return text[:60].strip().rstrip(".")


def _listed_tasks(lines: list[str]) -> list[str]:
    """The top-level items under the largest task heading's list."""
    best: list[str] = []
    for index, line in enumerate(lines):
        if not (_HEADING.match(line) and _TASK_HEADING.search(line)):
            continue
        items: list[str] = []
        indent = None
        for following in lines[index + 1:]:
            if not following.strip():
                continue
            item = _ITEM.match(following)
            if item is None:
                if _HEADING.match(following) or items:
                    break
                continue
            depth = len(item.group(1).expandtabs(4))
            if indent is None:
                indent = depth
            if depth == indent:
                items.append(_name(item.group(2)))
        if len(items) > len(best):
            best = items
    return best


def detect_tasks(text: str | None) -> list[str]:
    """The separate tasks a prompt lists (best of the three forms), or []."""
    lines = (text or "").splitlines()
    listed = _listed_tasks(lines)
    named = [_name(m.group(1)) for m in map(_TASK_LINE.match, lines) if m]
    branches = [_name("when the user asks" + m.group(1)) for m in map(_WHEN_ASKS.match, lines) if m]
    best = max((listed, named, branches), key=len)
    return [n for n in best if n] if len(best) >= MIN_TASKS else []


def reply_sections(text: str | None) -> int:
    """The sections of a structure fixed for every reply (0: none fixed)."""
    text = text or ""
    match = _EVERY_REPLY.search(text)
    if match is None:
        return 0
    after = text[match.end():].splitlines()[1:]
    sections = sum(1 for line in after[:80] if _SECTION.match(line))
    return sections if sections >= MIN_SECTIONS else 0


#: The todo tool's name: a prompt that names it relies on the list.
TODO_TOOL = "write_todos"


def keeps_todo_list(conf: Any, prompt: str | None, *, steps_on: bool) -> bool:
    """C-03: with the todo list limited to multi-step agents
    (``todos_multi_step_only``), whether this agent still keeps it.

    It does when marked ``additional_conf.multi_step``; when its prompt names
    write_todos; when it declares two or more tasks that do not run as checked
    steps (``steps_on`` false, C-161); and when its prompt holds several tasks
    it has not declared as tasks (fewer than two declared). Otherwise the
    declared tasks, the done checks and the steps do the tracking.
    """
    conf = conf if isinstance(conf, Mapping) else {}
    if conf.get("multi_step"):
        return True
    if TODO_TOOL in (prompt or ""):
        return True
    raw = conf.get("tasks")
    declared = [t for t in raw if isinstance(t, Mapping)] if isinstance(raw, list) else []
    if len(declared) >= 2:
        return not steps_on
    return bool(detect_tasks(prompt))
