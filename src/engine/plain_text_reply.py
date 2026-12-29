"""C-12 (ITMLEDSI-9261, harness flag ``plain_text_reply``): the reply is text.

Today every agent's prompt carries a response format block (6k chars, or
1.7k in the split form) asking for a six-key JSON object "in a message of
its own after your last tool call". With the flag on, the agent answers in
Markdown and code builds the six-key response the UI reads
(``AgentResponseParser.build_plain_text_response``): ``text_response`` from
the answer, the visual keys empty, an image URL from the object store moved
into ``image_response`` as today (``extract_and_move_presigned_urls``).

No tool draws a chart on this platform: a chart exists only when the model
writes ``chart_response``. So the short format text still offers the JSON
object, only for an answer that needs a chart; the builder accepts it as
today. Neither chat UI draws the step graph (``graph_response`` solution
nodes are not an ECharts option, so both renderers drop them), so steps go in
the Markdown, where they are shown.

An agent keeps today's format block (``keeps_envelope``) when it was written
for the envelope or draws through a tool:

- ``additional_conf.visualization`` is ``True``;
- its prompt names a response key (``chart_response``, ``graph_response``,
  ...), or the prompt already carries a format block (the legacy layouts
  paste ``OUTPUT_FORMAT_PROMPT`` into it);
- one of its tools draws: a name with diagram, mermaid, chart, plot, image,
  picture, photo, visualise or echarts in it, or a description naming a
  diagram, mermaid, echarts, a flowchart or a response key (a diagram tool's
  output is passed into ``diagram_response`` unchanged, by the model);
- a builder done check needs a JSON answer: an ``output_shape`` check in
  ``additional_conf.done_checks.checks`` or in a task's ``done_checks``
  (``additional_conf.tasks``); the done-check gate validates the answer text
  against its schema, so a Markdown answer would fail it.

The prompt read is the builder's objective plus the addenda the turn adds to
it (a lone workflow agent carries the workflow's objective there).

C-134(a) (harness flag ``member_brief_only``, supervisor level, ITMLEDSI-9263
batch 2): a member of a several-agent workflow answers the supervisor, never
the UI, so under that flag it answers in plain text whatever this flag says
(``member=True``; the caller reads the flag, a lone workflow agent is the app
and is never a member). ``keeps_envelope`` still applies, and its text
(:data:`MEMBER_REPLY_PROMPT`) asks for the ``Findings:`` and ``Next:``
sections the typed report reads (member_report.parse_sections).

The standalone app template carries an identical copy
(``src/templates/standalone_app/src/engine/plain_text_reply.py``).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Mapping
from typing import Any

from src.engine.harness_flags import harness_flag, without_derived_checks

logger = logging.getLogger(__name__)

FLAG = "plain_text_reply"

#: The keys of the response object. A prompt that names one was written for it.
RESPONSE_KEYS: tuple[str, ...] = (
    "text_response",
    "chart_response",
    "diagram_response",
    "image_response",
    "graph_response",
    "jsx_artifact_response",
)

#: A tool whose name says it draws: its output belongs in a visual key.
_VISUAL_TOOL = re.compile(
    r"diagram|mermaid|chart|plot|image|picture|photo|visuali[sz]|echarts",
    re.IGNORECASE,
)
#: A tool whose description says it draws (narrower: descriptions are prose).
_VISUAL_DESCRIPTION = re.compile(
    r"diagram|mermaid|echarts|flowchart|\b(?:" + "|".join(RESPONSE_KEYS) + r")\b",
    re.IGNORECASE,
)

PLAIN_REPLY_PROMPT = (
    "## Response format\n"
    "Write your final answer as Markdown text, not as a JSON object."
)

#: C-134(a): a workflow member's format text (its answer is read by the
#: supervisor). The section names are member_report.parse_sections'.
MEMBER_REPLY_PROMPT = (
    "## Response format\n"
    "Your answer is read by the workflow supervisor. Write it as Markdown text, "
    "not as a JSON object. Call the tools the task needs first; then write your "
    "final answer, starting with the result. When a later step needs "
    "ids or values from your work, add a line 'Findings:' followed by one list "
    "item per id or value. You may end with one line 'Next: <what should happen next>'."
)

#: Kept for an agent with a todo list: an answer written next to the last
#: todo update is followed by one more message, which would replace it.
PLAIN_REPLY_TIMING = (
    " It comes in a message of its own after your last tool call (todo updates included)."
)

CHART_ON_DEMAND_PROMPT = (
    "Only when the answer needs a chart (the user asks for a chart or a graph, or one "
    "simple chart shows the data best), reply instead with one JSON object and nothing "
    "before or after it:\n"
    '{"text_response": {"format": "markdown", "data": "<the answer>"}, '
    '"chart_response": {"format": "echarts", "data": <complete ECharts option>}}'
)


def reply_prompt(
    *, visualization: bool = True, planning: bool = True, member: bool = False
) -> str:
    """The format text an agent with the flag on gets instead of the block.

    ``visualization=False`` (``additional_conf.visualization`` is False):
    no chart offer. ``planning``: the agent has a todo list, so the answer
    still comes after the last todo update. ``member`` (C-134(a)): the
    member text (:data:`MEMBER_REPLY_PROMPT`) instead of the first line.
    """
    text = (MEMBER_REPLY_PROMPT if member else PLAIN_REPLY_PROMPT) + (
        PLAIN_REPLY_TIMING if planning else ""
    )
    if visualization:
        text = f"{text}\n{CHART_ON_DEMAND_PROMPT}"
    return text


def _conf_of(agent_definition: Any) -> Mapping[str, Any]:
    conf = (
        agent_definition.get("additional_conf")
        if isinstance(agent_definition, Mapping)
        else getattr(agent_definition, "additional_conf", None)
    )
    return conf if isinstance(conf, Mapping) else {}


def _prompt_of(agent_definition: Any) -> str:
    prompt = (
        agent_definition.get("system_prompt")
        if isinstance(agent_definition, Mapping)
        else getattr(agent_definition, "system_prompt", None)
    )
    return prompt if isinstance(prompt, str) else ""


def _tool_name(entry: Any) -> str:
    """A tool's name from a bound tool, a saved ``tools_names`` entry or a string."""
    if isinstance(entry, str):
        return entry
    if isinstance(entry, Mapping):
        return str(entry.get("name") or entry.get("globalId") or "")
    return str(getattr(entry, "name", "") or "")


def _tool_description(entry: Any) -> str:
    """A bound tool's description ('' for a name or a saved entry)."""
    if isinstance(entry, (str, Mapping)):
        return ""
    description = getattr(entry, "description", "")
    return description if isinstance(description, str) else ""


#: The done check that validates the answer text against a JSON schema
#: (done_checks._BUILDER_TYPES).
_JSON_ANSWER_CHECK = "output_shape"


def _json_answer_check(conf: Mapping[str, Any]) -> bool:
    """Whether the agent or one of its tasks declares an output_shape check.
    Checks under the derivation record are not run (9261 follow-up T1), so
    they keep no agent on the response format."""

    def declares(done_checks: Any) -> bool:
        checks = done_checks.get("checks") if isinstance(done_checks, Mapping) else None
        return isinstance(checks, list) and any(
            isinstance(c, Mapping) and c.get("type") == _JSON_ANSWER_CHECK for c in checks
        )

    conf = without_derived_checks(conf)
    if declares(conf.get("done_checks")):
        return True
    tasks = conf.get("tasks")
    return isinstance(tasks, list) and any(
        isinstance(t, Mapping) and declares(t.get("done_checks")) for t in tasks
    )


def keeps_envelope(
    system_prompt: str | None,
    additional_conf: Mapping[str, Any] | None,
    tool_names: Iterable[Any] = (),
) -> str | None:
    """Why this agent keeps today's response format block, or None.

    Today's behaviour for an agent that relies on a visual key: its
    builder turned visuals on, its prompt names a response key, or one of
    its tools draws; or a done check of its validates the answer as JSON.
    """
    conf = additional_conf if isinstance(additional_conf, Mapping) else {}
    if conf.get("visualization") is True:
        return "additional_conf.visualization"
    if _json_answer_check(conf):
        return "a done check needs a JSON answer (output_shape)"
    prompt = system_prompt or ""
    for key in RESPONSE_KEYS:
        if key in prompt:
            return f"its prompt names {key}"
    for entry in tool_names or ():
        name = _tool_name(entry)
        if name and _VISUAL_TOOL.search(name):
            return f"tool {name} draws"
        if _VISUAL_DESCRIPTION.search(_tool_description(entry)):
            return f"tool {name} draws (its description)"
    return None


def plain_text_reply_on(
    agent_definition: Any,
    *,
    system_prompt: str | None = None,
    additional_conf: Mapping[str, Any] | None = None,
    tool_names: Iterable[Any] = (),
    member: bool = False,
) -> bool:
    """Whether this agent answers in plain text: the flag is on and it does
    not rely on a visual key. ``member`` (C-134(a)): the agent is a member of
    a several-agent workflow and ``member_brief_only`` is on (the caller
    decides both), which stands for the flag. Never raises: on an error it
    keeps today's format block."""
    try:
        if not member and not harness_flag(FLAG, agent_definition):
            return False
        reason = keeps_envelope(
            _prompt_of(agent_definition) if system_prompt is None else system_prompt,
            _conf_of(agent_definition) if additional_conf is None else additional_conf,
            tool_names,
        )
        if reason:
            logger.info("plain_text_reply: the agent keeps the response format (%s)", reason)
            return False
        return True
    except Exception:
        logger.exception("plain_text_reply: could not decide; the agent keeps the response format")
        return False
