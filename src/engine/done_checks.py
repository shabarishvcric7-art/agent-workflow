"""Done checks (C-16) with the platform's number check (C-165) and grounding
check (C-175).

A builder says what "done" means for an agent; the platform checks it in code
before the run may end. Today the only gate is the todo list
(run_to_completion): done is whatever the model says.

``DoneCheckMiddleware`` runs after the model, on a reply that is a final
answer (text, no call of its own). Every check gets the answer and what the
run read. A failed check goes back to the model as a tool result: the note
answers a call the platform adds to the draft (``platform_notes``, as C-17),
so the draft and its reasoning stay in the thread and the model sees exactly
which check failed. Each check has its own repair cap:

* builder checks (``additional_conf.done_checks.checks``): 3 repairs by
  default (``limit``). Still failing after that, the run ends ``incomplete``
  and the answer's record lists what passed and what did not.
* the number check (C-165): in shadow (below), no repair. A figure not found
  in what the run read is listed as unverified.
* the grounding check (C-175): in shadow (below), no repair. An answer not
  based on a tool result is marked so. Only for an agent that has data tools; the
  builder can switch it off for an agent whose job is conversation
  (``done_checks.grounded = false``).

The number and grounding checks run in shadow (:data:`SHADOW_CHECKS`,
ITMLEDSI-9261 R7): they run and their verdict is recorded (``shadow`` in the
record lists them), but they never repair and add no notice. On Dev-Int the
number check sent a workflow member a false "not verified" repair: it reads
the member's brief, not the user's message.

Checks under the platform's derivation record (``additional_conf.derived``
present) never run, anywhere (ITMLEDSI-9261 follow-up T1, :func:`run_config`);
hand-declared checks run everywhere.

The outcome is recorded on the final answer (``additional_kwargs``
:data:`DONE_CHECK_KEY`); :func:`done_check_notices` turns it into the
``done`` frame's notices and ``supervisor_planning.agent_result_status``
reads an ``incomplete`` member result as partial.

The set the number check reads holds only text the harness recorded itself:
the system prompt (recorded by ``wrap_model_call``), the user's messages and
the context the platform added to them, and tool results. Never the model's
own text or its tool-call arguments.

Check types a builder can declare today: ``evidence`` (a named tool returned
a result in this run) and ``output_shape`` (the answer is JSON that matches a
schema). The verifier and the custom check need the delegate (C-20) and a
governed tool call; until then a declared one is reported as not run.

Byte-identical copies: agentbuilder-be ``src/engine/done_checks.py`` and the
standalone template's ``src/engine/done_checks.py``.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Annotated, Any, Callable, NotRequired

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import AgentState, PrivateStateAttr, hook_config
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from src.engine import platform_notes

try:  # langchain >= 1.1: a wrap_model_call may also update state
    from langchain.agents.middleware.types import ExtendedModelResponse, ModelResponse
    from langgraph.types import Command
except ImportError:  # pragma: no cover - older langchain: no prompt record
    ExtendedModelResponse = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

#: additional_kwargs key on the final answer: the outcome of its checks.
DONE_CHECK_KEY = "aos_done_check"
#: The note's mark (platform_notes.note_mark) and the key listing the checks
#: it reported (on the note), so repairs are counted per check from state.
NOTE_MARK = "done_check"
FAILED_KEY = "aos_done_check_failed"
#: Private state: the figures in the system prompt the model was last sent.
PROMPT_NUMBERS_KEY = "done_check_prompt_numbers"

STATUS_COMPLETE = "complete"
STATUS_INCOMPLETE = "incomplete"
#: C-21: additional_kwargs key on the answer that is the agent's question to
#: the user (agent_ask.ASKED_KEY, the same literal). A question is not a final
#: answer: the run ended on purpose, so this gate never stamps it incomplete.
#: An unattended run's question (agent_ask mode ``unattended``) arrives
#: already stamped by agent_ask: ``incomplete``, "needs user input"; the gate
#: leaves that record as it is and never repairs it.
ASKED_KEY = "aos_asked_user"
#: The failed check agent_ask records on an unattended run's question
#: ("needs user input"): the notice says the agent needs user input.
ASK_USER_CHECK = "ask_user"

#: Builder checks: repairs before the run ends incomplete (plan G-5).
DEFAULT_LIMIT = 3
#: With this many model calls left in the run or fewer, a failed check is
#: recorded, not repaired (a repair would end the run on the limit's cut).
REPAIR_MIN_LEFT = 2
#: final_step.FINAL_STEP_KEY (the same literal): on the answer the forced
#: final step (C-166) ended the run with; the gate did not run on it.
FINAL_STEP_KEY = "aos_final_step"
#: Tools that are the platform's, not data: an agent with only these has no
#: data tools (C-175), and their results are not evidence.
#: Tools that deliver instructions, not data: their text counts for the
#: number check (like the system prompt), never as evidence or grounding.
INSTRUCTION_TOOLS = frozenset({"load_skill", "load_task"})
#: Platform tools that write or hand out a link: never data, never read.
#: remember (agent_memory.remember), create/update_artifact
#: (artifacts.tools), get_uploaded_file_link (utility.agent_tools).
WRITE_TOOLS = frozenset(
    {"remember", "create_artifact", "update_artifact", "get_uploaded_file_link"}
)
PLATFORM_TOOLS = frozenset(
    {
        "write_todos",
        "ask_user",
        "ask_human",
        platform_notes.NOTE_TOOL_NAME,
        *INSTRUCTION_TOOLS,
        *WRITE_TOOLS,
    }
)
#: Platform tools that read the conversation's own context (memory, the
#: user's uploads, a stored earlier result). Every agent may have them, so
#: they never make it an agent with data tools (C-175); what they return is
#: still something the run read (figures, evidence), like recalled memory
#: or an upload the platform puts on the user's message.
CONTEXT_TOOLS = frozenset(
    {
        "recall_memory",
        "list_uploaded_files",
        "read_uploaded_file",
        "search_uploaded_files",
        "get_uploaded_file_content",
        "read_tool_output",
    }
)
#: Tools that read no data an answer is about (a clock, a date): they never
#: make an agent one that answers from data tools (9261 follow-up T4); a
#: result of one is still something the run read.
UTILITY_TOOLS = frozenset(
    {"get_current_timestamp", "get_current_time", "get_current_date", "get_current_datetime"}
)
#: Tools that do not make an agent one that answers from data tools.
NON_DATA_TOOLS = PLATFORM_TOOLS | CONTEXT_TOOLS | UTILITY_TOOLS
#: C-20: a delegate result is the helper's report. It counts as read data
#: only when the helper ran a data tool; its tools count as run by this run.
DELEGATE_TOOL = "delegate_to_helper"
_HELPER_REPORT_KEY = "aos_helper_report"
#: C-161: run_tasks carries one report per task step, read the same way.
RUN_TASKS_TOOL = "run_tasks"
_HELPER_REPORTS_KEY = "aos_helper_reports"
HELPER_RESULT_TOOLS = frozenset({DELEGATE_TOOL, RUN_TASKS_TOOL})

_INTERNAL_KEY = platform_notes.INTERNAL_MESSAGE_KEY
_UNTRUSTED_KEY = "aos_untrusted_context"
_TURN_CONTEXT_KEY = "aos_turn_context"
#: C-32: the session-context message (untrusted_context.SESSION_CONTEXT_KEY).
SESSION_CONTEXT_KEY = "aos_session_context"


class DoneCheckState(AgentState):
    done_check_prompt_numbers: NotRequired[Annotated[list[str], PrivateStateAttr]]


# ------------------------------------------------------------------ numbers
# A figure: digits with optional thousands commas and decimals, an optional
# percent sign. Not inside a word or an id (INC0012345), not after a dot.
_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?%?(?![\w])")
# A numbered list marker at the start of a line ("1. ", "12) ").
_LIST_MARKER = re.compile(r"^[ \t]*(\d+)[.)][ \t]", re.MULTILINE)


def _normalise(whole: str, fraction: str | None) -> str:
    whole = whole.replace(",", "").lstrip("0") or "0"
    fraction = (fraction or "").rstrip("0")
    return whole + (fraction if fraction not in ("", ".") else "")


def figures(text: str, *, skip_small: bool = False) -> list[str]:
    """The figures in ``text``, normalised (``1,234.50`` -> ``1234.5``), in
    order without repeats. ``skip_small`` leaves out one-digit integers and
    numbered-list markers (an answer's own counting, not a sourced figure)."""
    text = text or ""
    markers = {m.start(1) for m in _LIST_MARKER.finditer(text)} if skip_small else set()
    seen: dict[str, None] = {}
    for match in _NUMBER.finditer(text):
        whole, fraction = match.group(1), match.group(2)
        if match.start() in markers:
            continue
        if skip_small and not fraction and len(whole) == 1:
            continue
        seen.setdefault(_normalise(whole, fraction), None)
    return list(seen)


# --------------------------------------------------------------- messages
def text_of(content: Any) -> str:
    """A message content's text (str, or its text blocks)."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") in ("text", None):
            parts.append(str(block.get("text") or ""))
    return "\n".join(parts)


#: Human messages the platform puts into a run that are no user turn (as
#: context_guard.INTERNAL_MESSAGE_KEYS): its own notes, a member's untrusted
#: context (sub_agent_memory), the context guard's.
_NOT_A_TURN_KEYS = (_INTERNAL_KEY, _UNTRUSTED_KEY, "aos_context_guard")
#: A first message the platform built, not the user (supervisor_planning.
#: MEMBER_BRIEF_KEY): it starts a turn but carries no user material (T4).
_PLATFORM_BUILT_KEYS = ("aos_member_brief",)
#: The bare query a chat turn parks on its composed message
#: (turn_context.STORED_QUERY_KEY) when the stored turn is stripped.
_STORED_QUERY_KEY = "aos_stored_query"


def _is_user_turn(message: Any) -> bool:
    if not isinstance(message, HumanMessage):
        return False
    extra = message.additional_kwargs or {}
    return not any(extra.get(key) for key in _NOT_A_TURN_KEYS)


def turn_messages(messages: list[Any]) -> list[Any]:
    """The current turn: from the last user message on."""
    for index in range(len(messages) - 1, -1, -1):
        if _is_user_turn(messages[index]):
            return messages[index:]
    return list(messages)


def _helper_reports(message: Any) -> list[dict[str, Any]]:
    if not isinstance(message, ToolMessage) or message.name not in HELPER_RESULT_TOOLS:
        return []
    artifact = getattr(message, "artifact", None)
    if not isinstance(artifact, dict):
        return []
    one = artifact.get(_HELPER_REPORT_KEY)
    many = artifact.get(_HELPER_REPORTS_KEY)
    reports = [one] if isinstance(one, dict) else []
    reports += [r for r in many if isinstance(r, dict)] if isinstance(many, list) else []
    return reports


def helper_tools_run(message: Any) -> list[str]:
    """The data tools a helper result's helpers ran (C-20, C-161); [] otherwise."""
    seen: dict[str, None] = {}
    for report in _helper_reports(message):
        ran = report.get("tools_run")
        for name in ran if isinstance(ran, list) else []:
            if name and str(name) not in PLATFORM_TOOLS:
                seen.setdefault(str(name), None)
    return list(seen)


def _helper_figures_read(message: Any) -> list[str]:
    out: list[str] = []
    for report in _helper_reports(message):
        read = report.get("figures_read")
        out += [str(f) for f in read] if isinstance(read, list) else []
    return out


def _is_result(message: Any) -> bool:
    """A tool result that counts as something the run read."""
    return (
        isinstance(message, ToolMessage)
        and not platform_notes.is_note_result(message)
        and getattr(message, "status", "success") != "error"
        and (message.name or "") not in PLATFORM_TOOLS
        and (message.name not in HELPER_RESULT_TOOLS or bool(helper_tools_run(message)))
    )


#: A tool's own error text returned with an ok status. Explicit phrases fail
#: at any length ("Error executing ...", "An error occurred ...", "Failed to
#: ..."): a long query or stack in the message does not make it data.
_FAILURE_EXPLICIT = re.compile(
    r"(?:an\s+error\s+(?:has\s+)?occurred"
    r"|(?:error|exception)\s+(?:executing|calling|running|fetching|processing|connecting"
    r"|occurred|while|during)\b"
    r"|failed\s+(?:to|because|due)\b)",
    re.IGNORECASE,
)
#: Ambiguous forms ("Error: ...", "Failed: ...", "Error in ...") fail only in a
#: short text, and "Failed:" never as a count ("Failed: 0, Passed: 12"; an
#: "Error: 404" is still an error): a result that
#: only starts with such a word is data ("ERROR 2026-12-16 ..." in a log,
#: "Failed logins: 42").
_FAILURE_AMBIGUOUS = re.compile(
    r"(?:(?:error|exception|fatal)\s*:|failed\s*:(?!\s*\d+\s*(?:[,;]|$))"
    r"|(?:error|exception|fatal)\s+(?:when|in)\b"
    r"|failed\s+with\b)",
    re.IGNORECASE | re.MULTILINE,
)
_FAILURE_TEXT_MAX_CHARS = 500
#: A JSON body longer than this is not parsed (only its first key is read).
_ERROR_BODY_PARSE_MAX_CHARS = 200_000
_TRACEBACK = "traceback (most recent call last)"
_STATUS_ERROR_FIRST = re.compile(r'\{\s*"status"\s*:\s*"error"', re.IGNORECASE)


def _error_body(text: str) -> bool:
    """A JSON body that says it is an error: MCP ``isError``, or a top-level
    ``"status": "error"`` (an engine refusal, credential_context._error)."""
    if not text.startswith("{"):
        return False
    if '"iserror": true' in text[:200].lower() or _STATUS_ERROR_FIRST.match(text):
        return True
    if len(text) > _ERROR_BODY_PARSE_MAX_CHARS:
        return False
    try:
        body = json.loads(text)
    except Exception:  # noqa: BLE001 - not JSON: not an error body
        return False
    if not isinstance(body, dict):
        return False
    status = body.get("status")
    return (isinstance(status, str) and status.lower() == "error") or body.get("isError") is True


def reads_as_failure(text: Any, *, chars: Any = None) -> bool:
    """``text`` (a tool result's) reads as an error: an error body, a
    traceback, an explicit error phrase, or a short ambiguous one. ``chars``:
    the whole result's length when ``text`` is only its preview (an engine
    artifact), so "short" is judged on the result, not on the preview."""
    text = str(text or "").strip()
    if _error_body(text) or text[:200].lower().startswith(_TRACEBACK):
        return True
    if _FAILURE_EXPLICIT.match(text):
        return True
    length = chars if isinstance(chars, int) and not isinstance(chars, bool) and chars > 0 else len(text)
    return length <= _FAILURE_TEXT_MAX_CHARS and bool(_FAILURE_AMBIGUOUS.match(text))


def _looks_failed(message: Any) -> bool:
    """A result that is an error in practice: an error status, or text that
    reads as an error with an ok status (:func:`reads_as_failure`). The circuit
    breaker's wider prefix test is not used: it also catches a good result
    that starts with "ERROR" or "Failed". A helper's report is its own
    writing, judged by its status only. False when the test cannot run."""
    if message.name in HELPER_RESULT_TOOLS:
        return False
    try:
        if getattr(message, "status", None) == "error":
            return True
        return reads_as_failure(text_of(getattr(message, "content", None)))
    except Exception:  # noqa: BLE001 - today's reading
        logger.warning("[DONE_CHECK] could not test a result for failure text", exc_info=True)
        return False


def is_evidence(message: Any) -> bool:
    """A tool result an evidence or grounding check accepts: a result the
    run read (:func:`_is_result`) that is not an error in practice. Its text
    still counts for the number check (:func:`read_texts`)."""
    return _is_result(message) and not _looks_failed(message)


def read_names(messages: list[Any]) -> set[str]:
    """The tools among ``messages`` whose result read something: it did not
    fail, and it is no platform tool's or platform note."""
    return {
        str(message.name or "")
        for message in messages
        if isinstance(message, ToolMessage) and is_evidence(message)
    }


def read_texts(messages: list[Any]) -> list[str]:
    """What the run read (the number check's source): the user's messages and
    the context the platform added to them, and tool results. Never text the
    model wrote: its replies, its call arguments, or a platform note that
    repeats its todo items."""
    texts: list[str] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            extra = message.additional_kwargs or {}
            if extra.get(_INTERNAL_KEY) and not extra.get(_UNTRUSTED_KEY):
                continue
            texts.append(text_of(message.content))
            context = extra.get(_TURN_CONTEXT_KEY)
            if context:
                texts.append(context if isinstance(context, str) else json.dumps(context, default=str))
        elif isinstance(message, ToolMessage) and message.name in HELPER_RESULT_TOOLS:
            # C-20: only the figures the helper read; never its own writing.
            if _is_result(message):
                texts.append(" ".join(_helper_figures_read(message)))
        elif _is_result(message) or (
            isinstance(message, ToolMessage)
            and (message.name or "") in INSTRUCTION_TOOLS
            and getattr(message, "status", "success") != "error"
        ):
            texts.append(text_of(message.content))
    return texts


# ----------------------------------------------------------------- checks
@dataclass
class CheckContext:
    answer: AIMessage
    text: str
    messages: list[Any]
    turn: list[Any]
    prompt_numbers: list[str]
    tool_names: frozenset[str]


@dataclass
class Result:
    name: str
    passed: bool
    detail: str = ""
    builder: bool = False
    #: The note sent when it fails (an outcome, never an instruction).
    note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    #: The check could not run on this answer: neither passed nor failed,
    #: never repaired (the engine's record, review R15).
    skipped: bool = False


@dataclass
class Check:
    name: str
    max_repairs: int
    run: Callable[[CheckContext], Result]
    builder: bool = False
    #: A builder check's declared type (``evidence``, ``output_shape``, ...).
    kind: str = ""


#: :class:`Check` kind of task_steps' task-results check: a builder check
#: for the gate (it repairs, and fails the answer as incomplete), but not
#: one the builder declared (:meth:`DoneCheckMiddleware.stamp_unchecked`).
TASK_RESULTS_KIND = "task_results"


#: The response object's text key (plain_text_reply.RESPONSE_KEYS): an
#: answer that is that object is read by its text only, never its chart,
#: diagram or graph JSON (an ECharts option is full of layout numbers).
ENVELOPE_TEXT_KEY = "text_response"
_ENVELOPE_KEYS = frozenset(
    {
        "text_response",
        "chart_response",
        "diagram_response",
        "image_response",
        "graph_response",
        "jsx_artifact_response",
    }
)
# An ISO date with an optional time (2026-12-16, 2026-12-16T10:30:00Z) or a
# time of day (10:30, 10:30:15.5): a date is not a sourced figure.
_ISO_DATE_TIME = re.compile(
    r"(?<![\w.])\d{4}-\d{2}-\d{2}"
    r"(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?(?![\w])"
    r"|(?<![\w.:])\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?![\w:])"
)


def answer_text(text: str) -> str:
    """The human-readable text of an answer: an answer that is the response
    object (its JSON, fenced or not, with a response key) gives its
    ``text_response`` text (``{"format", "data"}`` or a string; '' when it
    has none); any other answer is read whole."""
    try:
        body = _answer_json(text)
    except Exception:  # noqa: BLE001 - not JSON: the text is the answer
        return text
    if not isinstance(body, dict) or not _ENVELOPE_KEYS.intersection(body):
        return text
    part = body.get(ENVELOPE_TEXT_KEY)
    if isinstance(part, dict):
        part = part.get("data")
    return part if isinstance(part, str) else ""


def answer_figures(text: str) -> list[str]:
    """The figures the number check asks a source for: those of the
    answer's text (:func:`answer_text`), ISO dates and times left out."""
    return figures(_ISO_DATE_TIME.sub(" ", answer_text(text)), skip_small=True)


#: Where a derived total's addends must be: its own sentence or line.
_SENTENCE_OR_LINE = re.compile(r"(?<=[.!?])\s+|\n")


def derived_totals(text: str) -> set[str]:
    """Integers of the answer's text that equal the sum of the other whole
    numbers (two or more, one-digit ones included) in the same sentence or
    line: "12 codes: 4 critical, 6 warning, 2 info" gives 12 (9261 follow-up
    T5). Only a sum of figures the answer itself shows is accepted; a figure
    that happens to equal the sum of the others in its sentence passes too
    (in "4 critical, 6 warning, 2 info" so does 6, as 4 + 2). A percentage,
    a decimal, a list marker and a zero are no addend and no total, and a
    figure that occurs twice in its sentence is no total (its copy would be
    its own addend: "4,812 with 0 adjustments, so 4,812"). Nothing wider (a
    count of items read is not). Known limit: no addend has to be sourced, so
    a total of figures that are themselves unsourced is accepted as a total
    ("15 open incidents: 7 P1, 8 P2" passes 15; 7 and 8 are still checked)."""
    totals: set[str] = set()
    body = _ISO_DATE_TIME.sub(" ", answer_text(text or ""))
    for part in _SENTENCE_OR_LINE.split(body):
        markers = {m.start(1) for m in _LIST_MARKER.finditer(part)}
        values: list[int] = []
        for match in _NUMBER.finditer(part):
            whole, fraction = match.group(1), match.group(2)
            if fraction or match.group(0).endswith("%") or match.start() in markers:
                continue
            value = int(whole.replace(",", ""))
            if value:
                values.append(value)
        if len(values) < 3:  # a total and at least two addends
            continue
        whole_sum = sum(values)
        counts = Counter(values)
        for value, count in counts.items():
            if count == 1 and whole_sum == 2 * value:
                totals.add(_normalise(str(value), None))
    return totals


def number_check(ctx: CheckContext) -> Result:
    """C-165: every figure in the answer occurs in what the run read."""
    sources: set[str] = set(ctx.prompt_numbers)
    for text in read_texts(ctx.messages):
        sources.update(figures(text))
    missing = [n for n in answer_figures(ctx.text) if n not in sources]
    if missing:
        # T5: a total the answer adds up from figures in its own sentence or
        # line is no unsourced figure.
        totals = derived_totals(ctx.text)
        missing = [n for n in missing if n not in totals]
    if not missing:
        return Result("numbers", True)
    listed = ", ".join(missing[:20])
    return Result(
        "numbers",
        False,
        detail=f"not found in anything the run read: {listed}",
        note=(
            "Number check: these figures in the answer do not appear in anything "
            f"the run read (tool results, the request, the instructions): {listed}. "
            "A figure taken from a tool result or the request passes. A figure "
            "worked out from others, or one that cannot be sourced, is reported "
            "to the user as unverified."
        ),
        extra={"unverified": missing},
    )


def has_data_tools(tool_names: frozenset[str]) -> bool:
    return any(name not in NON_DATA_TOOLS for name in tool_names)


#: state_trimmer.TOOLS_USED_KEY: on a stored answer, the tools its turn
#: called (the stored thread keeps no tool results of earlier turns).
TOOLS_USED_KEY = "aos_tools_used"
#: state_trimmer.TOOLS_READ_KEY: on a stored answer, the tools whose result
#: was evidence (:func:`is_evidence`; a helper's: the tools it ran).
TOOLS_READ_KEY = "aos_tools_read"


#: How many earlier turns a follow-up answer may be grounded by: a chain
#: such as search, "make it shorter", "now as a table" stays grounded, an
#: unrelated answer further on does not (review R8 / H7). A starting value:
#: to be scored on the regression set before it is tuned.
GROUNDING_LOOKBACK_TURNS = 3


def _recent_turns(messages: list[Any], turns: int) -> list[Any]:
    """The last ``turns`` turns of ``messages`` (each from a user message
    on); all of them when there are fewer."""
    starts = [i for i, m in enumerate(messages) if _is_user_turn(m)]
    if len(starts) < turns:
        return list(messages)
    return list(messages[starts[-turns]:])


def _earlier_reads(ctx: CheckContext) -> bool:
    """One of the last :data:`GROUNDING_LOOKBACK_TURNS` turns before this one
    read data: a tool result in it that is evidence, or its stored answer
    names a data tool whose result was (:data:`TOOLS_READ_KEY`; an answer
    stored before that key: the tools its turn called, as before). Only what
    those turns read counts, never that their answers were grounded:
    grounding does not pass along a chain of answers."""
    earlier = ctx.messages[: max(0, len(ctx.messages) - len(ctx.turn))]
    for message in _recent_turns(earlier, GROUNDING_LOOKBACK_TURNS):
        if is_evidence(message):
            return True
        if isinstance(message, AIMessage):
            extra = message.additional_kwargs or {}
            read = extra.get(TOOLS_READ_KEY)
            used = read if isinstance(read, list) else extra.get(TOOLS_USED_KEY)
            if isinstance(used, list) and any(
                isinstance(n, str) and n not in PLATFORM_TOOLS for n in used
            ):
                return True
    return False


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
#: Words a sentence before the question may have ("Hello!", "Got it.").
_ASIDE_WORDS = 2


def _only_asks(text: str) -> bool:
    """An answer that claims nothing: one line, no figures, ending on a
    question to the user, with at most a short aside before it ("Hello! How
    can I help?", "Which quarter do you mean?"). "Q3 beat every quarter.
    Want the breakdown?" states something: not this."""
    body = (text or "").strip()
    if not body.endswith("?") or "\n" in body or answer_figures(body):
        return False
    *before, _question = _SENTENCE_END.split(body)
    return all(len(s.split()) <= _ASIDE_WORDS for s in before)


#: A user message that itself carries the material an answer is about
#: (pasted notes, a log, a document; 9261 follow-up T4): three or more
#: non-empty lines and 200 or more characters, or 800 or more characters in
#: any form. A short question does not.
_MATERIAL_MIN_LINES = 3
_MATERIAL_MIN_CHARS = 200
_MATERIAL_ANY_CHARS = 800


def _typed_text(message: Any) -> str:
    """What the user typed in a (possibly composed) chat turn: the parked
    bare query when there is one, else the user's own words of the composed
    text (guardian.original_user_request: fenced memory, feedback, files and
    the agents' configuration left out). Never the platform's context (review
    H1): a short question padded with recalled memory carries no material."""
    stored = (message.additional_kwargs or {}).get(_STORED_QUERY_KEY)
    if isinstance(stored, str):
        return stored.strip()
    try:
        from src.engine.guardian import original_user_request
    except Exception:  # noqa: BLE001 - no material: grounding stays on
        logger.warning("[DONE_CHECK] could not read the user's own text", exc_info=True)
        return ""
    return original_user_request(text_of(message.content))


def request_carries_material(turn: list[Any]) -> bool:
    """The turn's user message (its first message) carries material the
    answer can be built from (:data:`_MATERIAL_MIN_LINES` and friends). Only
    a message the user typed: a supervisor's brief to a member is not one."""
    first = turn[0] if turn else None
    if not _is_user_turn(first):
        return False
    if any((first.additional_kwargs or {}).get(key) for key in _PLATFORM_BUILT_KEYS):
        return False
    text = _typed_text(first)
    lines = [line for line in text.splitlines() if line.strip()]
    return len(text) >= _MATERIAL_ANY_CHARS or (
        len(lines) >= _MATERIAL_MIN_LINES and len(text) >= _MATERIAL_MIN_CHARS
    )


def grounding_check(ctx: CheckContext) -> Result:
    """C-175: an agent with data tools answers from something the run read.
    A follow-up turn may answer from what an earlier turn read, an answer
    built from material the user's own message carries is grounded by it
    (9261 follow-up T4), and an answer that only asks the user something
    claims nothing."""
    if not has_data_tools(ctx.tool_names):
        return Result("grounded", True, detail="no data tools")
    for message in ctx.turn:
        if is_evidence(message):
            return Result("grounded", True)
        extra = getattr(message, "additional_kwargs", None) or {}
        if extra.get(_UNTRUSTED_KEY) or extra.get(_TURN_CONTEXT_KEY):
            return Result("grounded", True)  # a reused memory entry, an upload
    if _earlier_reads(ctx):
        return Result("grounded", True, detail="an earlier turn read data")
    if request_carries_material(ctx.turn):
        return Result("grounded", True, detail="the request carries the material")
    if _only_asks(answer_text(ctx.text)):
        return Result("grounded", True, detail="the answer only asks the user")
    return Result(
        "grounded",
        False,
        detail="not based on a tool result",
        note=(
            "Grounding check: this agent answers from its tools, and no tool "
            "result was read in this run. An answer that is not based on a tool "
            "result is marked so to the user."
        ),
    )


def _evidence(spec: dict[str, Any], name: str) -> Callable[[CheckContext], Result]:
    tools = [str(t) for t in spec.get("tools") or [] if t]

    def run(ctx: CheckContext) -> Result:
        for message in ctx.turn:
            if is_evidence(message) and (
                not tools
                or message.name in tools
                or any(t in tools for t in helper_tools_run(message))
            ):
                return Result(name, True, builder=True)
        wanted = ", ".join(tools) or "any tool"
        return Result(
            name,
            False,
            builder=True,
            detail=f"no result from {wanted} in this run",
            note=f"Done check '{name}' failed: no result from {wanted} in this run.",
        )

    return run


def _answer_json(text: str) -> Any:
    body = text.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", body, re.DOTALL)
    return json.loads(fenced.group(1) if fenced else body)


_NO_JSONSCHEMA_WARNED = False


def _warn_no_jsonschema() -> None:
    """Log once per process that output_shape checks cannot run."""
    global _NO_JSONSCHEMA_WARNED
    if not _NO_JSONSCHEMA_WARNED:
        _NO_JSONSCHEMA_WARNED = True
        logger.error("[DONE_CHECK] output_shape check cannot run: jsonschema is not installed")


def _output_shape(spec: dict[str, Any], name: str) -> Callable[[CheckContext], Result]:
    schema = spec.get("schema") if isinstance(spec.get("schema"), dict) else {}

    def run(ctx: CheckContext) -> Result:
        try:
            import jsonschema
        except ImportError:
            # Review fix 18h / R15: a missing package is the platform's fault,
            # not the answer's: log it once, record the check as skipped
            # (never passed, never failed), and let the answer through.
            _warn_no_jsonschema()
            return Result(name, False, builder=True, skipped=True,
                          detail="not run: jsonschema is not installed")
        try:
            jsonschema.validate(_answer_json(ctx.text), schema)
            return Result(name, True, builder=True)
        except Exception as exc:  # noqa: BLE001 - any failure is the check failing
            reason = getattr(exc, "message", None) or str(exc).splitlines()[0]
            return Result(
                name,
                False,
                builder=True,
                detail=f"the answer does not match the required shape: {reason}",
                note=(
                    f"Done check '{name}' failed: the answer does not match the "
                    f"required shape: {reason}"
                ),
            )

    return run


def _not_run(spec: dict[str, Any], name: str) -> Callable[[CheckContext], Result]:
    kind = spec.get("type")

    def run(ctx: CheckContext) -> Result:
        return Result(name, False, builder=True, detail=f"a {kind} check cannot run yet")

    return run


_BUILDER_TYPES = {"evidence": _evidence, "output_shape": _output_shape}


def builder_checks(config: Any, *, prefix: str = "") -> list[Check]:
    """The checks a builder declared (``additional_conf.done_checks``).
    ``prefix`` goes before each check's name (a task's checks, C-159)."""
    if not isinstance(config, dict):
        return []
    limit = repair_limit(config.get("limit", DEFAULT_LIMIT))
    checks: list[Check] = []
    for index, spec in enumerate(config.get("checks") or []):
        if not isinstance(spec, dict):
            continue
        name = prefix + str(spec.get("name") or f"{spec.get('type', 'check')}-{index + 1}")
        kind = str(spec.get("type") or "")
        factory = _BUILDER_TYPES.get(spec.get("type"))
        if factory is None:
            # Not runnable here: never a repair loop, always reported.
            checks.append(Check(name, 0, _not_run(spec, name), builder=True, kind=kind))
            continue
        checks.append(Check(name, limit, factory(spec, name), builder=True, kind=kind))
    return checks


#: The repairs a builder may give a check: 1 to 3.
MIN_LIMIT, MAX_LIMIT = 0, 3


def repair_limit(value: Any) -> int:
    """``done_checks.limit`` as a repair count: an int (never a bool, which
    is an int to Python) capped at 3, 0 meaning no repair as before; anything else, a negative included, is the default."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return DEFAULT_LIMIT
    return max(MIN_LIMIT, min(MAX_LIMIT, value))


#: Platform checks that run in shadow (ITMLEDSI-9261 R7): no repair (limit
#: 0), no notice; the record names them under ``shadow``.
SHADOW_CHECKS = ("numbers", "grounded")


def _platform_limit(name: str) -> int:
    return 0 if name in SHADOW_CHECKS else 1


def build_checks(
    *, gate: bool, numbers: bool, grounded: bool, config: Any = None
) -> list[Check]:
    """The checks for one agent: builder checks under C-16, the number check
    under C-165, the grounding check under C-175 unless the builder switched
    it off (``done_checks.grounded = false``). The last two in shadow
    (:data:`SHADOW_CHECKS`)."""
    checks = builder_checks(config) if gate else []
    if numbers:
        checks.append(Check("numbers", _platform_limit("numbers"), number_check))
    grounded_on = not (isinstance(config, dict) and config.get("grounded") is False)
    if grounded and grounded_on:
        checks.append(Check("grounded", _platform_limit("grounded"), grounding_check))
    return checks


def declared(config: Any) -> bool:
    """The builder declared checks (so a run that ends before they ran is
    incomplete, never complete)."""
    return bool(builder_checks(config))


#: additional_conf key of the server-owned derivation record
#: (taskDerivation.DERIVED_KEY, the same literal). Present: the agent's
#: ``done_checks.checks`` were derived by the platform, not declared by hand.
DERIVED_KEY = "derived"


def run_config(additional_conf: Any, *, member: bool) -> dict | None:
    """``additional_conf.done_checks`` for one run (None when absent).

    Checks stored under the derivation record (the :data:`DERIVED_KEY`
    record is present) are never run, in agent chat or a workflow
    (ITMLEDSI-9261 follow-up T1, decision 16: no derived checks;
    ``harness_flags.without_derived_checks``, the one rule every reader of
    stored checks uses); ``grounded`` and ``limit`` stay, so the number and
    grounding checks run as before. Hand-declared checks (no record) are
    unchanged. ``member`` (a workflow member) no longer changes anything:
    kept for the callers. An error keeps the stored value (logged)."""
    from src.engine.harness_flags import without_derived_checks  # src.config first (import order)

    del member
    conf = additional_conf if isinstance(additional_conf, dict) else {}
    value = conf.get("done_checks")
    value = value if isinstance(value, dict) else None
    if value is None:
        return None
    try:
        if "checks" in value and isinstance(conf.get(DERIVED_KEY), Mapping):  # as the helper reads it
            logger.info("[DONE_CHECK] the agent's derived done checks are not run")
            kept = without_derived_checks(conf).get("done_checks")
            return dict(kept) if isinstance(kept, Mapping) else None
    except Exception:  # noqa: BLE001 - today's checks
        logger.warning("[DONE_CHECK] could not leave out derived checks", exc_info=True)
    return value


# --------------------------------------------------------------- the gate
def _final_answer(messages: list[Any]) -> AIMessage | None:
    last = messages[-1] if messages else None
    if (
        isinstance(last, AIMessage)
        and not platform_notes.model_calls(last)
        and not getattr(last, "invalid_tool_calls", None)
        and text_of(last.content).strip()
        and DONE_CHECK_KEY not in (last.additional_kwargs or {})
    ):
        return last
    return None


def _is_repair_note(message: Any) -> bool:
    """A repair note: a C-17 note result, or the internal human message sent
    in its place (a reply that cannot carry a note)."""
    if platform_notes.note_mark(message) != NOTE_MARK:
        return False
    return platform_notes.is_note_result(message) or isinstance(message, HumanMessage)


def _repairs_used(turn: list[Any]) -> dict[str, int]:
    used: dict[str, int] = {}
    for message in turn:
        if _is_repair_note(message):
            for name in (message.additional_kwargs or {}).get(FAILED_KEY) or []:
                used[name] = used.get(name, 0) + 1
    return used


def _tool_names(tools: Any) -> frozenset[str]:
    names = set()
    for tool in tools or []:
        name = tool.get("name") if isinstance(tool, dict) else getattr(tool, "name", None)
        if isinstance(tool, dict) and isinstance(tool.get("function"), dict):
            name = tool["function"].get("name")
        if name:
            names.add(str(name))
    return frozenset(names)


def outcome(results: list[Result]) -> dict[str, Any]:
    """The record put on the final answer. A skipped check (it could not
    run) is listed under ``skipped``, neither passed nor failed."""
    ran = [r for r in results if not r.skipped]
    failed = [r for r in ran if not r.passed]
    record: dict[str, Any] = {
        "status": STATUS_INCOMPLETE if any(r.builder for r in failed) else STATUS_COMPLETE,
        "passed": [r.name for r in ran if r.passed],
        "failed": [{"check": r.name, "detail": r.detail} for r in failed],
    }
    skipped = [{"check": r.name, "detail": r.detail} for r in results if r.skipped]
    if skipped:
        record["skipped"] = skipped
    shadow = [r.name for r in ran if not r.builder and r.name in SHADOW_CHECKS]
    if shadow:
        record["shadow"] = shadow
    for r in failed:
        if r.name == "numbers":
            record["unverified_numbers"] = r.extra.get("unverified", [])
        if r.name == "grounded":
            record["not_grounded"] = True
    return record


class DoneCheckMiddleware(AgentMiddleware):
    """The done-check gate (see the module docstring)."""

    state_schema = DoneCheckState

    def __init__(
        self,
        checks: list[Check],
        *,
        tool_names: Any = None,
        task_checks: dict[str, list[Check]] | None = None,
        chosen_tasks: Callable[[list[Any]], list[str]] | None = None,
        run_limit: int | None = None,
        count_key: str = "run_model_call_count",
    ) -> None:
        """The gate never changes the answer's text (9261 follow-up T3: no
        code-added parts). ``run_limit``: the
        run's model-call limit (the call limit middleware's, whose
        ``after_model`` has counted the answer's call in ``count_key`` when
        the gate runs); with :data:`REPAIR_MIN_LEFT` or fewer calls left a
        failed check is recorded, never repaired. None: no such stop."""
        super().__init__()
        self._run_limit = run_limit if isinstance(run_limit, int) and run_limit > 0 else None
        self._count_key = count_key
        self._checks = list(checks)
        self._tool_names = frozenset(tool_names or ())
        # C-159: the checks of the tasks loaded this turn join the agent's own.
        self._task_checks = dict(task_checks or {})
        self._chosen_tasks = chosen_tasks

    def _active(self, messages: list[Any]) -> list[Check]:
        if not self._task_checks or self._chosen_tasks is None:
            return self._checks
        try:
            chosen = self._chosen_tasks(messages)
        except Exception:  # noqa: BLE001 - the agent's own checks still run
            logger.exception("[DONE_CHECK] could not read the chosen tasks")
            return self._checks
        return [*self._checks, *(c for name in chosen for c in self._task_checks.get(name, ()))]

    # -- record the figures in the system prompt the model is sent ---------
    def _with_prompt_record(self, request, response):
        if ExtendedModelResponse is None or not any(c.name == "numbers" for c in self._checks):
            return response
        system = getattr(request, "system_message", None)
        text = text_of(getattr(system, "content", "") or "")
        # C-32 (stable_system_prompt): the session ids left the system prompt
        # for a platform message; its figures are the prompt's as before.
        session = [
            text_of(m.content)
            for m in (getattr(request, "messages", None) or [])
            if (getattr(m, "additional_kwargs", None) or {}).get(SESSION_CONTEXT_KEY)
        ]
        if session:
            text = "\n".join([text, *session])
        numbers = figures(text)
        if numbers == list((request.state or {}).get(PROMPT_NUMBERS_KEY) or []):
            return response
        if isinstance(response, ExtendedModelResponse):
            return response  # another wrapper's command: leave it alone
        if isinstance(response, AIMessage):
            response = ModelResponse(result=[response])
        return ExtendedModelResponse(
            model_response=response, command=Command(update={PROMPT_NUMBERS_KEY: numbers})
        )

    def wrap_model_call(self, request, handler):
        response = platform_notes.mark_no_tools(request, handler(request))
        return self._with_prompt_record(request, response)

    async def awrap_model_call(self, request, handler):
        response = platform_notes.mark_no_tools(request, await handler(request))
        return self._with_prompt_record(request, response)

    # -- the gate ---------------------------------------------------------
    def _context(self, state, answer: AIMessage, runtime_tools: frozenset[str]) -> CheckContext:
        messages = list(state.get("messages") or [])
        return CheckContext(
            answer=answer,
            text=text_of(answer.content),
            messages=messages,
            turn=turn_messages(messages),
            prompt_numbers=list(state.get(PROMPT_NUMBERS_KEY) or []),
            tool_names=runtime_tools,
        )

    def gate(self, state) -> dict[str, Any] | None:
        messages = list(state.get("messages") or [])
        checks = self._active(messages)
        if not checks:
            return None
        answer = _final_answer(messages)
        if answer is None:
            return None
        ctx = self._context(state, answer, self._tool_names)
        results: list[Result] = []
        for check in checks:
            try:
                result = check.run(ctx)
            except Exception:  # noqa: BLE001 - a broken check never breaks a run
                logger.exception("[DONE_CHECK] %s raised; counted as not run", check.name)
                result = Result(check.name, False, builder=check.builder, detail="the check raised an error")
            results.append(result)
        used = _repairs_used(ctx.turn)
        # Each check's own limit (a builder check may share a platform
        # check's name; the platform one in shadow has limit 0).
        repair = [
            r
            for check, r in zip(checks, results)
            if not r.passed and not r.skipped and r.note and used.get(r.name, 0) < check.max_repairs
        ]
        near_limit = bool(repair) and self._near_limit(state)
        if repair and near_limit:
            # A repair now would leave no call for the repaired answer: the
            # limit would end the run on a cut instead of on this answer.
            logger.info(
                "[DONE_CHECK] %s failed with %d or fewer model calls left; recorded, not repaired",
                [r.name for r in repair],
                REPAIR_MIN_LEFT,
            )
        elif repair:
            logger.info("[DONE_CHECK] repair: %s", [r.name for r in repair])
            return self._repair(answer, repair)
        record = outcome(results)
        if near_limit:
            record["repair_skipped"] = "near the model-call limit"
        if record["failed"] or record.get("skipped"):
            # Check names only: a detail can quote the answer (review H1).
            logger.info(
                "[DONE_CHECK] %s: failed=%s skipped=%s shadow=%s",
                record["status"],
                [f["check"] for f in record["failed"]],
                [s["check"] for s in record.get("skipped") or []],
                list(record.get("shadow") or []),
            )
        kwargs = {**(answer.additional_kwargs or {}), DONE_CHECK_KEY: record}
        return {"messages": [answer.model_copy(update={"additional_kwargs": kwargs})]}

    def _repair(self, answer: AIMessage, repair: list[Result]) -> dict[str, Any]:
        """The repair: the note as a C-17 tool result on the draft, or, for a
        draft that cannot carry it (no id, made with no tools bound), as an
        internal human message after it (the old way)."""
        text = "\n\n".join(r.note for r in repair)
        failed = [r.name for r in repair]
        carried = platform_notes.note_messages(answer, text, NOTE_MARK)
        if carried is not None:
            note = carried[1]
            note.additional_kwargs = {**note.additional_kwargs, FAILED_KEY: failed}
            return {"jump_to": "model", "messages": carried}
        human = HumanMessage(
            content=text, additional_kwargs={_INTERNAL_KEY: NOTE_MARK, FAILED_KEY: failed}
        )
        return {"jump_to": "model", "messages": [human]}

    def _near_limit(self, state) -> bool:
        """:data:`REPAIR_MIN_LEFT` or fewer model calls left in the run."""
        if self._run_limit is None:
            return False
        try:
            count = int((state or {}).get(self._count_key) or 0)
        except (TypeError, ValueError):
            return False
        return self._run_limit - count <= REPAIR_MIN_LEFT

    @hook_config(can_jump_to=["model"])
    def after_model(self, state, runtime):
        return self.gate(state)

    @hook_config(can_jump_to=["model"])
    async def aafter_model(self, state, runtime):
        return self.gate(state)

    # -- exits that bypass the gate ----------------------------------------
    def stamp_unchecked(self, state) -> dict[str, Any] | None:
        """With builder checks declared (the task-results check of task steps
        is not one), a run that ended before the gate ran
        on its last reply (a call limit, a budget, a cut: their jump to the
        end passes here) is incomplete, never complete. A question to the
        user (C-21, :data:`ASKED_KEY`) is not an answer: this gate adds no
        record (an unattended run's question already carries agent_ask's
        ``incomplete`` record, "needs user input", which is kept)."""
        messages = list(state.get("messages") or [])
        active = self._active(messages)
        if not active:
            return None
        last = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        if last is None or not last.id or answer_outcome(last) is not None:
            return None
        if (last.additional_kwargs or {}).get(ASKED_KEY):
            return None
        # The task-results check (task steps) is the platform's, not a check
        # the builder declared: alone it does not make a budget or limit
        # ending "the run ended before its done checks ran" (T2a).
        if not any(c.builder and c.kind != TASK_RESULTS_KIND for c in active):
            return self._stamp_forced(last, active)
        record = {
            "status": STATUS_INCOMPLETE,
            "passed": [],
            "failed": [{"check": "done_checks", "detail": "the run ended before its done checks ran"}],
        }
        kwargs = {**(last.additional_kwargs or {}), DONE_CHECK_KEY: record}
        return {"messages": [last.model_copy(update={"additional_kwargs": kwargs})]}

    @staticmethod
    def _stamp_forced(last: AIMessage, active: list[Check]) -> dict[str, Any] | None:
        """Only the platform's checks: the answer the forced final step
        (C-166) ended the run with is marked unchecked (they did not run on
        it). Any other ending is left as today."""
        if not isinstance((last.additional_kwargs or {}).get(FINAL_STEP_KEY), dict):
            return None
        record = {
            "status": STATUS_COMPLETE,
            "passed": [],
            "failed": [],
            "unchecked": [c.name for c in active],
        }
        shadow = [c.name for c in active if not c.builder and c.name in SHADOW_CHECKS]
        if shadow:
            record["shadow"] = shadow
        kwargs = {**(last.additional_kwargs or {}), DONE_CHECK_KEY: record}
        return {"messages": [last.model_copy(update={"additional_kwargs": kwargs})]}

    def after_agent(self, state, runtime):
        return self.stamp_unchecked(state)

    async def aafter_agent(self, state, runtime):
        return self.stamp_unchecked(state)


# ---------------------------------------------------------------- reading
def answer_outcome(message: Any) -> dict[str, Any] | None:
    record = (getattr(message, "additional_kwargs", None) or {}).get(DONE_CHECK_KEY)
    return record if isinstance(record, dict) else None


def done_check_notices(messages: list[Any]) -> list[dict[str, Any]]:
    """The ``done`` frame's notices for a turn's final answer (none when no
    check ran)."""
    last = next((m for m in reversed(messages or []) if isinstance(m, AIMessage)), None)
    record = answer_outcome(last)
    if record is None:
        return []
    notices: list[dict[str, Any]] = []
    builder_failed = [f for f in record.get("failed") or [] if f.get("check") not in ("numbers", "grounded")]
    if record.get("status") == STATUS_INCOMPLETE:
        listed = "; ".join(f"{f.get('check')}: {f.get('detail')}" for f in builder_failed)
        failed = [f for f in record.get("failed") or [] if isinstance(f, dict)]
        asks = bool(failed) and all(f.get("check") == ASK_USER_CHECK for f in failed)
        notices.append({
            "code": "done_check_incomplete",
            "severity": "warning",
            # 18d: an unattended run's question (agent_ask's record).
            "text": "Incomplete: the agent needs user input to finish."
            if asks
            else f"Incomplete: these done checks did not pass: {listed}.",
            "passed": list(record.get("passed") or []),
            "failed": builder_failed,
        })
    shadow = set(record.get("shadow") or [])
    if record.get("unverified_numbers") and "numbers" not in shadow:
        listed = ", ".join(record["unverified_numbers"])
        notices.append({
            "code": "numbers_unverified",
            "severity": "warning",
            "text": f"These figures could not be traced to a tool result or the request: {listed}.",
            "numbers": list(record["unverified_numbers"]),
        })
    if record.get("not_grounded") and "grounded" not in shadow:
        notices.append({
            "code": "answer_not_grounded",
            "severity": "warning",
            "text": "This answer is not based on a tool result.",
        })
    # Checks in shadow add no notice, unchecked or not (R7).
    unchecked = [n for n in record.get("unchecked") or [] if n not in shadow]
    if unchecked:
        notices.append({
            "code": "answer_unverified",
            "severity": "warning",
            "text": (
                "Unverified: the run was stopped before this answer could be "
                "checked, so its figures and sources are not verified."
            ),
            "checks": unchecked,
        })
    return notices
