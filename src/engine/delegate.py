"""C-20: delegate -- a helper with its own context, a brief and a typed report
(harness flag ``delegate``, ITMLEDSI-9261).

The agent calls ``delegate_to_helper(brief)``. A helper graph starts with a fresh
context: the brief and the user's request, the agent's own tools and the
agent's own middleware (authorization, guardian, approval, credential
injection, result store, clamp, context guard, fallback: the same
instances, so the same rules and the same stored results). It ends by
calling ``helper_report``; code turns that into a typed report, checks its size
and marks any cut. The tool returns once, with the report.

* Depth 1: the helper has no ``delegate_to_helper`` tool.
* Several ``delegate_to_helper`` calls in one reply run in parallel (each tool call is
  its own task in the agent graph). At most ``MAX_PARALLEL`` per reply and
  ``MAX_PER_TURN`` per turn.
* The helper's model calls and input tokens are added to the agent's run
  call count and turn token budget at the agent's next model call
  (``DelegateMiddleware``, inside the model step: no extra graph step).
* The helper runs inside the agent's run (the run's config, checkpointer and
  callbacks), so an approval pause inside it pauses the run and usage is
  counted. Its runs carry ``HELPER_TAG``: chat relays never stream its text
  as the answer.

The platform (agentBuilder) and the standalone template (app.py) build it;
this file is byte-identical in both.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Annotated, Any, Literal, Sequence

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain.agents.middleware.types import PrivateStateAttr
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain.tools import ToolRuntime
from langchain_core.tools import StructuredTool
from langgraph.channels.untracked_value import UntrackedValue
from typing_extensions import NotRequired

try:
    from langchain.agents.middleware.types import ExtendedModelResponse
    from langgraph.types import Command
except ImportError:  # pragma: no cover - older langchain: no usage carry-over
    ExtendedModelResponse = None  # type: ignore[assignment]

try:
    from langgraph.errors import GraphBubbleUp
except ImportError:  # pragma: no cover
    GraphBubbleUp = ()  # type: ignore[assignment]

from src.engine import done_checks

logger = logging.getLogger(__name__)

FLAG = "delegate"
DELEGATE_TOOL_NAME = "delegate_to_helper"
REPORT_TOOL_NAME = "helper_report"
#: Tag on every run inside a helper: relays skip its tokens (not the answer).
HELPER_TAG = "aos_helper"
#: ToolMessage.artifact key set on a delegate result.
REPORT_KEY = "aos_helper_report"
#: ToolMessage.artifact key for several reports (C-161 run_tasks).
REPORTS_KEY = "aos_helper_reports"
#: Run-config metadata key: the tools a helper may use (C-161 task steps).
SCOPE_KEY = "aos_helper_tools"

#: A helper's own model-call limit.
HELPER_RUN_LIMIT = 15
#: Graph steps a helper may take per model call (its stack's hooks), plus slack.
_HELPER_STEPS_PER_CALL = 12
MAX_PARALLEL = 4
MAX_PER_TURN = 8
#: Model calls the agent keeps for itself after its helpers: to read their
#: reports and answer. A helper gets a share of what is left above this.
AGENT_RESERVE = 3
#: Run-config metadata key: this helper's own call limit.
LIMIT_KEY = "aos_helper_run_limit"
#: The helper's last allowed model call: only helper_report is offered.
LAST_CALL_NOTE = (
    "This is your last model call for this brief. Call helper_report now with "
    "what you have: what is done, what is not, and why."
)
#: additional_kwargs mark on the platform's limit message (not a model call).
_LIMIT_MARK = "aos_helper_limit"

#: Report sizes. Over these the platform cuts and says so in the report.
SUMMARY_CHARS = 4_000
ITEM_CHARS = 500
MAX_ITEMS = 20

STATUS_DONE = "done"
STATUS_BLOCKED = "blocked"
STATUS_NEED_CONTEXT = "need_context"
#: Set by the platform, never by the helper.
STATUS_INCOMPLETE = "incomplete"
STATUS_FAILED = "failed"
HELPER_STATUSES = (STATUS_DONE, STATUS_BLOCKED, STATUS_NEED_CONTEXT)

#: Middleware a helper does not take from the agent: its todo list, done
#: checks and turn bookkeeping are the agent's, and it gets its own call
#: limit. Matched by class name, so one list serves platform and template.
HELPER_DROPPED_MIDDLEWARE = frozenset(
    {
        "TodoListMiddleware",
        "DoneCheckMiddleware",
        "DelegateMiddleware",
        "ModelCallLimitMiddleware",
        # The limit with the forced final step (C-166 / C-19): a helper keeps
        # its own limit and ends with helper_report, never tools-off.
        "FinalStepCallLimitMiddleware",
        "RunToCompletionMiddleware",
        "TurnTokenBudgetMiddleware",
        "TurnContextMiddleware",
        "TurnCutStateMiddleware",
        "HelperCallLimitMiddleware",
        "HelperToolScopeMiddleware",
    }
)

DELEGATE_SECTION = """---
## DELEGATE
`delegate_to_helper` hands one self-contained piece of work to a helper. The helper starts with a fresh context: it sees only your brief and the user's request, uses your tools under the same rules, and returns one report (status, summary, findings, open questions). It cannot delegate further, and the user does not see its work.
- Delegate work that takes several tool calls and whose details you do not need in your own context, such as a search across many records or one independent part of a larger request.
- Write the brief so it stands alone: the goal, what is already known, and what the report must contain.
- Several delegate_to_helper calls in one reply run at the same time: use that for independent parts. Each call returns once, when its helper is done; there is nothing to poll.
- Do not delegate a single quick tool call: make it yourself.
- The report is the helper's own account. When its status is not done, say in your answer what is missing."""

HELPER_SECTION = """---
## YOU ARE A HELPER
You are working on one brief for the agent described above, in your own context. The agent sees only your report; the user sees neither your messages nor your tool calls.
- Do only what the brief asks, with the tools you have. Every rule above still applies.
- Finish by calling `helper_report` once. Status `done` when the brief is complete, `blocked` when something stops you, `need_context` when the brief lacks something only the agent or the user can supply. Put the answer in `summary`, facts worth keeping in `findings`, anything the agent must decide in `open_questions`, and the handles of stored tool results the agent may need in `handles`.
- You have no todo list, and any answer format above is the agent's: your report is your only output.
- Keep the summary short and factual. Do not address the user."""

_DELEGATE_DESCRIPTION = (
    "Hand one self-contained piece of work to a helper with its own context. "
    "`brief`: the goal, what is already known and what the report must contain. "
    "Returns the helper's report: status (done, blocked, need_context, or "
    "incomplete / failed when the platform ended it), summary, findings, open "
    "questions, handles and the tools it ran."
)
_REPORT_DESCRIPTION = (
    "Finish your brief: send your report to the agent. Call it once, last."
)


# ------------------------------------------------------------------ report
@dataclass
class HelperReport:
    status: str
    summary: str
    findings: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    handles: list[str] = field(default_factory=list)
    #: Tools the helper ran (results it got), in order without repeats.
    tools_run: list[str] = field(default_factory=list)
    model_calls: int = 0
    input_tokens: int = 0
    #: False: the helper never called ``helper_report``; the platform wrote this one.
    structured: bool = True
    #: Fields the platform cut to size.
    truncated: list[str] = field(default_factory=list)
    #: Figures in the summary and findings found in what the helper read (the
    #: user's words and its tool results, never the brief), and the rest. Only
    #: the first count as read data for the agent's number check.
    figures_read: list[str] = field(default_factory=list)
    unverified_figures: list[str] = field(default_factory=list)
    #: True: the helper's last reply carries the spend block's cut marker
    #: (turn_spend.allowance_cut): the turn's token budget ended its run.
    #: Kept out of :meth:`as_dict` when False, so every other report's
    #: artifact is unchanged.
    budget_cut: bool = False

    def as_dict(self) -> dict[str, Any]:
        record = asdict(self)
        if not self.budget_cut:
            record.pop("budget_cut")
        return record

    def as_text(self) -> str:
        lines = [f"Helper report. Status: {self.status}"]
        if not self.structured:
            lines.append(
                "(The turn's token budget ran out during this helper's run; "
                "this is its last message.)"
                if self.budget_cut
                else "(The helper sent no report; this is its last message.)"
            )
        lines.append(f"Summary:\n{self.summary or '(none)'}")
        for label, items in (
            ("Findings", self.findings),
            ("Open questions", self.open_questions),
            ("Handles", self.handles),
        ):
            if items:
                lines.append(label + ":\n" + "\n".join(f"- {item}" for item in items))
        lines.append("Tools run: " + (", ".join(self.tools_run) or "none"))
        if self.unverified_figures:
            lines.append(
                "Figures the platform did not find in anything the helper read: "
                + ", ".join(self.unverified_figures)
                + "."
            )
        if self.truncated:
            lines.append(
                "The platform cut these fields to size: " + ", ".join(self.truncated) + "."
            )
        return "\n".join(lines)


def _cut(text: str, limit: int) -> tuple[str, bool]:
    text = str(text or "")
    if len(text) <= limit:
        return text, False
    return (
        text[:limit] + f" [cut by the platform: {len(text) - limit} characters left out]",
        True,
    )


def _items(values: Any) -> tuple[list[str], bool]:
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, (list, tuple)):
        return [], False
    cut = len(values) > MAX_ITEMS
    out: list[str] = []
    for value in list(values)[:MAX_ITEMS]:
        text, was_cut = _cut(str(value), ITEM_CHARS)
        cut = cut or was_cut
        out.append(text)
    return out, cut


def _sized(report: HelperReport) -> HelperReport:
    report.summary, cut = _cut(report.summary, SUMMARY_CHARS)
    if cut:
        report.truncated.append("summary")
    for name in ("findings", "open_questions", "handles"):
        values, cut = _items(getattr(report, name))
        setattr(report, name, values)
        if cut:
            report.truncated.append(name)
    return report


def _usage(messages: Sequence[Any]) -> tuple[int, int]:
    """Model calls and input tokens; a reply without usage figures is
    estimated from what it was sent (as the turn budget does)."""
    calls = tokens = 0
    messages = list(messages)
    for index, message in enumerate(messages):
        if not isinstance(message, AIMessage) or (message.additional_kwargs or {}).get(_LIMIT_MARK):
            continue
        calls += 1
        usage = getattr(message, "usage_metadata", None) or {}
        value = usage.get("input_tokens") if isinstance(usage, dict) else None
        if isinstance(value, int) and value > 0:
            tokens += value
        else:
            try:
                from langchain_core.messages.utils import count_tokens_approximately

                tokens += count_tokens_approximately(messages[:index])
            except Exception:
                pass
    return calls, tokens


def _tools_run(messages: Sequence[Any]) -> list[str]:
    seen: dict[str, None] = {}
    for message in messages:
        if (
            isinstance(message, ToolMessage)
            and getattr(message, "status", "success") != "error"
            and message.name
            and message.name != REPORT_TOOL_NAME
        ):
            seen.setdefault(message.name, None)
    return list(seen)


def _report_args(messages: Sequence[Any]) -> dict[str, Any] | None:
    """The args of the helper's last answered ``helper_report`` call."""
    answered = {
        m.tool_call_id
        for m in messages
        if isinstance(m, ToolMessage) and getattr(m, "status", "success") != "error"
    }
    for message in reversed(messages):
        if not isinstance(message, AIMessage):
            continue
        for call in reversed(message.tool_calls or []):
            if call.get("name") == REPORT_TOOL_NAME and call.get("id") in answered:
                args = call.get("args")
                return args if isinstance(args, dict) else {}
    return None


def report_from_messages(messages: Sequence[Any]) -> HelperReport:
    """The typed report a helper's run ends with."""
    messages = list(messages or [])
    calls, tokens = _usage(messages)
    args = _report_args(messages)
    if args is not None:
        status = str(args.get("status") or "")
        report = HelperReport(
            status=status if status in HELPER_STATUSES else STATUS_DONE,
            summary=str(args.get("summary") or ""),
            findings=args.get("findings") or [],
            open_questions=args.get("open_questions") or [],
            handles=args.get("handles") or [],
        )
    else:
        last = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        text = done_checks.text_of(last.content) if last is not None else ""
        report = HelperReport(status=STATUS_INCOMPLETE, summary=text, structured=False)
        # Read from the marker only, never from the helper's text.
        from src.engine.turn_spend import allowance_cut

        report.budget_cut = last is not None and allowance_cut(last)
    report.tools_run = _tools_run(messages)
    report.model_calls = calls
    report.input_tokens = tokens
    report = _sized(report)
    _check_figures(report, messages)
    return report


def _check_figures(report: HelperReport, messages: Sequence[Any]) -> None:
    """Split the report's figures into read and unverified (C-165 for helpers)."""
    from src.engine.guardian import original_user_request

    first = messages[0] if messages and isinstance(messages[0], HumanMessage) else None
    sources = [original_user_request(done_checks.text_of(first.content))] if first else []
    sources += done_checks.read_texts([m for m in messages if m is not first])
    seen: set[str] = set()
    for text in sources:
        seen.update(done_checks.figures(text))
    text = "\n".join([report.summary, *report.findings])
    # Read as the number check reads an answer: ISO dates and times are not
    # figures to source.
    for figure in done_checks.answer_figures(text):
        (report.figures_read if figure in seen else report.unverified_figures).append(figure)


def make_report_tool() -> StructuredTool:
    """The helper's last call; ``return_direct`` ends its run."""

    def report(
        status: Literal["done", "blocked", "need_context"],
        summary: str,
        findings: list[str] | None = None,
        open_questions: list[str] | None = None,
        handles: list[str] | None = None,
    ) -> str:
        return "Report sent."

    return StructuredTool.from_function(
        func=report,
        name=REPORT_TOOL_NAME,
        description=_REPORT_DESCRIPTION,
        return_direct=True,
    )


# ------------------------------------------------------------------ helper
#: Run-config metadata key: what the agent's turn token budget had counted
#: when this helper started (``used``) and how many helpers share what is
#: left (``split``). Review fix 6: helpers spend the agent's turn budget.
TOKENS_KEY = "aos_helper_turn_tokens"
#: The agent's counted turn input tokens (context_budget.TURN_TOKENS_KEY,
#: spelled out: the standalone app has no context_budget).
TURN_TOKENS_STATE_KEY = "aos_turn_input_tokens"
#: The agent's turn budget middleware, matched by class name.
_TURN_BUDGET_CLASS = "TurnTokenBudgetMiddleware"
#: The helper's own counted input tokens and its forced-report mark.
_HELPER_TOKENS = "aos_helper_input_tokens"
_HELPER_BUDGET_FINAL = "aos_helper_budget_final"


class _LimitState(AgentState):
    run_model_call_count: NotRequired[Annotated[int, UntrackedValue, PrivateStateAttr]]
    aos_helper_input_tokens: NotRequired[Annotated[int, UntrackedValue, PrivateStateAttr]]
    aos_helper_budget_final: NotRequired[Annotated[bool, UntrackedValue, PrivateStateAttr]]


def _config_metadata() -> dict[str, Any]:
    try:
        from langgraph.config import get_config

        metadata = get_config().get("metadata")
    except Exception:
        metadata = None
    return metadata if isinstance(metadata, dict) else {}


def _config_limit(default: int) -> int:
    value = _config_metadata().get(LIMIT_KEY)
    return value if isinstance(value, int) and value > 0 else default


def _whole(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _input_tokens(messages: Sequence[Any]) -> int:
    """The last reply's input tokens as ``_usage`` counts them (what the
    agent's budget is charged for the helper): its usage figure, else an
    estimate from what it was sent."""
    last = messages[-1] if messages else None
    usage = getattr(last, "usage_metadata", None) or {}
    value = usage.get("input_tokens") if isinstance(usage, dict) else None
    if isinstance(value, int) and value > 0:
        return value
    try:
        from langchain_core.messages.utils import count_tokens_approximately

        return count_tokens_approximately(list(messages[:-1]))
    except Exception:
        return 0


class HelperCallLimitMiddleware(AgentMiddleware):
    """A helper's model-call limit, read per run from its config (helpers
    running in parallel share the instance, each with its own share).

    With the agent's turn token budget (``token_budget``), a helper also gets
    a share of what the agent's turn has left of it (read per run from
    ``TOKENS_KEY``): what is left divided by the helpers sharing it (parallel
    helpers, or task steps still to run). The share is checked before each
    call against the input tokens the helper's earlier calls counted: once
    they reach it, its next call offers only helper_report; with no share at
    all it makes no call. So a helper can pass its share by the call that
    crossed it plus that report call. Task steps run in order, so together
    they can pass what the turn had left by that much; helpers running at
    once can pass it by that much per helper running. The agent's own turn
    budget then makes its next call a final one without tools."""

    state_schema = _LimitState

    def __init__(self, default: int = HELPER_RUN_LIMIT, token_budget: int | None = None) -> None:
        super().__init__()
        self._default = default
        budget = _whole(token_budget)
        self._token_budget = budget if budget and budget > 0 else None

    def _allowance(self) -> int | None:
        """This run's share of the turn token budget (None: no token limit)."""
        if self._token_budget is None:
            return None
        try:
            value = _config_metadata().get(TOKENS_KEY)
            if not isinstance(value, dict):
                return None
            used, split = _whole(value.get("used")), _whole(value.get("split"))
            if used is None:
                return None
            return max(0, self._token_budget - max(0, used)) // max(1, split or 1)
        except Exception:  # noqa: BLE001 - fail open: the call limit still holds
            logger.warning("[DELEGATE] helper token share not read; call limit only")
            return None

    def _stop(self, text: str) -> dict[str, Any]:
        return {
            "jump_to": "end",
            "messages": [AIMessage(text, additional_kwargs={_LIMIT_MARK: True})],
        }

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime):
        limit = _config_limit(self._default)
        if int(state.get("run_model_call_count") or 0) >= limit:
            return self._stop(f"The helper reached its limit of {limit} model calls.")
        allowance = self._allowance()
        if allowance is not None and (allowance <= 0 or state.get(_HELPER_BUDGET_FINAL)):
            return self._stop(
                f"The helper reached its share of this turn's token budget ({allowance} input tokens)."
            )
        return None

    @hook_config(can_jump_to=["end"])
    async def abefore_model(self, state, runtime):
        return self.before_model(state, runtime)

    def after_model(self, state, runtime):
        update: dict[str, Any] = {
            "run_model_call_count": int(state.get("run_model_call_count") or 0) + 1
        }
        allowance = self._allowance()
        if allowance is not None:
            spent = int(state.get(_HELPER_TOKENS) or 0)
            if spent >= allowance:
                update[_HELPER_BUDGET_FINAL] = True  # that was the forced report call
            update[_HELPER_TOKENS] = spent + _input_tokens(list(state.get("messages") or []))
        return update

    async def aafter_model(self, state, runtime):
        return self.after_model(state, runtime)

    def _at_last_call(self, state: Any) -> bool:
        limit = _config_limit(self._default)
        if int((state or {}).get("run_model_call_count") or 0) >= limit - 1:
            return True
        allowance = self._allowance()
        return allowance is not None and int((state or {}).get(_HELPER_TOKENS) or 0) >= allowance

    def _last_call(self, request):
        """The helper's last allowed call offers only helper_report, so even a
        short share ends with a report, not the limit's line."""
        if not self._at_last_call(request.state):
            return request
        tools = [t for t in request.tools or [] if _name(t) == REPORT_TOOL_NAME]
        if not tools:
            return request
        system = getattr(request, "system_message", None)
        text = getattr(system, "content", "") if system is not None else ""
        note = LAST_CALL_NOTE
        from langchain_core.messages import SystemMessage

        if isinstance(text, str):
            message = SystemMessage(f"{text}\n\n{note}" if text else note)
        else:
            message = SystemMessage([*text, {"type": "text", "text": note}])
        return request.override(tools=tools, system_message=message)

    def wrap_model_call(self, request, handler):
        return handler(self._last_call(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._last_call(request))


def _name(tool: Any) -> str:
    return tool.get("name", "") if isinstance(tool, dict) else getattr(tool, "name", "")


def _config_scope() -> set[str] | None:
    try:
        from langgraph.config import get_config

        value = (get_config().get("metadata") or {}).get(SCOPE_KEY)
    except Exception:
        value = None
    return {str(v) for v in value} if isinstance(value, (list, tuple)) else None


def step_tools() -> set[str]:
    """The tools this helper run is scoped to (none outside a scoped run):
    tool retrieval passes them, as it passes a loaded task's tools."""
    return _config_scope() or set()


class HelperToolScopeMiddleware(AgentMiddleware):
    """A helper's tools, narrowed per run when its config names them (a task
    step gets only its task's tools). Outermost: a call outside the scope is
    refused before any other layer sees it."""

    def _narrowed(self, request):
        scope = _config_scope()
        if scope is None:
            return request
        return request.override(tools=[t for t in request.tools or [] if _name(t) in scope])

    def wrap_model_call(self, request, handler):
        return handler(self._narrowed(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._narrowed(request))

    def _refusal(self, request):
        scope = _config_scope()
        name = (request.tool_call or {}).get("name", "")
        if scope is None or name in scope:
            return None
        return ToolMessage(
            f"Not run: {name} is not one of this step's tools ({', '.join(sorted(scope))}).",
            tool_call_id=(request.tool_call or {}).get("id", ""),
            name=name,
            status="error",
        )

    def wrap_tool_call(self, request, handler):
        return self._refusal(request) or handler(request)

    async def awrap_tool_call(self, request, handler):
        return self._refusal(request) or await handler(request)


def helper_middleware(middleware: Sequence[Any], *, run_limit: int = HELPER_RUN_LIMIT) -> list:
    """The helper's stack: the agent's own instances, without its todo list,
    done checks, delegate and turn bookkeeping, with its own call limit and
    (outermost) its per-run tool scope. The agent's turn token budget is not
    the helper's own: the call limit gives each helper run a share of what
    the turn has left of it."""
    kept = [m for m in middleware if type(m).__name__ not in HELPER_DROPPED_MIDDLEWARE]
    budget = next(
        (getattr(m, "_budget", None) for m in middleware
         if type(m).__name__ == _TURN_BUDGET_CLASS),
        None,
    )
    return [
        HelperToolScopeMiddleware(),
        *kept,
        HelperCallLimitMiddleware(run_limit, token_budget=budget),
    ]


#: The heading the guardian reads the user's own words after
#: (guardian.original_user_request): the helper's guardian judges a call
#: against the user's request, never against the agent's brief.
USER_QUERY_MARK = "## User Query\n"
_FENCE_MARKS = re.compile(r"<<<|>>>")


def _neutral_brief(brief: str) -> str:
    """The brief, unable to pose as the user: no fence markers (an open fence
    would hide the user's request from the guardian) and no user heading."""
    text = _FENCE_MARKS.sub("", str(brief or ""))
    return re.sub(r"(?im)^\s*##\s*User Query\s*$", "## Brief", text).strip()


def user_words(messages: Sequence[Any]) -> str:
    """The user's own words in this turn of the agent's state."""
    from src.engine.guardian import original_user_request

    turn = done_checks.turn_messages(list(messages or []))
    first = turn[0] if turn else None
    if not isinstance(first, HumanMessage):
        return ""
    return original_user_request(done_checks.text_of(first.content))


def rebase_prompt(final: str, base: str, replacement: str | None,
                  reminders: Sequence[str] = ()) -> str:
    """``final`` with its composed ``base`` swapped for ``replacement`` (the
    same composition without the planning section). Late addenda go ahead of
    the closing reminder, so the base is matched without it. Unchanged when
    there is no replacement or ``final`` does not start with the base."""
    if not replacement or replacement == base:
        return final
    for reminder in (*reminders, ""):
        if reminder and not (base.endswith(reminder) and replacement.endswith(reminder)):
            continue
        head = base[: -len(reminder)].rstrip() if reminder else base
        new_head = replacement[: -len(reminder)].rstrip() if reminder else replacement
        if final.startswith(head):
            return new_head + final[len(head):]
    return final


def without_sections(text: str, sections: Sequence[str | None]) -> str:
    """``text`` without the given prompt sections (the tools a helper lacks)."""
    for section in sections:
        section = (section or "").strip()
        if section and section in text:
            text = text.replace(section, "")
    return re.sub(r"\n{3,}", "\n\n", text)


def helper_input(brief: str, user_request: str | None, context: str = "") -> dict[str, Any]:
    """The helper's first message. ``context``: platform-built text placed
    after the brief as it is, never neutralised (C-161: the earlier steps'
    reports inside the untrusted fence, which the brief itself cannot open)."""
    text = f"Brief from the agent:\n{_neutral_brief(brief)}\n\n"
    if context:
        text += f"{context}\n\n"
    text += (
        "The user's request, for context only (your task is the brief above):\n"
        f"{USER_QUERY_MARK}{_FENCE_MARKS.sub('', (user_request or '').strip())}"
    )
    return {"messages": [HumanMessage(content=text)]}


def helper_config(tool_call_id: str | None, run_limit: int = HELPER_RUN_LIMIT,
                  tools: Sequence[str] | None = None,
                  tokens: tuple[int, int] | None = None) -> dict[str, Any]:
    """Overlaid on the run's config (callbacks, checkpointer, thread).
    ``tokens``: (the agent's turn tokens counted so far, the helpers sharing
    what is left), for ``TOKENS_KEY``."""
    metadata: dict[str, Any] = {
        HELPER_TAG: True, "aos_delegate_call": tool_call_id or "", LIMIT_KEY: run_limit,
    }
    if tools is not None:
        metadata[SCOPE_KEY] = list(tools)
    if tokens is not None:
        metadata[TOKENS_KEY] = {"used": int(tokens[0]), "split": max(1, int(tokens[1]))}
    return {
        "tags": [HELPER_TAG],
        "metadata": metadata,
        "recursion_limit": run_limit * _HELPER_STEPS_PER_CALL + 20,
    }


def is_helper_event(event: dict[str, Any]) -> bool:
    """Whether a streamed event came from inside a helper."""
    tags = event.get("tags") if isinstance(event, dict) else None
    if isinstance(tags, (list, tuple)) and HELPER_TAG in tags:
        return True
    metadata = event.get("metadata") if isinstance(event, dict) else None
    return bool(isinstance(metadata, dict) and metadata.get(HELPER_TAG))


async def run_helper(
    graph: Any,
    brief: str,
    *,
    user_request: str | None = None,
    tool_call_id: str | None = None,
    run_limit: int = HELPER_RUN_LIMIT,
    tools: Sequence[str] | None = None,
    context: str = "",
    tokens: tuple[int, int] | None = None,
) -> HelperReport:
    """Run ``graph`` on ``brief`` and return its typed report. A pause inside
    the helper (an approval) propagates: the run pauses. ``tools``: the only
    tools it may use (None: all of the agent's). ``context``: see
    :func:`helper_input`; ``tokens``: see :func:`helper_config`."""
    try:
        state = await graph.ainvoke(
            helper_input(brief, user_request, context),
            helper_config(tool_call_id, run_limit, tools, tokens),
        )
    except GraphBubbleUp:
        raise
    except Exception as exc:  # the agent gets a report, not a crash
        logger.warning("[DELEGATE] helper failed: %s", type(exc).__name__)
        return HelperReport(
            status=STATUS_FAILED,
            summary=f"The helper stopped with an error: {type(exc).__name__}.",
            structured=False,
        )
    return report_from_messages((state or {}).get("messages") or [])


def run_helper_sync(graph: Any, brief: str, *, user_request=None, tool_call_id=None,
                    run_limit: int = HELPER_RUN_LIMIT,
                    tools: Sequence[str] | None = None, context: str = "",
                    tokens: tuple[int, int] | None = None) -> HelperReport:
    try:
        state = graph.invoke(
            helper_input(brief, user_request, context),
            helper_config(tool_call_id, run_limit, tools, tokens),
        )
    except GraphBubbleUp:
        raise
    except Exception as exc:
        logger.warning("[DELEGATE] helper failed: %s", type(exc).__name__)
        return HelperReport(
            status=STATUS_FAILED,
            summary=f"The helper stopped with an error: {type(exc).__name__}.",
            structured=False,
        )
    return report_from_messages((state or {}).get("messages") or [])


# ------------------------------------------------------------------ the tool
def _share(state: Any, tool_call_id: str | None, agent_run_limit: int | None,
           max_parallel: int) -> int:
    """This helper's call limit: its share of the agent's run left above the
    agent's reserve, split across the helpers of this reply; at most
    HELPER_RUN_LIMIT. 0: too little is left."""
    if not agent_run_limit:
        return HELPER_RUN_LIMIT
    used = int((state or {}).get("run_model_call_count") or 0)
    left = agent_run_limit - used - AGENT_RESERVE
    share = min(HELPER_RUN_LIMIT, left // _split(state, max_parallel))
    return share if share >= 2 else 0


def _split(state: Any, max_parallel: int) -> int:
    """The helpers of this reply that run (they share what is left)."""
    return max(1, min(len(_batch(state)), max_parallel))


def turn_tokens(state: Any, consumed: int = 0, split: int = 1) -> tuple[int, int]:
    """``helper_config``'s ``tokens``: the agent's turn input tokens counted
    so far (plus ``consumed``: helpers of this tool call not yet added to
    them) and the helpers sharing what is left."""
    try:
        used = int((state or {}).get(TURN_TOKENS_STATE_KEY) or 0)
    except (TypeError, ValueError):
        used = 0
    return used + max(0, int(consumed or 0)), max(1, int(split or 1))


def _batch(state: Any) -> list[str]:
    for message in reversed(list((state or {}).get("messages") or [])):
        if isinstance(message, AIMessage):
            return [
                c.get("id") for c in message.tool_calls or [] if c.get("name") == DELEGATE_TOOL_NAME
            ]
    return []


def _refusal(state: Any, tool_call_id: str | None, max_parallel: int = MAX_PARALLEL) -> str | None:
    """Why this delegate call may not run, or None."""
    messages = list((state or {}).get("messages") or [])
    turn = done_checks.turn_messages(messages)
    earlier = sum(
        1 for m in turn if isinstance(m, ToolMessage) and m.name == DELEGATE_TOOL_NAME
    )
    batch = _batch(state)
    position = batch.index(tool_call_id) if tool_call_id in batch else 0
    if position >= max_parallel:
        return (
            f"Not run: at most {max_parallel} helper{'s' if max_parallel > 1 else ''} at "
            "once. Delegate this part again after the running helpers report."
        )
    if earlier + position >= MAX_PER_TURN:
        return f"Not run: at most {MAX_PER_TURN} helpers per request. Do this part yourself."
    return None


def _result(report: HelperReport) -> tuple[str, dict[str, Any]]:
    return report.as_text(), {REPORT_KEY: report.as_dict()}


def make_delegate_tool(
    graph: Any,
    *,
    user_request: str | None = None,
    agent_run_limit: int | None = None,
    max_parallel: int = MAX_PARALLEL,
    agent_name: str | None = None,
) -> StructuredTool:
    """The agent's ``delegate_to_helper`` tool over a compiled helper ``graph``.
    ``user_request``: the user's own words when the builder knows them; else
    they are read from the start of the agent's turn. ``agent_run_limit``:
    the agent's model-call limit; each helper gets a share of what is left
    (``_share``), so helpers never push the agent past it. ``max_parallel``:
    1 where an approval can pause a helper (one paused helper at a time).
    ``agent_name``: named on the log line of each use (R7 logging)."""

    def _request(runtime) -> str:
        if isinstance(user_request, str) and user_request.strip():
            from src.engine.guardian import original_user_request

            return original_user_request(user_request)
        return user_words((runtime.state or {}).get("messages") or [])

    def _gate(runtime) -> tuple[str | None, int]:
        refusal = _refusal(runtime.state, runtime.tool_call_id, max_parallel)
        if refusal:
            return refusal, 0
        # Names and counts only (R7 logging).
        logger.info(
            "[DELEGATE] %s: delegate_to_helper, %d helper(s) in this reply",
            agent_name or "agent", len(_batch(runtime.state)),
        )
        share = _share(runtime.state, runtime.tool_call_id, agent_run_limit, max_parallel)
        if not share:
            return (
                "Not run: too little of this run's budget is left for a helper. "
                "Finish with what you have.",
                0,
            )
        return None, share

    def _tokens(runtime) -> tuple[int, int]:
        return turn_tokens(runtime.state, split=_split(runtime.state, max_parallel))

    def delegate(brief: str, runtime: ToolRuntime) -> tuple[str, dict[str, Any]]:
        refusal, share = _gate(runtime)
        if refusal:
            return refusal, {}
        return _result(
            run_helper_sync(graph, brief, user_request=_request(runtime),
                            tool_call_id=runtime.tool_call_id, run_limit=share,
                            tokens=_tokens(runtime))
        )

    async def adelegate(brief: str, runtime: ToolRuntime) -> tuple[str, dict[str, Any]]:
        refusal, share = _gate(runtime)
        if refusal:
            return refusal, {}
        return _result(
            await run_helper(graph, brief, user_request=_request(runtime),
                             tool_call_id=runtime.tool_call_id, run_limit=share,
                             tokens=_tokens(runtime))
        )

    return StructuredTool.from_function(
        func=delegate,
        coroutine=adelegate,
        name=DELEGATE_TOOL_NAME,
        description=_DELEGATE_DESCRIPTION,
        response_format="content_and_artifact",
    )


def helper_report(message: Any) -> dict[str, Any] | None:
    """The typed report on a delegate result, or None."""
    if not isinstance(message, ToolMessage) or message.name != DELEGATE_TOOL_NAME:
        return None
    artifact = getattr(message, "artifact", None)
    report = artifact.get(REPORT_KEY) if isinstance(artifact, dict) else None
    return report if isinstance(report, dict) else None


def helper_reports(message: Any) -> list[dict[str, Any]]:
    """Every typed report a tool result carries: a delegate result's one, or
    a run_tasks result's one per step."""
    single = helper_report(message)
    if single is not None:
        return [single]
    artifact = getattr(message, "artifact", None) if isinstance(message, ToolMessage) else None
    many = artifact.get(REPORTS_KEY) if isinstance(artifact, dict) else None
    return [r for r in many if isinstance(r, dict)] if isinstance(many, list) else []


# ------------------------------------------------------------ the counting
class DelegateState(AgentState):
    run_model_call_count: NotRequired[Annotated[int, UntrackedValue, PrivateStateAttr]]
    aos_turn_input_tokens: NotRequired[Annotated[int, UntrackedValue, PrivateStateAttr]]


def _new_helper_usage(messages: Sequence[Any]) -> tuple[int, int]:
    """Calls and input tokens of the helper reports since the agent's last reply."""
    calls = tokens = 0
    for message in reversed(list(messages or [])):
        if isinstance(message, AIMessage):
            break
        for report in helper_reports(message):
            calls += int(report.get("model_calls") or 0)
            tokens += int(report.get("input_tokens") or 0)
    return calls, tokens


class DelegateMiddleware(AgentMiddleware):
    """Adds the helpers' model calls and input tokens to the agent's run call
    count and turn token budget, inside the agent's next model step."""

    state_schema = DelegateState

    def _command(self, state: Any):
        calls, tokens = _new_helper_usage((state or {}).get("messages") or [])
        if not (calls or tokens) or ExtendedModelResponse is None:
            return None
        update: dict[str, Any] = {}
        if calls:
            update["run_model_call_count"] = int((state or {}).get("run_model_call_count") or 0) + calls
        if tokens:
            update["aos_turn_input_tokens"] = int((state or {}).get("aos_turn_input_tokens") or 0) + tokens
        return Command(update=update)

    def wrap_model_call(self, request, handler):
        response = handler(request)
        command = self._command(request.state)
        if command is None:
            return response
        return ExtendedModelResponse(model_response=response, command=command)

    async def awrap_model_call(self, request, handler):
        response = await handler(request)
        command = self._command(request.state)
        if command is None:
            return response
        return ExtendedModelResponse(model_response=response, command=command)
