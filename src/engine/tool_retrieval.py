# Source: agentbuilder-be src/engine/tool_retrieval.py -- a trimmed copy:
# keyword (BM25) ranking only, never an embedding call, and the selection is
# made at the first model call for each question rather than at build time.
# The ranking functions are the platform's, compared by
# test/test_standalone_tool_retrieval.py.
"""Tool retrieval for the app's agents (CONTEXT-MANAGEMENT-GAPS-PLAN SA-4).

For an agent with many saved tools, each model call is offered only the
tools relevant to the current question, plus every tool the app adds itself
and every tool already called in the conversation. The question is the
turn's user message, or a workflow member's hand-off task; the selection is
made once per question at its first model call (the app builds its agents
before it knows the question). The tools left out stay registered, are named
in one line of the system message, and are offered with their schema once
called.

Ranking is BM25 over each tool's name and description. With fewer saved
tools than ``APP_TOOL_RETRIEVAL_MIN_TOOLS`` (12) no middleware is attached;
with a short question, no keyword signal, or any fault, the call is offered
every tool, as without retrieval. Settings: ``APP_TOOL_RETRIEVAL`` (on),
``APP_TOOL_RETRIEVAL_TOP_K`` (8), ``APP_TOOL_RETRIEVAL_MIN_TOOLS`` (12).
"""

from __future__ import annotations

import logging
import math
import os
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain.agents.middleware import AgentMiddleware

logger = logging.getLogger(__name__)

FLAG_ENV = "APP_TOOL_RETRIEVAL"
TOP_K_ENV = "APP_TOOL_RETRIEVAL_TOP_K"
MIN_TOOLS_ENV = "APP_TOOL_RETRIEVAL_MIN_TOOLS"
DEFAULT_TOP_K = 8
DEFAULT_MIN_TOOLS = 12

#: Platform tools that are bound regardless of the ranking.
ALWAYS_INCLUDE = frozenset(
    {
        "write_todos",
        "read_tool_output",
        "load_skill",
        "load_task",  # C-159
        "delegate_to_helper",  # C-20
        "run_tasks",  # C-161
        "query_knowledge_graph",
        "get_graph_entities",
        "list_knowledge_graphs",
    }
)

#: A message this short ("yes", "do it") carries no ranking signal; the
#: tool it refers to was chosen in an earlier turn, so bind everything.
MIN_QUERY_WORDS = 3
_DESCRIPTION_CHARS = 1_000
#: Distinct questions remembered per agent build (a turn has one, plus one
#: per hand-off to a member).
_SELECTIONS_MAX = 32


def setting_int(name: str, default: int) -> int:
    """A positive integer setting; anything else is the default."""
    try:
        value = int((os.getenv(name) or "").strip())
    except ValueError:
        return default
    return value if value > 0 else default


@dataclass
class Selection:
    names: set[str]
    method: str  # "bm25" | "all:<reason>"
    ranked: list[str] = field(default_factory=list)


def _tool_text(tool: Any) -> str:
    name = str(getattr(tool, "name", "") or "")
    description = str(getattr(tool, "description", "") or "")[:_DESCRIPTION_CHARS]
    return f"{name.replace('_', ' ')}: {description}"


_TOKEN = re.compile(r"[a-z0-9]+")


def _terms(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower().replace("_", " ")) if len(t) > 1]


def bm25_scores(tools: Sequence[Any], query: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
    docs = [_terms(_tool_text(t)) for t in tools]
    if not docs:
        return []
    avg_len = sum(len(d) for d in docs) / len(docs) or 1.0
    df: Counter = Counter()
    for doc in docs:
        df.update(set(doc))
    n = len(docs)
    query_terms = set(_terms(query))
    scores = []
    for doc in docs:
        tf = Counter(doc)
        score = 0.0
        for term in query_terms:
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            freq = tf[term]
            score += idf * freq * (k1 + 1) / (freq + k1 * (1 - b + b * len(doc) / avg_len))
        scores.append(score)
    return scores


def _top(tools: Sequence[Any], scores: Sequence[float], top_k: int) -> list[str]:
    order = sorted(range(len(tools)), key=lambda i: (-scores[i], str(tools[i].name)))
    return [tools[i].name for i in order[:top_k]]


def select_tool_names(
    tools: Sequence[Any],
    query: str | None,
    *,
    top_k: int = DEFAULT_TOP_K,
    always_include: Iterable[str] = (),
) -> Selection:
    """Names of the tools to offer for ``query``: the platform's selection
    with its keyword fallback only. Never raises."""
    tools = [t for t in tools if isinstance(getattr(t, "name", None), str)]
    every = {t.name for t in tools}
    keep = ALWAYS_INCLUDE | set(always_include)
    pinned = {n for n in every if n in keep}
    candidates = [t for t in tools if t.name not in pinned]
    text = (query or "").strip()
    if len(candidates) <= top_k:
        return Selection(every, "all:few_tools")
    if len(text.split()) < MIN_QUERY_WORDS:
        return Selection(every, "all:short_query")
    try:
        scores = bm25_scores(candidates, text)
    except Exception as exc:  # noqa: BLE001 - retrieval narrows, it never fails a turn
        logger.warning("[TOKEN_OPT] tool retrieval: ranking failed (%s); all tools", type(exc).__name__)
        return Selection(every, "all:error")
    if not any(scores):
        return Selection(every, "all:no_signal")
    ranked = _top(candidates, scores, top_k)
    return Selection(pinned | set(ranked), "bm25", ranked)


# --------------------------------------------------------------------------
# Never hide what the author asked for (plan 3.0h)
# --------------------------------------------------------------------------


def named_in_prompt(tools: Sequence[Any], prompt: str | None) -> set[str]:
    """Tools whose name the author's prompt writes out (word match)."""
    text = prompt or ""
    if not text:
        return set()
    names = set()
    for tool in tools:
        name = getattr(tool, "name", None)
        bare = (getattr(tool, "metadata", None) or {}).get("mcp_tool_name") or name
        for candidate in {name, bare}:
            if isinstance(candidate, str) and candidate and re.search(
                rf"(?<![A-Za-z0-9_]){re.escape(candidate)}(?![A-Za-z0-9_])", text
            ):
                names.add(name)
    return names


def _tool_name(tool: Any) -> str | None:
    if isinstance(tool, dict):
        return tool.get("name") or (tool.get("function") or {}).get("name")
    return getattr(tool, "name", None)


# --------------------------------------------------------------------------
# C-22 (harness flag frozen_tool_set): one tool set per turn, in name order
# --------------------------------------------------------------------------

#: Harness flag (src/engine/harness_flags.py), ITMLEDSI-9261 C-22.
FROZEN_FLAG = "frozen_tool_set"
#: additional_kwargs key on the result that answered a left-out tool's first
#: call of the turn with its description (the tool did not run).
DESCRIBED_KEY = "aos_tool_described"


def called_names(messages: Sequence[Any]) -> set[str]:
    """Names of the tools the AI messages among ``messages`` called."""
    names: set[str] = set()
    for message in messages or []:
        for call in getattr(message, "tool_calls", None) or []:
            name = call.get("name") if isinstance(call, dict) else None
            if name:
                names.add(name)
    return names


def before_turn(messages: Sequence[Any]) -> list:
    """The messages before the current turn's question (all of them when no
    question is found, which keeps today's set)."""
    from src.engine.context_guard import turn_start

    messages = list(messages or [])
    index = turn_start(messages)
    return messages if index is None else messages[:index]


def _this_turn(messages: Sequence[Any]) -> list:
    from src.engine.context_guard import turn_start

    messages = list(messages or [])
    index = turn_start(messages)
    return [] if index is None else messages[index:]


def _state_messages(state: Any) -> list:
    if isinstance(state, dict):
        return list(state.get("messages") or [])
    return list(getattr(state, "messages", None) or [])


def described_this_turn(messages: Sequence[Any], name: str) -> bool:
    """Whether a result of this turn already gave ``name``'s description."""
    for message in _this_turn(messages):
        kwargs = getattr(message, "additional_kwargs", None) or {}
        if kwargs.get(DESCRIBED_KEY) == name:
            return True
    return False


#: The most a description result carries: it is answered outside the tool
#: output clamp (the describe step is outermost), so it is capped here.
DESCRIPTION_MAX_CHARS = 8_000
DESCRIPTION_CUT_MARK = (
    "\n\n[Cut: the description and argument schema are longer than "
    f"{DESCRIPTION_MAX_CHARS:,} characters; the rest is not shown.]"
)


def _without(parameters: Any, hidden: frozenset[str]) -> Any:
    """``parameters`` (a JSON schema, or a plain ``tool.args`` mapping)
    without the ``hidden`` params."""
    if not hidden or not isinstance(parameters, dict):
        return parameters
    if isinstance(parameters.get("properties"), dict):
        reduced = dict(parameters)
        reduced["properties"] = {
            k: v for k, v in parameters["properties"].items() if k not in hidden
        }
        if isinstance(parameters.get("required"), list):
            reduced["required"] = [r for r in parameters["required"] if r not in hidden]
        return reduced
    return {k: v for k, v in parameters.items() if k not in hidden}


def tool_description_text(tool: Any, name: str, hidden: Iterable[str] = ()) -> str:
    """What a left-out tool's first call gets back: its description and its
    argument schema, as the model would have been offered them (``hidden``:
    params the model is never shown, left out), at most
    :data:`DESCRIPTION_MAX_CHARS`."""
    import json

    hidden = frozenset(hidden or ())
    description = str(getattr(tool, "description", "") or "")
    parameters: Any = None
    try:
        from langchain_core.utils.function_calling import convert_to_openai_tool

        function = convert_to_openai_tool(tool).get("function") or {}
        description = str(function.get("description") or description)
        parameters = function.get("parameters")
    except Exception:  # noqa: BLE001 - the plain args are enough
        parameters = getattr(tool, "args", None)
    parameters = _without(parameters, hidden)
    try:
        schema = json.dumps(parameters, ensure_ascii=False, sort_keys=True, default=str)
    except Exception:  # noqa: BLE001
        schema = str(parameters)
    text = (
        f"Not run: {name} was not among the tools shown in this turn. Its "
        "description and argument schema follow; a call with matching "
        "arguments runs it.\n\n"
        f"Description: {description}\n\n"
        f"Arguments (JSON schema): {schema}"
    )
    if len(text) > DESCRIPTION_MAX_CHARS:
        text = text[: DESCRIPTION_MAX_CHARS - len(DESCRIPTION_CUT_MARK)] + DESCRIPTION_CUT_MARK
    return text


class HiddenToolCallMiddleware(AgentMiddleware):
    """C-22: the first call this turn to a tool the turn left out is answered
    with that tool's description instead of running it, so the model can
    call it correctly without the tools array changing mid-turn. The next
    call runs it. Outermost, so no other layer (approval, guardian, the
    repeat guards) sees the call that does not run. Any fault: the call goes
    through, as without the flag.

    ``source`` is the agent's retrieval middleware: anything with
    ``hidden_now(messages, state) -> set[str]``.

    ``hidden_params``: ``tool -> params the model is never shown``, left
    out of the description. The standalone template passes the injector's
    (its registered tools stay whole; ``HideInjectedParamsMiddleware`` hides
    them per model call); the platform's tools are already stripped. If it
    raises, the call runs rather than describe those params.

    ``approvals``: a tool call of this agent can pause for a person's
    approval (``AgentBuilder._approval_route_on``). The approval pause sits
    in ``after_model``, before the tool node and so before this layer: a
    described call would be one the person approved that never ran, and the
    model's retry would pause again. So every call goes through, as without
    the flag; the tools offered per call stay frozen. The template has no
    approval pause (its guardian is built with ``hil_enabled=False``).
    """

    def __init__(
        self,
        source: Any,
        *,
        hidden_params: Callable[[Any], Iterable[str]] | None = None,
        approvals: bool = False,
    ) -> None:
        super().__init__()
        self._source = source
        self._hidden_params = hidden_params
        self._approvals = bool(approvals)

    def _described(self, request):
        if self._approvals:
            return None
        try:
            call = getattr(request, "tool_call", None) or {}
            name = call.get("name") if isinstance(call, dict) else None
            tool = getattr(request, "tool", None)
            if not name or tool is None:
                return None
            state = getattr(request, "state", None)
            messages = _state_messages(state)
            if name not in self._source.hidden_now(messages, state):
                return None
            if described_this_turn(messages, name):
                return None
            from langchain_core.messages import ToolMessage

            hidden = self._hidden_params(tool) if self._hidden_params is not None else ()
            logger.info("[TOKEN_OPT] frozen tool set: %s described, not run", name)
            return ToolMessage(
                tool_description_text(tool, name, hidden),
                tool_call_id=call.get("id") or "",
                name=name,
                status="error",
                additional_kwargs={DESCRIBED_KEY: name},
            )
        except Exception as exc:  # noqa: BLE001 - the call runs, as today
            logger.warning(
                "[TOKEN_OPT] frozen tool set: describe step failed (%s)", type(exc).__name__
            )
            return None

    def wrap_tool_call(self, request, handler):
        return self._described(request) or handler(request)

    async def awrap_tool_call(self, request, handler):
        described = self._described(request)
        if described is not None:
            return described
        return await handler(request)


class SortedToolsMiddleware(AgentMiddleware):
    """C-22: every model call is offered its tools in name order, so the
    tools block of the request is the same on every call of a turn and
    across turns. Innermost of the layers that shape the tools."""

    def _sorted(self, request):
        tools = list(getattr(request, "tools", None) or [])
        try:
            ordered = sorted(tools, key=lambda t: str(_tool_name(t) or ""))
        except Exception:  # noqa: BLE001 - the order as it was
            return request
        if all(a is b for a, b in zip(ordered, tools)):
            return request
        return request.override(tools=ordered)

    def wrap_model_call(self, request, handler):
        return handler(self._sorted(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._sorted(request))


#: state_trimmer.STORED_QUERY_KEY: the user's own words, parked on the turn
#: message whose content also carries the agents block and the URL rules.
_STORED_QUERY_KEY = "aos_stored_query"


def _question(messages: Sequence[Any]) -> str | None:
    """Text of the current question: the turn's user message or a member's
    hand-off task (the context guard's ``turn_start``). For the user's
    message, the words the user typed when the app parked them on it
    (MEMORY_STRIP_STORED_TURNS, on by default), not the composed content."""
    from src.engine.context_guard import _text, turn_start

    messages = list(messages or [])
    index = turn_start(messages)
    if index is None:
        return None
    parked = (getattr(messages[index], "additional_kwargs", None) or {}).get(_STORED_QUERY_KEY)
    if isinstance(parked, str) and parked.strip():
        return parked
    return _text(messages[index])


class ToolRetrievalMiddleware(AgentMiddleware):
    """Narrows each model call to the current question's tools, never locking
    the rest away (the platform's ToolRetrievalMiddleware, selecting per
    question).

    Only ``candidates`` (the agent's saved MCP tools) are ever left out; a
    tool the app adds itself (the reader, skills, artifacts, memory, the
    knowledge-graph tools, write_todos) is always offered. Any fault offers
    the request unchanged.

    ``frozen`` (harness flag ``frozen_tool_set``, C-22, as on the platform):
    the set is decided by what stood before the question and does not change
    within the turn, except that a loaded task's tools join (C-160). A
    left-out tool called this turn is answered once with its description
    (:class:`HiddenToolCallMiddleware`) and runs on the next call.
    """

    def __init__(
        self,
        *,
        tools: Sequence[Any],
        candidates: Iterable[str],
        always_include: Iterable[str] = (),
        top_k: int = DEFAULT_TOP_K,
        also_allowed: Callable[[Sequence[Any]], set[str]] | None = None,
        frozen: bool = False,
    ) -> None:
        super().__init__()
        # C-160: the tools of the tasks loaded this turn (agent_tasks).
        self._also_allowed = also_allowed
        self._frozen = bool(frozen)  # C-22
        self._candidates = set(candidates)
        self._tools = [t for t in tools if _tool_name(t) in self._candidates]
        self._always = set(always_include)
        self._top_k = top_k
        self._selections: dict[str, set[str]] = {}
        self._failed = False

    def _selected(self, messages: Sequence[Any]) -> set[str]:
        question = _question(messages) or ""
        selected = self._selections.get(question)
        if selected is None:
            selection = select_tool_names(
                self._tools, question, top_k=self._top_k, always_include=self._always
            )
            selected = selection.names
            if len(self._selections) >= _SELECTIONS_MAX:
                self._selections.clear()
            self._selections[question] = selected
            logger.info(
                "[TOKEN_OPT] tool retrieval (%s): %d of %d tools offered",
                selection.method,
                len(selected & self._candidates),
                len(self._candidates),
            )
        return selected

    def _allowed(self, messages: Sequence[Any]) -> set[str]:
        messages = list(messages or [])
        allowed = set(self._selected(messages))
        if self._also_allowed is not None:
            allowed |= set(self._also_allowed(messages))
        # C-22: only what stood before this question decides the set.
        allowed |= called_names(before_turn(messages) if self._frozen else messages)
        return allowed

    def hidden_now(self, messages: Sequence[Any], state: Any = None) -> set[str]:
        """The candidates a model call is not offered with these messages."""
        return self._candidates - self._allowed(messages)

    def _narrowed(self, request):
        allowed = self._allowed(getattr(request, "messages", None))
        tools = [
            t for t in request.tools or []
            if _tool_name(t) not in self._candidates or _tool_name(t) in allowed
        ]
        hidden = sorted(self._candidates - allowed)
        if not hidden:
            return request.override(tools=tools)
        from langchain_core.messages import SystemMessage

        system = getattr(request, "system_message", None)
        text = getattr(system, "content", "") if system is not None else ""
        note = (
            "More tools of this agent are available but not shown this turn: "
            f"{', '.join(hidden)}. If you need one, call it by name and its "
            "full description will be provided."
        )
        if isinstance(text, str):
            message = SystemMessage(f"{text}\n\n{note}" if text else note)
        else:
            message = SystemMessage([*text, {"type": "text", "text": note}])
        return request.override(tools=tools, system_message=message)

    def _safe(self, request):
        try:
            return self._narrowed(request)
        except Exception as exc:  # noqa: BLE001 - every tool, as without retrieval
            if not self._failed:
                self._failed = True
                logger.warning(
                    "[TOKEN_OPT] tool retrieval failed (%s); offering every tool",
                    type(exc).__name__,
                )
            return request

    def wrap_model_call(self, request, handler):
        return handler(self._safe(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._safe(request))
