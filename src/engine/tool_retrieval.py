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
from collections.abc import Iterable, Sequence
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
    """

    def __init__(
        self,
        *,
        tools: Sequence[Any],
        candidates: Iterable[str],
        always_include: Iterable[str] = (),
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        super().__init__()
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
        allowed = set(self._selected(messages))
        for message in messages or []:
            for call in getattr(message, "tool_calls", None) or []:
                name = call.get("name") if isinstance(call, dict) else None
                if name:
                    allowed.add(name)
        return allowed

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
