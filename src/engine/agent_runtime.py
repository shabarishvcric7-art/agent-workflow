"""The limits and rules the app builds every agent with, in one place.

app.py's builder (AgentBuilder.load_agent, _with_member_guards,
_tool_output_clamp) reads these; ``runtime_profile()`` reports them, computed
from the same constants and functions, and the parity contract test compares
that report with ``agent_parity_contract.json`` (plan 4.1). The contract is
shared with agentbuilder-be and execution-engine: a change here that the
contract does not make fails the build.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

#: ModelCallLimitMiddleware / RunToCompletionMiddleware run limit per agent.
AGENT_MODEL_CALL_LIMIT = 75
#: ToolRetryMiddleware: retries after the first attempt, transport errors only.
TOOL_RETRY_MAX_RETRIES = 2
#: ToolCallCircuitBreakerMiddleware: identical failing calls before it opens.
CIRCUIT_BREAKER_IDENTICAL_FAILURES = 3
#: Large tool results: kept in the store above this, the model sees a preview.
TOOL_RESULT_CLAMP_CHARS = 40_000
TOOL_RESULT_PREVIEW_CHARS = 12_000
#: SummarizationMiddleware fires at this share of the room left for input.
SUMMARIZE_AT = 0.8
SUMMARIZE_FLOOR_TOKENS = 20_000

CONTRACT_PATH = Path(__file__).resolve().parents[2] / "agent_parity_contract.json"
SURFACE = "standalone"

# Same rule as agentbuilder-be src/engine/tool_retry_policy.py (compared by
# test_standalone_runtime_drift): retry only what never reached the tool --
# a connect failure or timeout, a pool timeout, a stream closed before use,
# name resolution, or HTTP 502 / 503 from the MCP endpoint. Never a read
# timeout or an error mid-request (the tool may have acted), never a
# ToolException or an MCP protocol error.
_RETRYABLE_TYPES = frozenset(
    {
        "ConnectError",
        "ConnectTimeout",
        "PoolTimeout",
        "ConnectionRefusedError",
        "ClosedResourceError",
        "BrokenResourceError",
        "EndOfStream",
        "gaierror",
    }
)
_RETRYABLE_STATUSES = frozenset({502, 503})
_NEVER_RETRY_TYPES = frozenset({"McpError", "ValidationError"})


def is_transport_error(exc: BaseException, _depth: int = 0) -> bool:
    """Whether a failed tool call may be retried: the call never reached the
    tool (see above). Looks inside exception groups (the MCP session's task
    group) and causes; a ToolException anywhere is never retried."""
    from langchain_core.tools import ToolException
    from langgraph.errors import GraphBubbleUp

    if exc is None or _depth > 6:
        return False
    if isinstance(exc, (ToolException, GraphBubbleUp)):
        return False
    name = type(exc).__name__
    if name in _NEVER_RETRY_TYPES:
        return False
    if name in _RETRYABLE_TYPES:
        return True
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if name == "HTTPStatusError" and status in _RETRYABLE_STATUSES:
        return True
    subs = getattr(exc, "exceptions", None)
    if subs:
        return any(is_transport_error(sub, _depth + 1) for sub in subs)
    cause = exc.__cause__ or exc.__context__
    return cause is not None and is_transport_error(cause, _depth + 1)


def summarize_trigger_tokens(context_window: int, max_output_tokens: int | None) -> int:
    """Input tokens at which an agent's history is summarised: 0.8 of the
    window less the room reserved for the reply (plan 2.11), floored."""
    room = int(context_window) - int(max_output_tokens or 0)
    return max(SUMMARIZE_FLOOR_TOKENS, int(room * SUMMARIZE_AT))


def _breaker_reads_block_content() -> bool:
    from langchain_core.messages import ToolMessage

    from src.engine.tool_call_circuit_breaker import _looks_like_failure

    blocks = ToolMessage(
        content=[{"type": "text", "text": "Error executing query: timeout"}], tool_call_id="c"
    )
    return _looks_like_failure(blocks)


def _reasoning_effort() -> dict[str, str]:
    """The deep-tier effort as the builder applies it
    (model_tiers.reasoning_profile); the rule for every other tier is the
    contract's wording, checked by its own test."""
    from src.llm_models.model_tiers import TIER_DEEP, reasoning_profile

    deep = (reasoning_profile("gpt-5.4", TIER_DEEP) or {}).get("reasoning_effort")
    return {"deep_tier": deep, "other": "BASIC_TIER_REASONING_EFFORT or medium"}


def _summarize_rule() -> str | None:
    """The contract's formula, when summarize_trigger_tokens computes it."""
    if summarize_trigger_tokens(400_000, 128_000) != int((400_000 - 128_000) * 0.8):
        return None
    return "0.8 * (context_window - reserved_output_tokens)"


def _context_guard_profile() -> dict[str, Any]:
    """app.py _context_guard / _with_member_guards in the contract's shared
    terms (CONTEXT-MANAGEMENT-GAPS-PLAN SA-1; agentbuilder-be
    agentBuilder.context_guard_profile): from the switches and the guard's
    module constants only -- no guard is built, nothing is logged, no model
    or Redis is touched. On unless APP_CONTEXT_GUARD=false; it replaces the
    library summariser unless APP_LIBRARY_SUMMARIZER=true; sized from the
    model the agent runs on; an unrecoverable turn ends on the chat's error
    frame."""
    from src.engine.context_guard import SUMMARY_KEEP_TAIL, THRESHOLD_SHARE
    from src.utility.memory_policy import env_bool

    enabled = env_bool("APP_CONTEXT_GUARD", True)
    return {
        "enabled": enabled,
        "replaces_library_summarizer": enabled and not env_bool("APP_LIBRARY_SUMMARIZER", False),
        "threshold_share": THRESHOLD_SHARE,
        "summary_keep_tail": SUMMARY_KEEP_TAIL,
        "window": "routed_model",
        "ending": "error_path",
    }


def runtime_profile() -> dict[str, Any]:
    """What this app builds an agent with, in the contract's terms.

    Prose keys of the contract (tool_error_source, tool_schema,
    max_output_tokens, gateway_retry) are reported as the contract words
    them; test_standalone_parity_contract checks each with its own assertion.
    """
    from src.engine.tool_result_store import READ_TOOL_NAME
    from src.utility.memory_policy import env_bool

    return {
        "model_call_limit": AGENT_MODEL_CALL_LIMIT,
        "tool_retry": {
            "max_retries": TOOL_RETRY_MAX_RETRIES,
            "retry_on": "transport_errors_only",
        },
        "circuit_breaker": {
            "identical_failures": CIRCUIT_BREAKER_IDENTICAL_FAILURES,
            "reads_block_content": _breaker_reads_block_content(),
        },
        "tool_error_source": "mcp_is_error_and_message_status",
        "tool_schema": "full_json_schema",
        "tool_result_store": {
            # app.py _tool_output_clamp: off only with APP_TOOL_RESULT_STORE=false.
            "enabled": env_bool("APP_TOOL_RESULT_STORE", True),
            "clamp_chars": TOOL_RESULT_CLAMP_CHARS,
            "preview_chars": TOOL_RESULT_PREVIEW_CHARS,
            "reader_tool": READ_TOOL_NAME,
        },
        "reasoning_effort": _reasoning_effort(),
        "max_output_tokens": "per-model table; the table must be identical in every copy",
        "summarize_trigger": _summarize_rule(),
        "gateway_retry": "multiplexer",
        "skills": True,
        "memory_recall_tool": True,
        "context_guard": _context_guard_profile(),
    }


def contract_profile(surface: str = SURFACE) -> dict[str, Any]:
    """The contract's profile for ``surface`` (its declared differences applied)."""
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    profile = dict(contract["profile"])
    profile.update(contract["declared_differences"].get(surface) or {})
    return profile


def tool_error_message_middleware():
    """A tool call that raised (after any transport retries) reaches the model
    as an error ToolMessage, never as an exception that ends the turn.

    Placed inside the circuit breaker, so the breaker counts the failure, and
    outside ToolRetryMiddleware, which now re-raises what it may not retry.
    MCP tools report their own failures through ``handle_tool_error`` (a
    ToolException is a ToolMessage with status "error", the tool's text), so
    this catches only what is left: protocol errors, bugs, retries exhausted
    under on_failure="error".
    """
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.messages import ToolMessage
    from langgraph.errors import GraphBubbleUp

    def _message(request, exc: Exception) -> ToolMessage:
        call = request.tool_call or {}
        return ToolMessage(
            content=f"Error: {type(exc).__name__}: {exc}"[:2000],
            tool_call_id=call.get("id") or "",
            name=call.get("name"),
            status="error",
        )

    class ToolErrorMessageMiddleware(AgentMiddleware):
        def wrap_tool_call(self, request, handler):
            try:
                return handler(request)
            except GraphBubbleUp:
                raise
            except Exception as exc:  # noqa: BLE001 - becomes the tool's answer
                return _message(request, exc)

        async def awrap_tool_call(self, request, handler):
            try:
                return await handler(request)
            except GraphBubbleUp:
                raise
            except Exception as exc:  # noqa: BLE001 - becomes the tool's answer
                return _message(request, exc)

    return ToolErrorMessageMiddleware()
