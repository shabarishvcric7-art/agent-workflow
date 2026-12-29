# Source: agentbuilder-be src/engine/tool_call_circuit_breaker.py -- a separate
# copy (logger import differs; _content_text reads content blocks, plan 1.13).
"""Consecutive-failure circuit breaker for tool calls.

A failing tool call is retried at the transport level (ToolRetryMiddleware)
and then surfaced to the model — which, especially inside workflows, tends to
re-issue the SAME call verbatim and dead-loop until the run limit (observed
live: execute_psql_query re-called every ~10s for 12+ minutes on a stale
credential). Nothing model-side detects "this exact call already failed
repeatedly", so the harness must.

This middleware fingerprints each call by tool name + the model-supplied
arguments (it sits OUTSIDE CredentialInjectionMiddleware, so injected values
never enter the fingerprint) and, after ``max_consecutive_failures`` identical
failing calls, short-circuits further repeats with a terminal error message
instead of executing the tool again. Any success — or a different-args call —
resets the counter for that fingerprint.
"""

from __future__ import annotations

import json
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage

import logging

logger = logging.getLogger(__name__)

# ---- breaker-core (parity: keep identical with the standalone app copy) ----
# Content prefixes that mark a "successful" ToolMessage as a failure in
# practice: several MCP tools catch internally and return the error as plain
# text with an ok status (e.g. aos-mcp's "Error executing PSQL query: …").
_ERROR_PREFIXES = ("error", "an error", "exception", "failed", "fatal", "traceback")


def _content_text(content: Any) -> str | None:
    """A ToolMessage's text: the string, or the text of its content blocks
    joined by newlines (the MCP adapter answers with a block list; the breaker
    read only strings and never saw their failures -- plan 1.13). Non-text
    blocks (images, files) carry no error text and are left out."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block if isinstance(block, str) else str(block.get("text") or "")
            for block in content
            if isinstance(block, str)
            or (isinstance(block, dict) and block.get("type") in (None, "text"))
        )
    return None


def _looks_like_failure(result: Any) -> bool:
    for msg in result if isinstance(result, list) else [result]:
        if getattr(msg, "status", None) == "error":
            return True
        content = _content_text(getattr(msg, "content", None))
        if content is not None:
            head = content.strip().lower()
            if head.startswith(_ERROR_PREFIXES):
                return True
            if head.startswith("{") and '"iserror": true' in head[:200]:
                return True
    return False


# C-19 (harness flag repeat_stopper_retry): the breaker's message asks for a
# different approach instead of "finish with what you have"; on the second
# firing in one run the next step runs without tools (final_step, C-166).
# response_metadata key marking a refused call (final_step.STOP_MARK_KEY).
REPEAT_STOP_KEY = "aos_repeat_stop"


def _prior_firings(request: ToolCallRequest) -> int:
    """Repeat-stopper firings earlier in this run (final_step.state_firings);
    0 when the state cannot be read."""
    try:
        from src.engine.final_step import state_firings

        return state_firings(getattr(request, "state", None) or {})
    except Exception:  # noqa: BLE001 - the wording never breaks a tool call
        return 0


class ToolCallCircuitBreakerMiddleware(AgentMiddleware):
    """Stop identical failing tool calls after N consecutive attempts.

    ``retry_wording`` (harness flag ``repeat_stopper_retry``, C-19): the
    message says try a different approach; a second firing in the run says
    the next step has no tools (the limit middleware then forces it)."""

    def __init__(self, max_consecutive_failures: int = 3, retry_wording: bool = False) -> None:
        super().__init__()
        self._max = max(1, max_consecutive_failures)
        self._failures: dict[str, int] = {}
        self._retry_wording = retry_wording

    @staticmethod
    def _fingerprint(request: ToolCallRequest) -> str:
        call = request.tool_call or {}
        try:
            args_key = json.dumps(call.get("args"), sort_keys=True, default=str)
        except Exception:
            args_key = str(call.get("args"))
        # Bound the key size — huge args (file bodies) still fingerprint.
        return f"{call.get('name', '')}::{args_key[:2000]}"

    def _open_circuit_message(
        self, request: ToolCallRequest, failures: int
    ) -> ToolMessage:
        tool_name = (request.tool_call or {}).get("name", "")
        logger.warning(
            "Circuit breaker OPEN for tool '%s' after %d identical failing "
            "calls — further repeats are short-circuited.",
            tool_name,
            failures,
        )
        if self._retry_wording:
            return self._retry_message(request, tool_name, failures)
        return ToolMessage(
            content=(
                f"Tool '{tool_name}' has already failed {failures} times with "
                "these exact arguments — this call was NOT executed again. "
                "STOP retrying it: repeating the same call cannot succeed. "
                "Explain the failure to the user, and either take a genuinely "
                "different approach or finish with what you have."
            ),
            tool_call_id=(request.tool_call or {}).get("id", ""),
            name=tool_name,
            status="error",
        )

    @staticmethod
    def _retry_message(request: ToolCallRequest, tool_name: str, failures: int) -> ToolMessage:
        lead = (
            f"Tool '{tool_name}' has already failed {failures} times with these "
            "exact arguments; this call was NOT executed again. Repeating the "
            "same call cannot succeed."
        )
        if _prior_firings(request) >= 1:
            tail = (
                " Repeated calls have now been stopped twice in this run, so "
                "the next step runs without tools: give your answer with what "
                "you have, and say what failed."
            )
        else:
            tail = (
                " Try a different approach: other arguments, another tool, or "
                "a way around the failure."
            )
        return ToolMessage(
            content=lead + tail,
            tool_call_id=(request.tool_call or {}).get("id", ""),
            name=tool_name,
            status="error",
            response_metadata={REPEAT_STOP_KEY: "circuit_breaker"},
        )

    def _before(self, request: ToolCallRequest) -> tuple[str, ToolMessage | None]:
        fingerprint = self._fingerprint(request)
        failures = self._failures.get(fingerprint, 0)
        if failures >= self._max:
            return fingerprint, self._open_circuit_message(request, failures)
        return fingerprint, None

    def _after(self, fingerprint: str, result: Any) -> Any:
        if _looks_like_failure(result):
            self._failures[fingerprint] = self._failures.get(fingerprint, 0) + 1
        else:
            self._failures.pop(fingerprint, None)
        return result

    def wrap_tool_call(self, request: ToolCallRequest, handler):
        fingerprint, short_circuit = self._before(request)
        if short_circuit is not None:
            return short_circuit
        return self._after(fingerprint, handler(request))

    async def awrap_tool_call(self, request: ToolCallRequest, handler):
        fingerprint, short_circuit = self._before(request)
        if short_circuit is not None:
            return short_circuit
        return self._after(fingerprint, await handler(request))
