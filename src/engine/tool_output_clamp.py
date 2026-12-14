# Source: agentbuilder-be src/engine/tool_output_clamp.py -- a separate copy
# (logger import differs).
"""Clamp oversized tool outputs before they enter the message state.

A single ToolMessage carrying megabytes (e.g. a whole file inlined as base64)
reaches every subsequent model call verbatim and can exceed the model's
context window on its own — a 4 MB CSV base64-encodes to ~5.6M tokens against
a 272k-token limit. Retry and fallback middleware cannot help because every
attempt resends the same payload, and deep-tier summarization triggers
*between* model calls so it cannot shrink one oversized message either. This
middleware truncates any tool result above a character budget and tells the
model how to get at the data properly (pagination, links, dedicated tools).

Applied to every tier; ``TOOL_OUTPUT_CLAMP_CHARS`` overrides the budget.

With a ``ToolResultContext`` (token flag ``tool_result_store``, on by default)
an oversized result is kept in full in the per-conversation store instead of
being cut: the model gets a preview (head + tail), the shape of the data when
it is JSON, a handle, and the ``read_tool_output`` tool, which this
middleware then provides. Without one, the result is cut at the budget.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage

from src.engine.tool_artifact_cap import artifact_max_chars, cap_tool_artifact
from src.engine.tool_result_store import (
    HANDLE_METADATA_KEY,
    READ_TOOL_NAME,
    ToolResultContext,
    flatten_content,
    make_read_tool,
    readable,
    store_tool_message,
)

logger = logging.getLogger(__name__)

_DEFAULT_CLAMP_CHARS = 100_000  # ~25-30k tokens, well inside any model window


def _clamp_chars() -> int:
    try:
        return max(1_000, int(os.getenv("TOOL_OUTPUT_CLAMP_CHARS", "")))
    except ValueError:
        return _DEFAULT_CLAMP_CHARS


def _block_text(block: Any) -> str:
    """Best-effort text of one content block for measuring/flattening."""
    if isinstance(block, dict):
        text = block.get("text")
        return text if isinstance(text, str) else str(block)
    return str(block)


def _notice(original_chars: int, max_chars: int) -> str:
    return (
        f"\n\n[TOOL OUTPUT TRUNCATED: {original_chars} characters exceeded the "
        f"{max_chars}-character limit; only the beginning is shown. Do NOT "
        "retry this call expecting the full payload. Fetch the data in small "
        "pieces instead (pagination / row limits / filtered queries), or pass "
        "a link or path to a dedicated tool rather than reading content inline.]"
    )


def _stored_notice(
    original_chars: int,
    head: int,
    tail: int,
    handle: str,
    code_hint: bool,
    outline: str | None = None,
) -> str:
    code = (
        " To process all of it in code_execution_tool, write <toolres:"
        f"{handle}> in the code where the data should go (it becomes a Python "
        "string); do not paste the data yourself."
        if code_hint
        else ""
    )
    shape = f" It is JSON: {outline}." if outline else ""
    return (
        f"[TOOL OUTPUT CLAMPED: {original_chars} characters; showing the first "
        f"{head} and the last {tail}.{shape} The full output is stored as handle "
        f'"{handle}". Call {READ_TOOL_NAME}(handle="{handle}", offset=..., '
        f'length=...) to page through it, or {READ_TOOL_NAME}(handle="{handle}", '
        'query="text") to get only the matching lines. Do NOT re-run this tool '
        f"call to get the rest.{code}]"
    )


class ToolOutputClampMiddleware(AgentMiddleware):
    """Truncate any single tool result above a character budget."""

    def __init__(
        self,
        *,
        max_chars: int | None = None,
        result_context: ToolResultContext | None = None,
        store_min_chars: int | None = None,
        code_hint: bool = False,
        preview_chars: int | None = None,
    ) -> None:
        super().__init__()
        self._max_chars = max_chars if max_chars is not None else _clamp_chars()
        # What the model is shown of a stored result. A result up to
        # max_chars passes whole; a larger one is shown this much.
        self._preview_chars = min(
            self._max_chars, preview_chars if preview_chars else self._max_chars
        )
        self._context = result_context
        # Also store (without showing a handle) results at or above this size,
        # so context editing can point a cleared result at its handle.
        self._store_min_chars = store_min_chars
        self._code_hint = code_hint
        self.tools = [make_read_tool(result_context)] if result_context else []
        self._artifact_max_chars = artifact_max_chars()

    # Both sync and async tool paths must clamp, or an async MCP tool would
    # bypass the guard entirely.
    def wrap_tool_call(self, request, handler):
        return self._clamped(handler(request), request)

    async def awrap_tool_call(self, request, handler):
        result = await handler(request)
        if self._context is not None and self._is_stored(result):
            # Parsing, compressing and the Redis write of a large result
            # must not hold the event loop.
            return await asyncio.to_thread(self._clamped, result, request)
        return self._clamped(result, request)

    def _is_stored(self, result) -> bool:
        if not isinstance(result, ToolMessage):
            return False
        content = result.content
        if isinstance(content, str):
            total = len(content)
        elif isinstance(content, list):
            total = sum(len(_block_text(b)) for b in content)
        else:
            return False
        floor = self._max_chars + 1
        if self._store_min_chars is not None:
            floor = min(floor, self._store_min_chars)
        return total >= floor

    def _clamped(self, result, request=None):
        # The structured result (MCP structuredContent) is never shown to the
        # model but is checkpointed at every step: bound it (tool_artifact_cap).
        result = cap_tool_artifact(result, self._artifact_max_chars)
        if not isinstance(result, ToolMessage):
            return result  # Commands (HIL/handoff) carry no bulk payload
        if self._context is not None:
            return self._stored(result, request)
        return self._plain(result)

    def _plain(self, result: ToolMessage):
        content = result.content
        if isinstance(content, str):
            total = len(content)
            flat = content
        elif isinstance(content, list):
            parts = [_block_text(b) for b in content]
            total = sum(len(p) for p in parts)
            flat = "\n".join(p for p in parts if p)
        else:
            return result
        if total <= self._max_chars:
            return result
        logger.warning(
            "[TOOL_OUTPUT_CLAMP] tool=%s output of %d chars clamped to %d",
            getattr(result, "name", None),
            total,
            self._max_chars,
        )
        return result.model_copy(
            update={"content": flat[: self._max_chars] + _notice(total, self._max_chars)}
        )

    def _stored(self, result: ToolMessage, request) -> ToolMessage:
        """Store-backed clamp: head + tail + handle instead of a hard cut."""
        if result.name == READ_TOOL_NAME:
            return result  # already a bounded page of a stored result
        flat = flatten_content(result.content)
        if flat is None:
            return result
        total = len(flat)
        oversized = total > self._max_chars
        if not oversized and (
            self._store_min_chars is None or total < self._store_min_chars
        ):
            return result
        outline = None
        config = getattr(getattr(request, "runtime", None), "config", None)
        try:
            if oversized:
                # Offsets in the notice and in read_tool_output count the
                # stored text, so the preview is cut from it too.
                flat, outline = readable(flat)
                total = len(flat)
                if total <= self._max_chars:
                    # Re-encoding brought it under the clamp (\uXXXX escapes
                    # become characters): the model gets all of it.
                    return result.model_copy(update={"content": flat})
            handle = store_tool_message(self._context, result, flat, config)
        except Exception:
            logger.exception("[TOOL_OUTPUT_CLAMP] could not store tool output")
            return self._plain(result)
        metadata = {
            **(result.response_metadata or {}),
            HANDLE_METADATA_KEY: handle,
        }
        if not oversized:
            return result.model_copy(update={"response_metadata": metadata})
        head = int(self._preview_chars * 0.75)
        tail = max(0, self._preview_chars - head - 1_000)
        logger.warning(
            "[TOOL_OUTPUT_CLAMP] tool=%s output of %d chars stored as %s; "
            "%d+%d chars shown",
            result.name,
            total,
            handle,
            head,
            tail,
        )
        shown = flat[:head]
        if tail:
            shown += f"\n\n[... {total - head - tail} characters omitted ...]\n\n"
            shown += flat[total - tail :]
        notice = _stored_notice(
            total, head, tail, handle, self._code_hint, outline
        )
        return result.model_copy(
            update={"content": f"{shown}\n\n{notice}", "response_metadata": metadata}
        )
