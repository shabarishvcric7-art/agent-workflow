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

With ``honest=True`` (harness flag ``honest_result_pointers``, C-167) every
result passed on is stamped with what the model was shown of it
(``result_pointers.SHOWN_METADATA_KEY``) and a cut says "shown N of M
characters", so a pointer left when it is later cut or cleared can say what
the agent read.

With ``workspace=True`` (harness flag ``workspace_offload``, C-13) a result is
also kept in the store when it is over 2,000 lines or 50 KB, whatever its
character count; the model gets head + tail, the saved handle and a reader
that pages by numbered lines and searches (``make_read_tool(lines=True)``).
``ToolErrorCapMiddleware`` applies the same cap to the tool errors that
middleware outside this one writes (the retry's failure message).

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

from src.engine.result_pointers import SHOWN_METADATA_KEY, shown_stamp
from src.engine.tool_artifact_cap import artifact_max_chars, cap_tool_artifact
from src.engine.tool_result_store import (
    HANDLE_METADATA_KEY,
    READ_TOOL_NAME,
    ToolResultContext,
    flatten_content,
    line_count,
    make_read_tool,
    over_workspace_cap,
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


def _notice(original_chars: int, max_chars: int, honest: bool = False) -> str:
    shown = (
        f"you were shown {max_chars} of {original_chars} characters (the beginning); "
        "the rest was not kept"
        if honest
        else "only the beginning is shown"
    )
    return (
        f"\n\n[TOOL OUTPUT TRUNCATED: {original_chars} characters exceeded the "
        f"{max_chars}-character limit; {shown}. Do NOT "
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
    honest: bool = False,
) -> str:
    code = (
        " To process all of it in code_execution_tool, write <toolres:"
        f"{handle}> in the code where the data should go (it becomes a Python "
        "string); do not paste the data yourself."
        if code_hint
        else ""
    )
    shape = f" It is JSON: {outline}." if outline else ""
    shown = (
        f"you were shown {head + tail} of {original_chars} characters (the first "
        f"{head} and the last {tail})"
        if honest
        else f"{original_chars} characters; showing the first {head} and the last {tail}"
    )
    return (
        f"[TOOL OUTPUT CLAMPED: {shown}.{shape} The full output is stored as handle "
        f'"{handle}". Call {READ_TOOL_NAME}(handle="{handle}", offset=..., '
        f'length=...) to page through it, or {READ_TOOL_NAME}(handle="{handle}", '
        'query="text") to get only the matching lines. Do NOT re-run this tool '
        f"call to get the rest.{code}]"
    )


#: C-13: of a saved result's preview, the head keeps at most this many lines
#: and the tail at most WORKSPACE_TAIL_LINES (a result of many short lines).
WORKSPACE_HEAD_LINES = 1_500
WORKSPACE_TAIL_LINES = 500


def _workspace_notice(
    original_chars: int,
    lines: int,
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
        f"[TOOL OUTPUT SAVED TO THE WORKSPACE: you were shown {head + tail} of "
        f"{original_chars} characters (the first {head} and the last {tail}); it "
        f'has {lines} numbered lines.{shape} The full output is saved as handle "{handle}". '
        f'Call {READ_TOOL_NAME}(handle="{handle}", start_line=N, max_lines=200) to '
        f'read numbered lines, or {READ_TOOL_NAME}(handle="{handle}", query="text") '
        "for only the matching lines with a few lines around each. Do NOT re-run "
        f"this tool call to get the rest.{code}]"
    )


def _first_lines(text: str, count: int) -> str:
    if text.count("\n") < count:
        return text
    return "\n".join(text.split("\n", count)[:count])


def _last_lines(text: str, count: int) -> str:
    if text.count("\n") < count:
        return text
    return "\n".join(text.rsplit("\n", count)[-count:])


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
        honest: bool = False,
        workspace: bool = False,
    ) -> None:
        super().__init__()
        # C-13: also offload a result over 2,000 lines or 50 KB; read by lines.
        self._workspace = workspace
        # C-167: stamp what the model was shown; say "shown N of M" on a cut.
        self._honest = honest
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
        self.tools = (
            [make_read_tool(result_context, lines=workspace)] if result_context else []
        )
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
        if self._workspace and isinstance(content, str) and total < floor:
            return over_workspace_cap(content, self._max_chars)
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
        # C-13's line cap needs a store to keep the rest: without one (or
        # when the store failed) the result is clamped as without C-13.
        if total <= self._max_chars:
            return self._stamp(result, total, total)
        logger.warning(
            "[TOOL_OUTPUT_CLAMP] tool=%s output of %d chars clamped to %d",
            getattr(result, "name", None),
            total,
            self._max_chars,
        )
        kept = flat[: self._max_chars]
        cut = result.model_copy(
            update={"content": kept + _notice(total, len(kept), self._honest)}
        )
        return self._stamp(cut, len(kept), total)

    def _stamp(self, result: ToolMessage, shown: int, total: int) -> ToolMessage:
        """``result`` with what the model was shown of it (honest only)."""
        if not self._honest:
            return result
        metadata = {
            **(result.response_metadata or {}),
            SHOWN_METADATA_KEY: shown_stamp(shown, total),
        }
        return result.model_copy(update={"response_metadata": metadata})

    def _stored(self, result: ToolMessage, request) -> ToolMessage:
        """Store-backed clamp: head + tail + handle instead of a hard cut."""
        if result.name == READ_TOOL_NAME:
            return result  # already a bounded page of a stored result
        flat = flatten_content(result.content)
        if flat is None:
            return result
        total = len(flat)
        # C-13: lines and bytes count the result as the tool returned it
        # (re-indented JSON has many more lines, all of them short).
        over_lines = self._workspace and over_workspace_cap(flat, total)
        oversized = total > self._max_chars or over_lines
        if not oversized and (
            self._store_min_chars is None or total < self._store_min_chars
        ):
            return self._stamp(result, total, total)
        outline = None
        config = getattr(getattr(request, "runtime", None), "config", None)
        try:
            if oversized:
                # Offsets in the notice and in read_tool_output count the
                # stored text, so the preview is cut from it too.
                flat, outline = readable(flat)
                total = len(flat)
                if total <= self._max_chars and not over_lines:
                    # Re-encoding brought it under the clamp (\uXXXX escapes
                    # become characters): the model gets all of it.
                    return self._stamp(
                        result.model_copy(update={"content": flat}), total, total
                    )
            handle = store_tool_message(self._context, result, flat, config)
        except Exception:
            logger.exception("[TOOL_OUTPUT_CLAMP] could not store tool output")
            return self._plain(result)
        metadata = {
            **(result.response_metadata or {}),
            HANDLE_METADATA_KEY: handle,
        }
        if not oversized:
            return self._stamp(
                result.model_copy(update={"response_metadata": metadata}), total, total
            )
        if self._workspace:
            return self._saved(result, flat, handle, metadata, outline)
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
            total, head, tail, handle, self._code_hint, outline, self._honest
        )
        return self._stamp(
            result.model_copy(
                update={"content": f"{shown}\n\n{notice}", "response_metadata": metadata}
            ),
            head + tail,
            total,
        )

    def _saved(
        self, result: ToolMessage, flat: str, handle: str, metadata: dict, outline: str | None
    ) -> ToolMessage:
        """C-13: head + tail of a result saved to the workspace, each bounded
        in characters and in lines, and the reader's way in."""
        total = len(flat)
        head_chars = int(self._preview_chars * 0.75)
        tail_chars = max(0, self._preview_chars - head_chars - 1_000)
        head = _first_lines(flat[:head_chars], WORKSPACE_HEAD_LINES)
        tail = (
            _last_lines(flat[total - tail_chars :], WORKSPACE_TAIL_LINES) if tail_chars else ""
        )
        if len(head) + len(tail) >= total:
            head, tail = flat, ""
        logger.warning(
            "[TOOL_OUTPUT_CLAMP] tool=%s output of %d chars saved as %s; %d+%d chars shown",
            result.name,
            total,
            handle,
            len(head),
            len(tail),
        )
        shown = head
        if tail:
            shown += f"\n\n[... {total - len(head) - len(tail)} characters omitted ...]\n\n{tail}"
        notice = _workspace_notice(
            total,
            line_count(flat) + sum(len(line) // 2_000 for line in flat.split("\n") if len(line) > 2_000),
            len(head),
            len(tail),
            handle,
            self._code_hint,
            outline,
        )
        return self._stamp(
            result.model_copy(
                update={"content": f"{shown}\n\n{notice}", "response_metadata": metadata}
            ),
            len(head) + len(tail),
            total,
        )


class ToolErrorCapMiddleware(ToolOutputClampMiddleware):
    """C-13: the workspace cap for a tool error written outside the clamp
    (the tool retry's failure message carries the exception text, which can
    be a whole response body). Placed outside the retry; a tool result that
    is not an error passes untouched. It offers no tool of its own: the
    clamp's reader reads what it saves (same store)."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.tools = []

    @staticmethod
    def _unsaved_error(result) -> bool:
        """An error the clamp has not handled: one it saved carries a handle,
        and saving its preview again would overwrite the full text."""
        return (
            isinstance(result, ToolMessage)
            and result.status == "error"
            and not (result.response_metadata or {}).get(HANDLE_METADATA_KEY)
        )

    def wrap_tool_call(self, request, handler):
        result = handler(request)
        if self._unsaved_error(result):
            return self._clamped(result, request)
        return result

    async def awrap_tool_call(self, request, handler):
        result = await handler(request)
        if self._unsaved_error(result):
            return await asyncio.to_thread(self._clamped, result, request)
        return result
