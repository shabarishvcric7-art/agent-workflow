# Source: agentbuilder-be src/engine/tool_result_store.py -- a separate copy
# (logger import differs; the app passes its own Redis client and its own key
# prefix, app.py _app_tool_result_store; without one, results are kept in the
# app's process only).
"""Per-conversation store for large tool results (token-efficiency plan P1-1).

A result above the clamp is kept in full here; the model sees a preview and
a handle and reads the rest with ``read_tool_output`` (the Deep Agents /
Claude Code spill-to-file pattern). Results that context editing later
clears (P1-2) can be re-read the same way.

Storage: Redis key ``aos:toolres:{thread_id}:{handle}`` (the handle is the
tool_call_id when it is a plain identifier), zlib-compressed, TTL 24 h
(``TOOL_RESULT_STORE_TTL_SECONDS``), on the agent interaction Redis DB (7,
the DB whose keys already carry a 24 h TTL). An in-process LRU, bounded by
total size, always holds a copy: it serves reads within the turn without a
round trip and is the fallback while Redis is down.

JSON written on a few very long lines (what most MCP tools return) is stored
re-indented, so a page ends on field boundaries and ``query`` returns the
matching fields instead of the whole payload.

Scope is the LangGraph ``thread_id`` from the run config -- never a value the
model supplies -- so a handle from one conversation cannot read another's
results.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
import zlib
from collections import OrderedDict
from typing import Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.prebuilt.tool_node import ToolRuntime


logger = logging.getLogger(__name__)

KEY_PREFIX = "aos:toolres:"
TTL_SECONDS = 24 * 60 * 60
HANDLE_METADATA_KEY = "aos_toolres_handle"
READ_TOOL_NAME = "read_tool_output"
DEFAULT_READ_LENGTH = 8_000
MAX_READ_LENGTH = 16_000
#: Largest single result kept (chars). Above it the tail is dropped.
MAX_STORED_CHARS = 5_000_000
#: Per process. Small on purpose: the pods run close to their memory limit
#: and Redis holds the durable copy.
_LRU_MAX_CHARS = 8_000_000
_REDIS_RETRY_AFTER = 60.0
_COMPRESSED_PREFIX = b"z1:"
#: JSON whose lines average more than this is stored re-indented.
_REFORMAT_AVG_LINE_CHARS = 1_000
#: Larger text is not parsed (the parsed form costs several times its size in
#: memory): it is stored as it came and searched by window.
_PARSE_MAX_CHARS = 2_000_000
#: A matching line longer than this is returned as a window around the match.
_MATCH_LINE_CHARS = 600
_OUTLINE_MAX_CHARS = 800

_HANDLE_OK = re.compile(r"[A-Za-z0-9_\-]{1,80}")


def handle_for(tool_call_id: str | None) -> str:
    """The model-facing handle for a tool call's stored result."""
    if tool_call_id and _HANDLE_OK.fullmatch(tool_call_id):
        return tool_call_id
    seed = tool_call_id or uuid.uuid4().hex
    return "h" + hashlib.sha1(seed.encode("utf-8", "replace")).hexdigest()[:16]


def scope_from_config(config: Any, fallback: str) -> str:
    """The conversation scope (thread_id) of a run, or ``fallback``."""
    try:
        configurable = (config or {}).get("configurable") or {}
        thread_id = configurable.get("thread_id")
    except Exception:
        thread_id = None
    return str(thread_id) if thread_id else fallback


def ttl_seconds() -> int:
    """Lifetime of a stored result; ``TOOL_RESULT_STORE_TTL_SECONDS`` overrides."""
    try:
        value = int(os.getenv("TOOL_RESULT_STORE_TTL_SECONDS", ""))
    except ValueError:
        return TTL_SECONDS
    return value if value > 0 else TTL_SECONDS


def describe_json(data: Any, depth: int = 2, max_keys: int = 12) -> str:
    """The shape of parsed JSON in a few words: keys, array lengths, types."""
    if isinstance(data, dict):
        if depth <= 0:
            return f"object with {len(data)} keys"
        keys = list(data)
        shown = ", ".join(
            f"{str(key)[:40]}: {describe_json(data[key], depth - 1, max_keys)}"
            for key in keys[:max_keys]
        )
        more = f", ... {len(keys) - max_keys} more keys" if len(keys) > max_keys else ""
        return f"object {{{shown}{more}}}"
    if isinstance(data, list):
        if not data:
            return "empty array"
        if depth <= 0:
            return f"array of {len(data)} items"
        return (
            f"array of {len(data)} items, the first: "
            f"{describe_json(data[0], depth - 1, max_keys)}"
        )
    if isinstance(data, str):
        return f"string of {len(data)} characters" if len(data) > 80 else "string"
    if isinstance(data, bool):
        return "boolean"
    if data is None:
        return "null"
    return "number"


def readable(text: str) -> tuple[str, str | None]:
    """``text`` as it is stored and paged, and an outline when it is JSON.

    JSON on long lines is re-indented (same data, so ``json.loads`` of the
    stored text gives the same value); anything else is returned unchanged.
    """
    if len(text) > _PARSE_MAX_CHARS or text.lstrip()[:1] not in ("{", "["):
        return text, None
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return text, None
    outline = describe_json(data)
    if len(outline) > _OUTLINE_MAX_CHARS:
        outline = outline[:_OUTLINE_MAX_CHARS] + " ..."
    if not _encodable(outline):
        outline = None
    if len(text) / (text.count("\n") + 1) <= _REFORMAT_AVG_LINE_CHARS:
        return text, outline
    try:
        pretty = json.dumps(data, indent=1, ensure_ascii=False)
    except (ValueError, RecursionError):
        return text, outline
    if len(pretty) > MAX_STORED_CHARS:
        return text, outline  # indentation must never cost the tail
    if not _encodable(pretty):
        return text, outline
    return pretty, outline


def _encodable(text: str) -> bool:
    """False for text holding a lone surrogate. JSON can carry one as an
    escape (``\\udcff``); parsed and written back unescaped it is a character
    that neither the model request nor the checkpoint can encode."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def flatten_content(content: Any) -> str | None:
    """Text of a ToolMessage content (str or blocks); None for other shapes."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                text = block.get("text")
                parts.append(text if isinstance(text, str) else str(block))
            else:
                parts.append(str(block))
        return "\n".join(p for p in parts if p)
    return None


class ToolResultStore:
    """Redis-backed store with an in-process LRU copy and fallback.

    ``redis_factory`` returns a client that does not decode responses; None
    keeps results in this process only. ``key_prefix`` replaces ``KEY_PREFIX``
    (the app keys its results under its own prefix: apps share a Redis host
    and number their conversations from 1).
    """

    def __init__(self, redis_factory=None, key_prefix: str | None = None) -> None:
        self._redis_factory = redis_factory
        self._key_prefix = key_prefix or KEY_PREFIX
        self._redis = None
        self._redis_down_until = 0.0
        self._lru: OrderedDict[str, str] = OrderedDict()
        self._lru_chars = 0
        self._lock = threading.Lock()

    def key(self, scope: str, handle: str) -> str:
        return f"{self._key_prefix}{scope}:{handle}"

    # ------------------------------------------------------------ redis
    def _client(self):
        if self._redis_factory is None or time.monotonic() < self._redis_down_until:
            return None
        if self._redis is None:
            try:
                self._redis = self._redis_factory()
            except Exception as exc:
                self._mark_down(exc)
                return None
        return self._redis

    def _mark_down(self, exc: Exception) -> None:
        logger.warning(
            "[TOOL_RESULT_STORE] Redis unavailable (%s); using in-process store",
            type(exc).__name__,
        )
        self._redis_down_until = time.monotonic() + _REDIS_RETRY_AFTER

    # -------------------------------------------------------------- lru
    def _lru_put(self, key: str, value: str) -> None:
        with self._lock:
            old = self._lru.pop(key, None)
            if old is not None:
                self._lru_chars -= len(old)
            self._lru[key] = value
            self._lru_chars += len(value)
            while self._lru_chars > _LRU_MAX_CHARS and len(self._lru) > 1:
                _, evicted = self._lru.popitem(last=False)
                self._lru_chars -= len(evicted)

    def _lru_get(self, key: str) -> str | None:
        with self._lock:
            value = self._lru.get(key)
            if value is not None:
                self._lru.move_to_end(key)
            return value

    # ------------------------------------------------------------ public
    def put(self, scope: str, handle: str, content: str) -> None:
        if len(content) > MAX_STORED_CHARS:
            content = content[:MAX_STORED_CHARS] + (
                f"\n[stored output cut at {MAX_STORED_CHARS} characters]"
            )
        key = self.key(scope, handle)
        self._lru_put(key, content)
        client = self._client()
        if client is None:
            return
        try:
            packed = _COMPRESSED_PREFIX + zlib.compress(content.encode("utf-8", "replace"))
            client.set(key, packed, ex=ttl_seconds())
        except Exception as exc:
            self._mark_down(exc)

    @staticmethod
    def _unpacked(raw: Any) -> str | None:
        if raw is None or isinstance(raw, str):
            return raw
        if raw.startswith(_COMPRESSED_PREFIX):
            raw = zlib.decompress(raw[len(_COMPRESSED_PREFIX) :])
        # Bytes without the prefix were written before values were compressed.
        return raw.decode("utf-8", "replace")

    def get(self, scope: str, handle: str) -> str | None:
        key = self.key(scope, handle)
        value = self._lru_get(key)
        if value is not None:
            return value
        client = self._client()
        if client is None:
            return None
        try:
            raw = client.get(key)
        except Exception as exc:
            self._mark_down(exc)
            return None
        try:
            value = self._unpacked(raw)
        except Exception:
            logger.warning("[TOOL_RESULT_STORE] unreadable value at %s", key)
            return None
        if value is not None:
            self._lru_put(key, value)
        return value


_shared_store: ToolResultStore | None = None
_shared_lock = threading.Lock()


def shared_store() -> ToolResultStore:
    """One store per process (one Redis pool, one LRU)."""
    global _shared_store
    with _shared_lock:
        if _shared_store is None:
            _shared_store = ToolResultStore()
        return _shared_store


class ToolResultContext:
    """What the clamp, the reader tool and the ref resolver share per agent."""

    def __init__(self, store: ToolResultStore | None = None) -> None:
        self.store = store or shared_store()
        # Scope for runs without a thread_id (previews): unique per agent build.
        self.fallback_scope = f"adhoc-{uuid.uuid4().hex}"

    def scope(self, config: Any) -> str:
        return scope_from_config(config, self.fallback_scope)


# --------------------------------------------------------------------------
# read_tool_output
# --------------------------------------------------------------------------

READ_TOOL_DESCRIPTION = (
    "Read a tool result that was too large to show in full (or was cleared "
    "from context). Pass the handle quoted in that result. Returns `length` "
    "characters starting at `offset`. With `query`, returns only the lines "
    "containing that text (case-insensitive), each prefixed with @ and its "
    "character offset in the stored output, so you can read around a match "
    "with `offset`. Prefer `query` to paging through everything."
)


def _matching_lines(content: str, query: str) -> list[str]:
    """``@offset: line`` for every line containing ``query``; a very long
    line is cut to a window around the match."""
    needle = query.lower()
    matches: list[str] = []
    position = 0
    for line in content.split("\n"):
        found = line.lower().find(needle)
        if found >= 0:
            if len(line) <= _MATCH_LINE_CHARS:
                matches.append(f"@{position}: {line.rstrip()}")
            else:
                start = max(0, found - _MATCH_LINE_CHARS // 2)
                end = min(len(line), start + _MATCH_LINE_CHARS)
                matches.append(
                    f"@{position + start}: {'...' if start else ''}"
                    f"{line[start:end]}{'...' if end < len(line) else ''}"
                )
        position += len(line) + 1
    return matches


def read_stored_output(
    context: ToolResultContext,
    scope: str,
    handle: str,
    offset: int = 0,
    length: int = DEFAULT_READ_LENGTH,
    query: str | None = None,
    max_length: int = MAX_READ_LENGTH,
) -> str:
    handle = (handle or "").strip().strip('"').strip("'")
    # Handles are plain identifiers (handle_for); anything else, a ":" above
    # all, could name a key outside this scope.
    content = context.store.get(scope, handle) if _HANDLE_OK.fullmatch(handle) else None
    if content is None:
        return (
            f"No stored output for handle '{handle}' in this conversation (it may "
            "have expired after 24 hours). Do not retry this handle."
        )
    if query:
        matches = _matching_lines(content, query)
        if not matches:
            return f"[{READ_TOOL_NAME} {handle}: no line contains {query!r}]"
        content = "\n".join(matches)
    try:
        offset = max(0, int(offset or 0))
    except (TypeError, ValueError):
        offset = 0
    try:
        length = int(length or DEFAULT_READ_LENGTH)
    except (TypeError, ValueError):
        length = DEFAULT_READ_LENGTH
    length = max(1, min(length, max_length))
    total = len(content)
    end = min(total, offset + length)
    if query:
        more = (
            f"More matches: call again with the same query and offset={end}."
            if end < total
            else "End of matches."
        )
        return (
            f"[{READ_TOOL_NAME} {handle}: {len(matches)} lines contain {query!r}; "
            f"characters {offset}-{end} of {total} of that list. The number after "
            "@ is the line's character offset in the stored output: to read "
            f"around a match, call again without query and with that offset. {more}]"
            f"\n{content[offset:end]}"
        )
    tail = (
        f"More: call again with offset={end}."
        if end < total
        else "End of output."
    )
    return (
        f"[{READ_TOOL_NAME} {handle}: output, characters {offset}-{end} of "
        f"{total}. {tail}]\n{content[offset:end]}"
    )


def make_read_tool(
    context: ToolResultContext, *, max_length: int | None = None
) -> StructuredTool:
    """The ``read_tool_output`` tool bound to one agent's result context.
    ``max_length``: the most one call returns (default ``MAX_READ_LENGTH``;
    the workflow supervisor's reader passes a larger one)."""
    cap = max_length if max_length and max_length > 0 else MAX_READ_LENGTH

    def read_tool_output(
        handle: str,
        offset: int = 0,
        length: int = DEFAULT_READ_LENGTH,
        query: str | None = None,
        runtime: ToolRuntime = None,  # injected; never in the model's schema
    ) -> str:
        scope = context.scope(getattr(runtime, "config", None))
        return read_stored_output(context, scope, handle, offset, length, query, cap)

    return StructuredTool.from_function(
        func=read_tool_output,
        name=READ_TOOL_NAME,
        description=READ_TOOL_DESCRIPTION,
    )


def store_tool_message(
    context: ToolResultContext, result: ToolMessage, text: str, config: Any
) -> str:
    """Store ``text`` for ``result``; returns the handle."""
    handle = handle_for(getattr(result, "tool_call_id", None))
    context.store.put(context.scope(config), handle, text)
    return handle
