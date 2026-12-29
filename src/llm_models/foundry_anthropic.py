"""Native Anthropic (Claude) chat model over the ROK gateway's Foundry route.

Claude is **not served** on the Azure-OpenAI deployments path
(``/openai/deployments/{model}/chat/completions``) — requests there 404. The
gateway exposes it at ``/foundry/models/chat/completions`` speaking the native
Anthropic Messages schema: model-in-body, ``content`` blocks instead of
``choices``, ``thinking`` instead of ``reasoning_effort``.

``MsalChatLLM`` is subclassed purely to inherit credential parsing, the MSAL
token provider and the ``Ocp-Apim-Subscription-Key`` header — this gateway
requires BOTH that key and the bearer token. Every part of the request and
response is overridden.

Verified live against the gateway (``claude-sonnet-4-6``): tools, ``thinking``
and tools together, and the full tool_result round-trip all work — provided the
assistant's **signed** ``thinking`` blocks are replayed verbatim on later turns.
That is what ``ANTHROPIC_BLOCKS_KEY`` exists for: the raw blocks are stashed on
the AIMessage and re-sent instead of being rebuilt from text, because a
rebuilt thinking block has no signature and the API rejects it.

Two quirks of this route drive the request shape below. Both were re-verified
on 2026-09-14 against QA (``rokaigateway-nonprod``) and dev (``genai-api-q``),
on sonnet-4-5, sonnet-4-6, haiku-4-5 and opus-4-5:

* A **top-level** ``system`` field is silently discarded — the model never sees
  it. A system instruction sent that way is not obeyed, and its tokens are
  absent from ``usage.input_tokens`` (10 in, against 25 for the same text as a
  system turn). The gateway honours the system prompt only as a
  ``{"role": "system"}`` entry in ``messages``, which is what this client
  sends. That entry is a gateway affordance, not native Anthropic schema.
* ``cache_control`` is honoured only on blocks inside ``messages``. On a
  ``tools`` entry, or on the system turn's own block, it is dropped without
  error. That costs nothing, because Anthropic caches the whole prefix *ahead
  of* a marked block: one breakpoint on the first user turn covers the tools
  and the system prompt as well. See ``apply_cache_control``.

Byte-identical mirror of agentbuilder-be ``src/llm_models/foundry_anthropic.py``
(same convention as ``model_tiers.py`` next door). It lives in the template —
not in aos-multiplexer — because template source is re-copied on every app
build, so existing apps gain Claude support from a plain redeploy with no
base-image rebuild and no MULTIPLEXER_TOKEN. Keep the two copies in sync.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import os
import random
import re
import time
from typing import Any, Iterator

import requests
from aos_multiplexer.msal_provider import MsalChatLLM
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from src.llm_models.context_overflow import overflow_error, response_is_overflow

try:  # fix 15: the Multiplexer's retry hook; an older release records no retries
    from aos_multiplexer.msal_provider import notify_retry, run_manager_kwarg
except ImportError:  # pragma: no cover - version skew only

    def notify_retry(run_manager, attempt_number=1):
        return None

    def run_manager_kwarg(run_manager):
        return {}


logger = logging.getLogger(__name__)

# Thinking models take longer than chat; match the reasoning client's headroom.
_REQUEST_TIMEOUT_SECONDS = 300
# Streaming: connect timeout, then max silence BETWEEN chunks (not total).
# Anthropic SSE carries `ping` keepalives during long thinking, so a healthy
# stream never approaches this.
_STREAM_TIMEOUT_SECONDS = (30, 310)
# Kill switch for wire-level SSE ("stream": true) on the Foundry route. On by
# default since the gateway streaming fix of 2026-08-24: streamed bytes are
# what reset the LB idle timer that reaps a silent long call at ~230s/~300s.
_STREAM_ENV_FLAG = "FOUNDRY_ANTHROPIC_STREAM"
# Kill switch for prompt caching (the cache_control breakpoints). Off turns the
# markers off; nothing else about the request changes.
_CACHE_ENV_FLAG = "FOUNDRY_ANTHROPIC_CACHE"
# Kill switch for carrying the system prompt as a role="system" turn. Only
# reason to flip it: the gateway starts honouring top-level `system` again, at
# which point sending both would duplicate the prompt. Ops revert, no rebuild.
_SYSTEM_TURN_ENV_FLAG = "FOUNDRY_ANTHROPIC_SYSTEM_TURN"
# Gateway retry (plan 2.1): the same names and defaults as the multiplexer.
# At most ROCKGPT_RETRY_MAX_ATTEMPTS sends (1 disables retry) inside
# ROCKGPT_RETRY_BUDGET_S seconds, on 429/502/503/504 and connect failures,
# exponential backoff with jitter, Retry-After honoured. Every retry happens
# before the response is read, so never after a streamed byte.
_RETRY_ATTEMPTS_ENV = "ROCKGPT_RETRY_MAX_ATTEMPTS"
_RETRY_BUDGET_ENV = "ROCKGPT_RETRY_BUDGET_S"
_DEFAULT_RETRY_ATTEMPTS = 3
_DEFAULT_RETRY_BUDGET_S = 60.0
_RETRY_STATUSES = frozenset({429, 502, 503, 504})
_RETRY_BASE_DELAY_S = 1.0
_RETRY_MAX_DELAY_S = 20.0


def _env_enabled(flag: str) -> bool:
    """A default-on env switch: only an explicit falsey word turns it off."""
    return os.environ.get(flag, "true").strip().lower() not in (
        "false",
        "0",
        "no",
        "off",
    )


def _env_stream_enabled() -> bool:
    return _env_enabled(_STREAM_ENV_FLAG)


def _env_number(name: str, default: float, minimum: float) -> float:
    """A numeric env setting; a missing or invalid value is the default."""
    try:
        value = float(os.environ.get(name, "").strip())
    except ValueError:
        return default
    return value if value >= minimum else default


def _retry_after_seconds(response: Any) -> float | None:
    """``Retry-After`` in seconds (the delta form), else None."""
    headers = getattr(response, "headers", None) or {}
    try:
        raw = headers.get("Retry-After") or headers.get("retry-after")
    except AttributeError:
        return None
    try:
        return max(0.0, float(str(raw).strip())) if raw is not None else None
    except ValueError:
        return None


def _retry_delay(attempt: int, response: Any | None) -> float:
    """Wait before send ``attempt + 1``: Retry-After when given, else
    exponential backoff with full jitter."""
    hinted = _retry_after_seconds(response) if response is not None else None
    if hinted is not None:
        return hinted
    ceiling = min(_RETRY_MAX_DELAY_S, _RETRY_BASE_DELAY_S * (2 ** (attempt - 1)))
    return random.uniform(ceiling / 2, ceiling)


# Where the raw assistant content blocks are stashed on an AIMessage so the
# next turn can replay them verbatim (signatures included).
ANTHROPIC_BLOCKS_KEY = "anthropic_content_blocks"

_DEFAULT_FOUNDRY_PATH = "/foundry/models/chat/completions"

# Reasoning effort -> Anthropic thinking budget. Anthropic's floor is 1024;
# anything lower is rejected outright.
_EFFORT_BUDGET_TOKENS = {
    "minimal": 1024,
    "low": 2048,
    "medium": 4096,
    "high": 8192,
    "xhigh": 16384,
}
_DEFAULT_BUDGET_TOKENS = 4096

# max_tokens must exceed the thinking budget — it covers thinking *and* the
# visible reply, so leave room for an answer after the model finishes thinking.
_ANSWER_HEADROOM_TOKENS = 4096

# Ceiling asked for when the caller set none: the largest Claude maximum on the
# gateway (2026-11-11: sonnet-4-6, opus-4-6 and every 5.x model). Anthropic
# requires max_tokens, so "none" cannot be sent; a model with a smaller maximum
# (haiku-4-5, sonnet-4-5, opus-4-5: 64,000) answers 400 naming it, and the call
# is retried once at that figure.
_DEFAULT_MAX_TOKENS = 128_000
# "max_tokens: 128000 > 64000, which is the maximum allowed number of output
# tokens for claude-sonnet-4-5-20250929" -- the gateway's 400 for an over-stated
# ceiling.
_MAX_TOKENS_REJECTION = re.compile(r">\s*(\d+), which is the maximum allowed")

# Blocks that are echoed back verbatim rather than rebuilt. redacted_thinking is
# opaque ciphertext: never shown to the user, but dropping it breaks the
# signature chain on the following turn.
_REPLAYED_BLOCK_TYPES = {"thinking", "redacted_thinking"}

# Block types that may carry cache_control. A `thinking` block must never be
# marked — it is replayed verbatim and an added key would break its signature.
_CACHEABLE_BLOCK_TYPES = {"text", "tool_result", "image", "document"}
# Anthropic's hard ceiling: a 5th marked block is a 400, not a degraded cache.
_MAX_CACHE_BREAKPOINTS = 4
# Anthropic will not cache a prefix below ~1024 tokens (2048 on Haiku); it just
# declines silently. Characters are a cheap stand-in for a tokenizer we do not
# have here — ~4 chars/token, deliberately conservative, so the only cost of
# being wrong is a breakpoint the API ignores anyway.
_MIN_CACHEABLE_PREFIX_CHARS = 4096


def thinking_budget_for_effort(effort: str | None) -> int:
    """Anthropic thinking budget for a reasoning-effort label."""
    return _EFFORT_BUDGET_TOKENS.get(
        (effort or "").strip().lower(), _DEFAULT_BUDGET_TOKENS
    )


def effort_for_thinking_budget(budget: int) -> str:
    """The ``output_config.effort`` level a thinking budget stands for.

    Inverse of :func:`thinking_budget_for_effort`, so a profile's effort label
    reaches adaptive-thinking models unchanged (``minimal`` has no Anthropic
    level and becomes ``low``).
    """
    if budget >= _EFFORT_BUDGET_TOKENS["xhigh"]:
        return "xhigh"
    if budget >= _EFFORT_BUDGET_TOKENS["high"]:
        return "high"
    if budget >= _EFFORT_BUDGET_TOKENS["medium"]:
        return "medium"
    return "low"


# claude-<family>-<major>[-<minor>], ignoring any date suffix.
_CLAUDE_MODEL_RE = re.compile(
    r"claude-(opus|sonnet|haiku|fable|mythos)-(\d{1,2})(?:-(\d{1,2}))?(?!\d)"
)


def _claude_version(model: str | None) -> tuple[str, int, int] | None:
    """``(family, major, minor)`` of a Claude model id, or None if unrecognised."""
    match = _CLAUDE_MODEL_RE.search((model or "").lower())
    if not match:
        return None
    family, major, minor = match.groups()
    return family, int(major), int(minor or 0)


def uses_adaptive_thinking(model: str | None) -> bool:
    """Whether the model takes only adaptive thinking and no sampling params.

    Opus 4.7 onward, Sonnet/Haiku 5 onward and every Fable/Mythos reject
    ``thinking: {type: enabled, budget_tokens}`` and ``temperature`` with a
    400; depth is set by ``output_config.effort`` instead. Verified on the
    gateway 2026-10-30 for opus-5-5, opus-5, fable-5 and sonnet-5-5 (and that
    sonnet-4-6 / haiku-4-5 still take the budget form). Unrecognised ids keep
    the budget form.
    """
    version = _claude_version(model)
    if version is None:
        return False
    family, major, minor = version
    return family in {"fable", "mythos"} or (major, minor) >= (4, 7)


def rejects_forced_tool_choice(model: str | None) -> bool:
    """Whether ``tool_choice`` ``any``/``tool`` is a 400 for the model.

    True for Opus/Sonnet/Haiku 5.5 onward and Fable/Mythos 5.1 onward (on the
    gateway: 400 on opus-5-5 and sonnet-5-5, accepted on opus-5 and fable-5).
    """
    version = _claude_version(model)
    if version is None:
        return False
    family, major, minor = version
    floor = (5, 1) if family in {"fable", "mythos"} else (5, 5)
    return (major, minor) >= floor


def _content_to_text(content: Any) -> str:
    """Flatten LangChain message content (str or block list) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text") or "")
        return "".join(parts)
    return "" if content is None else str(content)


def _image_block_from_url_part(block: dict[str, Any]) -> dict[str, Any] | None:
    """Translate an OpenAI ``image_url`` part to an Anthropic image block.

    Only base64 data URIs convert: the Anthropic schema takes the bytes inline
    (``source.type = "base64"``) and the gateway will not fetch a remote URL on
    our behalf, so a plain https image_url has nothing to map to.
    """
    url = (block.get("image_url") or {}).get("url")
    if not isinstance(url, str) or not url.startswith("data:"):
        return None
    try:
        header, data = url.split(",", 1)
        media_type = header[len("data:") :].split(";", 1)[0]
    except ValueError:
        return None
    if not media_type.startswith("image/") or not data:
        return None
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media_type, "data": data},
    }


def _user_blocks(content: Any) -> list[dict[str, Any]]:
    """User-turn blocks for a message, preserving attached images.

    A plain string (the common case) becomes a single text block. A content-part
    list keeps consecutive text merged into ONE block — agent history routinely
    arrives pre-split into many small text blocks — with inlined images
    converted in place. Parts that convert to nothing are dropped rather than
    sent as broken blocks.
    """
    if not isinstance(content, list):
        return [{"type": "text", "text": _content_to_text(content)}]

    blocks: list[dict[str, Any]] = []
    pending_text: list[str] = []

    def _flush_text() -> None:
        if pending_text:
            blocks.append({"type": "text", "text": "".join(pending_text)})
            pending_text.clear()

    for block in content:
        if isinstance(block, str):
            pending_text.append(block)
        elif isinstance(block, dict) and block.get("type") == "image_url":
            image_block = _image_block_from_url_part(block)
            if image_block:
                _flush_text()
                blocks.append(image_block)
            else:
                logger.warning(
                    "Dropping non-base64 image part; Anthropic needs inline bytes"
                )
        elif isinstance(block, dict) and block.get("type") == "text":
            pending_text.append(block.get("text") or "")
    _flush_text()
    return blocks or [{"type": "text", "text": ""}]


def _clean_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop blocks the API rejects (empty text) while keeping the rest.

    Anthropic 400s on a text block whose text is empty, which happens routinely
    for an assistant turn that only called a tool.
    """
    cleaned: list[dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text" and not (block.get("text") or "").strip():
            continue
        cleaned.append(block)
    return cleaned


def _append_turn(
    turns: list[dict[str, Any]], role: str, blocks: list[dict[str, Any]]
) -> None:
    """Append blocks, merging into the previous turn when the role repeats.

    Anthropic requires strictly alternating user/assistant turns, so N tool
    results must arrive as N blocks inside ONE user turn, not N user turns.
    """
    blocks = _clean_blocks(blocks)
    if not blocks:
        return
    if turns and turns[-1]["role"] == role:
        turns[-1]["content"].extend(blocks)
        return
    turns.append({"role": role, "content": blocks})


def _call_id(call: Any) -> Any:
    return call.get("id") if isinstance(call, dict) else getattr(call, "id", None)


def _strip_orphaned_tool_calls(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Drop tool calls with no result, and results with no call.

    The equivalent of the multiplexer's ``_strip_orphaned_tool_calls`` for
    the OpenAI paths: an interrupted tool cycle (a stopped turn, a resumed
    checkpoint) leaves a ``tool_use`` without its ``tool_result`` -- or the
    reverse -- and Anthropic rejects either with a 400. An unanswered call is
    removed from ``tool_calls`` and from the stashed raw blocks (a signed
    thinking block stays); a message left with no call and no text goes.
    """
    cleaned: list[BaseMessage] = []
    declared: set[Any] = set()
    for index, msg in enumerate(messages):
        if isinstance(msg, ToolMessage):
            if msg.tool_call_id in declared:
                cleaned.append(msg)
            else:
                logger.warning("Dropping a tool result with no tool call: %s", msg.tool_call_id)
            continue
        declared = set()
        if not (isinstance(msg, AIMessage) and msg.tool_calls):
            cleaned.append(msg)
            continue
        answered: set[Any] = set()
        interrupted = False
        for later in messages[index + 1 :]:
            if not isinstance(later, ToolMessage):
                interrupted = True
                break
            answered.add(later.tool_call_id)
        # A reply that ends the list with no results yet is still in flight,
        # not orphaned (the converter is also used on such a list).
        orphaned = (
            {_call_id(c) for c in msg.tool_calls} - answered
            if interrupted or answered
            else set()
        )
        declared = {_call_id(c) for c in msg.tool_calls} - orphaned
        if not orphaned:
            cleaned.append(msg)
            continue
        logger.warning(
            "Stripping %d orphaned tool call(s) before sending to Claude: %s",
            len(orphaned),
            sorted(str(o) for o in orphaned),
        )
        kept = [c for c in msg.tool_calls if _call_id(c) not in orphaned]
        kwargs = dict(msg.additional_kwargs or {})
        stashed = kwargs.get(ANTHROPIC_BLOCKS_KEY)
        if isinstance(stashed, list):
            kwargs[ANTHROPIC_BLOCKS_KEY] = [
                block
                for block in stashed
                if not (
                    isinstance(block, dict)
                    and block.get("type") == "tool_use"
                    and block.get("id") in orphaned
                )
            ]
        if kept or _content_to_text(msg.content).strip():
            cleaned.append(
                msg.model_copy(update={"tool_calls": kept, "additional_kwargs": kwargs})
            )
    return cleaned


def to_anthropic_messages(
    messages: list[BaseMessage],
) -> tuple[str, list[dict[str, Any]]]:
    """Translate LangChain messages to ``(system, messages)`` Anthropic form."""
    system_parts: list[str] = []
    turns: list[dict[str, Any]] = []

    for msg in _strip_orphaned_tool_calls(messages):
        if isinstance(msg, SystemMessage):
            text = _content_to_text(msg.content).strip()
            if text:
                system_parts.append(text)
        elif isinstance(msg, ToolMessage):
            _append_turn(
                turns,
                "user",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": msg.tool_call_id,
                        "content": _content_to_text(msg.content) or "(no output)",
                    }
                ],
            )
        elif isinstance(msg, AIMessage):
            _append_turn(turns, "assistant", _assistant_blocks(msg))
        else:
            _append_turn(turns, "user", _anchored_user_blocks(msg))

    return "\n\n".join(system_parts), turns


#: additional_kwargs key on a user message (C-136, ITMLEDSI-9263, harness flag
#: handoff_cache_anchor): the message text starts with these fixed words. They
#: are sent as a block of their own, so a cache breakpoint can sit after them
#: and the prefix ahead of the varying text (tools, system turn, platform
#: context) is written to the cache where the next call can read it. The words
#: the model reads are the same; only the block boundary is new.
CACHE_ANCHOR_KEY = "aos_cache_anchor"
# Private mark on that block; _build_anthropic_payload always takes it off.
_ANCHOR_BLOCK_KEY = "_aos_cache_anchor"


def _anchored_user_blocks(msg: BaseMessage) -> list[dict[str, Any]]:
    """``_user_blocks``, with the fixed words of a marked message split off."""
    blocks = _user_blocks(msg.content)
    anchor = (msg.additional_kwargs or {}).get(CACHE_ANCHOR_KEY)
    if not isinstance(anchor, str) or not anchor.strip() or not blocks:
        return blocks
    first = blocks[0]
    text = first.get("text") if first.get("type") == "text" else None
    if not isinstance(text, str) or not text.startswith(anchor):
        return blocks
    rest = text[len(anchor) :]
    if not rest.strip():
        return blocks
    return [
        {"type": "text", "text": anchor, _ANCHOR_BLOCK_KEY: True},
        {"type": "text", "text": rest},
        *blocks[1:],
    ]


def _take_cache_anchors(payload: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    """Take the private anchor marks off the payload's blocks: the (turn
    index, block) of each, in order."""
    anchors: list[tuple[int, dict[str, Any]]] = []
    for index, turn in enumerate(payload.get("messages") or []):
        for block in turn.get("content") or []:
            if isinstance(block, dict) and block.pop(_ANCHOR_BLOCK_KEY, None):
                anchors.append((index, block))
    return anchors


def _assistant_blocks(msg: AIMessage) -> list[dict[str, Any]]:
    """Blocks for an assistant turn, preferring the stashed originals.

    Replaying the raw blocks preserves the thinking signature; rebuilding from
    text would drop it and the API rejects an unsigned thinking block on a
    thinking+tools conversation.
    """
    stashed = (msg.additional_kwargs or {}).get(ANTHROPIC_BLOCKS_KEY)
    if isinstance(stashed, list) and stashed:
        return [block for block in stashed if isinstance(block, dict)]

    blocks: list[dict[str, Any]] = []
    text = _content_to_text(msg.content)
    if text:
        blocks.append({"type": "text", "text": text})
    for call in msg.tool_calls or []:
        blocks.append(
            {
                "type": "tool_use",
                "id": call.get("id") or "",
                "name": call.get("name") or "",
                "input": call.get("args") or {},
            }
        )
    return blocks


def to_anthropic_tools(tools: Any) -> list[dict[str, Any]]:
    """Convert bound tools to Anthropic's ``{name, description, input_schema}``.

    ``bind_tools`` is inherited from MsalChatLLM, so tools arrive in OpenAI
    ``{"type": "function", "function": {...}}`` form; already-Anthropic dicts
    pass through so callers can hand-write one.
    """
    converted: list[dict[str, Any]] = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        if "input_schema" in tool and tool.get("name"):
            converted.append(tool)
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name")
        if not name:
            continue
        converted.append(
            {
                "name": name,
                "description": fn.get("description") or "",
                "input_schema": fn.get("parameters")
                or {"type": "object", "properties": {}},
            }
        )
    return converted


def to_anthropic_tool_choice(choice: Any) -> dict[str, Any] | None:
    """Map an OpenAI-style tool_choice to Anthropic's object form."""
    if choice is None:
        return None
    if isinstance(choice, dict):
        if choice.get("type") in {"auto", "any", "none", "tool"}:
            return choice
        fn = choice.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            return {"type": "tool", "name": fn["name"]}
        return None
    if isinstance(choice, str):
        normalized = choice.strip().lower()
        if normalized == "auto":
            return {"type": "auto"}
        if normalized in {"any", "required"}:
            return {"type": "any"}
        if normalized == "none":
            return {"type": "none"}
        return {"type": "tool", "name": choice}
    return None


def _last_cacheable_block(turn: dict[str, Any]) -> dict[str, Any] | None:
    """The block a breakpoint goes on: the turn's last cache-eligible block."""
    for block in reversed(turn.get("content") or []):
        if isinstance(block, dict) and block.get("type") in _CACHEABLE_BLOCK_TYPES:
            return block
    return None


def _prefix_size(payload: dict[str, Any], upto: int) -> int:
    """Rough character size of everything cached by a breakpoint at ``upto``.

    Anthropic's cache prefix runs tools -> system -> messages, so a breakpoint
    inside ``messages`` covers the tool schemas and the system turn too.
    """
    size = len(json.dumps(payload.get("tools") or []))
    for turn in payload.get("messages", [])[: upto + 1]:
        size += len(json.dumps(turn.get("content") or []))
    return size


def apply_cache_control(
    payload: dict[str, Any], anchors: list[tuple[int, dict[str, Any]]] = ()
) -> dict[str, Any]:
    """Mark prompt-cache breakpoints on the payload's user turns, in place.

    Two breakpoints, which is what Anthropic recommends and well inside the
    limit of four:

    * the **first** user turn — everything ahead of it (tool schemas, the
      system prompt, the opening instructions) is the static prefix that every
      iteration of an agent loop re-sends unchanged. Marking it keeps that
      prefix alive in the cache even as the conversation below grows.
    * the **last** user turn — extends the cache over the turns accumulated so
      far, so the *next* iteration reads them back instead of re-paying for
      them. On a single-turn call this is the same turn as above and only one
      breakpoint is written.

    The marks go on user turns only. Assistant turns are replayed verbatim to
    preserve signed ``thinking`` blocks (see ``ANTHROPIC_BLOCKS_KEY``), and
    adding a key to one of those would invalidate the signature.

    ``anchors``: blocks that end a fixed prefix inside a turn (C-136, see
    ``CACHE_ANCHOR_KEY``); each gets one more breakpoint, still at most four.
    """
    messages = payload.get("messages") or []
    user_turns = [
        index
        for index, turn in enumerate(messages)
        if turn.get("role") == "user"
    ]
    if not user_turns:
        return payload

    marked = 0
    for index in sorted({user_turns[0], user_turns[-1]}):
        if marked >= _MAX_CACHE_BREAKPOINTS:
            break
        block = _last_cacheable_block(messages[index])
        if block is None or "cache_control" in block:
            continue
        if _prefix_size(payload, index) < _MIN_CACHEABLE_PREFIX_CHARS:
            # Too small for Anthropic to cache; spending a breakpoint here
            # would only crowd out one that could pay for itself.
            continue
        block["cache_control"] = {"type": "ephemeral"}
        marked += 1
    _mark_anchors(payload, anchors)
    return payload


def _mark_anchors(
    payload: dict[str, Any], anchors: list[tuple[int, dict[str, Any]]]
) -> None:
    """C-136: one more breakpoint on each anchor block (earliest first), within
    the limit of four counted over the whole payload. Anthropic bills a token
    written to the cache once, so a breakpoint inside a prefix that is written
    anyway costs nothing when no later call reads it."""
    if not anchors:
        return
    messages = payload.get("messages") or []
    marked = sum(
        1
        for turn in messages
        for block in turn.get("content") or []
        if isinstance(block, dict) and "cache_control" in block
    )
    for index, block in anchors:
        if marked >= _MAX_CACHE_BREAKPOINTS:
            return
        if "cache_control" in block:
            continue
        if _anchor_prefix_size(payload, index, block) < _MIN_CACHEABLE_PREFIX_CHARS:
            continue
        block["cache_control"] = {"type": "ephemeral"}
        marked += 1


def _anchor_prefix_size(payload: dict[str, Any], index: int, anchor: dict[str, Any]) -> int:
    """Rough character size of the prefix a breakpoint on ``anchor`` caches."""
    size = _prefix_size(payload, index - 1)  # tools and the turns before it
    for block in (payload.get("messages") or [])[index].get("content") or []:
        size += len(json.dumps(block))
        if block is anchor:
            break
    return size


def build_usage_metadata(usage: Any) -> dict[str, Any] | None:
    """Anthropic ``usage`` -> LangChain ``usage_metadata``.

    Anthropic reports input/output tokens (and cache counters) rather than the
    OpenAI prompt/completion names, so this cannot reuse the chat-schema helper.
    Thinking tokens are billed inside ``output_tokens``; the API reports no
    separate reasoning counter, so none is surfaced.

    ``input_tokens`` is reported here **inclusive** of the cache counters, which
    Anthropic's raw ``usage`` is not: it counts only the uncached remainder, so
    a fully-cached 18k-token prompt arrives as ``input_tokens: 3`` alongside
    ``cache_read_input_tokens: 18033``. LangChain's contract — and the metrics
    pipeline downstream, which caps a span's cache reads at
    ``min(cache_read, input_tokens)`` before pricing them — both treat the
    cache counters as a *subset* of input. Passing the raw number through would
    therefore price 3 tokens of a cache hit instead of 18033 and under-report
    every cached call to near zero.
    """
    if not isinstance(usage, dict):
        return None

    def _count(key: str) -> int:
        try:
            return int(usage.get(key) or 0)
        except (TypeError, ValueError):
            return 0

    uncached = _count("input_tokens")
    output_tokens = _count("output_tokens")
    cache_read = _count("cache_read_input_tokens")
    cache_creation = _count("cache_creation_input_tokens")
    if not (uncached or output_tokens or cache_read or cache_creation):
        return None

    input_tokens = uncached + cache_read + cache_creation
    metadata: dict[str, Any] = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    details = {}
    if cache_read:
        details["cache_read"] = cache_read
    if cache_creation:
        # Surfaced as cache_write_tokens on the span; billed at a premium, so
        # it has to be visible rather than folded into plain input.
        details["cache_creation"] = cache_creation
    if details:
        metadata["input_token_details"] = details
    return metadata


def _split_anthropic_blocks(
    blocks: list[Any],
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Split Anthropic content blocks into (text, thinking, tool_calls).

    Unknown block types are ignored: the gateway may add new ones and an
    unparsed block must not fail the whole response.
    """
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "text":
            text_parts.append(block.get("text") or "")
        elif block_type == "thinking":
            thinking_parts.append(block.get("thinking") or "")
        elif block_type == "tool_use":
            tool_calls.append(
                {
                    "id": block.get("id") or "",
                    "name": block.get("name") or "",
                    "args": block.get("input") or {},
                    "type": "tool_call",
                }
            )
    return text_parts, thinking_parts, tool_calls


# Where _AnthropicStreamState records the raw text of a tool_use input that
# did not parse (plan item 20); never part of the replayed blocks.
_INVALID_INPUTS_KEY = "_invalid_tool_inputs"


def _split_invalid_tool_calls(
    data: dict[str, Any], blocks: list[Any], tool_calls: list[dict[str, Any]]
) -> tuple[list[Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Move tool calls whose input did not parse -- or that the output limit
    cut off (a tool_use that is the last block of a ``max_tokens`` stop) --
    out of ``tool_calls`` into LangChain's ``invalid_tool_calls``, and their
    tool_use blocks out of the replay blocks: a replayed tool_use with no
    tool_result would be rejected. Same rule as the multiplexer: never run
    such a call with ``{}`` or with arguments repaired from a fragment.
    """
    invalid_inputs = dict(data.get(_INVALID_INPUTS_KEY) or {})
    if data.get("stop_reason") == "max_tokens" and blocks:
        last = blocks[-1]
        if isinstance(last, dict) and last.get("type") == "tool_use":
            invalid_inputs.setdefault(
                last.get("id") or "",
                {"raw": json.dumps(last.get("input") or {}), "error": "cut off at the output limit"},
            )
    if not invalid_inputs:
        return blocks, tool_calls, []
    invalid = [
        {
            "id": call["id"],
            "name": call["name"],
            "args": invalid_inputs[call["id"]].get("raw") or "",
            "error": invalid_inputs[call["id"]].get("error"),
            "type": "invalid_tool_call",
        }
        for call in tool_calls
        if call["id"] in invalid_inputs
    ]
    valid = [call for call in tool_calls if call["id"] not in invalid_inputs]
    kept = [
        b for b in blocks
        if not (isinstance(b, dict) and b.get("type") == "tool_use" and (b.get("id") or "") in invalid_inputs)
    ]
    return kept, valid, invalid


def parse_anthropic_response(
    data: dict[str, Any], expose_reasoning: bool = False
) -> ChatResult:
    """Parse an Anthropic Messages response into a LangChain ChatResult."""
    blocks = data.get("content")
    if not isinstance(blocks, list):
        raise ValueError("No content blocks in Anthropic response")

    text_parts, thinking_parts, tool_calls = _split_anthropic_blocks(blocks)
    blocks, tool_calls, invalid_tool_calls = _split_invalid_tool_calls(data, blocks, tool_calls)

    # Stash the raw blocks so the next turn can replay signed thinking verbatim.
    additional_kwargs: dict[str, Any] = {ANTHROPIC_BLOCKS_KEY: blocks}
    reasoning = "".join(thinking_parts)
    if reasoning and expose_reasoning:
        # The key extract_reasoning (stream_events) reads: it feeds the SSE
        # 'thinking' frame and the persisted trace.
        additional_kwargs["reasoning_content"] = reasoning

    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    usage_metadata = build_usage_metadata(usage)
    message_kwargs: dict[str, Any] = {
        "content": "".join(text_parts),
        "tool_calls": tool_calls,
        "invalid_tool_calls": invalid_tool_calls,
        "additional_kwargs": additional_kwargs,
        "response_metadata": {
            "model_name": data.get("model") or "",
            "stop_reason": data.get("stop_reason") or "",
            # The provider's message id ("msg_..."), for the span's
            # gen_ai.response.id.
            "id": data.get("id") or "",
        },
    }
    if usage_metadata is not None:
        message_kwargs["usage_metadata"] = usage_metadata
    if data.get("stop_reason") == "max_tokens":
        # The multiplexer's marker for a reply that hit the output limit.
        message_kwargs["response_metadata"]["truncated"] = True
        message_kwargs["response_metadata"]["finish_reason"] = "length"

    return ChatResult(
        generations=[ChatGeneration(message=AIMessage(**message_kwargs))],
        llm_output={"token_usage": usage, "model_name": data.get("model") or ""},
    )


class _AnthropicStreamState:
    """Fold native Anthropic SSE events back into a full Messages response.

    The reconstruction must be exact — the accumulated blocks are what the
    next turn replays verbatim (``ANTHROPIC_BLOCKS_KEY``), and a signed
    ``thinking`` block whose text or ``signature`` was mis-assembled is
    rejected by the API on replay. ``apply`` returns ``("text"|"thinking",
    delta)`` for streamable deltas so callers can surface them live, or None.
    """

    def __init__(self) -> None:
        self.message: dict[str, Any] = {}
        self.blocks: list[dict[str, Any]] = []
        self.done = False
        # tool_use id -> {"raw", "error"} for an input that did not parse.
        self.invalid_inputs: dict[str, dict[str, Any]] = {}

    def _block(self, index: Any) -> dict[str, Any]:
        idx = index if isinstance(index, int) and index >= 0 else len(self.blocks)
        while len(self.blocks) <= idx:
            self.blocks.append({})
        return self.blocks[idx]

    def apply(self, obj: dict[str, Any]) -> tuple[str, str] | None:
        etype = obj.get("type")
        if etype == "message_start":
            self.message = dict(obj.get("message") or {})
        elif etype == "content_block_start":
            block = dict(obj.get("content_block") or {})
            if block.get("type") == "tool_use":
                block["_partial_json"] = ""
            self.blocks[self._block_index(obj)] = block
        elif etype == "content_block_delta":
            block = self._block(obj.get("index"))
            delta = obj.get("delta") or {}
            dtype = delta.get("type")
            if dtype == "text_delta":
                text = delta.get("text") or ""
                block["text"] = (block.get("text") or "") + text
                return ("text", text) if text else None
            if dtype == "thinking_delta":
                thinking = delta.get("thinking") or ""
                block["thinking"] = (block.get("thinking") or "") + thinking
                return ("thinking", thinking) if thinking else None
            if dtype == "signature_delta":
                block["signature"] = (block.get("signature") or "") + (
                    delta.get("signature") or ""
                )
            elif dtype == "input_json_delta":
                block["_partial_json"] = (block.get("_partial_json") or "") + (
                    delta.get("partial_json") or ""
                )
        elif etype == "content_block_stop":
            block = self._block(obj.get("index"))
            if "_partial_json" in block:
                raw = block.pop("_partial_json")
                if not block.get("input"):
                    try:
                        block["input"] = json.loads(raw) if raw else {}
                    except json.JSONDecodeError as exc:
                        # Never run it with {}: the call goes back to the
                        # model as an invalid tool call (plan item 20).
                        block["input"] = {}
                        self.invalid_inputs[block.get("id") or ""] = {"raw": raw, "error": str(exc)}
        elif etype == "message_delta":
            self.message.update(
                {k: v for k, v in (obj.get("delta") or {}).items() if v is not None}
            )
            usage = obj.get("usage")
            if isinstance(usage, dict):
                merged = dict(self.message.get("usage") or {})
                merged.update(usage)
                self.message["usage"] = merged
        elif etype == "message_stop":
            self.done = True
        elif etype == "error":
            detail = (obj.get("error") or {}).get("message") or obj
            raise RuntimeError(f"Foundry Anthropic stream error: {detail}")
        return None

    def _block_index(self, obj: dict[str, Any]) -> int:
        index = obj.get("index")
        if not (isinstance(index, int) and index >= 0):
            index = len(self.blocks)
        while len(self.blocks) <= index:
            self.blocks.append({})
        return index

    def result(self) -> dict[str, Any]:
        if not self.done:
            raise RuntimeError(
                "Foundry Anthropic stream ended without message_stop"
            )
        data = dict(self.message)
        data["content"] = self.blocks
        if self.invalid_inputs:
            data[_INVALID_INPUTS_KEY] = dict(self.invalid_inputs)
        return data


def _iter_sse_data(response: requests.Response) -> Iterator[dict[str, Any]]:
    """Yield each SSE ``data:`` payload as a parsed dict ([DONE] ends it)."""
    for raw in response.iter_lines(decode_unicode=True):
        if not raw or not raw.startswith("data:"):
            continue
        data = raw[5:].strip()
        if data == "[DONE]":
            return
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            logger.warning("Skipping unparseable SSE data line (%d bytes)", len(data))
            continue
        if isinstance(obj, dict):
            yield obj


class FoundryAnthropicChatLLM(MsalChatLLM):
    """Claude over the gateway's Foundry route, native Anthropic schema."""

    # 0 disables thinking; otherwise the Anthropic budget in tokens.
    thinking_budget_tokens: int = 0
    expose_reasoning: bool = False
    # Wire-level SSE transport. None = follow FOUNDRY_ANTHROPIC_STREAM
    # (default on). Streamed thinking/text deltas plus the route's `ping`
    # keepalives reset the LB idle timer that otherwise reaps a silent
    # long-thinking call at ~230s(QA)/~300s(dev).
    stream_transport: bool | None = None
    # cache_control breakpoints. None = follow FOUNDRY_ANTHROPIC_CACHE
    # (default on). Per-instance so a caller can opt one model out without
    # changing the environment for the whole process.
    prompt_cache: bool | None = None

    @property
    def _llm_type(self) -> str:
        return "foundry_anthropic_chat"

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        params = super()._get_ls_params(stop=stop, **kwargs)
        # BaseChatModel reports the configured temperature even when this
        # client's payload deliberately omits it for thinking models.
        if self.thinking_budget_tokens > 0 or self._adaptive_thinking():
            params.pop("ls_temperature", None)
        return params

    def _build_url(self) -> str:
        # Path is env-overridable so a gateway route change needs no rebuild.
        # No api-version query: this route is versioned by the gateway, not the
        # caller (unlike the Azure-OpenAI surface).
        path = os.getenv("FOUNDRY_CHAT_PATH", _DEFAULT_FOUNDRY_PATH)
        return f"{self.api_base.rstrip('/')}/{path.lstrip('/')}"

    def _resolved_max_tokens(self) -> int:
        """max_tokens must leave room for an answer *after* the thinking budget."""
        ceiling = self.max_tokens or _DEFAULT_MAX_TOKENS
        if self.thinking_budget_tokens <= 0:
            return ceiling
        return max(ceiling, self.thinking_budget_tokens + _ANSWER_HEADROOM_TOKENS)

    def _clamped_to_rejection(
        self, payload: dict[str, Any], response: requests.Response
    ) -> bool:
        """Lower ``max_tokens`` to the maximum a 400 named; True when it did."""
        match = _MAX_TOKENS_REJECTION.search(_error_message(response))
        if not match:
            return False
        ceiling = int(match.group(1))
        if not isinstance(payload.get("max_tokens"), int) or payload["max_tokens"] <= ceiling:
            return False
        logger.warning(
            "Foundry: max_tokens=%d is over the maximum of %s; retrying at %d",
            payload["max_tokens"],
            self.deployment_name,
            ceiling,
        )
        payload["max_tokens"] = ceiling
        thinking = payload.get("thinking") or {}
        budget = thinking.get("budget_tokens")
        if isinstance(budget, int) and budget >= ceiling:
            # The budget must stay below max_tokens, with room for an answer.
            thinking["budget_tokens"] = max(1024, ceiling - _ANSWER_HEADROOM_TOKENS)
        return True

    def _build_anthropic_payload(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        system, turns = to_anthropic_messages(messages)
        if system and self._use_system_turn():
            # NOT payload["system"]: the gateway drops a top-level system field
            # on the floor (see module docstring). As the leading message it is
            # both obeyed and counted — and it sits inside the cached prefix.
            turns = [
                {"role": "system", "content": [{"type": "text", "text": system}]},
                *turns,
            ]
        payload: dict[str, Any] = {
            # Model rides in the body on this route, not in the URL.
            "model": self.deployment_name,
            "max_tokens": self._resolved_max_tokens(),
            "messages": turns,
        }
        if system and not self._use_system_turn():
            payload["system"] = system
        if self._adaptive_thinking():
            # No temperature at all: these models 400 on it, thinking or not.
            if self.thinking_budget_tokens > 0:
                thinking: dict[str, Any] = {"type": "adaptive"}
                if self.expose_reasoning:
                    # Thinking text is omitted by default on these models.
                    thinking["display"] = "summarized"
                payload["thinking"] = thinking
                payload["output_config"] = {
                    "effort": effort_for_thinking_budget(self.thinking_budget_tokens)
                }
        elif self.thinking_budget_tokens > 0:
            payload["thinking"] = {
                "type": "enabled",
                "budget_tokens": self.thinking_budget_tokens,
            }
        else:
            # Anthropic rejects a custom temperature while thinking is enabled.
            payload["temperature"] = self.temperature
        if stop:
            payload["stop_sequences"] = stop
        tools = to_anthropic_tools(kwargs.get("tools"))
        if tools:
            payload["tools"] = tools
            tool_choice = to_anthropic_tool_choice(kwargs.get("tool_choice"))
            if (
                tool_choice
                and tool_choice.get("type") in {"any", "tool"}
                and rejects_forced_tool_choice(self.deployment_name)
            ):
                # The model 400s on a forced call; let it choose instead.
                tool_choice = {"type": "auto"}
            if tool_choice:
                payload["tool_choice"] = tool_choice
        # Always, so the private mark never reaches the API.
        anchors = _take_cache_anchors(payload)
        # Last, so the breakpoints see the tools they will be caching.
        if self._use_prompt_cache():
            apply_cache_control(payload, anchors=anchors)
        return payload

    def _use_wire_stream(self) -> bool:
        if self.stream_transport is not None:
            return bool(self.stream_transport)
        return _env_stream_enabled()

    def _use_prompt_cache(self) -> bool:
        if self.prompt_cache is not None:
            return bool(self.prompt_cache)
        return _env_enabled(_CACHE_ENV_FLAG)

    def _use_system_turn(self) -> bool:
        return _env_enabled(_SYSTEM_TURN_ENV_FLAG)

    def _adaptive_thinking(self) -> bool:
        return uses_adaptive_thinking(self.deployment_name)

    @staticmethod
    def _final_chunk_tool_call_chunks(message: AIMessage) -> list[dict[str, Any]]:
        """Tool-call chunks of the folded reply for the last streamed chunk.

        An invalid call (item 20) rides as a JSON string literal of its raw
        text: it parses to a str, so the merged message keeps it invalid
        instead of repairing the fragment (the multiplexer's rule).
        """
        valid = message.tool_calls or []
        return [
            {
                "name": tc.get("name"),
                "args": json.dumps(tc.get("args") or {}),
                "id": tc.get("id"),
                "index": index,
                "type": "tool_call_chunk",
            }
            for index, tc in enumerate(valid)
        ] + [
            {
                "name": tc.get("name"),
                "args": json.dumps(tc.get("args") or ""),
                "id": tc.get("id"),
                "index": len(valid) + index,
                "type": "tool_call_chunk",
            }
            for index, tc in enumerate(getattr(message, "invalid_tool_calls", None) or [])
        ]

    def _send_with_retry(
        self, payload: dict[str, Any], stream: bool, timeout: Any, run_manager: Any | None
    ) -> requests.Response:
        """One POST, retried on gateway unavailability (see _RETRY_STATUSES).

        Returns the last response; the caller's ``raise_for_status`` reports
        a status that is not retried or ran out of attempts. A connect
        failure is retried; a read timeout is not (the request was sent).
        """
        attempts = int(_env_number(_RETRY_ATTEMPTS_ENV, _DEFAULT_RETRY_ATTEMPTS, 1))
        budget = _env_number(_RETRY_BUDGET_ENV, _DEFAULT_RETRY_BUDGET_S, 0)
        started = time.monotonic()
        attempt = 1
        while True:
            try:
                response = requests.post(
                    self._build_url(),
                    headers=self._build_headers(),
                    json=payload,
                    verify=self.verify_ssl,
                    stream=stream,
                    timeout=timeout,
                )
            except (requests.ConnectionError, requests.exceptions.ConnectTimeout) as exc:
                if isinstance(exc, requests.ReadTimeout):
                    raise
                delay = _retry_delay(attempt, None)
                if attempt >= attempts or time.monotonic() - started + delay > budget:
                    raise
                logger.warning(
                    "Foundry connect failed for %s (%s); retry %d/%d in %.1fs",
                    self.deployment_name, type(exc).__name__, attempt, attempts - 1, delay,
                )
            else:
                if response.status_code not in _RETRY_STATUSES:
                    return response
                delay = _retry_delay(attempt, response)
                if attempt >= attempts or time.monotonic() - started + delay > budget:
                    return response
                logger.warning(
                    "Foundry HTTP %s for %s; retry %d/%d in %.1fs",
                    response.status_code, self.deployment_name, attempt, attempts - 1, delay,
                )
                close = getattr(response, "close", None)
                if callable(close):
                    close()
            notify_retry(run_manager, attempt)
            time.sleep(delay)
            attempt += 1

    def _raise_if_overflow(self, response: requests.Response) -> None:
        """Raise ``ContextWindowExceededError`` for a context-length rejection.

        Anthropic reports it as a plain ``invalid_request_error`` ("prompt is
        too long"), so it is recognised by message text
        (src/llm_models/context_overflow.py). Same text as raise_for_status.
        """
        if response.ok or not response_is_overflow(response):
            return
        logger.error(
            "FoundryAnthropicChatLLM HTTP %s for deployment %s: context window "
            "exceeded (%s); not resent",
            response.status_code,
            self.deployment_name,
            _error_message(response),
        )
        try:
            response.raise_for_status()
            message = f"{response.status_code} Client Error"
        except requests.HTTPError as exc:
            message = str(exc)
        raise overflow_error(response, message, model=self.deployment_name)

    def _post_anthropic(
        self,
        payload: dict[str, Any],
        stream: bool,
        run_manager: Any | None = None,
    ) -> requests.Response:
        """POST the payload; on 400/422 retry once without ``thinking``.

        Thinking unsupported for this deployment — degrade to a plain answer
        rather than failing the turn. Signed thinking blocks from earlier
        turns must go too: they are only valid alongside thinking.
        ``run_manager`` lets the run's callbacks record the retry (fix 15).
        """
        timeout = _STREAM_TIMEOUT_SECONDS if stream else _REQUEST_TIMEOUT_SECONDS
        response = self._send_with_retry(payload, stream, timeout, run_manager)
        # A prompt over the context window is final: the same prompt fails
        # the same way without thinking, so it is never resent (BE-2).
        self._raise_if_overflow(response)
        # Before the thinking retry: an over-stated ceiling is a 400 too, and
        # read as "thinking rejected" it would drop thinking for nothing.
        if response.status_code == 400 and self._clamped_to_rejection(payload, response):
            response = self._send_with_retry(payload, stream, timeout, run_manager)
            self._raise_if_overflow(response)
        if response.status_code in (400, 422) and "thinking" in payload:
            logger.warning(
                "Foundry rejected thinking (HTTP %s: %s) for %s; retrying without it",
                response.status_code,
                _error_message(response),
                self.deployment_name,
            )
            notify_retry(run_manager)
            payload.pop("thinking", None)
            payload.pop("output_config", None)
            if not self._adaptive_thinking():
                payload["temperature"] = self.temperature
            payload["messages"] = _strip_replayed_blocks(payload["messages"])
            response = self._send_with_retry(payload, stream, timeout, run_manager)
        if not response.ok:
            logger.error(
                "FoundryAnthropicChatLLM HTTP %s for deployment %s: %s",
                response.status_code,
                self.deployment_name,
                _error_message(response),
            )
        response.raise_for_status()
        return response

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        payload = self._build_anthropic_payload(messages, stop, kwargs)
        if not self._use_wire_stream():
            response = self._post_anthropic(
                payload, stream=False, **run_manager_kwarg(run_manager)
            )
            return parse_anthropic_response(response.json(), self.expose_reasoning)

        # Wire streaming even for invoke(): the deltas are discarded but their
        # arrival (and the route's pings) resets the LB idle timer, letting a
        # long thinking call outlive the gateway cap. The events are folded
        # back into a complete Messages response, so parsing — including the
        # signed thinking blocks stashed for replay — is unchanged.
        payload["stream"] = True
        response = self._post_anthropic(
            payload, stream=True, **run_manager_kwarg(run_manager)
        )
        if "text/event-stream" not in (response.headers.get("content-type") or ""):
            # A gateway that ignores "stream": true answers with plain JSON.
            return parse_anthropic_response(response.json(), self.expose_reasoning)
        state = _AnthropicStreamState()
        with response:
            for obj in _iter_sse_data(response):
                state.apply(obj)
                if state.done:
                    break
        return parse_anthropic_response(state.result(), self.expose_reasoning)

    # ------------------------------------------------------------------ #
    # Streaming. Thinking deltas ride in their OWN chunk
    # (additional_kwargs['reasoning_content']) — the key extract_reasoning
    # (stream_events) reads on on_chat_model_stream — and text deltas as
    # content chunks. Tool calls, usage and the raw blocks for signed-thinking
    # replay ride the LAST chunk, built from the folded final response, so
    # LangGraph reconstructs the AIMessage exactly as the buffered path would.
    # ------------------------------------------------------------------ #
    def _wire_stream_chunks(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None,
        kwargs: dict[str, Any],
        run_manager: Any | None = None,
    ) -> Iterator[ChatGenerationChunk]:
        payload = self._build_anthropic_payload(messages, stop, kwargs)
        payload["stream"] = True
        response = self._post_anthropic(
            payload, stream=True, **run_manager_kwarg(run_manager)
        )
        if "text/event-stream" not in (response.headers.get("content-type") or ""):
            yield from self._result_to_chunks(
                parse_anthropic_response(response.json(), self.expose_reasoning)
            )
            return
        streamed_text = streamed_reasoning = False
        state = _AnthropicStreamState()
        with response:
            for obj in _iter_sse_data(response):
                delta = state.apply(obj)
                if state.done:
                    break
                if delta is None:
                    continue
                kind, text = delta
                if kind == "text":
                    streamed_text = True
                    yield ChatGenerationChunk(message=AIMessageChunk(content=text))
                elif kind == "thinking" and self.expose_reasoning:
                    streamed_reasoning = True
                    yield ChatGenerationChunk(
                        message=AIMessageChunk(
                            content="",
                            additional_kwargs={"reasoning_content": text},
                        )
                    )
        result = parse_anthropic_response(state.result(), self.expose_reasoning)
        yield self._final_chunk(result, streamed_text, streamed_reasoning)

    def _final_chunk(
        self, result: ChatResult, streamed_text: bool, streamed_reasoning: bool
    ) -> ChatGenerationChunk:
        """Last chunk: tools, usage and replay blocks; text/reasoning only if
        no deltas carried them already (never both ways, or the merged
        message would double its content)."""
        message = result.generations[0].message
        additional_kwargs: dict[str, Any] = {
            ANTHROPIC_BLOCKS_KEY: message.additional_kwargs.get(
                ANTHROPIC_BLOCKS_KEY, []
            )
        }
        reasoning = message.additional_kwargs.get("reasoning_content")
        if reasoning and not streamed_reasoning:
            additional_kwargs["reasoning_content"] = reasoning
        return ChatGenerationChunk(
            message=AIMessageChunk(
                content="" if streamed_text else (message.content or ""),
                additional_kwargs=additional_kwargs,
                tool_call_chunks=self._final_chunk_tool_call_chunks(message),
                usage_metadata=getattr(message, "usage_metadata", None),
                # Only this chunk carries it, so the merged message keeps
                # stop_reason / id intact on a streamed call too.
                response_metadata=message.response_metadata,
            )
        )

    def _result_to_chunks(self, result: ChatResult) -> list[ChatGenerationChunk]:
        """Buffered fallback: re-emit a full result as reasoning + final chunk."""
        chunks: list[ChatGenerationChunk] = []
        reasoning = result.generations[0].message.additional_kwargs.get(
            "reasoning_content"
        )
        if reasoning:
            chunks.append(
                ChatGenerationChunk(
                    message=AIMessageChunk(
                        content="",
                        additional_kwargs={"reasoning_content": reasoning},
                    )
                )
            )
        chunks.append(
            self._final_chunk(result, streamed_text=False, streamed_reasoning=True)
        )
        return chunks

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ):
        if self._use_wire_stream():
            chunks: Iterator[ChatGenerationChunk] = self._wire_stream_chunks(
                messages, stop, kwargs, **run_manager_kwarg(run_manager)
            )
        else:
            chunks = iter(
                self._result_to_chunks(
                    self._generate(messages, stop, run_manager, **kwargs)
                )
            )
        for chunk in chunks:
            if run_manager is not None:
                run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ):
        loop = asyncio.get_running_loop()
        # Executor threads start with an empty context; run each step in the
        # caller's so _build_headers sees its gateway attribution (x-rok-*).
        ctx = contextvars.copy_context()
        # The executor thread cannot await, so hand it the sync twin: that is
        # what lets a retry inside the blocking call reach the callbacks.
        sync_manager = getattr(run_manager, "get_sync", lambda: run_manager)()
        if self._use_wire_stream():
            # Drive the blocking SSE iterator from the executor one chunk at a
            # time so deltas surface as they arrive instead of after the call.
            gen = self._wire_stream_chunks(
                messages, stop, kwargs, **run_manager_kwarg(sync_manager)
            )
            sentinel = object()
            while True:
                chunk = await loop.run_in_executor(None, ctx.run, next, gen, sentinel)
                if chunk is sentinel:
                    break
                if run_manager is not None:
                    await run_manager.on_llm_new_token(chunk.text, chunk=chunk)
                yield chunk
            return
        result = await loop.run_in_executor(
            None, ctx.run, lambda: self._generate(messages, stop, sync_manager, **kwargs)
        )
        for chunk in self._result_to_chunks(result):
            if run_manager is not None:
                await run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk


def _error_message(response: requests.Response) -> str:
    """The API's ``error.message`` from a failed response, capped in length.

    Only that field, never the raw body: the message names the rejected
    parameter ("`temperature` is deprecated for this model"), while the rest
    of a body may echo user content.
    """
    try:
        error = response.json().get("error")
        message = error.get("message") if isinstance(error, dict) else None
    except Exception:
        message = None
    return str(message)[:300] if message else "(no error message)"


def _strip_replayed_blocks(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove thinking blocks so a retry without ``thinking`` stays valid."""
    stripped: list[dict[str, Any]] = []
    for turn in turns:
        content = [
            block
            for block in turn.get("content", [])
            if not (
                isinstance(block, dict)
                and block.get("type") in _REPLAYED_BLOCK_TYPES
            )
        ]
        if content:
            stripped.append({**turn, "content": content})
    return stripped
