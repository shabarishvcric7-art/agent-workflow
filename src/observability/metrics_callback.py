"""Per-run LangChain callback that records agent traces, spans, and usage.

One ``AosMetricsCallback`` instance per run — NEVER a singleton, and NEVER
attached at model-constructor level (invoke-config only, to avoid double
counting). Fail-open by design: ``raise_error = False`` and every handler body
is wrapped in try/except so a metrics bug can never break a chat/agent run.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import time
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Callable, Optional

from langchain_core.callbacks import BaseCallbackHandler

from src.observability import cost_engine, model_catalog_cache, otlp_emitter
from src.observability.context import RunContext
from src.observability.kg_tool_spans import annotate_kg_span, is_kg_tool
from src.observability.message_preview import (
    call_part,
    fit_messages,
    load_messages,
    message as chat_message,
    result_part,
    text_message,
    text_part,
)
from src.observability.metrics_writer import metrics_writer

logger = logging.getLogger(__name__)

# Error text, and attributes a recorded (standalone app) run carries in.
PREVIEW_CHARS = 2000
# What a message keeps of its labels, which the model or the client chose: a
# role or finish reason, then a tool's name or a call's id.
_LABEL_CHARS = 64
_NAME_CHARS = 256


def _content_cap() -> int:
    """AGENTOS_SPAN_CONTENT_CHARS: the most of one prompt, answer, tool call or
    tool result a span keeps (default 1,000,000).

    Evals replay and re-judge a run from its spans, and the collector receives
    the prompt as the model got it, so the prompt and the model response are
    stored whole. The default sits above the largest prompt a model's context
    window takes (about 250k tokens), so it never cuts a prompt; it only guards
    against a runaway tool result. The cap is per text: a chat span also
    carries its answer, system instructions and tool definitions, so the
    exporter cuts a span still over the collector's request limit to fit
    (otlp_convert.fit_span). Errors keep PREVIEW_CHARS.
    """
    try:
        value = int(os.getenv("AGENTOS_SPAN_CONTENT_CHARS") or 1_000_000)
    except (TypeError, ValueError):
        return 1_000_000
    return value if value > 0 else 1_000_000


CONTENT_CHARS = _content_cap()

# LangGraph plumbing nodes that would only add noise to the span tree.
IGNORE_NODES = {"__start__", "__end__", "model", "tools", "agent", "_write"}
IGNORE_NAME_PREFIXES = (
    "ChannelWrite",
    "Branch",
    "RunnableSequence",
    "RunnableLambda",
    "_",
)
# langchain 1.x create_agent middleware hooks run as graph nodes named
# "<X>Middleware.<hook>" — 0-1ms plumbing, never worth a span.
IGNORE_NAME_SUBSTRINGS = ("Middleware.",)
IGNORE_NAME_SUFFIXES = (
    ".before_agent",
    ".before_model",
    ".after_model",
    ".after_agent",
    ".wrap_model_call",
    ".wrap_tool_call",
)

_USAGE_KEYS = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "reasoning_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
)

# gen_ai.provider.name (OTel semconv) for LangChain's provider label, which is
# the model class name lowercased ("reasoningresponseschatllm"). The contract
# names ROKAI-served OpenAI models "azure.ai.openai", not "openai"; Anthropic
# models keep the vendor name, which is also what the pricing catalog uses.
_PROVIDER_BY_CLASS = {
    "reasoningresponseschatllm": "azure.ai.openai",
    "reasoningmsalchatllm": "azure.ai.openai",
    "msalchatllm": "azure.ai.openai",
    "azurechatopenai": "azure.ai.openai",
    "azure_openai": "azure.ai.openai",
    "azure": "azure.ai.openai",
    "foundryanthropicchatllm": "anthropic",
    "chatanthropic": "anthropic",
    "anthropic": "anthropic",
    "chatopenai": "openai",
    "openai": "openai",
    "chatdeepseek": "deepseek",
    "deepseek": "deepseek",
}
_OPENAI_MODEL = re.compile(r"^(gpt|o[1-9])")
_HANDOFF_PREFIX = "transfer_to_"
_TRANSFER_BACK_PREFIX = "transfer_back_to_"
# Span kinds the on_tool_* callbacks record. A handoff is a transfer tool call,
# but it is routing between agents, not a tool the agent chose to use.
_TOOL_LIKE_KINDS = ("tool", "handoff")

#: Span attributes that hold prompt content, not identity: withheld wherever
#: previews are (capture_previews=False runs, OTLP without previews, the
#: metrics API).
CONTENT_ATTRIBUTES = frozenset(
    {"system_instructions", "tool_definitions", "guardrail_reason"}
)

# The LangChain custom event GuardianMiddleware / ToolAuthorizationMiddleware
# dispatch once per audited tool-call decision (src.engine.guardian
# GUARDRAIL_DECISION_EVENT; a test keeps the two names equal). Each one becomes
# a "guardrail" span, exported to the collector at once.
GUARDRAIL_DECISION_EVENT = "guardrail_decision"
# Payload fields copied onto the span as guardrail_<field> attributes. Flat
# scalars and string lists only: a published app's recorded run is replayed
# through _recorded_attributes, which drops anything nested.
_GUARDRAIL_FIELDS = (
    "outcome",
    "blocked",
    "decision",
    "would_decision",
    "mode",
    "note",
    "policy",
    "policy_tag",
    "implicit",
    "layer",
    "risk",
    "risk_source",
    "risk_guessed",
    "policy_basis",
    "labels",
    "judge_kind",
    "judge_ms",
    "reason_code",
    "reason",
    "args_sha256",
)


def canonical_provider(ls_provider: Any, model: Any) -> Optional[str]:
    """The provider a dashboard can filter on, never an internal class name."""
    raw = str(ls_provider or "").strip().lower()
    if raw in _PROVIDER_BY_CLASS:
        return _PROVIDER_BY_CLASS[raw]
    name = str(model or "").strip().lower()
    if "claude" in name:
        return "anthropic"
    if "deepseek" in name:
        return "deepseek"
    if _OPENAI_MODEL.match(name):
        return "azure.ai.openai"
    for key, value in _PROVIDER_BY_CLASS.items():
        if key in raw:
            return value
    return raw or None


def _is_command_routing(error: Any) -> bool:
    """A LangGraph handoff, not a failure.

    A supervisor hands off by raising ``ParentCommand`` so the parent graph
    routes to the sub-agent. LangChain reports that raise as a chain error,
    which marked every handoff span ``error`` and stored the whole
    ``Command(update={...})`` -- messages, DB hostnames and usernames included
    -- in the error column (fixes 11/12).
    """
    if error is None:
        return False
    if type(error).__name__ == "ParentCommand":
        return True
    try:
        return str(error).lstrip().startswith("Command(")
    except Exception:
        return False


def _handoff_key(name: Any) -> str:
    """langgraph_supervisor's tool-name form of an agent name."""
    return re.sub(r"\s+", "_", str(name or "").strip()).lower()


def _handoff_target(name: Any, mcp_server: Any = None) -> Optional[str]:
    """The agent a ``transfer_to_*`` / ``transfer_back_to_*`` call hands control to.

    None for an ordinary tool. A tool an MCP server exposes is never a
    handoff, however it is named: the transfer tools belong to the supervisor
    framework, so a user-built ``transfer_to_savings_account`` stays a tool.
    The target comes back in tool-name form (see ``_handoff_key``).
    """
    if mcp_server:
        return None
    text = str(name or "")
    for prefix in (_HANDOFF_PREFIX, _TRANSFER_BACK_PREFIX):
        if text.startswith(prefix) and len(text) > len(prefix):
            return text[len(prefix) :]
    return None


def _error_type(error: Any) -> Optional[str]:
    """The exception class, for error.type. None for a bare message string,
    whose class (str) says nothing about what failed."""
    if error is None or isinstance(error, str):
        return None
    return type(error).__name__


# A step still open when its run failed did not fail itself; it was cut off.
_PARENT_FAILED = "parent_failed"
_PARENT_FAILED_MESSAGE = "run ended with an error before this step finished"
_PARENT_ERROR_CHARS = 500

# Responses API incomplete_details.reason -> the Chat Completions finish reason.
_INCOMPLETE_REASONS = {
    "max_output_tokens": "length",
    "content_filter": "content_filter",
}
# LangChain's own message ids ("run-<uuid>", "lc_run--<uuid>", and from
# langchain-core 1.9 the "lc_<uuid4>" every new message gets), not the provider's.
_LANGCHAIN_RUN_ID = re.compile(r"^(lc_)?run-|^lc_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def _finish_reason(metadata: Any) -> Optional[str]:
    """One generation's finish reason, whichever spelling its client used.

    finish_reason (OpenAI chat), stop_reason (Anthropic), or the Responses
    API's status, which only says "completed" or "incomplete" plus why.
    """
    for key in ("finish_reason", "stop_reason"):
        value = _get(metadata, key)
        if value:
            return str(value)
    status = _get(metadata, "status")
    if status == "completed":
        return "stop"
    if status == "incomplete":
        reason = _get(_get(metadata, "incomplete_details"), "reason")
        return _INCOMPLETE_REASONS.get(reason, str(reason)) if reason else "incomplete"
    return None


def _response_id(message: Any, metadata: Any) -> Optional[str]:
    """The provider's response id; LangChain's generated run ids do not count."""
    for candidate in (_get(metadata, "id"), getattr(message, "id", None)):
        if candidate and not _LANGCHAIN_RUN_ID.match(str(candidate)):
            return str(candidate)[:255]
    return None


from src.utility.security_utils.telemetry_redaction import (
    redact,
    redact_text,
    redact_trace_text,
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _preview(value: Any, limit: int = PREVIEW_CHARS) -> Optional[str]:
    """Render a value for a span, with any credential in it redacted.

    Every ``input_preview``, ``output_preview`` and ``error`` on a span passes
    through here, which is why the redaction lives at this one point rather
    than at each of the twelve call sites. Before it did, a connector
    credential that travelled through a prompt or a tool result was written raw
    into ``agent_spans`` - a second, unmasked exit for exactly the values
    ``secret_response_masking`` was added to keep out of API responses
    (pentest W3-12).

    Redaction runs before truncation, so a secret cannot survive by sitting
    across the cut. ``limit`` is PREVIEW_CHARS for error text and CONTENT_CHARS
    for the prompt, answer and tool payloads evals read back.
    """
    if value is None:
        return None
    try:
        text = value if isinstance(value, str) else str(value)
    except Exception:
        return None
    redacted = redact_text(text)
    return redacted[:limit] if isinstance(redacted, str) else None


def _content(value: Any) -> Optional[str]:
    """``_preview`` at the content cap: what a span stores as its input/output."""
    return _preview(value, CONTENT_CHARS)


def _clean_part(part: dict) -> dict:
    """A part with its text redacted and capped, before it is escaped into JSON,
    where a credential on a second line would no longer match."""
    part = dict(part)
    for key in ("content", "response"):
        if key in part:
            part[key] = _content(part[key]) or ""
    for key in ("id", "name"):
        if key in part:
            part[key] = _preview(part[key], _NAME_CHARS) or ""
    if "arguments" in part:
        text = _content(
            part["arguments"]
            if isinstance(part["arguments"], str)
            else json.dumps(part["arguments"], default=str)
        )
        try:
            part["arguments"] = json.loads(text)
        except (TypeError, ValueError, RecursionError):
            part["arguments"] = text
    return part


def _messages_json(messages: list) -> Optional[str]:
    """``{role, parts}`` messages as a span stores them, or None when there are none."""
    cleaned = [{**m, "parts": [_clean_part(p) for p in m["parts"]]} for m in messages]
    for m in cleaned:
        if m.get("finish_reason"):
            m["finish_reason"] = str(m["finish_reason"])[:_LABEL_CHARS]
    return fit_messages(cleaned, CONTENT_CHARS) if cleaned else None


def _recorded_content(value: Any) -> Optional[str]:
    """``_content`` for a preview a recorded run carries in."""
    messages = load_messages(value)
    if messages is None:
        return _content(value)
    return _messages_json(messages)


def _last_message_text(messages: Any, kinds: tuple) -> Optional[str]:
    """Text of the last message of one of ``kinds`` (human / ai) in a list."""
    if not isinstance(messages, (list, tuple)):
        return None
    for message in reversed(messages):
        if isinstance(message, dict):
            kind = message.get("type") or message.get("role")
            content = message.get("content")
        else:
            kind = getattr(message, "type", None)
            content = getattr(message, "content", None)
        if kind in kinds and content:
            text = _message_text(content)
            if text.strip():
                return text
    return None


_HUMAN = ("human", "user")
_AI = ("ai", "assistant")


def _as_message(message: Any) -> Any:
    """A state's message with a message's attributes: graph state also holds
    dicts, ``(role, content)`` pairs and bare strings (the user's)."""
    if isinstance(message, str):
        return SimpleNamespace(type="human", content=message)
    if isinstance(message, (list, tuple)) and len(message) == 2:
        return SimpleNamespace(type=message[0], content=message[1])
    if isinstance(message, dict):
        return SimpleNamespace(
            type=message.get("type") or message.get("role"),
            content=message.get("content") or "",
            tool_calls=[c for c in message.get("tool_calls") or [] if _get(c, "name")],
            tool_call_id=message.get("tool_call_id"),
        )
    return message


def _last_said(messages: Any) -> Optional[str]:
    """For a state with no message of the kind wanted: its last one that is not
    a system message. Never the state's repr, which carries the system prompt."""
    for item in reversed(messages):
        item = _as_message(item)
        if not _is_system(item):
            parts = _message_parts(item)
            if any(p["type"] != "text" or p["content"].strip() for p in parts):
                return _messages_json([chat_message(_message_role(item), parts)])
    return None


_MESSAGE_KINDS = ("human", "user", "ai", "assistant", "system", "developer", "tool")


def _is_message(value: Any) -> bool:
    if isinstance(value, dict):
        return "content" in value and (value.get("role") or value.get("type")) in _MESSAGE_KINDS
    return hasattr(value, "content") and isinstance(getattr(value, "type", None), str)


def _as_state(value: Any) -> Any:
    """A message, or a bare list of them, as the state that holds it."""
    if type(value).__name__ == "Command" and isinstance(getattr(value, "update", None), dict):
        return value.update
    if _is_message(value):
        return {"messages": [value]}
    if isinstance(value, (list, tuple)) and value and all(map(_is_message, value)):
        return {"messages": list(value)}
    return value


def _since_the_question(messages: Any) -> Any:
    """The messages after the last user message: what this turn produced.

    A single message is what a node returned, whoever it is from.
    """
    if len(messages) > 1:
        for index in range(len(messages) - 1, -1, -1):
            if _message_role(_as_message(messages[index])) == "user":
                return messages[index + 1 :]
    return messages


def _chain_input(inputs: Any) -> Optional[str]:
    """An agent span's input: the user's message, not the graph state repr.

    A graph's input is its state dict, whose str() is every message of the
    conversation with escapes. The span keeps what the agent was asked: the
    last user message, the workflow query, or the answer a paused run resumes
    with; anything else without messages as it is.
    """
    inputs = _as_state(inputs)
    if isinstance(inputs, dict):
        text = _last_message_text(inputs.get("messages"), _HUMAN)
        if text is None and isinstance(inputs.get("query"), str):
            text = inputs["query"]
        if text is not None:
            return _messages_json([text_message("user", text)])
        if isinstance(inputs.get("messages"), (list, tuple)):
            return _last_said(inputs["messages"])
    resume = getattr(inputs, "resume", None)
    if resume is not None:
        if not isinstance(resume, str):
            resume = json.dumps(redact(resume, mask_identity=True), default=str)
        return _messages_json([text_message("user", resume)])
    return _content(inputs)


def _chain_output(outputs: Any) -> Optional[str]:
    """An agent span's output: this turn's answer, not the state repr.

    A run that stopped at a tool call, waiting for approval, shows that call.
    An earlier turn's answer is never taken for this one's.
    """
    outputs = _as_state(outputs)
    if isinstance(outputs, dict):
        messages = outputs.get("messages")
        if isinstance(messages, (list, tuple)):
            turn = _since_the_question(messages)
            waiting = bool(turn) and getattr(_as_message(turn[-1]), "tool_calls", None)
            text = None if waiting else _last_message_text(turn, _AI)
            if text is not None:
                return _messages_json([text_message("assistant", text)])
            return _last_said(turn)
    return _content(outputs)


# Framework plumbing kwargs that make tool-input previews unreadable
# (ToolRuntime carries the full message history).
_TOOL_NOISE_KEYS = frozenset(
    {"runtime", "config", "callbacks", "run_manager", "state", "tags", "metadata"}
)
# The resolved credential set handed to code_execution_tool — secrets only, so
# it is dropped from the preview rather than masked field by field.
_CREDENTIAL_KEYS = frozenset({"credentials"})


def _message_text(content: Any) -> str:
    """Flatten message content (str or list of content blocks) to plain text —
    str()-ing a block list yields a repr with escaped newlines."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(str(block.get("text") or block.get("content") or block))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(content)


def _tool_calls(msg: Any) -> list[tuple]:
    """The tool calls a message made as ``(id, name, arguments)``, arguments
    masked as a tool span's are."""
    return [
        (_get(call, "id"), _get(call, "name"), redact(_get(call, "args"), mask_identity=True))
        for call in getattr(msg, "tool_calls", None) or []
    ]


def _tool_call_lines(msg: Any) -> list[str]:
    """The tool calls a message made, one line each, for the token estimate."""
    lines = []
    for call_id, name, args in _tool_calls(msg):
        try:
            args = json.dumps(args, default=str)
        except Exception:
            args = str(args)
        lines.append(f"tool_call {name} [{call_id}]: {args}")
    return lines


def _prompt_line(message: Any) -> str:
    """One message of a chat call as flat text, for the token estimate."""
    role = getattr(message, "type", "message")
    text = _message_text(getattr(message, "content", message))
    try:
        call_id = getattr(message, "tool_call_id", None)
        head = f"{role} [{call_id}]" if call_id else role
        return "\n".join(
            [f"{head}: {text}"] + [f"  {line}" for line in _tool_call_lines(message)]
        )
    except Exception:
        return f"{role}: {text}"


_ROLES = {"human": "user", "ai": "assistant", "function": "tool"}
_TOOL_CALL_BLOCKS = ("tool_use", "tool_call", "function_call")
_SYSTEM_ROLES = ("system", "developer")


def _message_role(message: Any) -> str:
    kind = getattr(message, "type", None)
    if kind == "chat":
        kind = getattr(message, "role", None)
    kind = str(kind or "message")
    if kind.endswith("MessageChunk"):
        kind = kind[: -len("MessageChunk")].lower()
    return _ROLES.get(kind, kind)[:_LABEL_CHARS]


def _is_system(message: Any) -> bool:
    """Whether a message is an instruction to the model, which belongs to
    ``system_instructions`` and not to the conversation."""
    return _message_role(message).lower() in _SYSTEM_ROLES


def _message_parts(msg: Any) -> list:
    """A message as parts: its text, the calls it made, or the call it answers.

    A tool result is one part with the id of the call it answers. An assistant
    turn lists the calls it made: one that only called a tool has no text, and
    without its calls the results after it answer nothing the reader can see.
    If that fails, the text alone is kept.
    """
    content = getattr(msg, "content", msg)
    try:
        calls = _tool_calls(msg)
        if calls and isinstance(content, list):
            # The same calls again, as provider content blocks.
            content = [
                block
                for block in content
                if not (isinstance(block, dict) and block.get("type") in _TOOL_CALL_BLOCKS)
            ]
        text = _message_text(content)
        call_id = getattr(msg, "tool_call_id", None)
        if call_id:
            return [result_part(call_id, text)]
        parts = [text_part(text)] if text else []
        parts += [call_part(*call) for call in calls]
        return parts or [text_part("")]
    except Exception:
        return [text_part(_message_text(content))]


def _input_messages(messages: Any) -> Optional[str]:
    """A chat call's conversation. System messages are left to
    ``system_instructions``."""
    return _messages_json(
        [
            chat_message(_message_role(item), _message_parts(item))
            for batch in messages or []
            for item in batch or []
            if not _is_system(item)
        ]
    )


def _reply_finish_reason(generation: Any, msg: Any) -> Optional[str]:
    """Why the model stopped, as the provider reports it."""
    info = getattr(generation, "generation_info", None)
    metadata = getattr(msg, "response_metadata", None)
    return _finish_reason(metadata) or _finish_reason(info)


def _output_message(generation: Any) -> Optional[str]:
    """The model's reply, or None when it said and called nothing."""
    msg = getattr(generation, "message", None)
    text = getattr(generation, "text", None)
    try:
        calls = _tool_calls(msg)
    except Exception:
        calls = []
    if not text and not calls:
        text = _message_text(getattr(msg, "content", None) or "")
    parts = ([text_part(text)] if text else []) + [call_part(*call) for call in calls]
    if not parts:
        return None
    return _messages_json([chat_message("assistant", parts, _reply_finish_reason(generation, msg))])


def _content_chars(content: Any) -> int:
    """Length of a message's text: a string, or the text of its blocks.

    Image and other binary blocks count 0 (a data URI is not prompt text).
    """
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        total = 0
        for block in content:
            if isinstance(block, str):
                total += len(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    total += len(text)
        return total
    return 0


def _message_chars(message: Any) -> int:
    chars = _content_chars(getattr(message, "content", None))
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        try:
            chars += len(
                json.dumps(
                    [
                        {"name": _get(c, "name"), "args": _get(c, "args")}
                        for c in tool_calls
                    ],
                    default=str,
                )
            )
        except Exception:
            pass
    return chars


def _bound_tools(invocation_params: Any) -> list:
    params = invocation_params if isinstance(invocation_params, dict) else {}
    tools = params.get("tools") or params.get("functions") or []
    return list(tools) if isinstance(tools, (list, tuple)) else []


def prompt_breakdown(messages: Any, invocation_params: Any = None) -> dict[str, int]:
    """How one LLM call's prompt is composed, in characters (plan item 15).

    Lengths only, never content. The message buckets partition every message:

    - ``system_chars``: system messages;
    - ``user_chars``: the current user turn, i.e. the run of user messages
      ending at the last one (the query plus a carry-over or nudge);
    - ``context_chars``: fenced untrusted-context messages (recalled memory,
      feedback, KB / marketplace context) added per call;
    - ``tool_results_chars``: tool messages;
    - ``history_chars``: everything else (earlier turns and this turn's
      assistant steps, tool-call arguments included).

    ``tools_n`` / ``tools_chars`` measure the tool schemas bound to the call.
    """
    flat = [
        message
        for batch in (messages or [])
        for message in (batch if isinstance(batch, (list, tuple)) else [batch])
    ]
    kinds = [getattr(message, "type", None) for message in flat]
    is_context = [
        bool(
            (getattr(message, "additional_kwargs", None) or {}).get(
                "aos_untrusted_context"
            )
        )
        for message in flat
    ]
    last_user = None
    for index in range(len(flat) - 1, -1, -1):
        if kinds[index] == "human" and not is_context[index]:
            last_user = index
            break
    turn_start = last_user
    if turn_start is not None:
        while turn_start > 0 and kinds[turn_start - 1] == "human":
            turn_start -= 1
    out = {
        "system_chars": 0,
        "tools_n": 0,
        "tools_chars": 0,
        "history_chars": 0,
        "tool_results_chars": 0,
        "user_chars": 0,
        "context_chars": 0,
        "messages_n": len(flat),
    }
    for index, message in enumerate(flat):
        chars = _message_chars(message)
        if kinds[index] == "system":
            out["system_chars"] += chars
        elif kinds[index] == "tool":
            out["tool_results_chars"] += chars
        elif is_context[index]:
            out["context_chars"] += chars
        elif last_user is not None and turn_start <= index <= last_user:
            out["user_chars"] += chars
        else:
            out["history_chars"] += chars
    tools = _bound_tools(invocation_params)
    out["tools_n"] = len(tools)
    if tools:
        try:
            out["tools_chars"] = len(json.dumps(tools, default=str))
        except Exception:
            out["tools_chars"] = sum(len(str(tool)) for tool in tools)
    return out


def _tool_input_preview(input_str: Any, inputs: Optional[dict]) -> Optional[str]:
    """Tool-call arguments only, pretty-printed; plumbing keys dropped.

    A tool's arguments are where a resolved connector credential actually
    reaches the trace, and they arrive as a dict - so the field name says what
    the value is and ``redact`` can mask by name rather than by shape. Applied
    to the structure, before it is rendered, so a secret cannot slip through as
    a substring of the JSON.

    Identity names (``email``, ``username``) are masked here as well, and only
    here: a connector's login rides in a tool's arguments, and the trace has a
    wider audience than the person who configured the connector. The tool is
    called with the real value; this is the span's copy.
    """
    if isinstance(inputs, dict) and inputs:
        cleaned = {
            k: v
            for k, v in inputs.items()
            if k not in _TOOL_NOISE_KEYS and str(k).lower() not in _CREDENTIAL_KEYS
        }
        if cleaned:
            safe = redact(cleaned, mask_identity=True)
            try:
                return json.dumps(safe, indent=2, default=str)[:CONTENT_CHARS]
            except Exception:
                return _content(safe)
    raw = input_str if input_str else inputs
    return _content(redact_trace_text(raw) if isinstance(raw, str) else raw)


def _loaded_skill(
    metadata: Optional[dict], input_str: Any, inputs: Optional[dict]
) -> dict[str, Any]:
    """skill_id / skill_version_id of the skill a load_skill call names.

    The load_skill tool carries ``skill_refs`` ({skill name: ids}) in its
    metadata for the agent's Skills Marketplace skills; the call names one by
    its ``name`` argument (ITMLEDSI-8810). Empty for any other tool and for a
    name the agent does not have.
    """
    refs = (metadata or {}).get("skill_refs")
    if not isinstance(refs, dict) or not refs:
        return {}
    name = inputs.get("name") if isinstance(inputs, dict) else None
    if name is None and isinstance(input_str, str):
        try:
            parsed = json.loads(input_str)
        except ValueError:
            parsed = input_str
        name = parsed.get("name") if isinstance(parsed, dict) else parsed
    ref = refs.get(name.strip()) if isinstance(name, str) else None
    return dict(ref) if isinstance(ref, dict) else {}


def _tool_output_preview(output: Any) -> Optional[str]:
    """Prefer the tool result's content over the framework object repr."""
    content = getattr(output, "content", None)
    if content is not None:
        return _content(_message_text(content))
    return _content(output)


def _tool_failed(output: Any) -> bool:
    """A tool error the tool handled itself.

    With handle_tool_error / handle_validation_error LangChain does not call
    on_tool_error: the error comes back as the tool's result, a ToolMessage
    with status "error", so the span read as a success.
    """
    return getattr(output, "status", None) == "error"


# Several tools catch their own errors and answer with the error as plain text
# ("Error: ...", "Error executing PSQL query: ..."), which LangChain reports as
# a success. The tool-call circuit breaker already treats a result that starts
# like this as a failure; the span has to agree with it. Keep in step with
# tool_call_circuit_breaker._ERROR_PREFIXES (a test compares the two).
_FAILED_RESULT_PREFIXES = (
    "error",
    "an error",
    "exception",
    "failed",
    "fatal",
    "traceback",
)


def _tool_result_failed(output: Any) -> bool:
    """A tool that returned its own failure as the result text.

    Only the start of the result is read, so a long result costs nothing and a
    result that merely mentions an error further down is not a failure.
    """
    text = _message_text(getattr(output, "content", output))
    head = text[:400].lstrip().lower()
    if head.startswith(_FAILED_RESULT_PREFIXES):
        return True
    return head.startswith("{") and '"iserror": true' in head[:200]


def _text_hash(text: str) -> str:
    """Short content hash that names one distinct system prompt / tool set."""
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]


def _system_instructions(messages: Any) -> Optional[str]:
    """The system messages of one chat call, joined, or None."""
    parts = [
        _message_text(getattr(message, "content", ""))
        for batch in (messages or [])
        for message in (batch if isinstance(batch, (list, tuple)) else [batch])
        if _is_system(message)
    ]
    text = "\n\n".join(part for part in parts if part)
    return text or None


def _tool_definitions(invocation_params: Any) -> Optional[str]:
    """The tool schemas bound to one chat call, as canonical JSON, or None."""
    tools = _bound_tools(invocation_params)
    if not tools:
        return None
    try:
        return json.dumps(tools, sort_keys=True, default=str)
    except Exception:
        return None


def _tool_call_ids(response: Any) -> list[str]:
    """The ids of the tool calls the model asked for in one chat response."""
    ids: list[str] = []
    generations = getattr(response, "generations", None) or []
    for generation in (generations[0] if generations else None) or []:
        message = getattr(generation, "message", None)
        for call in getattr(message, "tool_calls", None) or []:
            call_id = _get(call, "id")
            if call_id and str(call_id) not in ids:
                ids.append(str(call_id))
    return ids


def _column_text(value: Any, width: int) -> Optional[str]:
    """``value`` as text no longer than its column, or None."""
    if value is None or value == "":
        return None
    return str(value)[:width]


def _column_int(value: Any) -> Optional[int]:
    """``value`` as an int, or None when it is not one."""
    try:
        return None if value is None or isinstance(value, bool) else int(value)
    except (TypeError, ValueError):
        return None


def _session_id_default(user_id: Any) -> Optional[str]:
    """The session product events record for this request.

    The browser's X-Session-Id when the request carried one, else the same
    server pseudo session ``product_events_writer`` derives, so a trace and
    the events of the same visit share one session_id.
    """
    try:
        from src.observability.session_context import get_session_id

        browser_session = get_session_id()
    except Exception:
        browser_session = None
    if browser_session:
        return browser_session
    if user_id is None:
        return None
    return f"srv-{user_id}-{datetime.now(timezone.utc):%Y%m%d}"


# uuid5 namespace for conversation ids derived from a LangGraph thread id.
_CONVERSATION_NAMESPACE = uuid.UUID("5c0f3a3e-7d4b-4c41-9a0e-6d1f3b8e2a71")


def conversation_id_for(thread_id: Any) -> Optional[str]:
    """A plain uuid for the conversation a LangGraph thread holds.

    The thread id is the conversation's checkpointer key, so it is one per
    chat with one agent or workflow, but it is a composite string in four
    formats (``u8:a12:<session>``, ``u8:e545``, ``app:<deployment>:<id>``, a
    bare session key). The uuid5 of it is stable across the turns of that
    chat and new for a new chat, with no format to parse.
    """
    if not thread_id:
        return None
    return str(uuid.uuid5(_CONVERSATION_NAMESPACE, str(thread_id)))


def _get(container: Any, key: str, default: Any = None) -> Any:
    """dict.get that also works on attribute-style objects (OpenAI details)."""
    if container is None:
        return default
    if isinstance(container, dict):
        return container.get(key, default)
    return getattr(container, key, default)


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _has_stream_payload(token: str, chunk: Any) -> bool:
    if token:
        return True
    message = getattr(chunk, "message", None)
    content = getattr(message, "content", None)
    if _content_chars(content):
        return True
    # Reasoning and tool arguments are output too, even without text tokens.
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and any(
                block.get(key) for key in ("thinking", "reasoning", "partial_json")
            ):
                return True
    return any(
        call.get("name") or call.get("args") or call.get("id")
        for call in (getattr(message, "tool_call_chunks", None) or [])
    )


class AosMetricsCallback(BaseCallbackHandler):
    """Records a trace + span tree + token/cost usage for one agent run."""

    raise_error = False

    def __init__(
        self,
        context: RunContext,
        on_usage: Optional[Callable[[dict], None]] = None,
        trace_id: Optional[str] = None,
        *,
        create_root: bool = True,
    ) -> None:
        super().__init__()
        self.context = context
        self.on_usage = on_usage
        self.trace_id = trace_id or str(uuid.uuid4())
        self._default_conversation_identity()

        # run bookkeeping
        self._run_parents: dict[str, Optional[str]] = {}
        self._span_by_run: dict[str, dict[str, Any]] = {}
        self._spans: list[dict[str, Any]] = []  # creation order
        self._span_index: dict[str, dict[str, Any]] = {}
        self._root_span_id: Optional[str] = None
        # transfer_to_<agent> tool -> the span that called it, so the
        # sub-agent's span can parent to its dispatcher (fix 13), plus the
        # call's id and the dispatching agent, stamped on the sub-agent's span.
        self._pending_handoffs: dict[str, str] = {}
        self._pending_handoff_links: dict[str, dict[str, Any]] = {}
        # System prompts / tool-definition sets whose text a span of this trace
        # already carries; later spans carry only the hash.
        self._stored_content: set[tuple[str, str]] = set()

        # accumulators
        self._llm_calls = 0
        self._tool_calls = 0
        self._tokens = dict.fromkeys(_USAGE_KEYS, 0)
        self._cost_nano_priced = 0
        self._unpriced_calls = 0
        self._is_estimated = False
        self._models: set[str] = set()

        self._start_wall = _utcnow()
        self._start_mono = time.monotonic()
        self._final_duration_ms: Optional[float] = None
        self._finalized = False
        if create_root:
            try:
                self._start_run_root()
            except Exception:
                logger.debug("metrics run root creation failed", exc_info=True)

    def _default_conversation_identity(self) -> None:
        """session_id and conversation_id when the caller did not set them.

        Read at construction, which is run start and still inside the request
        that carries the browser session. Never raises.
        """
        try:
            context = self.context
            if getattr(context, "session_id", None) is None:
                context.session_id = _session_id_default(context.user_id)
            if getattr(context, "conversation_id", None) is None:
                context.conversation_id = conversation_id_for(context.thread_id)
        except Exception:
            logger.debug("metrics conversation identity failed", exc_info=True)

    # ------------------------------------------------------------------
    # span helpers
    # ------------------------------------------------------------------

    def _start_run_root(self) -> dict[str, Any]:
        if self._root_span_id is not None:
            return self._span_index[self._root_span_id]
        name = (
            self.context.agent_name
            or self.context.template_name
            or self.context.entry_point
        )
        root = self._open_span(
            f"agentos-root:{self.trace_id}",
            None,
            "agent",
            getattr(self.context, "root_span_name", None) or f"invoke_agent {name}",
            start_time=self._start_wall,
            _t0=self._start_mono,
            attributes={
                **(self._attributes(None, self.context) or {}),
                "run_root": True,
            },
        )
        self._root_span_id = root["span_id"]
        return root

    def _refresh_run_root(self) -> None:
        root = self._span_index.get(self._root_span_id)
        if root is None or not (root.get("attributes") or {}).get("run_root"):
            return
        name = (
            self.context.agent_name
            or root.get("agent_name")
            or self.context.template_name
            or self.context.entry_point
        )
        root["name"] = (
            getattr(self.context, "root_span_name", None) or f"invoke_agent {name}"
        )[:255]
        if self.context.agent_id is not None:
            root["agent_id"] = self.context.agent_id
        if self.context.agent_name:
            root["agent_name"] = self.context.agent_name

    def _record_parent(self, run_id: Any, parent_run_id: Any) -> None:
        self._run_parents[str(run_id)] = (
            str(parent_run_id) if parent_run_id is not None else None
        )

    def _resolve_parent_span_id(self, parent_run_id: Any) -> Optional[str]:
        """Nearest ANCESTOR run that has a recorded span (walk _run_parents)."""
        rid = str(parent_run_id) if parent_run_id is not None else None
        seen: set[str] = set()
        while rid is not None and rid not in seen:
            seen.add(rid)
            span = self._span_by_run.get(rid)
            if span is not None:
                return span["span_id"]
            rid = self._run_parents.get(rid)
        return self._root_span_id

    def _open_span(
        self,
        run_id: Any,
        parent_run_id: Any,
        kind: str,
        name: str,
        **fields: Any,
    ) -> dict[str, Any]:
        self._refresh_run_root()
        parent_span_id = self._resolve_parent_span_id(parent_run_id)
        parent = self._span_index.get(parent_span_id) or {}
        span: dict[str, Any] = {
            "span_id": str(uuid.uuid4()),
            "trace_id": self.trace_id,
            "parent_span_id": parent_span_id,
            "project_id": self.context.project_id,
            "kind": kind,
            "name": (name or kind)[:255],
            "agent_id": None,
            "agent_name": None,
            "model": None,
            "provider": None,
            "tool_name": None,
            "tool_call_id": None,
            "mcp_server": None,
            "status": "ok",
            "error": None,
            "start_time": _utcnow(),
            "end_time": None,
            "duration_ms": None,
            "input_preview": None,
            "output_preview": None,
            "usage": None,
            "cost_nano": None,
            "cost": None,
            "is_estimated": 0,
            "attributes": None,
            "_t0": time.monotonic(),
        }
        span.update(fields)
        for key in ("agent_id", "agent_name"):
            if span.get(key) is None:
                span[key] = parent.get(key) or getattr(self.context, key)
        self._span_by_run[str(run_id)] = span
        self._span_index[span["span_id"]] = span
        self._spans.append(span)
        return span

    @staticmethod
    def _close_span(
        span: dict[str, Any],
        status: str = "ok",
        error: Any = None,
        output_preview: Optional[str] = None,
        error_type: Optional[str] = None,
    ) -> None:
        if span.get("end_time") is not None:
            return
        span["end_time"] = _utcnow()
        t0 = span.get("_t0")
        if t0 is not None:
            span["duration_ms"] = round((time.monotonic() - t0) * 1000, 3)
        span["status"] = status
        if error is not None:
            span["error"] = _preview(error)
            # The error column holds the message; the class goes beside it
            # so error.type can be exported without parsing the text.
            kind = error_type or _error_type(error)
            if kind:
                span["attributes"] = {
                    **(span.get("attributes") or {}),
                    "error_type": kind,
                }
        if output_preview is not None:
            span["output_preview"] = output_preview

    @staticmethod
    def _identity(context: RunContext) -> dict[str, Any]:
        """Who and where, on every span (fixes 8/9), plus the workflow snapshot (fix 2)."""
        identity = {
            "user_id": context.user_id,
            "project_id": context.project_id,
            "role_id": context.role_id,
            "template_version_id": context.template_version_id,
            # Workflow and conversation identity, so a child span can be
            # grouped by run without joining back to its trace (oct-20 #14).
            "template_id": getattr(context, "template_id", None),
            "template_version_number": getattr(
                context, "template_version_number", None
            ),
            "template_name": getattr(context, "template_name", None),
            "application_id": getattr(context, "application_id", None),
            "agent_version_number": getattr(context, "agent_version_number", None),
            # The run's agent snapshot beside its number (item 08); a sub-agent
            # span keeps its own, set from its node metadata when it opened.
            "agent_version_id": getattr(context, "agent_version_id", None),
            "event_id": getattr(context, "event_id", None),
            "thread_id": getattr(context, "thread_id", None),
            "session_key": getattr(context, "session_key", None),
            "session_id": getattr(context, "session_id", None),
            "conversation_id": getattr(context, "conversation_id", None),
            "turn_number": getattr(context, "turn_number", None),
            # getattr: a context built before these fields existed (or a
            # stand-in object) simply has no test ids.
            "test_run_id": getattr(context, "test_run_id", None),
            "test_case_id": getattr(context, "test_case_id", None),
            "judged_trace_id": getattr(context, "judged_trace_id", None),
            "judged_span_id": getattr(context, "judged_span_id", None),
            "judge_agent_id": getattr(context, "judge_agent_id", None),
            # Connector creator runs: on every span's attributes (oct-15 #19-21).
            "connector_draft_id": getattr(context, "connector_draft_id", None),
            "connector_id": getattr(context, "connector_id", None),
        }
        return {k: v for k, v in identity.items() if v is not None}

    @classmethod
    def _attributes(
        cls, metadata: Optional[dict], context: RunContext
    ) -> Optional[dict]:
        metadata = metadata or {}
        attributes = {
            "langgraph_node": metadata.get("langgraph_node"),
            "langgraph_step": metadata.get("langgraph_step"),
            "message_id": context.message_id,
            "node_id": (context.extra or {}).get("node_id"),
            **cls._identity(context),
            # Entity links the run's metadata carries: the node metadata of a
            # sub-agent (fixes 3/4), the tool metadata of an MCP or datasource
            # tool (fixes 5-7).
            "agent_version_id": metadata.get(
                "agent_version_id", context.agent_version_id
            ),
            # A sub-agent's own version (node metadata) over the run's.
            "agent_version_number": metadata.get(
                "agent_version_number", getattr(context, "agent_version_number", None)
            ),
            "mcp_server_id": metadata.get("mcp_server_id"),
            "mcp_server": metadata.get("mcp_server"),
            "integration_instance_id": metadata.get("integration_instance_id"),
            "integration_template_id": metadata.get("integration_template_id"),
            # connector_registry id behind a datasource-bound tool; not
            # connector_id, which names the connector a creator run builds.
            "tool_connector_id": metadata.get("tool_connector_id"),
            # Which guardrails applied to this call (guardrail contract).
            "guardrail_version_hash": metadata.get("guardrail_version_hash"),
        }
        attributes = {k: v for k, v in attributes.items() if v is not None}
        return attributes or None

    @staticmethod
    def _run_name(serialized: Optional[dict], **kwargs: Any) -> str:
        serialized = serialized or {}
        name = kwargs.get("name") or serialized.get("name")
        if not name:
            ids = serialized.get("id") or []
            name = ids[-1] if ids else "run"
        return str(name)

    # ------------------------------------------------------------------
    # chain (agent) spans
    # ------------------------------------------------------------------

    def on_chain_start(
        self,
        serialized: Optional[dict],
        inputs: Any,
        *,
        run_id: Any,
        parent_run_id: Any = None,
        tags: Optional[list] = None,
        metadata: Optional[dict] = None,
        **kwargs: Any,
    ) -> None:
        try:
            self._record_parent(run_id, parent_run_id)
            name = self._run_name(serialized, **kwargs)
            metadata = metadata or {}

            is_root = parent_run_id is None
            langgraph_node = metadata.get("langgraph_node")
            is_named_node = (
                langgraph_node is not None
                and langgraph_node not in IGNORE_NODES
                and not name.startswith(IGNORE_NAME_PREFIXES)
                and not name.endswith(IGNORE_NAME_SUFFIXES)
                and not any(part in name for part in IGNORE_NAME_SUBSTRINGS)
            )
            if not is_root and not is_named_node:
                return  # parent link recorded; span-tree noise filtered

            parent_span_id = self._resolve_parent_span_id(parent_run_id)
            handoff_link = None
            if is_named_node:
                # One span per node invocation. LangGraph runs the node, then
                # the node's callable, then the sub-agent's own graph -- three
                # nested runs with the same langgraph_node and identical times
                # (fix 15). Children attach to the one span that stays open.
                parent = (
                    self._span_index.get(parent_span_id) if parent_span_id else None
                )
                if (
                    parent is not None
                    and parent["kind"] == "agent"
                    and parent.get("end_time") is None
                    and (parent.get("attributes") or {}).get("langgraph_node")
                    == langgraph_node
                ):
                    return
                # A sub-agent dispatched by transfer_to_<agent> runs as a
                # sibling node of the supervisor, so its run parents to the
                # graph. The causal parent is the supervisor that called the
                # tool (fix 13).
                handoff_parent = self._pending_handoffs.pop(
                    _handoff_key(langgraph_node), None
                )
                if handoff_parent is not None:
                    parent_span_id = handoff_parent
                handoff_link = self._pending_handoff_links.pop(
                    _handoff_key(langgraph_node), None
                )

            if is_root:
                root = self._span_index.get(self._root_span_id)
                if root is not None:
                    if root.get("input_preview") is None:
                        root["input_preview"] = _chain_input(inputs)
                    if root.get("agent_id") is None:
                        root["agent_id"] = metadata.get("agent_id")
                    if not root.get("agent_name"):
                        root["agent_name"] = metadata.get("agent_name")
                    for key in ("agent_version_id", "agent_version_number"):
                        if metadata.get(key) is not None:
                            root["attributes"].setdefault(key, metadata[key])
                span_name = (
                    metadata.get("agent_name") or self.context.agent_name or name
                )
                agent_id = metadata.get("agent_id", self.context.agent_id)
                agent_name = span_name
            else:
                span_name = name
                agent_id = metadata.get("agent_id")
                agent_id = agent_id if isinstance(agent_id, int) else None
                agent_name = metadata.get("agent_name") or span_name

            attributes = self._attributes(metadata, self.context)
            if handoff_link:
                # The transfer_to_* call that dispatched this agent, by id
                # (item 11): the tool span's gen_ai.tool.call.id equals it.
                attributes = {**(attributes or {}), **handoff_link}
            span = self._open_span(
                run_id,
                parent_run_id,
                "agent",
                span_name,
                parent_span_id=parent_span_id,
                agent_id=agent_id,
                agent_name=agent_name[:255] if agent_name else None,
                input_preview=_chain_input(inputs),
                attributes=attributes,
            )
            if is_root and self._root_span_id is None:
                self._root_span_id = span["span_id"]
        except Exception:
            logger.debug("metrics on_chain_start failed", exc_info=True)

    def on_chain_end(
        self, outputs: Any, *, run_id: Any, parent_run_id: Any = None, **kwargs: Any
    ) -> None:
        try:
            span = self._span_by_run.get(str(run_id))
            if span is not None and span["kind"] == "agent":
                self._close_span(span, output_preview=_chain_output(outputs))
                if self._run_parents.get(str(run_id)) is None:
                    root = self._span_index.get(self._root_span_id)
                    if root is not None:
                        root["output_preview"] = span.get("output_preview")
        except Exception:
            logger.debug("metrics on_chain_end failed", exc_info=True)

    def on_chain_error(
        self, error: Any, *, run_id: Any, parent_run_id: Any = None, **kwargs: Any
    ) -> None:
        try:
            span = self._span_by_run.get(str(run_id))
            if span is not None and span["kind"] == "agent":
                if _is_command_routing(error):
                    self._close_span(span)
                else:
                    self._close_span(span, status="error", error=error)
        except Exception:
            logger.debug("metrics on_chain_error failed", exc_info=True)

    # ------------------------------------------------------------------
    # llm spans
    # ------------------------------------------------------------------

    @staticmethod
    def _model_from_start(
        serialized: Optional[dict], metadata: Optional[dict], **kwargs: Any
    ) -> Optional[str]:
        model = (metadata or {}).get("ls_model_name")
        if model:
            return str(model)
        serialized_kwargs = (serialized or {}).get("kwargs") or {}
        invocation_params = kwargs.get("invocation_params") or {}
        for source in (serialized_kwargs, invocation_params):
            for key in ("deployment_name", "model", "model_name", "azure_deployment"):
                value = source.get(key)
                if value:
                    return str(value)
        return None

    def _open_llm_span(
        self,
        run_id: Any,
        parent_run_id: Any,
        serialized: Optional[dict],
        metadata: Optional[dict],
        input_preview: Optional[str],
        prompt_chars: int,
        **kwargs: Any,
    ) -> None:
        self._record_parent(run_id, parent_run_id)
        model = self._model_from_start(serialized, metadata, **kwargs)
        # ls_provider is the model class name; store what a dashboard filters
        # on (fix 14).
        provider = canonical_provider((metadata or {}).get("ls_provider"), model)
        self._open_span(
            run_id,
            parent_run_id,
            "llm",
            model or self._run_name(serialized, **kwargs),
            model=model[:255] if model else None,
            provider=str(provider)[:64] if provider else None,
            agent_id=(metadata or {}).get("agent_id"),
            agent_name=(metadata or {}).get("agent_name"),
            input_preview=input_preview,
            # attempt: how many times the request went out (fix 15). 1 unless
            # on_retry says the client re-sent it.
            attributes={**(self._attributes(metadata, self.context) or {}), "attempt": 1},
            _est_prompt_chars=prompt_chars,
        )

    def on_chat_model_start(
        self,
        serialized: Optional[dict],
        messages: Any,
        *,
        run_id: Any,
        parent_run_id: Any = None,
        tags: Optional[list] = None,
        metadata: Optional[dict] = None,
        **kwargs: Any,
    ) -> None:
        try:
            joined = "\n".join(
                _prompt_line(message)
                for batch in messages or []
                for message in batch or []
            )
            self._open_llm_span(
                run_id,
                parent_run_id,
                serialized,
                metadata,
                _input_messages(messages),
                len(joined),
                **kwargs,
            )
        except Exception:
            logger.debug("metrics on_chat_model_start failed", exc_info=True)
            return
        try:
            span = self._span_by_run.get(str(run_id))
            if span is not None:
                attributes = dict(span.get("attributes") or {})
                attributes.update(
                    self._request_parameters(kwargs.get("invocation_params"), metadata)
                )
                span["attributes"] = attributes
                attributes["prompt_breakdown"] = prompt_breakdown(
                    messages, kwargs.get("invocation_params")
                )
                span["attributes"] = attributes
        except Exception:
            logger.debug("metrics prompt_breakdown failed", exc_info=True)
        try:
            span = self._span_by_run.get(str(run_id))
            if span is not None:
                content = self._prompt_content(
                    messages, kwargs.get("invocation_params")
                )
                span["attributes"] = {**(span.get("attributes") or {}), **content}
        except Exception:
            logger.debug("metrics prompt content capture failed", exc_info=True)

    @staticmethod
    def _request_parameters(params: Any, metadata: Any = None) -> dict[str, Any]:
        """Only numeric request settings actually exposed by this invocation."""
        params = dict(params) if isinstance(params, dict) else {}
        metadata = metadata if isinstance(metadata, dict) else {}
        for key in ("temperature", "max_tokens"):
            if params.get(key) is None and not (
                key == "max_tokens" and params.get("max_completion_tokens") is not None
            ):
                params[key] = metadata.get("ls_" + key)
        model_type = params.get("_type")
        model = (
            str(params.get("deployment_name") or metadata.get("ls_model_name") or "")
            .strip()
            .lower()
            .replace(" ", "-")
        )
        # Match the gateway's _is_openai_reasoning_deployment rule. Its
        # LangSmith temperature describes configuration, not the wire payload.
        if (
            (re.match(r"^(gpt-5|o[134])([.-]|$)", model) and "chat" not in model)
            or model_type in {"reasoning_msal_chat", "reasoning_responses_msal_chat"}
            or (
                model_type == "foundry_anthropic_chat"
                and metadata.get("ls_temperature") is None
            )
        ):
            params.pop("temperature", None)
        out: dict[str, Any] = {}
        for key in ("temperature", "top_p"):
            value = params.get(key)
            if type(value) in (int, float):
                try:
                    number = float(value)
                except OverflowError:
                    continue
                if math.isfinite(number):
                    out["request_" + key] = number
        for key in ("max_tokens", "seed"):
            value = params.get(key)
            if key == "max_tokens" and value is None:
                value = params.get("max_completion_tokens")
            if type(value) is int and -(2**63) <= value < 2**63:
                out["request_" + key] = value
        return out

    def _prompt_content(self, messages: Any, invocation_params: Any) -> dict[str, Any]:
        """System instructions and tool definitions of one chat call (item 02).

        Every chat span carries the hash of each; the text rides only on the
        first span of the trace with that hash, so a 30-call run stores one
        copy of a prompt it sent 30 times. To read the text for any span, take
        the span in the same trace whose hash matches and whose text is set.
        """
        out: dict[str, Any] = {}
        for key, text in (
            ("system_instructions", _system_instructions(messages)),
            ("tool_definitions", _tool_definitions(invocation_params)),
        ):
            if not text:
                continue
            digest = _text_hash(text)
            out[key + "_hash"] = digest
            if (key, digest) not in self._stored_content:
                self._stored_content.add((key, digest))
                out[key] = _content(text)
        return out

    def on_llm_start(
        self,
        serialized: Optional[dict],
        prompts: Any,
        *,
        run_id: Any,
        parent_run_id: Any = None,
        tags: Optional[list] = None,
        metadata: Optional[dict] = None,
        **kwargs: Any,
    ) -> None:
        try:
            joined = "\n".join(str(p) for p in (prompts or []))
            self._open_llm_span(
                run_id,
                parent_run_id,
                serialized,
                metadata,
                _messages_json([text_message("user", str(p)) for p in (prompts or [])]),
                len(joined),
                **kwargs,
            )
        except Exception:
            logger.debug("metrics on_llm_start failed", exc_info=True)

    def on_llm_new_token(
        self, token: str, *, run_id: Any, chunk: Any = None, **kwargs: Any
    ) -> None:
        """Seconds from this LLM span's start to its first non-empty chunk."""
        try:
            span = self._span_by_run.get(str(run_id))
            if (
                self._finalized
                or span is None
                or span["kind"] != "llm"
                or span.get("end_time") is not None
            ):
                return
            attributes = span.get("attributes") or {}
            if "time_to_first_chunk" in attributes:
                return
            if not _has_stream_payload(token, chunk):
                return
            span["attributes"] = {
                **attributes,
                "time_to_first_chunk": time.monotonic() - span["_t0"],
            }
        except Exception:
            logger.debug("metrics on_llm_new_token failed", exc_info=True)

    @staticmethod
    def _usage_from_usage_metadata(um: Any) -> dict[str, int]:
        input_details = _get(um, "input_token_details") or {}
        output_details = _get(um, "output_token_details") or {}
        input_tokens = _int(_get(um, "input_tokens"))
        output_tokens = _int(_get(um, "output_tokens"))
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": _int(_get(um, "total_tokens"))
            or (input_tokens + output_tokens),
            "reasoning_tokens": _int(_get(output_details, "reasoning")),
            "cache_read_tokens": _int(_get(input_details, "cache_read")),
            "cache_write_tokens": _int(_get(input_details, "cache_creation")),
        }

    @staticmethod
    def _usage_from_token_usage(token_usage: Any) -> dict[str, int]:
        prompt_details = _get(token_usage, "prompt_tokens_details") or {}
        completion_details = _get(token_usage, "completion_tokens_details") or {}
        input_tokens = _int(_get(token_usage, "prompt_tokens"))
        output_tokens = _int(_get(token_usage, "completion_tokens"))
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": _int(_get(token_usage, "total_tokens"))
            or (input_tokens + output_tokens),
            "reasoning_tokens": _int(_get(completion_details, "reasoning_tokens")),
            "cache_read_tokens": _int(_get(prompt_details, "cached_tokens")),
            "cache_write_tokens": 0,
        }

    @staticmethod
    def _generation_text(generation: Any) -> Optional[str]:
        """Best-effort text of one generation (text attr, else message content)."""
        text = getattr(generation, "text", None)
        if not text:
            message = getattr(generation, "message", None)
            text = getattr(message, "content", None)
        return text

    @classmethod
    def _usage_estimate(
        cls, span: Optional[dict[str, Any]], generations: list
    ) -> dict[str, int]:
        """chars//4 token estimate over prompt + completion text (priority #3)."""
        prompt_chars = _int((span or {}).get("_est_prompt_chars"))
        completion_chars = 0
        for batch in generations:
            for generation in batch or []:
                text = cls._generation_text(generation)
                completion_chars += len(str(text)) if text else 0
        input_tokens = prompt_chars // 4
        output_tokens = completion_chars // 4
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "reasoning_tokens": 0,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
        }

    def _extract_usage(
        self, response: Any, span: Optional[dict[str, Any]]
    ) -> tuple[dict[str, int], bool, Optional[str]]:
        """Return (usage, is_estimated, model_hint) — priority order per contract."""
        llm_output = getattr(response, "llm_output", None) or {}
        model_hint = _get(llm_output, "model_name") or _get(llm_output, "model")
        generations = getattr(response, "generations", None) or []
        first = generations[0][0] if generations and generations[0] else None
        message = getattr(first, "message", None) if first is not None else None
        response_metadata = getattr(message, "response_metadata", None) or {}
        model_hint = (
            model_hint
            or _get(response_metadata, "model_name")
            or _get(response_metadata, "model")
        )

        # 1. provider-reported usage on the AIMessage
        usage_metadata = getattr(message, "usage_metadata", None)
        if usage_metadata:
            return self._usage_from_usage_metadata(usage_metadata), False, model_hint

        # 2. provider-reported usage in llm_output
        token_usage = _get(llm_output, "token_usage")
        if token_usage:
            return self._usage_from_token_usage(token_usage), False, model_hint

        # 3. char//4 estimation (honest provenance: is_estimated)
        return self._usage_estimate(span, generations), True, model_hint

    def on_llm_end(self, response: Any, *, run_id: Any, **kwargs: Any) -> None:
        try:
            span = self._span_by_run.get(str(run_id))
            if span is None:
                # llm start was missed (or filtered by an upstream bug): still count
                span = self._open_span(run_id, None, "llm", "llm")

            usage, is_estimated, model_hint = self._extract_usage(response, span)
            model = span.get("model") or (str(model_hint) if model_hint else None)
            if model:
                span["model"] = model[:255]
                span["provider"] = canonical_provider(span.get("provider"), model)

            cost_nano, cost_breakdown = cost_engine.compute_cost(model, usage)

            output_preview = None
            generations = getattr(response, "generations", None) or []
            if generations and generations[0]:
                output_preview = _output_message(generations[0][0])

            span["usage"] = dict(usage)
            span["cost_nano"] = cost_nano
            span["cost"] = cost_breakdown
            span["is_estimated"] = 1 if is_estimated else 0
            self._label_llm_span(span, response, model)
            self._close_span(span, output_preview=output_preview)

            self._accumulate_llm(usage, cost_nano, is_estimated, model)
            self._emit_usage()
        except Exception:
            logger.debug("metrics on_llm_end failed", exc_info=True)

    @staticmethod
    def _response_outcome(response: Any) -> tuple[list[str], Optional[str]]:
        """(finish reasons, provider response id) of one LLM result."""
        reasons: list[str] = []
        response_id = None
        generations = getattr(response, "generations", None) or []
        for generation in (generations[0] if generations else None) or []:
            message = getattr(generation, "message", None)
            metadata = getattr(message, "response_metadata", None) or {}
            info = getattr(generation, "generation_info", None) or {}
            reason = _finish_reason(metadata) or _finish_reason(info)
            if reason:
                reasons.append(reason)
            response_id = response_id or _response_id(message, metadata)
        return reasons, response_id

    def _label_llm_span(self, span: dict[str, Any], response: Any, model: Any) -> None:
        """Why the call stopped, the provider's id for it, and the catalog's
        category and window for the model as they were at call time."""
        try:
            reasons, response_id = self._response_outcome(response)
            category, window = model_catalog_cache.lookup(model)
            labels = {
                "finish_reasons": reasons or None,
                "response_id": response_id,
                "model_category": category,
                "model_context_window": window,
                # The tool calls this LLM call issued (item 10): each tool
                # span's tool_call_id equals one of these, which ties a tool
                # span to the call that asked for it with no re-parenting.
                "tool_call_ids": _tool_call_ids(response) or None,
            }
            labels = {k: v for k, v in labels.items() if v is not None}
            if labels:
                span["attributes"] = {**(span.get("attributes") or {}), **labels}
        except Exception:
            logger.debug("metrics llm span labels failed", exc_info=True)

    def _accumulate_llm(
        self,
        usage: dict[str, int],
        cost_nano: Optional[int],
        is_estimated: bool,
        model: Optional[str],
    ) -> None:
        """Fold one completed LLM call into the run accumulators."""
        self._llm_calls += 1
        for key in _USAGE_KEYS:
            self._tokens[key] += usage.get(key, 0)
        if cost_nano is None:
            self._unpriced_calls += 1
        else:
            self._cost_nano_priced += cost_nano
        self._is_estimated = self._is_estimated or is_estimated
        if model:
            self._models.add(model)

    def _emit_usage(self) -> None:
        """Push a live usage snapshot to the on_usage hook (fail-open)."""
        if self.on_usage is None:
            return
        try:
            self.on_usage(self.usage_snapshot())
        except Exception:
            logger.debug("metrics on_usage callback failed", exc_info=True)

    def on_retry(self, retry_state: Any, *, run_id: Any, **kwargs: Any) -> None:
        """A model client re-sent this call (fix 15): still one span, one more attempt.

        Raised by the gateway clients, which retry rejected requests by hand
        (the provider SDKs' own silent retries never reach a callback). Each
        retry is billed and takes time, so it is counted, not given a span.
        """
        try:
            span = self._span_by_run.get(str(run_id))
            if span is not None and span["kind"] == "llm":
                attributes = dict(span.get("attributes") or {})
                attributes["attempt"] = int(attributes.get("attempt") or 1) + 1
                span["attributes"] = attributes
        except Exception:
            logger.debug("metrics on_retry failed", exc_info=True)

    def on_llm_error(self, error: Any, *, run_id: Any, **kwargs: Any) -> None:
        try:
            span = self._span_by_run.get(str(run_id))
            if span is not None and span["kind"] == "llm":
                self._close_span(span, status="error", error=error)
        except Exception:
            logger.debug("metrics on_llm_error failed", exc_info=True)

    # ------------------------------------------------------------------
    # tool spans
    # ------------------------------------------------------------------

    def on_tool_start(
        self,
        serialized: Optional[dict],
        input_str: Any,
        *,
        run_id: Any,
        parent_run_id: Any = None,
        tags: Optional[list] = None,
        metadata: Optional[dict] = None,
        inputs: Optional[dict] = None,
        **kwargs: Any,
    ) -> None:
        try:
            self._record_parent(run_id, parent_run_id)
            tool_name = (serialized or {}).get("name") or kwargs.get("name")
            tool_call_id = kwargs.get("tool_call_id") or (metadata or {}).get(
                "tool_call_id"
            )
            # Attribute the call to the MCP server that exposed the tool (row 5 of
            # the MCP schema review). None for a non-MCP tool, which is correct.
            #
            # The tool's OWN metadata is the primary source: AgentBuilder stamps
            # `mcp_server` on every tool it loads, and LangChain merges a tool's
            # metadata into the run metadata it hands this callback. That makes
            # attribution work on every entry point at once rather than only the
            # ones that remembered to build a map -- agent_chat is 46% of tool
            # spans on QA, so a context-map-only version leaves the majority
            # (template_chat, agent_preview, agent_test) unattributed, which
            # reads as a working metric while being computed off half the data.
            #
            # It is also the more accurate source: it covers tools appended
            # outside the agent's saved tools_names (skill-declared ones),
            # agents saved before serverName was recorded, and the case of two
            # servers exposing the same tool name, which a name-keyed map
            # cannot represent. The context map stays as the fallback.
            mcp_server = (metadata or {}).get("mcp_server") or (
                self.context.tool_servers or {}
            ).get(tool_name)
            attributes = self._attributes(metadata, self.context)
            if mcp_server and tool_name:
                # The tool's global id, as an agent's tools_names records it
                # (globalId "<server>::<tool>"). The mcp_tools row id is the
                # SERVER's and already travels as mcp_server_id.
                attributes = {
                    **(attributes or {}),
                    "tool_id": f"{mcp_server}::{tool_name}",
                }
            skill = _loaded_skill(metadata, input_str, inputs)
            if skill:
                attributes = {**(attributes or {}), **skill}
            # transfer_to_<agent> is control moving between agents, not a tool
            # the agent chose to use. It gets its own kind so tool counts, tool
            # accuracy and tool KPIs exclude routing.
            handoff_to = _handoff_target(tool_name, mcp_server)
            if handoff_to is not None:
                attributes = {**(attributes or {}), "to_agent": handoff_to[:255]}
            span = self._open_span(
                run_id,
                parent_run_id,
                "tool" if handoff_to is None else "handoff",
                tool_name or "tool",
                tool_name=str(tool_name)[:255] if tool_name else None,
                tool_call_id=str(tool_call_id)[:64] if tool_call_id else None,
                mcp_server=str(mcp_server)[:255] if mcp_server else None,
                agent_id=(metadata or {}).get("agent_id"),
                agent_name=(metadata or {}).get("agent_name"),
                input_preview=_tool_input_preview(input_str, inputs),
                attributes=attributes,
            )
            if handoff_to is None:
                self._tool_calls += 1
            else:
                # The calling agent: the span inherits it from its parent.
                if span.get("agent_name"):
                    span["attributes"] = {
                        **(span.get("attributes") or {}),
                        "from_agent": span["agent_name"],
                    }
                if str(tool_name).startswith(_HANDOFF_PREFIX):
                    # Remember who dispatched the sub-agent (see on_chain_start).
                    dispatcher_id = span["parent_span_id"] or self._root_span_id
                    self._pending_handoffs[handoff_to] = dispatcher_id
                    dispatcher = self._span_index.get(dispatcher_id) or {}
                    link = {
                        "handoff.from_tool_call_id": span.get("tool_call_id"),
                        "handoff.from_agent_id": dispatcher.get("agent_id"),
                        "handoff.from_agent_name": dispatcher.get("agent_name"),
                    }
                    self._pending_handoff_links[handoff_to] = {
                        k: v for k, v in link.items() if v is not None
                    }
        except Exception:
            logger.debug("metrics on_tool_start failed", exc_info=True)

    def on_tool_end(self, output: Any, *, run_id: Any, **kwargs: Any) -> None:
        try:
            span = self._span_by_run.get(str(run_id))
            if span is not None and span["kind"] in _TOOL_LIKE_KINDS:
                result = _tool_output_preview(output)
                # The span ends in error when the tool failed, whichever way it
                # reported it. The result text is kept as it is: the model
                # still needs it to fix the call and retry.
                if _tool_failed(output):
                    error_type = "ToolError"
                elif _tool_result_failed(output):
                    # The tool handled its own error and returned it as text.
                    error_type = "ToolResultError"
                else:
                    error_type = None
                if error_type:
                    self._close_span(
                        span,
                        status="error",
                        error=result or "tool returned an error",
                        output_preview=result,
                        error_type=error_type,
                    )
                else:
                    self._close_span(span, output_preview=result)
                if is_kg_tool(span.get("tool_name")):
                    # The payload's own status decides (ITMLEDSI-8939); the
                    # whole result, not the capped preview, is parsed.
                    content = getattr(output, "content", output)
                    annotate_kg_span(
                        span,
                        content if isinstance(content, (str, dict)) else _message_text(content),
                        failed=_tool_failed(output),
                    )
        except Exception:
            logger.debug("metrics on_tool_end failed", exc_info=True)

    def on_tool_error(self, error: Any, *, run_id: Any, **kwargs: Any) -> None:
        try:
            span = self._span_by_run.get(str(run_id))
            if span is not None and span["kind"] in _TOOL_LIKE_KINDS:
                self._close_span(span, status="error", error=error)
                if is_kg_tool(span.get("tool_name")):
                    annotate_kg_span(span, str(error), failed=True)
        except Exception:
            logger.debug("metrics on_tool_error failed", exc_info=True)

    # ------------------------------------------------------------------
    # snapshot + finalize
    # ------------------------------------------------------------------

    def on_custom_event(
        self,
        name: str,
        data: Any,
        *,
        run_id: Any,
        tags: Optional[list] = None,
        metadata: Optional[dict] = None,
        **kwargs: Any,
    ) -> None:
        try:
            if name == GUARDRAIL_DECISION_EVENT and isinstance(data, dict):
                self._record_guardrail_decision(data, run_id, metadata)
        except Exception:
            logger.debug("metrics guardrail decision failed", exc_info=True)

    def _record_guardrail_decision(
        self, data: dict, run_id: Any, metadata: Optional[dict]
    ) -> None:
        """One guardian / tool-access decision -> one closed "guardrail" span,
        shipped to the collector now (the run may never finish: a killed pod,
        a hung run). It stays in the run for Postgres and the trace view, and
        finalize() does not send it to the collector again."""
        if self._finalized:
            return
        tool_name = str(data.get("tool_name") or "tool")[:255]
        attributes = dict(self._attributes(metadata, self.context) or {})
        for field in _GUARDRAIL_FIELDS:
            value = data.get(field)
            if value is None or value == "" or value == []:
                continue
            if field == "labels":
                value = [str(item)[:255] for item in list(value)[:20]]
            elif field == "reason":
                value = _preview(value)
            attributes["guardrail_" + field] = value
        if data.get("policy_version_hash"):
            attributes["guardrail_version_hash"] = data["policy_version_hash"]
        args = data.get("args")
        span = self._open_span(
            f"agentos-guardrail:{uuid.uuid4()}",
            run_id,
            "guardrail",
            f"guardrail {tool_name}",
            tool_name=tool_name,
            tool_call_id=(str(data["tool_call_id"])[:64] if data.get("tool_call_id") else None),
            mcp_server=(str(data["mcp_server"])[:255] if data.get("mcp_server") else None),
            input_preview=(
                _tool_input_preview(None, args)
                if isinstance(args, dict) and args
                else None
            ),
            attributes=attributes or None,
        )
        self._close_span(span)
        judge_ms = data.get("judge_ms")
        if isinstance(judge_ms, (int, float)) and judge_ms > 0:
            # The event fires after the judge answered: the span covers it.
            span["start_time"] = span["end_time"] - timedelta(milliseconds=judge_ms)
            span["duration_ms"] = round(float(judge_ms), 3)
        row = {k: v for k, v in span.items() if not k.startswith("_")}
        self._stamp_row_identity(row)
        if not getattr(self.context, "capture_previews", True):
            row["input_preview"] = None
            if row.get("attributes"):
                row["attributes"] = {
                    k: v for k, v in row["attributes"].items() if k not in CONTENT_ATTRIBUTES
                } or None
        if otlp_emitter.emit_decision(row):
            span["attributes"] = {**(span.get("attributes") or {}), "exported": True}

    def _stamp_row_identity(self, row: dict) -> None:
        """What finalize's _default_conversation_identity + _stamp_identity
        would add, on ONE row that leaves before finalize. Reads the context,
        never changes it (finalize still decides the run's own identity)."""
        try:
            context = self.context
            identity = self._identity(context)
            if identity.get("session_id") is None:
                session_id = _session_id_default(getattr(context, "user_id", None))
                if session_id:
                    identity["session_id"] = session_id
            if identity.get("conversation_id") is None:
                conversation_id = conversation_id_for(getattr(context, "thread_id", None))
                if conversation_id:
                    identity["conversation_id"] = conversation_id
            if row.get("project_id") is None:
                row["project_id"] = context.project_id
            attributes = dict(row.get("attributes") or {})
            for key, value in identity.items():
                attributes.setdefault(key, value)
            row["attributes"] = attributes or None
        except Exception:
            logger.debug("guardrail row identity failed", exc_info=True)

    def usage_snapshot(self) -> dict[str, Any]:
        """Exact UsageSnapshot shape from the design contract (§1)."""
        unpriced = self._unpriced_calls > 0
        duration_ms = (
            self._final_duration_ms
            if self._final_duration_ms is not None
            else round((time.monotonic() - self._start_mono) * 1000, 3)
        )
        return {
            "trace_id": self.trace_id,
            "input_tokens": self._tokens["input_tokens"],
            "output_tokens": self._tokens["output_tokens"],
            "total_tokens": self._tokens["total_tokens"],
            "reasoning_tokens": self._tokens["reasoning_tokens"],
            "cache_read_tokens": self._tokens["cache_read_tokens"],
            "cache_write_tokens": self._tokens["cache_write_tokens"],
            "llm_calls": self._llm_calls,
            "tool_calls": self._tool_calls,
            "duration_ms": duration_ms,
            "cost_usd": None if unpriced else cost_engine.usd(self._cost_nano_priced),
            "unpriced": unpriced,
            "is_estimated": self._is_estimated,
            "models": sorted(self._models),
            # Total context window for the run's model(s), so the UI can show a
            # "tokens used / window" bar. None until a model is known.
            "context_window": self._context_window(),
        }

    def _context_window(self) -> int | None:
        """Largest context window among the models used this run (or None)."""
        if not self._models:
            return None
        from src.llm_models.model_tiers import context_window_for_model

        return max(context_window_for_model(model) for model in self._models)

    def _attributed_agent(
        self, span: dict[str, Any], span_index: dict[str, dict[str, Any]]
    ) -> tuple[Optional[int], Optional[str]]:
        """Nearest recorded ancestor `agent` span, else the run context."""
        current = span
        seen: set[str] = set()
        while current is not None and current["span_id"] not in seen:
            seen.add(current["span_id"])
            if current["kind"] == "agent" and (
                current.get("agent_id") is not None or current.get("agent_name")
            ):
                return current.get("agent_id"), current.get("agent_name")
            parent_id = current.get("parent_span_id")
            current = span_index.get(parent_id) if parent_id else None
        return self.context.agent_id, self.context.agent_name

    def _build_daily_rollups(self, status: str) -> list[dict[str, Any]]:
        day = self._start_wall.date()
        base = {
            "day": day,
            "project_id": self.context.project_id,
            "template_id": self.context.template_id,
            "entry_point": self.context.entry_point,
        }
        span_index = {span["span_id"]: span for span in self._spans}
        groups: dict[tuple, dict[str, Any]] = {}
        order: list[tuple] = []

        for span in self._spans:
            if span["kind"] != "llm":
                continue
            agent_id, agent_name = self._attributed_agent(span, span_index)
            key = (agent_id, agent_name, span.get("model"))
            if key not in groups:
                groups[key] = {
                    **base,
                    "agent_id": agent_id,
                    "agent_name": agent_name,
                    "model": span.get("model"),
                    "runs": 0,
                    "llm_calls": 0,
                    "tool_calls": 0,
                    "errors": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "reasoning_tokens": 0,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                    "total_tokens": 0,
                    "cost_nano": 0,
                    "unpriced_calls": 0,
                }
                order.append(key)
            group = groups[key]
            group["llm_calls"] += 1
            usage = span.get("usage") or {}
            for token_key in _USAGE_KEYS:
                group[token_key] += _int(usage.get(token_key))
            if span.get("cost_nano") is None:
                group["unpriced_calls"] += 1
            else:
                group["cost_nano"] += span["cost_nano"]

        # The run itself (runs/tool_calls/errors) lands on the first llm group,
        # or on a context-only row when the run made no LLM calls at all.
        if order:
            primary = groups[order[0]]
        else:
            primary = {
                **base,
                "agent_id": self.context.agent_id,
                "agent_name": self.context.agent_name,
                "model": None,
                "runs": 0,
                "llm_calls": 0,
                "tool_calls": 0,
                "errors": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "total_tokens": 0,
                "cost_nano": 0,
                "unpriced_calls": 0,
            }
            groups[("__run__",)] = primary
            order.append(("__run__",))
        primary["runs"] += 1
        primary["tool_calls"] += self._tool_calls
        if status == "error":
            primary["errors"] += 1

        return [groups[key] for key in order]

    def _close_open_spans(self, status: str, error: Any) -> None:
        """Close every span still open; only the root carries the run error.

        A step a failed run left unfinished is an error too, but not its own:
        it is labelled parent_failed and quotes the run's error, so it cannot
        be mistaken for the step that actually failed.
        """
        for span in self._spans:
            if span.get("end_time") is not None:
                continue
            if span["span_id"] == self._root_span_id:
                self._close_span(span, status=status, error=error)
            elif status == "error":
                run_error = (_preview(error) or "")[:_PARENT_ERROR_CHARS]
                self._close_span(
                    span,
                    status="error",
                    error=(
                        f"{_PARENT_FAILED_MESSAGE}: {run_error}"
                        if run_error
                        else _PARENT_FAILED_MESSAGE
                    ),
                    error_type=_PARENT_FAILED,
                )
            else:
                self._close_span(span, status="ok")

    def _stamp_identity(self) -> None:
        """Identity the context learned after a span opened lands on it anyway.

        The trace row is built from the context at finalize, so a project or
        user filled in late reached the trace but not the spans opened before
        it -- which is how spans ended up with project_id NULL under traces
        that had one.
        """
        identity = self._identity(self.context)
        for span in self._spans:
            if span.get("project_id") is None:
                span["project_id"] = self.context.project_id
            attributes = dict(span.get("attributes") or {})
            for key, value in identity.items():
                attributes.setdefault(key, value)
            span["attributes"] = attributes or None

    def _trace_cost_breakdown(self) -> Optional[dict[str, float]]:
        """USD display breakdown summed over llm spans; None when unpriced."""
        if self._unpriced_calls > 0 or not self._llm_calls:
            return None
        breakdown = {
            "input": 0.0,
            "output": 0.0,
            "cache_read": 0.0,
            "cache_write": 0.0,
            "total": 0.0,
        }
        for span in self._spans:
            for key in breakdown:
                breakdown[key] += float((span.get("cost") or {}).get(key) or 0)
        return {k: round(v, 6) for k, v in breakdown.items()}

    def _build_trace_row(
        self, status: str, error: Any, end_wall: Any
    ) -> dict[str, Any]:
        """Assemble the agent_traces row from context + accumulators."""
        unpriced = self._unpriced_calls > 0
        ctx = self.context
        return {
            "trace_id": self.trace_id,
            "project_id": ctx.project_id,
            "user_id": ctx.user_id,
            "role_id": getattr(ctx, "role_id", None),
            "entry_point": ctx.entry_point,
            "agent_id": ctx.agent_id,
            "agent_name": ctx.agent_name,
            "template_id": ctx.template_id,
            "event_id": ctx.event_id,
            "session_key": ctx.session_key,
            "message_id": ctx.message_id,
            "thread_id": ctx.thread_id,
            # The browser visit, the chat and the turn's place in it: on the
            # trace itself, not only on its spans' attributes (ITMLEDSI-9016).
            # Cut to the column widths: an over-long id must not fail the
            # whole batch the trace is written in.
            "session_id": _column_text(getattr(ctx, "session_id", None), 128),
            "conversation_id": _column_text(getattr(ctx, "conversation_id", None), 64),
            "turn_number": _column_int(getattr(ctx, "turn_number", None)),
            "template_version_id": ctx.template_version_id,
            "template_version_number": getattr(ctx, "template_version_number", None),
            "template_name": getattr(ctx, "template_name", None),
            "application_id": getattr(ctx, "application_id", None),
            "agent_version_number": ctx.agent_version_number,
            "agent_version_id": getattr(ctx, "agent_version_id", None),
            "test_run_id": getattr(ctx, "test_run_id", None),
            "test_case_id": getattr(ctx, "test_case_id", None),
            "mcp_build_id": getattr(ctx, "mcp_build_id", None),
            "mcp_server_id": getattr(ctx, "mcp_server_id", None),
            "deployment_id": getattr(ctx, "deployment_id", None),
            "connector_draft_id": getattr(ctx, "connector_draft_id", None),
            "connector_id": getattr(ctx, "connector_id", None),
            "memory_mode": getattr(ctx, "memory_mode", None),
            "memory_source": getattr(ctx, "memory_source", None),
            "status": status,
            "error": _preview(error),
            "start_time": self._start_wall,
            "end_time": end_wall,
            "duration_ms": self._final_duration_ms,
            "llm_calls": self._llm_calls,
            "tool_calls": self._tool_calls,
            "agent_count": sum(
                1
                for s in self._spans
                if s["kind"] == "agent"
                and not (s.get("attributes") or {}).get("run_root")
            )
            or 1,
            "usage": dict(self._tokens),
            "cost_nano": None if unpriced else self._cost_nano_priced,
            "cost": self._trace_cost_breakdown(),
            "is_estimated": 1 if self._is_estimated else 0,
            "models": sorted(self._models),
        }

    @property
    def llm_span_count(self) -> int:
        """How many LLM spans this run has opened so far."""
        return sum(1 for span in self._spans if span["kind"] == "llm")

    def annotate_llm_spans(
        self,
        since: int = 0,
        *,
        status: Optional[str] = None,
        error: Any = None,
        **attributes: Any,
    ) -> None:
        """Label the LLM spans opened after the first ``since`` of them.

        For callers that learn a call's outcome only after the model returned,
        e.g. the evaluation judge marking a reply it could not parse. Must run
        before ``finalize``; never raises.
        """
        try:
            llm_spans = [span for span in self._spans if span["kind"] == "llm"]
            for span in llm_spans[since:]:
                merged = dict(span.get("attributes") or {})
                merged.update({k: v for k, v in attributes.items() if v is not None})
                if status is not None:
                    span["status"] = status
                if error is not None:
                    span["error"] = _preview(error)
                    if _error_type(error):
                        merged["error_type"] = _error_type(error)
                span["attributes"] = merged or None
        except Exception:
            logger.debug("metrics annotate_llm_spans failed", exc_info=True)

    def annotate_root(self, **attributes: Any) -> None:
        """Merge ``attributes`` into the run's root span (e.g. the workflow
        supervisor's per-turn ``supervisor_stats``). A run that opened no span
        has no root and is left alone. Must run before ``finalize``; never
        raises."""
        try:
            root = self._span_index.get(self._root_span_id)
            if root is None:
                return
            merged = dict(root.get("attributes") or {})
            merged.update({k: v for k, v in attributes.items() if v is not None})
            root["attributes"] = merged or None
        except Exception:
            logger.debug("metrics annotate_root failed", exc_info=True)

    def add_finalize_hook(self, hook: Callable[["AosMetricsCallback"], None]) -> None:
        """Run ``hook(self)`` at the start of :meth:`finalize`, before the open
        spans close (e.g. to label the turn's LLM spans with what only the
        caller knows). A hook that raises is logged and skipped; never raises."""
        try:
            hooks = self.__dict__.setdefault("_finalize_hooks", [])
            hooks.append(hook)
        except Exception:
            logger.debug("metrics add_finalize_hook failed", exc_info=True)

    def record_span(
        self,
        kind: str,
        name: str,
        *,
        start_time: Any = None,
        duration_ms: Optional[float] = None,
        status: str = "ok",
        error: Any = None,
        attributes: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        """Record one finished step that is not a LangChain run (a memory read
        or write, ITMLEDSI-8969) as a span under the run's root.

        Before :meth:`finalize` the span joins the trace like any other. After
        it (work that finishes once the trace was written, e.g. the detached
        memory write of a chat turn) the span is enqueued on its own under the
        same ``trace_id``; the writer accepts a batch without a trace row.
        ``input_preview`` / ``output_preview`` stay null. Never raises; returns
        the span row (None on failure).
        """
        try:
            start = start_time or _utcnow()
            elapsed = float(duration_ms) if duration_ms is not None else 0.0
            fields: dict[str, Any] = {
                "start_time": start,
                "_t0": time.monotonic() - elapsed / 1000.0,
                "attributes": {
                    **(self._attributes(None, self.context) or {}),
                    **{k: v for k, v in (attributes or {}).items() if v is not None},
                },
            }
            late = self._finalized
            span = self._open_span(
                f"agentos-{kind}:{uuid.uuid4()}", None, kind, name, **fields
            )
            self._close_span(span, status=status, error=error)
            if duration_ms is not None:
                span["duration_ms"] = round(elapsed, 3)
            if not late:
                return span
            # The trace row is already queued: send this span alone (its
            # attributes already carry the run identity, see _attributes).
            if span.get("project_id") is None:
                span["project_id"] = self.context.project_id
            row = {k: v for k, v in span.items() if not k.startswith("_")}
            metrics_writer.enqueue(None, [row], [])
            return span
        except Exception:
            logger.debug("metrics record_span failed", exc_info=True)
            return None

    def start_span(
        self,
        kind: str,
        name: str,
        *,
        parent: Optional[dict[str, Any]] = None,
        attributes: Optional[dict[str, Any]] = None,
        **columns: Any,
    ) -> Optional[dict[str, Any]]:
        """Open a step that is not a LangChain run and may hold children (a
        tool the Platform Assistant calls by hand, the platform request under
        it; ITMLEDSI-9016). ``parent`` is a span this method returned, else the
        run's root. ``columns`` are span columns (``tool_name``). Close it with
        :meth:`end_span`. Never raises; returns None on failure.
        """
        try:
            run_id = f"agentos-{kind}:{uuid.uuid4()}"
            span = self._open_span(
                run_id,
                (parent or {}).get("_run_id"),
                kind,
                name,
                attributes={
                    **(self._attributes(None, self.context) or {}),
                    **{k: v for k, v in (attributes or {}).items() if v is not None},
                },
                _run_id=run_id,
                _late=self._finalized,
                **columns,
            )
            if kind == "tool" and not self._finalized:
                self._tool_calls += 1
            return span
        except Exception:
            logger.debug("metrics start_span failed", exc_info=True)
            return None

    def end_span(
        self,
        span: Optional[dict[str, Any]],
        *,
        status: str = "ok",
        error: Any = None,
        **attributes: Any,
    ) -> None:
        """Close a span :meth:`start_span` opened, merging ``attributes`` in.

        A span opened before :meth:`finalize` and still open at it was closed
        and written there: nothing more is sent for it. One opened after
        finalize (work on the side that outlives its turn) is enqueued on its
        own under the same ``trace_id``, as :meth:`record_span` does. Never
        raises.
        """
        if span is None:
            return
        try:
            if span.get("end_time") is not None:
                return
            merged = dict(span.get("attributes") or {})
            merged.update({k: v for k, v in attributes.items() if v is not None})
            span["attributes"] = merged or None
            self._close_span(span, status=status, error=error)
            if not span.get("_late"):
                return
            if span.get("project_id") is None:
                span["project_id"] = self.context.project_id
            row = {k: v for k, v in span.items() if not k.startswith("_")}
            metrics_writer.enqueue(None, [row], [])
        except Exception:
            logger.debug("metrics end_span failed", exc_info=True)

    def finalize(self, status: str = "ok", error: Any = None) -> None:
        """Close open spans, build trace/span/rollup rows, enqueue. Idempotent."""
        try:
            if self._finalized:
                return
            for hook in list(self.__dict__.get("_finalize_hooks") or []):
                try:
                    hook(self)
                except Exception:
                    logger.debug("metrics finalize hook failed", exc_info=True)
            self._finalized = True

            self._refresh_run_root()
            self._close_open_spans(status, error)
            end_wall = _utcnow()
            self._final_duration_ms = round(
                (time.monotonic() - self._start_mono) * 1000, 3
            )

            root = self._span_index.get(self._root_span_id)
            if root is not None and (root.get("attributes") or {}).get("run_root"):
                root["end_time"] = end_wall
                root["duration_ms"] = self._final_duration_ms
            # A thread id the run learned after it started still names the
            # conversation.
            self._default_conversation_identity()
            self._stamp_identity()
            trace_row = self._build_trace_row(status, error, end_wall)
            span_rows = [
                {k: v for k, v in span.items() if not k.startswith("_")}
                for span in self._spans
            ]
            if not getattr(self.context, "capture_previews", True):
                # Prompts here carry connector fields and generated code.
                for row in span_rows:
                    row["input_preview"] = None
                    row["output_preview"] = None
                    if row.get("attributes"):
                        row["attributes"] = {
                            k: v
                            for k, v in row["attributes"].items()
                            if k not in CONTENT_ATTRIBUTES
                        } or None
            daily_rollups = self._build_daily_rollups(status)

            metrics_writer.enqueue(trace_row, span_rows, daily_rollups)
            # Continuous export to the OTel Collector: the same finished run,
            # converted and shipped as it completes rather than by a scheduled
            # batch. A no-op unless OTEL_EXPORTER_OTLP_ENDPOINT is set, and a
            # non-blocking queue put either way, so a stalled collector can
            # never delay the Postgres write above or the chat turn.
            otlp_emitter.emit(trace_row, span_rows)
        except Exception:
            logger.exception("metrics finalize failed")


# ----------------------------------------------------------------------
# Runs recorded elsewhere (deployed standalone apps)
# ----------------------------------------------------------------------

#: The span fields a recorded run may carry in, with their length limits.
#: Anything else on a recorded span is dropped.
_RECORDED_SPAN_TEXT = {
    "name": 255,
    "agent_name": 255,
    "model": 255,
    "provider": 64,
    "tool_name": 255,
    "tool_call_id": 255,
    "mcp_server": 255,
}
_RECORDED_SPAN_KINDS = {"agent", "llm", "tool", "handoff", "guardrail"}
#: Span attributes the platform decides, never the recording process: who and
#: where (re-stamped from the trusted context) and the model catalog labels
#: (re-read from this platform's catalog).
_TRUSTED_ATTRIBUTES = {
    "user_id",
    "project_id",
    "role_id",
    "template_id",
    "template_version_id",
    "template_version_number",
    "template_name",
    "application_id",
    "agent_version_id",
    "agent_version_number",
    "event_id",
    "thread_id",
    "session_key",
    "session_id",
    "conversation_id",
    "turn_number",
    # No longer set by the platform (item 20), but still reserved: a recorder
    # must not label its spans with an orchestration run id.
    "run_id",
    "message_id",
    "test_run_id",
    "test_case_id",
    "judged_trace_id",
    "judged_span_id",
    "judge_agent_id",
    "connector_draft_id",
    "connector_id",
    "deployment_id",
    "invocation_channel",
    "model_category",
    "model_context_window",
    # Looked up by the metrics writer from this platform's knowledge_graphs.
    "kg_id",
    # Whether a span already went to the collector is this platform's own
    # bookkeeping: a recorder must not be able to keep a span from export.
    "exported",
}
_MAX_RECORDED_ATTRIBUTES = 64


def _parse_time(value: Any) -> Optional[datetime]:
    """An ISO timestamp from a recorded run, as an aware UTC datetime."""
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _recorded_uuid(value: Any) -> Optional[str]:
    try:
        return str(uuid.UUID(str(value)))
    except (TypeError, ValueError, AttributeError):
        return None


def _recorded_number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def _recorded_prompt_breakdown(value: Any) -> Optional[dict[str, int]]:
    """Accept only the known, non-negative integer counters from a recorder."""
    required = (
        "system_chars",
        "tools_chars",
        "history_chars",
        "tool_results_chars",
        "user_chars",
        "messages_n",
        "tools_n",
    )
    if not isinstance(value, dict) or any(key not in value for key in required):
        return None
    counts = {key: value[key] for key in (*required, "context_chars") if key in value}
    if not all(type(count) is int and 0 <= count < 2**63 for count in counts.values()):
        return None
    return counts


def _recorded_attributes(value: Any) -> Optional[dict[str, Any]]:
    """Scalar attributes and validated prompt counts; no arbitrary nested data."""
    if not isinstance(value, dict):
        return None
    attributes: dict[str, Any] = {}
    # Reserve a slot for valid chat counts before optional recorder attributes.
    breakdown = _recorded_prompt_breakdown(value.get("prompt_breakdown"))
    if breakdown is not None:
        attributes["prompt_breakdown"] = breakdown
    for key, item in value.items():
        key = str(key)[:64]
        if (
            key == "prompt_breakdown"
            or key in _TRUSTED_ATTRIBUTES
            or len(attributes) >= _MAX_RECORDED_ATTRIBUTES
        ):
            continue
        if isinstance(item, (bool, int, float)) or item is None:
            attributes[key] = item
        elif isinstance(item, str):
            # Prompt content is kept whole and redacted again, like the
            # span's own previews.
            attributes[key] = (
                _content(item) if key in CONTENT_ATTRIBUTES else item[:PREVIEW_CHARS]
            )
        elif isinstance(item, list) and all(isinstance(i, str) for i in item):
            attributes[key] = [i[:255] for i in item[:20]]
    return attributes or None


def _recorded_span(
    raw: Any, trace_id: str, span_ids: dict[str, str]
) -> Optional[dict[str, Any]]:
    """One recorded span in the shape finalize() builds, or None to drop it.

    Previews and errors go through ``_preview`` again: the recording process
    redacts with the same rules, but what reaches the platform's tables is
    the platform's decision.
    """
    if not isinstance(raw, dict) or raw.get("kind") not in _RECORDED_SPAN_KINDS:
        return None
    span_id = span_ids.get(str(raw.get("span_id")))
    start = _parse_time(raw.get("start_time"))
    if span_id is None or start is None:
        return None
    usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else None
    span: dict[str, Any] = {
        "span_id": span_id,
        "trace_id": trace_id,
        "parent_span_id": span_ids.get(str(raw.get("parent_span_id"))),
        "project_id": None,
        "kind": raw["kind"],
        # Registry ids are the recorder's own numbering; the agent name is
        # what identifies an agent on both sides.
        "agent_id": None,
        "status": "error" if raw.get("status") == "error" else "ok",
        "error": _preview(raw.get("error")) if raw.get("error") else None,
        "start_time": start,
        "end_time": _parse_time(raw.get("end_time")) or start,
        "duration_ms": _recorded_number(raw.get("duration_ms")),
        "input_preview": _recorded_content(raw.get("input_preview")),
        "output_preview": _recorded_content(raw.get("output_preview")),
        "usage": (
            {key: _int(usage.get(key)) for key in _USAGE_KEYS} if usage else None
        ),
        "cost_nano": None,
        "cost": None,
        "is_estimated": 1 if raw.get("is_estimated") else 0,
        "attributes": _recorded_attributes(raw.get("attributes")),
    }
    for key, limit in _RECORDED_SPAN_TEXT.items():
        value = raw.get(key)
        span[key] = str(value)[:limit] if value not in (None, "") else None
    # Knowledge base outcome, decided here from the relayed previews, so a
    # deployed app's spans read like the platform's own (ITMLEDSI-8939).
    annotate_kg_span(span)
    return span


def _price_recorded_llm_span(span: dict[str, Any]) -> None:
    """Cost and catalog labels for one recorded LLM span, from this platform."""
    usage = span["usage"] or dict.fromkeys(_USAGE_KEYS, 0)
    span["usage"] = usage
    span["cost_nano"], span["cost"] = cost_engine.compute_cost(span["model"], usage)
    category, window = model_catalog_cache.lookup(span["model"])
    labels = {"model_category": category, "model_context_window": window}
    labels = {k: v for k, v in labels.items() if v is not None}
    if labels:
        span["attributes"] = {**(span["attributes"] or {}), **labels}


def agent_name_key(name: Any) -> Optional[str]:
    """An agent name as both sides spell it: the app's graph turns
    ``postgres-query-agent`` into the node ``postgres_query_agent``."""
    key = re.sub(r"[^a-z0-9]+", "_", str(name or "").lower()).strip("_")
    return key or None


def _apply_recorded_agent(span: dict[str, Any], agents: dict[str, dict]) -> None:
    """The platform's id and version for the agent a recorded span names."""
    agent = agents.get(agent_name_key(span.get("agent_name")) or "")
    if not agent:
        return
    span["agent_id"] = agent.get("agent_id")
    versions = {
        key: agent.get(key)
        for key in ("agent_version_id", "agent_version_number")
        if agent.get(key) is not None
    }
    if versions:
        span["attributes"] = {**(span["attributes"] or {}), **versions}


def replay_recorded_run(
    context: RunContext,
    trace_row: dict[str, Any],
    span_rows: list[Any],
    *,
    span_attributes: Optional[dict[str, Any]] = None,
    agents: Optional[dict[str, dict]] = None,
) -> Optional[str]:
    """Price, attribute and ship a run that another process recorded.

    A deployed standalone app records its chat turns with this same callback
    but can neither price them (it has no ``model_pricing``) nor be trusted
    about its platform identity. It sends the finished rows here, and they
    come out as if this process had recorded the run: costed by this
    platform's pricing, labelled from its model catalog, stamped with the
    trusted ``context`` (whatever identity the recorder claimed is
    discarded), then written and exported through the same writer and OTLP
    emitter as every other run.

    ``span_attributes`` land on every span on top of the context identity
    (the deployment and channel). ``agents`` maps ``agent_name_key`` to the
    platform's ``agent_id`` / ``agent_version_id`` / ``agent_version_number``
    for the agents the app shipped with: the recorder's own agent ids are not
    the platform's, but the names are. Returns the trace id, or None when
    nothing usable arrived. Never raises.
    """
    try:
        if not isinstance(trace_row, dict):
            return None
        callback = AosMetricsCallback(
            context,
            trace_id=_recorded_uuid(trace_row.get("trace_id")),
            create_root=False,
        )
        # Fresh span ids, remapped consistently: a recorded id is trusted to
        # link the recorder's own spans, never to be unique here.
        span_ids = {
            str(raw.get("span_id")): str(uuid.uuid4())
            for raw in span_rows
            if isinstance(raw, dict) and raw.get("span_id") is not None
        }
        for raw in span_rows:
            span = _recorded_span(raw, callback.trace_id, span_ids)
            if span is None:
                continue
            if span_attributes:
                span["attributes"] = {**(span["attributes"] or {}), **span_attributes}
            if agents:
                _apply_recorded_agent(span, agents)
            if span["kind"] == "tool":
                # An app deployed before the handoff kind existed records its
                # transfer calls as tools; classify them as this platform does.
                target = _handoff_target(
                    span.get("tool_name") or span.get("name"), span.get("mcp_server")
                )
                if target is not None:
                    span["kind"] = "handoff"
                    span["attributes"] = {
                        **(span["attributes"] or {}),
                        "to_agent": target[:255],
                        **(
                            {"from_agent": span["agent_name"]}
                            if span.get("agent_name")
                            else {}
                        ),
                    }
            if span["kind"] == "llm":
                _price_recorded_llm_span(span)
                callback._accumulate_llm(
                    span["usage"],
                    span["cost_nano"],
                    bool(span["is_estimated"]),
                    span["model"],
                )
            elif span["kind"] == "tool":
                callback._tool_calls += 1
            callback._spans.append(span)
            callback._span_index[span["span_id"]] = span
        if not callback._spans:
            return None

        recorded_root = next(
            (s for s in callback._spans if s["parent_span_id"] is None),
            callback._spans[0],
        )
        start = _parse_time(trace_row.get("start_time")) or recorded_root["start_time"]
        end = _parse_time(trace_row.get("end_time")) or max(
            span["end_time"] for span in callback._spans
        )
        callback._start_wall = start
        root = next(
            (
                s
                for s in callback._spans
                if s["kind"] == "agent"
                and s["parent_span_id"] is None
                and (s.get("attributes") or {}).get("run_root") is True
            ),
            None,
        )
        if root is None:
            # Older recorders had only model/step roots. Persist the same
            # run envelope that export previously created only on the wire.
            root = callback._start_run_root()
            if recorded_root["kind"] == "agent":
                root["agent_id"] = recorded_root.get("agent_id")
                root["agent_name"] = recorded_root.get("agent_name")
                root["input_preview"] = recorded_root.get("input_preview")
                root["output_preview"] = recorded_root.get("output_preview")
                for key in ("agent_version_id", "agent_version_number"):
                    value = (recorded_root.get("attributes") or {}).get(key)
                    if value is not None:
                        root["attributes"].setdefault(key, value)
        if span_attributes:
            root["attributes"] = {**(root.get("attributes") or {}), **span_attributes}
        root["attributes"]["run_root"] = True
        root["parent_span_id"] = None
        callback._root_span_id = root["span_id"]
        for span in callback._spans:
            if span is not root and span.get("attributes"):
                span["attributes"].pop("run_root", None)
            if span is not root and span["parent_span_id"] not in callback._span_index:
                span["parent_span_id"] = root["span_id"]

        callback._final_duration_ms = _recorded_number(
            trace_row.get("duration_ms")
        ) or round((end - start).total_seconds() * 1000, 3)
        callback._finalized = True

        status = "error" if trace_row.get("status") == "error" else "ok"
        error = trace_row.get("error") if status == "error" else None
        callback._refresh_run_root()
        root.update(
            start_time=start,
            end_time=end,
            duration_ms=callback._final_duration_ms,
            status=status,
            error=_preview(error),
        )
        if status == "error" and (recorded_root.get("attributes") or {}).get(
            "error_type"
        ):
            root["attributes"] = {
                **(root.get("attributes") or {}),
                "error_type": recorded_root["attributes"]["error_type"],
            }
        callback._stamp_identity()
        built = callback._build_trace_row(status, error, end)
        rows = [dict(span) for span in callback._spans]
        rollups = callback._build_daily_rollups(status)

        metrics_writer.enqueue(built, rows, rollups)
        otlp_emitter.emit(built, rows)
        return callback.trace_id
    except Exception:
        logger.exception("replay of a recorded run failed")
        return None
