# Source: agentbuilder-be src/llm_models/context_overflow.py -- an identical
# copy below this note (test/test_standalone_context_guard.py compares them).
"""Recognise a context-length rejection (CONTEXT-MANAGEMENT-GAPS-PLAN, BE-1/BE-2).

The typed error comes from the multiplexer library from 0.7.0 on
(``aos_multiplexer.ContextWindowExceededError``, a ``requests.HTTPError``
subclass, and ``aos_multiplexer.is_context_overflow``). Images vendor the
multiplexer at build time, so an image may still carry 0.6.x: the import is
guarded and this module then defines the same class name locally (also an
``HTTPError`` subclass) and recognises the rejection itself, from the
exception's response body, status and message, with the ONE table below.

Add a message measured on the ROK gateway to ``OVERFLOW_PATTERNS`` and mark
it as captured; nothing else reads message text.

Not recognisable here: on multiplexer < 0.7.0 a STREAMED Responses-route
overflow surfaces as ``RuntimeError("Responses stream reported failure:
error")`` -- the failure event's code and message are dropped before the
exception is built, so nothing in it says "overflow". That case keeps today's
behaviour (the turn fails with that error); 0.7.0 raises the typed error.
"""

from __future__ import annotations

import re
from typing import Any

import requests

try:  # multiplexer >= 0.7.0
    from aos_multiplexer import ContextWindowExceededError
    from aos_multiplexer import is_context_overflow as _multiplexer_is_overflow

    MULTIPLEXER_TYPED_ERROR = True
except ImportError:  # 0.6.x and older: same name, recognised here
    MULTIPLEXER_TYPED_ERROR = False
    _multiplexer_is_overflow = None

    class ContextWindowExceededError(requests.HTTPError):  # type: ignore[no-redef]
        """The prompt does not fit the model's context window (local
        stand-in for the multiplexer 0.7.0 class). Never resend it."""


#: How a rejection says the prompt does not fit. ("code", value) matches an
#: error ``code`` or ``type`` exactly; ("text", regex) matches the error
#: message. A generic code (invalid_request_error, unsupported_request_value)
#: must never be listed: every rejection of its kind carries it. Counts may
#: carry thousands separators ("236,291"). Kept consistent with the
#: multiplexer 0.7.0 table (msal_provider._CONTEXT_OVERFLOW_PATTERNS); the
#: captured bodies are test fixtures (test/fixtures/be0_overflow_bodies.json).
OVERFLOW_PATTERNS: tuple[tuple[str, Any], ...] = (
    # Azure OpenAI chat route (every model) and Responses route (streamed or not).
    ("code", "context_length_exceeded"),  # captured from the ROK gateway 2026-11-23 (BE-0)
    # OpenAI: one message string over the per-string maximum (in characters).
    ("code", "string_above_max_length"),  # documented by provider, not captured from this gateway
    # Chat route, gpt-4o / gpt-4.1 / o1: "This model's maximum context length is
    # 128000 tokens. However, your messages resulted in 166407 tokens. ..."
    ("text", re.compile(r"maximum context length is [\d,]+ tokens", re.IGNORECASE)),  # captured from the ROK gateway 2026-11-23 (BE-0)
    # Chat route, gpt-5.x: "Input tokens exceed the configured limit of 272000
    # tokens. Your messages resulted in 520006 tokens. ..." (an input limit).
    ("text", re.compile(r"input tokens exceed the configured limit of [\d,]+ tokens", re.IGNORECASE)),  # captured from the ROK gateway 2026-11-23 (BE-0)
    # Claude via Foundry, HTTP 400 invalid_request_error with no code, thinking
    # on or off, streamed or not (before any stream starts):
    # "prompt is too long: 260023 tokens > 200000 maximum".
    ("text", re.compile(r"prompt is too long", re.IGNORECASE)),  # captured from the ROK gateway 2026-11-23 (BE-0)
    # Llama via Foundry (code unsupported_request_value is generic, so text
    # only): "Request context length (236,291 tokens) exceeds the maximum
    # sequence length for this model (131,072 tokens)."
    (
        "text",
        re.compile(
            r"request context length \([\d,]+ tokens\) exceeds the maximum sequence length",
            re.IGNORECASE,
        ),
    ),  # captured from the ROK gateway 2026-11-23 (BE-0)
    # Responses route, buffered (HTTP 400) and in-stream, no numbers: "Your
    # input exceeds the context window of this model. ..."
    ("text", re.compile(r"exceeds the context window", re.IGNORECASE)),  # captured from the ROK gateway 2026-11-23 (BE-0)
)
_CODES = frozenset(value for kind, value in OVERFLOW_PATTERNS if kind == "code")
_TEXTS = tuple(value for kind, value in OVERFLOW_PATTERNS if kind == "text")
#: Statuses a context-length rejection comes with (the multiplexer's set; no
#: 413 was seen up to a 7.4 MB body); None = no HTTP status (a failure
#: reported inside a stream). The size-induced 429 (a request over the
#: deployment's per-minute token limit) is recognised only as multiplexer
#: 0.7.0's typed error, never from a bare 429 here.
_STATUSES = frozenset({400, 422})
_MAX_DEPTH = 6


def _body(response: Any) -> dict[str, Any] | None:
    try:
        data = response.json()
    except Exception:  # noqa: BLE001 - not JSON, or no body
        return None
    return data if isinstance(data, dict) else None


def _error_fields(data: dict[str, Any] | None) -> tuple[set[str], str]:
    """(codes, message) of an error body: ``{"error": {code, type, message}}``,
    a bare ``{code, message}``, or a stream failure event's ``response.error``."""
    if not data:
        return set(), ""
    error = data.get("error")
    if not isinstance(error, dict):
        nested = data.get("response")
        error = nested.get("error") if isinstance(nested, dict) else None
    if not isinstance(error, dict):
        error = data
    codes = {str(error[key]) for key in ("code", "type") if error.get(key)}
    message = error.get("message")
    return codes, str(message) if message else ""


def message_says_overflow(text: str | None) -> bool:
    """True when an error message matches a documented overflow message."""
    return bool(text) and any(pattern.search(text) for pattern in _TEXTS)


def response_is_overflow(response: Any) -> bool:
    """True when an HTTP response is a context-length rejection."""
    status = getattr(response, "status_code", None)
    if status is not None and status not in _STATUSES:
        return False
    codes, message = _error_fields(_body(response))
    return bool(codes & _CODES) or message_says_overflow(message)


def _status(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int):
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


def _one_is_overflow(exc: BaseException) -> bool:
    if isinstance(exc, ContextWindowExceededError):
        return True
    if _multiplexer_is_overflow is not None:
        try:
            if _multiplexer_is_overflow(exc):
                return True
        except Exception:  # noqa: BLE001 - a classifier must never raise
            pass
    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) is not None:
        return response_is_overflow(response)
    status = _status(exc)
    if status is not None and status not in _STATUSES:
        return False
    # No response object (an SDK error, or a failure event inside a stream):
    # its own code / body / message.
    codes = {str(v) for v in (getattr(exc, "code", None), getattr(exc, "type", None)) if v}
    if codes & _CODES:
        return True
    body_codes, body_message = _error_fields(
        getattr(exc, "body", None) if isinstance(getattr(exc, "body", None), dict) else None
    )
    if body_codes & _CODES or message_says_overflow(body_message):
        return True
    return message_says_overflow(str(exc))


def is_context_overflow(exc: BaseException | None) -> bool:
    """True when ``exc``, or an exception it wraps, is a context-length
    rejection. Never raises. An exception marked ``aos_context_final`` (the
    context guard's own ending) is not one, whatever it wraps."""
    seen = 0
    while exc is not None and seen <= _MAX_DEPTH:
        if getattr(exc, "aos_context_final", False):
            return False
        try:
            if _one_is_overflow(exc):
                return True
            for sub in getattr(exc, "exceptions", None) or ():
                if is_context_overflow(sub):
                    return True
        except Exception:  # noqa: BLE001
            return False
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return False


def overflow_error(response: Any, message: str, *, model: str | None = None) -> ContextWindowExceededError:
    """The typed error for a rejected ``response`` (what ``raise_for_status``
    would have raised, with the same ``.response``)."""
    error = ContextWindowExceededError(message, response=response)
    # Set after construction: the 0.7.0 constructor's keywords are not relied on.
    for name, value in (("model", model), ("status", getattr(response, "status_code", None))):
        try:
            setattr(error, name, value)
        except Exception:  # noqa: BLE001
            pass
    return error
