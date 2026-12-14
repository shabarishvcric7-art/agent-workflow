"""
LangChain BaseChatModel implementation for the Rockwell/custom MSAL-authenticated LLM API.

The model calls:
    POST {api_base}/openai/deployments/{deployment_name}/chat/completions?api-version={api_version}

Authentication headers injected per request:
    Authorization: Bearer <msal_token>
    Ocp-Apim-Subscription-Key: <subscription_key>   (if provided)
    Content-Type: application/json
"""

import asyncio
import contextvars
import inspect
import json
import logging
import random
import re
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http.cookiejar import DefaultCookiePolicy
from typing import Any, Callable, Dict, Generator, Iterator, List, NamedTuple, Optional, Sequence, Tuple, Union

import requests
import requests.adapters
from pydantic import Field
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    ChatMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable

from .attribution import gateway_attribution_headers
from .credential_parser import MsalCredentials, parse_msal_credentials
from .exception import ContextWindowExceededError, ContextWindowExceededStreamError
from .msal_auth import MsalTokenProvider, shared_token_provider
from .msal_auth import MsalTokenProvider as _RealMsalTokenProvider

logger = logging.getLogger("aos_multiplexer.msal_provider")

# f044: the blanket suppression of InsecureRequestWarning is deliberately gone.
# When verification is disabled that is exactly the moment an operator needs to
# see the warning rather than have it silenced. (The suppression was itself
# evidence that the insecure path was being exercised by design.)

_TRUE = ("true", "1", "yes", "on")
_FALSE = ("false", "0", "no", "off")
_warned_no_tls = False


class _RetryNotice:
    """Duck-typed stand-in for ``tenacity.RetryCallState``.

    LangChain's ``on_retry`` hook is shaped around tenacity, which these
    clients do not use -- they retry by hand. Handlers only read the fields
    the built-in tracer does, so carry those and nothing else.
    """

    outcome = None
    next_action = None
    idle_for = 0.0

    def __init__(self, attempt_number: int) -> None:
        self.attempt_number = attempt_number


def notify_retry(run_manager: Optional[Any], attempt_number: int = 1) -> None:
    """Tell the run's callbacks this model call is being sent again.

    The gateway clients re-send a rejected request by hand (a clamped token
    limit, dropped stream/cache/reasoning params, reshaped token params). Without
    this the retry is invisible: one LLM span whose latency and cost nobody can
    explain. ``run_manager`` is None outside a LangChain run, and observability
    must never break a model call, so every failure here is swallowed.
    """
    on_retry = getattr(run_manager, "on_retry", None)
    if on_retry is None:
        return
    try:
        result = on_retry(_RetryNotice(attempt_number))
        if inspect.iscoroutine(result):  # an async manager: never awaited here
            result.close()
    except Exception:
        logger.debug("on_retry callback failed", exc_info=True)


def run_manager_kwarg(run_manager: Optional[Any]) -> Dict[str, Any]:
    """``{"run_manager": rm}`` when there is one, else nothing.

    Lets a call site forward the manager without changing the call (and so
    without breaking a stub that predates it) when there is no run.
    """
    return {} if run_manager is None else {"run_manager": run_manager}


# Transient gateway failures: retried with backoff instead of failing the turn
# on the first attempt. A 400/422 is NOT one of these -- that has its own
# resend logic (_post_chat / _post_responses), which needs the body to say a
# parameter was rejected. A read timeout is not retried either: the request
# reached the model and may still be running there.
_RETRY_STATUSES = frozenset({429, 502, 503, 504})
_RETRY_ATTEMPTS_ENV = "ROCKGPT_RETRY_MAX_ATTEMPTS"  # 1 = no retry
_RETRY_BUDGET_ENV = "ROCKGPT_RETRY_BUDGET_S"
_DEFAULT_RETRY_ATTEMPTS = 3
_DEFAULT_RETRY_BUDGET_SECONDS = 60.0
_RETRY_BASE_DELAY_SECONDS = 1.0
_RETRY_AFTER_CAP_SECONDS = 30.0


def _env_positive(name: str, default: Any, cast: Any) -> Any:
    """A positive number from the environment; unset, junk or <= 0 -> default."""
    import os

    try:
        value = cast((os.getenv(name) or "").strip())
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _retry_after_seconds(response: Any) -> Optional[float]:
    """``Retry-After`` as seconds (delta-seconds or an HTTP date), else None."""
    value = ((getattr(response, "headers", None) or {}).get("Retry-After") or "").strip()
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


# A 429 for a request that is by itself over the deployment's per-minute token
# limit can never succeed on a resend. Measured on the ROK gateway 2026-11-23
# (BE-0): o3-mini on the Responses route answered 429 rate_limit_exceeded with
# x-ratelimit-limit-tokens: 100000 for a request the gateway charged at its
# characters / 4. On by default; false/0/off retries it like any other 429.
_OVERSIZE_429_ENV = "ROCKGPT_OVERSIZE_429_FINAL"
_RATELIMIT_LIMIT_TOKENS_HEADER = "x-ratelimit-limit-tokens"
_CHARS_PER_CHARGED_TOKEN = 4


def _ratelimit_limit_tokens(response: Any) -> Optional[int]:
    """The ``x-ratelimit-limit-tokens`` header as a positive int, else None."""
    headers = getattr(response, "headers", None) or {}
    value = headers.get(_RATELIMIT_LIMIT_TOKENS_HEADER)
    if value is None and isinstance(headers, dict):  # a plain dict is case-sensitive
        lowered = {str(k).lower(): v for k, v in headers.items()}
        value = lowered.get(_RATELIMIT_LIMIT_TOKENS_HEADER)
    try:
        limit = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return limit if limit > 0 else None


def _raise_if_oversize_429(
    response: Any, request_chars: Optional[int], model: Optional[str], what: str
) -> None:
    """Raise ``ContextWindowExceededError`` for a 429 the request size alone causes.

    Only when the status is 429, the response states its token limit, and the
    request's estimated charge (``request_chars`` / 4) is over it. Anything
    else returns, and the 429 is retried as before.
    """
    if response.status_code != 429 or not request_chars:
        return
    limit = _ratelimit_limit_tokens(response)
    if limit is None:
        return
    estimate = request_chars // _CHARS_PER_CHARGED_TOKEN
    if estimate <= limit or not _env_flag(_OVERSIZE_429_ENV, True):
        return
    logger.warning(
        "%s: HTTP 429 for a request of ~%d tokens, over the deployment's token "
        "rate limit of %d; not retrying",
        what,
        estimate,
        limit,
    )
    _codes, _param, message = _rejection_fields(response)
    try:
        response.raise_for_status()
        failure: Optional[requests.HTTPError] = None
        error_text = f"{response.status_code} Client Error"
    except requests.HTTPError as exc:
        failure = exc
        error_text = str(exc)
    if message and message != (getattr(response, "text", None) or ""):
        error_text = f"{error_text} -- {message[:500]}"
    error = ContextWindowExceededError(
        error_text,
        response=response,
        request=getattr(failure, "request", None),
        model=model,
        status=429,
        code="rate_limit_exceeded",
        raw_message=message,
        limit_tokens=limit,
        requested_tokens=estimate,
    )
    if failure is not None:
        raise error from failure
    raise error


def send_with_retry(
    send: Callable[[], requests.Response],
    run_manager: Optional[Any] = None,
    what: str = "gateway request",
    request_chars: Optional[int] = None,
    model: Optional[str] = None,
) -> requests.Response:
    """Call ``send`` until it is not a transient failure, within the budget.

    Retries HTTP 429/502/503/504 and failed connects (connection errors,
    connect timeouts; not TLS errors). At most ``ROCKGPT_RETRY_MAX_ATTEMPTS``
    attempts (default 3) inside ``ROCKGPT_RETRY_BUDGET_S`` seconds (default
    60): ~1 s then ~2 s with jitter, or the server's ``Retry-After`` capped at
    30 s, and never past the budget. Each retry is reported to
    ``run_manager``'s callbacks.

    ``send`` only POSTs; a streamed body is read by the caller after this
    returns, so nothing is retried once a chunk has reached the caller. After
    the last attempt the transient response is returned for the caller to
    raise as before (``raise_for_status`` -> ``HTTPError`` with
    ``.response``), and a connect failure is re-raised as it is.

    ``request_chars`` (the serialized body's length) lets a 429 that the
    request's size alone causes be raised at once as
    ``ContextWindowExceededError`` instead of retried (see
    ``_raise_if_oversize_429``); without it every 429 is retried as before.
    """
    attempts = _env_positive(_RETRY_ATTEMPTS_ENV, _DEFAULT_RETRY_ATTEMPTS, int)
    budget = _env_positive(_RETRY_BUDGET_ENV, _DEFAULT_RETRY_BUDGET_SECONDS, float)
    started = time.monotonic()
    attempt = 1
    while True:
        failure: Optional[BaseException] = None
        response: Optional[requests.Response] = None
        try:
            response = send()
        except requests.exceptions.SSLError:
            raise  # a certificate problem fails the same way every time
        except requests.exceptions.ConnectionError as exc:  # includes ConnectTimeout
            if attempt >= attempts:
                raise
            failure = exc
        if response is not None:
            _raise_if_oversize_429(response, request_chars, model, what)
        if response is not None and (
            response.status_code not in _RETRY_STATUSES or attempt >= attempts
        ):
            return response

        backoff = _RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1))
        delay = backoff * (1 + 0.25 * random.random())
        if response is not None:
            retry_after = _retry_after_seconds(response)
            if retry_after is not None:
                delay = retry_after
        remaining = budget - (time.monotonic() - started)
        if remaining <= 0:
            if failure is not None:
                raise failure
            return response
        delay = min(delay, _RETRY_AFTER_CAP_SECONDS, remaining)
        logger.warning(
            "%s failed (%s); retrying in %.1fs (attempt %d of %d)",
            what,
            f"HTTP {response.status_code}" if response is not None else type(failure).__name__,
            delay,
            attempt + 1,
            attempts,
        )
        if response is not None:
            close = getattr(response, "close", None)
            if close is not None:
                close()  # hand the pooled connection back
        notify_retry(run_manager, attempt)
        time.sleep(delay)
        attempt += 1

# A long reply on a plain chat model used to die at 60s: one blocking POST, and
# a 30,000-token answer takes several minutes. The buffered fallback now gets
# the same headroom as the reasoning client; the gateway LB still reaps a
# silent connection at ~230s(QA)/~300s(dev), which is why streaming is the
# default (below).
_CHAT_REQUEST_TIMEOUT_SECONDS = 300
# Streaming: connect timeout, then max silence BETWEEN chunks (not total).
_CHAT_STREAM_TIMEOUT_SECONDS = (30, 310)
# Kill switch for wire-level SSE ("stream": true) on chat/completions. On by
# default: streamed tokens are what keep the LB idle timer from reaping a long
# reply. Set to false only to fall back to single-shot POSTs.
_CHAT_STREAM_ENV_FLAG = "ROCKGPT_CHAT_STREAM"

# How a deployment says the requested ceiling is over its maximum. Both forms
# were returned by the ROK gateway on 2026-11-11 for max_tokens=10,000,000:
#   Azure OpenAI: "... This model supports at most 32768 completion tokens ..."
#   Anthropic:    "max_tokens: 10000000 > 64000, which is the maximum allowed ..."
_MAX_TOKENS_REJECTION = re.compile(
    r"supports at most (\d+)|>\s*(\d+), which is the maximum allowed"
)


def max_tokens_from_rejection(body: Optional[str]) -> Optional[int]:
    """The model's output maximum named in a 400 body, or None.

    Lets a client ask for a model's full reply length without a table of every
    model: an over-stated ceiling comes back with the real one, and one retry
    at that figure succeeds.
    """
    match = _MAX_TOKENS_REJECTION.search(body or "")
    if not match:
        return None
    return int(match.group(1) or match.group(2))


# A 400/422 is resent with a parameter dropped or reshaped only when the body
# says a parameter was rejected. Anything else -- context length, content
# filter, a malformed message -- fails the same way on every resend, so it is
# raised at once instead of burning rate limit (and, on the Responses API,
# stripping the call's reasoning).
_PARAM_REJECTION_CODES = frozenset(
    {"unsupported_parameter", "unsupported_value", "unknown_parameter", "extra_forbidden"}
)

# How a rejection says the prompt does not fit the model's context window --
# the one table classify_context_overflow reads. ("code", value) matches an
# error code/type exactly; ("text", regex) matches the error message, and its
# named groups ``limit`` / ``requested`` are read as token counts. A generic
# code such as invalid_request_error or unsupported_request_value must never
# be listed: it is on every rejection of its kind. Counts may carry thousands
# separators ("236,291"). The captured bodies are test fixtures
# (tests/fixtures/be0_bodies.json).
_CONTEXT_OVERFLOW_PATTERNS: Tuple[Tuple[str, Any], ...] = (
    # Azure OpenAI chat route (every model) and Responses route (streamed or not).
    ("code", "context_length_exceeded"),  # captured from the ROK gateway 2026-11-23 (BE-0)
    # OpenAI: one message string over the per-string maximum (in characters).
    ("code", "string_above_max_length"),  # documented by provider, not captured from this gateway
    # Chat route, gpt-4o / gpt-4.1 / o1: "This model's maximum context length is
    # 128000 tokens. However, your messages resulted in 166407 tokens. ..."
    # The "However, you requested N tokens" form is documented by the
    # provider and was not seen on this gateway.
    (
        "text",
        re.compile(
            r"maximum context length is (?P<limit>[\d,]+) tokens"
            r"(?:.*?(?:resulted in|requested) (?P<requested>[\d,]+) tokens)?",
            re.IGNORECASE | re.DOTALL,
        ),
    ),  # captured from the ROK gateway 2026-11-23 (BE-0)
    # Chat route, gpt-5.x: "Input tokens exceed the configured limit of 272000
    # tokens. Your messages resulted in 520006 tokens. ..." (an input limit).
    (
        "text",
        re.compile(
            r"input tokens exceed the configured limit of (?P<limit>[\d,]+) tokens"
            r"(?:.*?resulted in (?P<requested>[\d,]+) tokens)?",
            re.IGNORECASE | re.DOTALL,
        ),
    ),  # captured from the ROK gateway 2026-11-23 (BE-0)
    # Claude via Foundry (no code): "prompt is too long: 260023 tokens > 200000 maximum".
    (
        "text",
        re.compile(
            r"prompt is too long(?::\s*(?P<requested>[\d,]+) tokens\s*>\s*(?P<limit>[\d,]+) maximum)?",
            re.IGNORECASE,
        ),
    ),  # captured from the ROK gateway 2026-11-23 (BE-0)
    # Llama via Foundry (code unsupported_request_value, generic): "Request
    # context length (236,291 tokens) exceeds the maximum sequence length for
    # this model (131,072 tokens)." The requested figure is the gateway's estimate.
    (
        "text",
        re.compile(
            r"request context length \((?P<requested>[\d,]+) tokens\) exceeds the maximum"
            r" sequence length for this model \((?P<limit>[\d,]+) tokens\)",
            re.IGNORECASE,
        ),
    ),  # captured from the ROK gateway 2026-11-23 (BE-0)
    # Responses route, buffered (HTTP 400) and in-stream (error / response.failed
    # events), no numbers: "Your input exceeds the context window of this model. ..."
    (
        "text",
        re.compile(r"exceeds the context window", re.IGNORECASE),
    ),  # captured from the ROK gateway 2026-11-23 (BE-0)
)
# Off = recognise an overflow by its error code only, never by message text.
_OVERFLOW_TEXT_MATCH_ENV = "ROCKGPT_OVERFLOW_TEXT_MATCH"
# Statuses a context-length rejection comes back with. A failure reported
# inside a stream has no status of its own (None) and is classified too.
_OVERFLOW_STATUSES = frozenset({400, 422})
_OVERFLOW_CODES = frozenset(value for kind, value in _CONTEXT_OVERFLOW_PATTERNS if kind == "code")

_FINAL_REJECTION_CODES = frozenset(
    {
        *_OVERFLOW_CODES,
        "content_filter",
        "content_policy_violation",
        "ResponsibleAIPolicyViolation",
    }
)
_PARAM_REJECTION_TEXT = re.compile(
    r"unsupported parameter|unsupported value|unknown parameter|unrecognized request argument"
    r"|unrecognized (?:parameter|argument)|extra inputs are not permitted"
    r"|is not supported with this model|(?:argument|parameter|field)s? (?:is |are )?not allowed",
    re.IGNORECASE,
)


def _rejection_fields(response: Any) -> Tuple[set, Optional[str], str]:
    """(error codes, rejected param, message text) read from a 4xx body."""
    return _body_rejection_fields(getattr(response, "text", None) or "")


def _body_rejection_fields(body: Any) -> Tuple[set, Optional[str], str]:
    """``_rejection_fields`` for a body given as text or as parsed JSON."""
    text = body if isinstance(body, str) else ""
    if isinstance(body, str):
        try:
            body = json.loads(text)
        except (TypeError, ValueError):
            return set(), None, text
    elif isinstance(body, dict):
        text = json.dumps(body, default=str)
    codes: set = set()
    param: Optional[str] = None
    messages: List[str] = []
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            for value in (error.get("code"), error.get("type"), (error.get("innererror") or {}).get("code")):
                if isinstance(value, str):
                    codes.add(value)
            if isinstance(error.get("param"), str):
                param = error["param"]
            if isinstance(error.get("message"), str):
                messages.append(error["message"])
        elif isinstance(error, str):
            messages.append(error)
        # FastAPI/pydantic 422 from a gateway in front: {"detail": [{type, loc, msg}]}.
        for item in body.get("detail") if isinstance(body.get("detail"), list) else []:
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("type"), str):
                codes.add(item["type"])
            loc = item.get("loc")
            if param is None and isinstance(loc, list) and loc and isinstance(loc[-1], str):
                param = loc[-1]
            if isinstance(item.get("msg"), str):
                messages.append(item["msg"])
    return codes, param, " ".join(messages) or text


class ContextOverflow(NamedTuple):
    """What a context-length rejection says, from classify_context_overflow."""

    code: Optional[str]
    message: str
    limit_tokens: Optional[int]
    requested_tokens: Optional[int]


def classify_context_overflow(status: Optional[int], body: Any) -> Optional[ContextOverflow]:
    """A ``ContextOverflow`` when the rejection says the prompt is too large, else None.

    ``body`` is the response text, its bytes, or the parsed JSON -- a whole
    body (``{"error": {...}}``), a stream failure event (``{"response":
    {"error": {...}}}``, ``{"type": "error", "code": ..., "message": ...}``) or
    an error object on its own. ``status`` None means a failure reported
    inside a stream. Matched on the codes and messages in
    ``_CONTEXT_OVERFLOW_PATTERNS``; with ``ROCKGPT_OVERFLOW_TEXT_MATCH`` off,
    on the codes alone. Usable on any client's error body, not only this
    package's.
    """
    if status is not None and status not in _OVERFLOW_STATUSES:
        return None
    if isinstance(body, (bytes, bytearray)):
        body = body.decode("utf-8", errors="replace")
    if isinstance(body, dict) and "error" not in body:
        inner = body.get("response")
        inner = inner.get("error") if isinstance(inner, dict) else None
        if isinstance(inner, dict):
            body = {"error": inner}
        elif isinstance(body.get("code"), str) or isinstance(body.get("message"), str):
            body = {"error": body}
    codes, _param, message = _body_rejection_fields(body)
    code: Optional[str] = None
    text_matched = False
    limit: Optional[int] = None
    requested: Optional[int] = None
    for kind, pattern in _CONTEXT_OVERFLOW_PATTERNS:
        if kind == "code":
            if code is None and pattern in codes:
                code = pattern
            continue
        match = pattern.search(message)
        if not match:
            continue
        text_matched = True
        groups = match.groupdict()
        if limit is None and groups.get("limit"):
            limit = int(groups["limit"].replace(",", ""))
        if requested is None and groups.get("requested"):
            requested = int(groups["requested"].replace(",", ""))
    if code is None and not (text_matched and _env_flag(_OVERFLOW_TEXT_MATCH_ENV, True)):
        return None
    return ContextOverflow(code, message, limit, requested)


def is_context_overflow(exc: Optional[BaseException]) -> bool:
    """True when ``exc`` is a context-length rejection.

    A ``ContextWindowExceededError`` always is. Any other exception is read
    the way this package reads a gateway reply: its ``.response`` (status and
    text, as on ``requests`` and ``httpx`` errors), else its ``status_code``
    and ``body``, else -- with no status -- its message text.
    """
    if exc is None:
        return False
    if isinstance(exc, ContextWindowExceededError):
        return True
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(status, int):
        try:
            text = getattr(response, "text", None)
        except Exception:  # e.g. an unread httpx stream: its .text raises
            return False
        return classify_context_overflow(status, text) is not None
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        body = getattr(exc, "body", None)
        return classify_context_overflow(status, body if body is not None else str(exc)) is not None
    return classify_context_overflow(None, str(exc)) is not None


def raise_if_stream_overflow(event: Any, text: str, model: Optional[str] = None) -> None:
    """Raise ``ContextWindowExceededStreamError(text)`` when a stream failure
    event is a context-length rejection; otherwise return and let the caller
    raise what it raised before."""
    overflow = classify_context_overflow(None, event)
    if overflow is None:
        return
    raise ContextWindowExceededStreamError(
        text,
        model=model,
        status=None,
        code=overflow.code,
        raw_message=overflow.message,
        limit_tokens=overflow.limit_tokens,
        requested_tokens=overflow.requested_tokens,
    )


def rejection_is_final(response: Any) -> bool:
    """True for a 400/422 no resend can fix: context length, content filter."""
    codes, _param, _text = _rejection_fields(response)
    if codes & _FINAL_REJECTION_CODES:
        return True
    # A context-length rejection recognised by its message alone (no code).
    return classify_context_overflow(
        getattr(response, "status_code", None), getattr(response, "text", None)
    ) is not None


def rejected_parameter(response: Any) -> Optional[str]:
    """The parameter a 400/422 body says was rejected; None when it says no such thing.

    ``""`` means a parameter was rejected but the body does not name it (an
    older api-version: "Unrecognized request argument supplied: x", param
    null). Read from the error ``code``, ``param`` and ``message``.
    """
    codes, param, text = _rejection_fields(response)
    if rejection_is_final(response):
        return None
    if codes & _PARAM_REJECTION_CODES or _PARAM_REJECTION_TEXT.search(text):
        return param or ""
    return None


# Kill switch for the classification above: the error bodies it matches are
# known formats, not all captured from this gateway. True restores the old
# behaviour, where any 400/422 triggers the resends.
_RESEND_ANY_400_ENV = "ROCKGPT_RESEND_ANY_400"


def _is_overflow_reply(response: Any) -> bool:
    """True when a gateway reply is a context-length rejection."""
    return classify_context_overflow(
        getattr(response, "status_code", None), getattr(response, "text", None)
    ) is not None


def resend_rejection(response: Any) -> Optional[str]:
    """What the resend branches act on: ``rejected_parameter``, or -- with
    ``ROCKGPT_RESEND_ANY_400`` on -- ``""`` (an unnamed rejection, which every
    branch accepts) for any body, as before the classification existed.
    A context-length rejection is never resent, switch or not: the same
    prompt fails the same way."""
    if _env_flag(_RESEND_ANY_400_ENV, False):
        return None if _is_overflow_reply(response) else ""
    return rejected_parameter(response)


def resend_is_final(response: Any) -> bool:
    """``rejection_is_final``; with ``ROCKGPT_RESEND_ANY_400`` on, true only
    for a context-length rejection."""
    if _env_flag(_RESEND_ANY_400_ENV, False):
        return _is_overflow_reply(response)
    return rejection_is_final(response)


def raise_for_gateway_status(response: Any, model: Optional[str] = None) -> None:
    """``response.raise_for_status()``, with the gateway's error message added.

    ``requests`` only says "400 Client Error: Bad Request for url: ..."; the
    reason (context length, unknown parameter, ...) was in the pod log alone.
    Same exception type, same ``.response`` -- except that a context-length
    rejection raises ``ContextWindowExceededError`` (a ``requests.HTTPError``,
    same message) carrying ``model`` and what the body says.
    """
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        _codes, _param, message = _rejection_fields(response)
        status = getattr(response, "status_code", None)
        overflow = classify_context_overflow(status, getattr(response, "text", None))
        if not message or message == (getattr(response, "text", None) or ""):
            if overflow is None:
                raise  # no parsed error message to add
            error_text = str(exc)
        else:
            error_text = f"{exc} -- {message[:500]}"
        if overflow is None:
            raise requests.HTTPError(
                error_text,
                response=getattr(exc, "response", None) or response,
                request=getattr(exc, "request", None),
            ) from exc
        raise ContextWindowExceededError(
            error_text,
            response=getattr(exc, "response", None) or response,
            request=getattr(exc, "request", None),
            model=model,
            status=status,
            code=overflow.code,
            raw_message=overflow.message,
            limit_tokens=overflow.limit_tokens,
            requested_tokens=overflow.requested_tokens,
        ) from exc


# Rejections a resend fixed, remembered per (deployment, surface, parameter)
# so later calls leave the parameter out from the start instead of paying a
# 400 + resend every time against the shared gateway rate limit. Only
# recorded when the resend succeeded. ROCKGPT_REJECTION_MEMO_S=0 disables it.
_REJECTION_MEMO_ENV = "ROCKGPT_REJECTION_MEMO_S"
_DEFAULT_REJECTION_MEMO_SECONDS = 600.0
_rejection_memo: Dict[Tuple[str, str, str], float] = {}
_rejection_memo_lock = threading.Lock()
_memo_clock = time.monotonic
# (logger name, deployment, what) already warned about, for once-per-deployment logs.
_warned_once: set = set()


def _rejection_memo_ttl() -> float:
    import os

    raw = (os.getenv(_REJECTION_MEMO_ENV) or "").strip()
    try:
        value = float(raw)
    except ValueError:
        return _DEFAULT_REJECTION_MEMO_SECONDS
    return value if value >= 0 else _DEFAULT_REJECTION_MEMO_SECONDS


def remember_rejections(deployment: str, surface: str, params: Sequence[str]) -> None:
    ttl = _rejection_memo_ttl()
    if ttl <= 0 or not params:
        return
    expires = _memo_clock() + ttl
    with _rejection_memo_lock:
        for param in params:
            _rejection_memo[(deployment, surface, param)] = expires


def is_remembered_rejection(deployment: str, surface: str, param: str) -> bool:
    if _rejection_memo_ttl() <= 0:
        return False
    key = (deployment, surface, param)
    with _rejection_memo_lock:
        expires = _rejection_memo.get(key)
        if expires is None:
            return False
        if _memo_clock() >= expires:
            del _rejection_memo[key]
            return False
        return True


def warn_once(log: logging.Logger, deployment: str, what: str, message: str, *args: Any) -> None:
    """Log ``message`` at WARNING the first time per (deployment, what); DEBUG after."""
    key = (log.name, deployment, what)
    with _rejection_memo_lock:
        first = key not in _warned_once
        _warned_once.add(key)
    (log.warning if first else log.debug)(message, *args)


def _resolve_verify(configured: Any):
    """Resolve the ``verify=`` argument for a gateway request (f044).

    Precedence:

    1. An explicit per-instance ``verify_ssl`` (anything other than ``None``) --
       callers that pass a CA path or an explicit bool still win.
    2. ``AOS_GATEWAY_CA_BUNDLE`` -- the correct fix: verify against the
       internal CA.
    3. ``AOS_GATEWAY_TLS_VERIFY`` -- explicit on/off.
    4. Otherwise: preserve the historical behaviour (verification off) and warn
       once. Defaulting this to ``True`` would break every LLM call in
       deployments whose gateway certificate chains to an internal CA that the
       image's trust store does not carry -- which is precisely the situation
       this setting existed for. Security here is configuration-led, not a flag
       flip that takes the platform down.
    """
    global _warned_no_tls

    if configured is not None:
        return configured

    import os

    ca_bundle = (os.getenv("AOS_GATEWAY_CA_BUNDLE", os.getenv("KIVOR_GATEWAY_CA_BUNDLE")) or "").strip()
    if ca_bundle:
        return ca_bundle

    explicit = (os.getenv("AOS_GATEWAY_TLS_VERIFY", os.getenv("KIVOR_GATEWAY_TLS_VERIFY")) or "").strip().lower()
    if explicit in _TRUE:
        return True
    if explicit in _FALSE:
        return False

    if not _warned_no_tls:
        _warned_no_tls = True
        logger.warning(
            "Gateway TLS verification is DISABLED (neither "
            "AOS_GATEWAY_CA_BUNDLE nor AOS_GATEWAY_TLS_VERIFY is set). "
            "Requests carry an Entra bearer token and the subscription key, "
            "readable and tamperable by anyone on-path. Mount the internal CA "
            "and set AOS_GATEWAY_CA_BUNDLE to close this."
        )
    return False


# One pooled HTTP session per process (per TLS setting) for gateway calls.
# A bare requests.post opens a new session -- and a new TCP + TLS handshake --
# for every model call. Sized for the threads a busy service runs at once; a
# call past the pool size still goes out, on a connection that is not kept.
_GATEWAY_POOL_MAXSIZE = 32
_gateway_sessions: Dict[str, requests.Session] = {}
_gateway_sessions_lock = threading.Lock()


def _gateway_session(verify: Any) -> requests.Session:
    """The shared session for one ``verify`` value.

    One per value rather than one in all: before requests 2.32 a pooled
    connection kept the verify setting it was opened with, so a session shared
    across settings could reuse an unverified connection for a verified call.
    Cookies are never kept, as with a bare ``requests.post``: a gateway
    affinity cookie must not pin every later call to one backend.
    """
    key = repr(verify)
    with _gateway_sessions_lock:
        session = _gateway_sessions.get(key)
        if session is None:
            session = requests.Session()
            session.cookies.set_policy(DefaultCookiePolicy(allowed_domains=[]))
            adapter = requests.adapters.HTTPAdapter(
                pool_connections=4, pool_maxsize=_GATEWAY_POOL_MAXSIZE
            )
            session.mount("https://", adapter)
            session.mount("http://", adapter)
            _gateway_sessions[key] = session
        return session


def gateway_post(url: str, *, verify: Any, **kwargs: Any) -> requests.Response:
    """POST to the gateway on the process's pooled session.

    Same arguments as ``requests.post``; ``verify`` is still passed on every
    call, so the TLS behaviour (see _resolve_verify) is exactly as before.

    ``requests.post`` is looked up at call time: before 0.6.0 every gateway
    call went through it, and other services' tests fake it to catch the
    call. When it has been replaced, the replacement gets the call (no
    pooling), as before.
    """
    post = requests.post
    if post is not _REAL_REQUESTS_POST:
        return post(url, verify=verify, **kwargs)
    return _gateway_session(verify).post(url, verify=verify, **kwargs)


_REAL_REQUESTS_POST = requests.post


def _token_provider_for(credentials: MsalCredentials, scope: Optional[list]) -> Any:
    """The token provider a client should use.

    ``MsalTokenProvider`` is looked up on this module at call time: other
    services' tests replace that name so building a client never reaches
    Entra. When it is still the real class, the process-wide shared provider
    is used; a replacement is built for this client and never cached, exactly
    as before 0.6.0.
    """
    provider_cls = MsalTokenProvider
    if provider_cls is _RealMsalTokenProvider:
        return shared_token_provider(credentials, scope=scope)
    return provider_cls(credentials, scope=scope)


def _env_flag(name: str, default: bool = False) -> bool:
    """Parse a ``TOKEN_OPT_*`` style boolean env flag (unset/junk -> default)."""
    import os

    value = (os.getenv(name) or "").strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    return default


def _dumps_payload(payload: Dict[str, Any]) -> str:
    """Serialise a request body with a stable key order.

    The gateway's prompt cache matches on an exact token prefix, and tool
    schemas are part of that prefix. Dict key order inside a schema can differ
    between processes (schemas assembled from sets, merged dicts, different
    MCP server builds), which turns an identical tool list into a different
    prefix and a cache miss. Sorting keys makes the bytes a pure function of
    the content. List order (tools, messages, ``required``) is untouched.
    """
    return json.dumps(payload, sort_keys=True)


def _resolve_prompt_cache_key(configured: Optional[str], kwargs: Dict[str, Any]) -> Optional[str]:
    """Per-call ``prompt_cache_key`` kwarg wins over the instance field."""
    value = kwargs.get("prompt_cache_key") or configured
    if value is None:
        return None
    value = str(value).strip()
    return value or None

# Reasoning-model families served through the gateway. OpenAI reasoning
# models (o-series, gpt-5.x) reject ``temperature`` and ``max_tokens``
# (they want ``max_completion_tokens``); chat-tuned variants don't reason.
_OPENAI_REASONING_FAMILY = re.compile(r"^(gpt-5|o[134])([.-]|$)")


def _is_openai_reasoning_deployment(deployment_name: Optional[str]) -> bool:
    if not deployment_name:
        return False
    name = deployment_name.strip().lower().replace(" ", "-")
    return bool(_OPENAI_REASONING_FAMILY.match(name)) and "chat" not in name


def _detail_count(details: Any, key: str) -> int:
    """One sub-count out of a ``*_tokens_details`` block; 0 when absent or junk."""
    if not isinstance(details, dict):
        return 0
    try:
        return int(details.get(key) or 0)
    except (TypeError, ValueError):
        return 0


def _build_usage_metadata(usage: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """LangChain usage_metadata dict from a chat-completions usage block.

    Cached prompt tokens (``prompt_tokens_details.cached_tokens``) are surfaced
    as ``input_token_details.cache_read`` — the key the AgentOS metrics
    callback reads. Without it every span records zero cache reads and the
    cost dashboard reports "no prompt caching benefit" even when Azure served
    most of the prompt from cache.
    """
    if not isinstance(usage, dict):
        return None
    try:
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        total = int(usage.get("total_tokens") or (prompt + completion))
    except (TypeError, ValueError):
        return None
    if not (prompt or completion or total):
        return None
    return _usage_metadata(
        prompt,
        completion,
        total,
        cached=_detail_count(usage.get("prompt_tokens_details"), "cached_tokens"),
        reasoning=_detail_count(usage.get("completion_tokens_details"), "reasoning_tokens"),
    )


def _usage_metadata(
    input_tokens: int,
    output_tokens: int,
    total_tokens: int,
    *,
    cached: int = 0,
    reasoning: int = 0,
) -> Dict[str, Any]:
    """The one ``usage_metadata`` shape every route of this library reports.

    ``input_tokens`` is the whole prompt, cached part included, and
    ``input_token_details.cache_read`` is the part of it served from the
    prompt cache, so ``cache_read <= input_tokens`` always and the uncached
    input is ``input_tokens - cache_read``. OpenAI reports cached tokens that
    way on both chat completions and the Responses API; a count above the
    prompt (a gateway bug) is clamped rather than passed on, because callers
    subtract it. ``cache_read`` is left out when it is 0, as before: callers
    read absent as 0.
    """
    metadata: Dict[str, Any] = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }
    cache_read = min(max(cached, 0), max(input_tokens, 0))
    if cache_read:
        metadata["input_token_details"] = {"cache_read": cache_read}
    if reasoning > 0:
        metadata["output_token_details"] = {"reasoning": reasoning}
    return metadata


def parse_tool_call(
    call_id: str, name: str, arguments: Any, truncated: bool = False
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """``(tool_call, None)``, or ``(None, invalid_tool_call)`` for bad arguments.

    Unparseable arguments used to become ``{}``, so a call cut off at the
    output limit ran with no arguments as if the model had asked for that.
    They now go to ``AIMessage.invalid_tool_calls`` with the raw text and an
    error. Empty arguments are still a call with no arguments.
    """
    raw = arguments if isinstance(arguments, str) else ("" if arguments is None else json.dumps(arguments))
    error: Optional[str] = None
    args: Any = {}
    if raw.strip():
        try:
            args = json.loads(raw)
        except json.JSONDecodeError as exc:
            reason = (
                "were cut off at the output token limit"
                if truncated
                else "are cut off or not valid JSON"
            )
            error = f"Tool call arguments {reason} ({len(raw)} chars; {exc.msg})"
        else:
            if not isinstance(args, dict):
                error = f"Tool call arguments are not a JSON object (got {type(args).__name__})"
    if error is not None:
        return None, {
            "id": call_id,
            "name": name,
            "args": raw,
            "error": error,
            "type": "invalid_tool_call",
        }
    return {"id": call_id, "name": name, "args": args, "type": "tool_call"}, None


def tool_call_chunks_for(message: BaseMessage) -> List[Dict[str, Any]]:
    """``tool_call_chunks`` that rebuild ``message``'s calls after a chunk merge.

    LangChain re-parses merged chunks with a partial-JSON repair that closes
    a cut-off string, which would turn an invalid call back into a runnable
    one. An invalid call's raw arguments are therefore sent as a JSON string
    literal: that parses to a str, never an object, so the merged message
    keeps it in ``invalid_tool_calls`` (``json.loads(args)`` gives the raw
    text back).
    """
    chunks: List[Dict[str, Any]] = [
        {
            "name": tc.get("name"),
            "args": json.dumps(tc.get("args") or {}),
            "id": tc.get("id"),
            "type": "tool_call_chunk",
        }
        for tc in getattr(message, "tool_calls", None) or []
    ]
    chunks.extend(
        {
            "name": tc.get("name"),
            "args": json.dumps(tc.get("args") or ""),
            "id": tc.get("id"),
            "type": "tool_call_chunk",
        }
        for tc in getattr(message, "invalid_tool_calls", None) or []
    )
    for index, chunk in enumerate(chunks):
        chunk["index"] = index
    return chunks


def _strip_orphaned_tool_calls(messages: List[BaseMessage]) -> List[BaseMessage]:
    """Remove AIMessages whose tool_calls lack matching ToolMessage responses.

    The OpenAI API returns HTTP 400 when an assistant message declares
    tool_calls but the subsequent messages do not include a ToolMessage for
    every tool_call_id.  This happens when the LangGraph checkpointer
    replays history that was interrupted mid-tool-call cycle.

    Strategy: scan forward; for each AIMessage with tool_calls collect all
    tool_call ids that are answered by the immediately-following ToolMessages.
    Any unanswered tool_call ids are stripped from the AIMessage.  If the
    AIMessage ends up with no tool_calls *and* no text content, the message
    is dropped entirely together with any orphaned ToolMessages that follow.
    """
    cleaned: List[BaseMessage] = []
    i = 0
    while i < len(messages):
        msg = messages[i]
        if isinstance(msg, AIMessage) and msg.tool_calls:
            # Collect ids declared by this message
            declared_ids: set = {
                (tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None))
                for tc in msg.tool_calls
            }
            declared_ids.discard(None)

            # Collect ids that are answered in the immediately following
            # ToolMessages (stop at first non-ToolMessage)
            j = i + 1
            answered_ids: set = set()
            while j < len(messages) and isinstance(messages[j], ToolMessage):
                tid = getattr(messages[j], "tool_call_id", None)
                if tid:
                    answered_ids.add(tid)
                j += 1

            orphaned_ids = declared_ids - answered_ids
            if orphaned_ids:
                logger.warning(
                    "Stripping %d orphaned tool_call(s) from AIMessage before "
                    "sending to LLM: %s",
                    len(orphaned_ids),
                    orphaned_ids,
                )
                # Keep only the tool_calls that were answered
                surviving_tool_calls = [
                    tc for tc in msg.tool_calls
                    if (tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None))
                    not in orphaned_ids
                ]
                if surviving_tool_calls or msg.content:
                    cleaned.append(
                        AIMessage(content=msg.content, tool_calls=surviving_tool_calls)
                    )
                else:
                    logger.warning("Dropping empty AIMessage after tool_call strip.")
                # Keep ToolMessages that responded to surviving (non-orphaned) ids
                for k in range(i + 1, j):
                    tm = messages[k]
                    if isinstance(tm, ToolMessage) and getattr(tm, "tool_call_id", None) not in orphaned_ids:
                        cleaned.append(tm)
                i = j
                continue

        cleaned.append(msg)
        i += 1

    return cleaned


def tool_result_text(content: Any) -> str:
    """A tool result as the text the model should read.

    MCP tools return a list of content blocks (``[{"type": "text", "text":
    ...}]``). ``str()`` of that list is a Python repr with escaped newlines,
    which is what chat/completions used to send. A string stays as it is; a
    list becomes its text blocks joined by newlines, and any other block
    (an image, a resource) is kept as compact JSON rather than dropped. Both
    the chat/completions and the Responses paths use this.
    """
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type", "text") == "text" and isinstance(
                block.get("text"), str
            ):
                parts.append(block["text"])
            else:
                parts.append(
                    json.dumps(block, separators=(",", ":"), ensure_ascii=False, default=str)
                )
        return "\n".join(parts)
    if isinstance(content, dict):
        return json.dumps(content, separators=(",", ":"), ensure_ascii=False, default=str)
    return str(content)


def _to_openai_messages(messages: List[BaseMessage]) -> List[Dict[str, Any]]:
    """Convert LangChain message objects to OpenAI-compatible dicts."""
    messages = _strip_orphaned_tool_calls(messages)
    result = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            result.append({"role": "system", "content": msg.content})
        elif isinstance(msg, HumanMessage):
            result.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage):
            ai_content = msg.content if msg.content else (None if msg.tool_calls else "")
            ai_dict: Dict[str, Any] = {"role": "assistant", "content": ai_content}
            if msg.tool_calls:
                ai_dict["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["args"]),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            result.append(ai_dict)
        elif isinstance(msg, ToolMessage):
            result.append({
                "role": "tool",
                "tool_call_id": msg.tool_call_id,
                "content": tool_result_text(msg.content),
            })
        elif isinstance(msg, ChatMessage):
            result.append({"role": msg.role, "content": msg.content})
        else:
            result.append({"role": "user", "content": str(msg.content)})
    return result


class MsalChatLLM(BaseChatModel):
    """
    LangChain chat model that authenticates via MSAL client-credential flow.

    Compatible with LangGraph agents, chains, and any code expecting a
    standard LangChain BaseChatModel.
    """

    api_base: str
    deployment_name: str
    api_version: str
    api_key_raw: str
    subscription_key: Optional[str] = None
    temperature: float = 0.7
    # Reply ceiling. None (the default) sends no ceiling, so the model's own
    # maximum applies -- 32,768 on gpt-4.1, 16,384 on gpt-4o. The old 4096
    # default cut every long answer off mid-sentence. A caller that wants a
    # smaller reply still passes its own figure.
    max_tokens: Optional[int] = None
    # Wire-level SSE transport. None = follow ROCKGPT_CHAT_STREAM (default on).
    stream_transport: Optional[bool] = None
    # f044: this ran with certificate verification off on every MSAL-path
    # request, carrying an Entra bearer token and the Ocp-Apim-Subscription-Key
    # plus all prompt/completion traffic, with no env toggle to change it.
    #
    # It is now resolved from the environment (see _resolve_verify) rather
    # than hardcoded. The default deliberately preserves existing behaviour:
    # the gateway certificate chains to an internal CA this image does not
    # trust, so flipping the default to True would break every LLM call instead
    # of securing it. Set AOS_GATEWAY_CA_BUNDLE (preferred) or
    # AOS_GATEWAY_TLS_VERIFY=true once the trust store carries the CA.
    #
    # Resolved HERE, at instantiation, rather than left as None for each call
    # site to resolve. Subclasses inherit this field and hand it straight to
    # requests -- ReasoningResponsesChatLLM (Responses API), and downstream
    # FoundryAnthropicChatLLM / ReasoningMsalChatLLM -- and `verify=None` is
    # not "unset" to requests: merge_setting falls back to Session.verify,
    # which is True. So a None default silently turned verification ON for
    # every reasoning model while plain chat stayed off, which is why deep
    # thinking broke on dev while ordinary answers kept working. An explicit
    # value passed by a caller still wins.
    verify_ssl: Any = Field(default_factory=lambda: _resolve_verify(None))

    # The agent this client was built for, sent as the gateway's x-rok-agent-*
    # attribution headers. A client built per agent knows its agent better than
    # the request context does (a supervisor's sub-agents share one context),
    # so when set these replace the context's agent; the user still comes from
    # the context. See aos_multiplexer.attribution.
    gateway_agent_name: Optional[str] = None
    gateway_agent_id: Optional[str] = None
    gateway_agent_version: Optional[str] = None
    # Routing hint for the provider's prompt cache (e.g. "agent:12:v3"). Calls
    # sharing a key are routed to the same cache shard, which is what makes
    # hits consistent behind a multi-replica gateway. None = not sent (the
    # historical payload). A per-call ``prompt_cache_key`` kwarg (``bind`` /
    # ``invoke(..., prompt_cache_key=...)``) overrides it.
    prompt_cache_key: Optional[str] = None

    # Internal token provider — not a Pydantic field, set post-init
    _token_provider: Optional[MsalTokenProvider] = None

    model_config = {"arbitrary_types_allowed": True}

    def model_post_init(self, __context: Any) -> None:
        credentials: MsalCredentials = parse_msal_credentials(self.api_key_raw)
        # Use subscription_key from credentials if not passed explicitly
        if not self.subscription_key and credentials.subscription_key:
            object.__setattr__(self, "subscription_key", credentials.subscription_key)
        # Build scope list from credentials; fall back to MSAL default ["/.default"]
        scope: Optional[list] = None
        if credentials.scope:
            # Decode URL-encoded scope (e.g. api%3A%2F%2F...%2F.default -> api://.../.default)
            from urllib.parse import unquote
            scope = [unquote(credentials.scope)]
        object.__setattr__(
            self,
            "_token_provider",
            _token_provider_for(credentials, scope),
        )

    @property
    def _llm_type(self) -> str:
        return "msal_chat"

    # LangChain only knows a model by ``model`` / ``model_name``; this class
    # (and every subclass: Responses, Foundry/Claude, reasoning) carries it as
    # ``deployment_name``. Without these two overrides the ``ls_model_name``
    # metadata and the ``invocation_params`` handed to ``on_chat_model_start``
    # carry no model at all. Non-streaming calls recovered it from
    # ``llm_output`` at the end, but the streaming paths end with
    # ``LLMResult(generations=...)`` and no ``llm_output`` -- so every streamed
    # span in AgentOS was stored with model=NULL and never priced.
    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {
            "deployment_name": self.deployment_name,
            "model_name": self.deployment_name,
            "api_base": self.api_base,
        }

    def _get_ls_params(self, stop: Optional[List[str]] = None, **kwargs: Any) -> Any:
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_model_name"] = self.deployment_name
        return params

    def _build_url(self) -> str:
        return (
            f"{self.api_base.rstrip('/')}/openai/deployments/"
            f"{self.deployment_name}/chat/completions"
            f"?api-version={self.api_version}"
        )

    def _build_headers(self) -> Dict[str, str]:
        token = self._token_provider.get_token()
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        }
        if self.subscription_key:
            headers["Ocp-Apim-Subscription-Key"] = self.subscription_key
        # getattr: subclasses and tests build instances without running
        # pydantic init, and a missing field must not fail the call.
        headers.update(
            gateway_attribution_headers(
                agent_name=getattr(self, "gateway_agent_name", None),
                agent_id=getattr(self, "gateway_agent_id", None),
                agent_version=getattr(self, "gateway_agent_version", None),
            )
        )
        return headers

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: Optional[Union[str, dict]] = None,
        **kwargs: Any,
    ) -> Runnable:
        """Bind OpenAI-format tools to this model for function-calling support.

        Tools are converted in the order given and never re-ordered here: the
        caller owns the order (AgentOS sorts by name), and the tool block is
        part of the cached prompt prefix.
        """
        from langchain_core.utils.function_calling import convert_to_openai_tool
        formatted = [convert_to_openai_tool(t) for t in tools]
        extra: Dict[str, Any] = {"tools": formatted}
        if tool_choice is not None:
            extra["tool_choice"] = tool_choice
        return self.bind(**extra, **kwargs)

    def _build_payload(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]],
        kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"messages": _to_openai_messages(messages)}
        if _is_openai_reasoning_deployment(self.deployment_name):
            # o-series / gpt-5.x reject temperature and max_tokens.
            if self.max_tokens:
                payload["max_completion_tokens"] = self.max_tokens
        else:
            payload["temperature"] = self.temperature
            if self.max_tokens:
                payload["max_tokens"] = self.max_tokens
        if stop:
            payload["stop"] = stop
        if kwargs.get("tools"):
            payload["tools"] = kwargs["tools"]
        if kwargs.get("tool_choice"):
            payload["tool_choice"] = kwargs["tool_choice"]
        # Verified through the ROK gateway on api-version 2024-10-21 (gpt-4.1-
        # mini: HTTP 200, 2nd call cached 1664/1768). Only sent when set.
        cache_key = _resolve_prompt_cache_key(
            getattr(self, "prompt_cache_key", None), kwargs
        )
        if cache_key:
            payload["prompt_cache_key"] = cache_key
        return payload

    @staticmethod
    def _reshape_rejected_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
        """Swap chat/reasoning token params after an HTTP 400.

        Backstop for deployments the family regex mis-classifies: a chat
        payload becomes a reasoning payload and vice versa, so one retry
        covers both directions.
        """
        reshaped = dict(payload)
        if "max_completion_tokens" in reshaped:
            reshaped["max_tokens"] = reshaped.pop("max_completion_tokens")
        else:
            reshaped.pop("temperature", None)
            if "max_tokens" in reshaped:
                reshaped["max_completion_tokens"] = reshaped.pop("max_tokens")
        return reshaped

    def _use_wire_stream(self) -> bool:
        # getattr: tests and subclasses build instances without pydantic init.
        configured = getattr(self, "stream_transport", None)
        if configured is not None:
            return bool(configured)
        return _env_flag(_CHAT_STREAM_ENV_FLAG, default=True)

    def _clamped_to_rejection(
        self, payload: Dict[str, Any], response: requests.Response
    ) -> Optional[Dict[str, Any]]:
        """The payload at the model's own maximum when a 400 named it, else None."""
        ceiling = max_tokens_from_rejection(response.text)
        if not ceiling:
            return None
        for key in ("max_tokens", "max_completion_tokens"):
            sent = payload.get(key)
            if isinstance(sent, int) and sent > ceiling:
                logger.warning(
                    "MsalChatLLM: %s=%d is over the maximum of deployment %s; "
                    "retrying at its maximum %d",
                    key,
                    sent,
                    self.deployment_name,
                    ceiling,
                )
                return {**payload, key: ceiling}
        return None

    def _post_chat(
        self,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        stream: bool,
        run_manager: Optional[Any] = None,
    ) -> requests.Response:
        """POST the payload, retrying the 400s a payload tweak can fix.

        Each re-send is reported to ``run_manager`` so the run's callbacks can
        count the attempt.
        """
        timeout = _CHAT_STREAM_TIMEOUT_SECONDS if stream else _CHAT_REQUEST_TIMEOUT_SECONDS

        def send(body: Dict[str, Any]) -> requests.Response:
            # 429/5xx/connect failures are retried in send_with_retry; the
            # 400 resends below are a separate decision.
            return send_with_retry(
                lambda: gateway_post(
                    url,
                    headers=headers,
                    data=_dumps_payload(body),
                    verify=_resolve_verify(self.verify_ssl),
                    stream=stream,
                    timeout=timeout,
                ),
                run_manager,
                f"MsalChatLLM request to deployment {self.deployment_name}",
            )

        deployment = self.deployment_name
        # Parameters this deployment rejected recently (and a resend without
        # them worked): leave them out from the start, see remember_rejections.
        if "stream_options" in payload and is_remembered_rejection(deployment, "chat", "stream_options"):
            payload = {k: v for k, v in payload.items() if k != "stream_options"}
        if "prompt_cache_key" in payload and is_remembered_rejection(deployment, "chat", "prompt_cache_key"):
            payload = {k: v for k, v in payload.items() if k != "prompt_cache_key"}
        if is_remembered_rejection(deployment, "chat", "token_params"):
            payload = self._reshape_rejected_payload(payload)
        dropped: List[str] = []

        response = send(payload)
        if response.status_code == 400:
            clamped = self._clamped_to_rejection(payload, response)
            if clamped is not None:
                payload = clamped
                notify_retry(run_manager)
                response = send(payload)
        # Every resend below needs the body to say a parameter was rejected
        # (see resend_rejection); context length, content filter and any
        # other 400 are raised as they are.
        if (
            response.status_code == 400
            and "stream_options" in payload
            and resend_rejection(response) is not None
            and "stream_options" in (response.text or "")
        ):
            # A surface that does not know stream_options: usage is lost from
            # the stream, the reply is not.
            logger.warning(
                "MsalChatLLM HTTP 400 for deployment %s on stream_options; "
                "retrying without it",
                self.deployment_name,
            )
            payload = {k: v for k, v in payload.items() if k != "stream_options"}
            dropped.append("stream_options")
            notify_retry(run_manager)
            response = send(payload)
        rejected = resend_rejection(response) if response.status_code == 400 else None
        if (
            rejected is not None
            and "prompt_cache_key" in payload
            and (rejected in ("", "prompt_cache_key") or "prompt_cache_key" in (response.text or ""))
        ):
            # An older api-version may not know prompt_cache_key. It is only a
            # routing hint, so drop it before touching the token params --
            # unless the body named another parameter.
            logger.warning(
                "MsalChatLLM HTTP 400 for deployment %s with prompt_cache_key; "
                "retrying without it",
                self.deployment_name,
            )
            payload = {k: v for k, v in payload.items() if k != "prompt_cache_key"}
            dropped.append("prompt_cache_key")
            notify_retry(run_manager)
            response = send(payload)
        if response.status_code == 400 and resend_rejection(response) is not None:
            # Wrong token/temperature params for this deployment — reshape
            # and retry once instead of failing the call.
            logger.warning(
                "MsalChatLLM HTTP 400 for deployment %s; retrying with "
                "reshaped token params",
                self.deployment_name,
            )
            payload = self._reshape_rejected_payload(payload)
            dropped.append("token_params")
            notify_retry(run_manager)
            response = send(payload)
            if response.status_code == 400:
                # The reshaped name (max_completion_tokens) can be over the
                # model's maximum too.
                clamped = self._clamped_to_rejection(payload, response)
                if clamped is not None:
                    notify_retry(run_manager)
                    response = send(clamped)
        if not response.ok:
            logger.error(
                "MsalChatLLM HTTP %s error for %s. Body: %s",
                response.status_code,
                url,
                response.text[:2000],
            )
        elif dropped:
            remember_rejections(deployment, "chat", dropped)
        raise_for_gateway_status(response, model=deployment)
        return response

    def _fold_chat_stream(self, response: requests.Response) -> Dict[str, Any]:
        """Fold ``chat.completion.chunk`` events into a non-streamed body.

        The result has the shape of a buffered chat/completions response, so
        the parsing below is the same for both transports.
        """
        reader = self._read_chat_stream(response)
        while True:
            try:
                next(reader)
            except StopIteration as done:
                return done.value

    def _read_chat_stream(
        self, response: requests.Response
    ) -> Generator[str, None, Dict[str, Any]]:
        """Yield each content delta as it arrives; return the folded body."""
        content_parts: List[str] = []
        tool_calls: Dict[int, Dict[str, Any]] = {}
        finish_reason: Optional[str] = None
        body: Dict[str, Any] = {}
        saw_choice = False
        for raw in response.iter_lines(decode_unicode=True):
            if not raw or not raw.startswith("data:"):
                continue
            data = raw[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                logger.warning("Skipping unparseable SSE data line (%d bytes)", len(data))
                continue
            if not isinstance(obj, dict):
                continue
            if obj.get("error"):
                failure = f"Chat stream reported failure: {obj['error']}"
                raise_if_stream_overflow(obj, failure, getattr(self, "deployment_name", None))
                raise RuntimeError(failure)
            for key in ("id", "model"):
                if obj.get(key) and key not in body:
                    body[key] = obj[key]
            if obj.get("usage"):
                # Final chunk when stream_options.include_usage is on.
                body["usage"] = obj["usage"]
            for choice in obj.get("choices") or []:
                if choice.get("index", 0) != 0:
                    continue
                saw_choice = True
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    content_parts.append(delta["content"])
                    yield delta["content"]
                for tc in delta.get("tool_calls") or []:
                    slot = tool_calls.setdefault(
                        tc.get("index", 0),
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name") and not slot["function"]["name"]:
                        slot["function"]["name"] = fn["name"]
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
        if not saw_choice:
            body["choices"] = []
            return body
        body["choices"] = [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "".join(content_parts),
                    "tool_calls": [tool_calls[i] for i in sorted(tool_calls)],
                },
                "finish_reason": finish_reason,
            }
        ]
        return body

    def _send_chat(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]],
        kwargs: Dict[str, Any],
        run_manager: Optional[Any] = None,
    ) -> Tuple[requests.Response, bool]:
        """POST the chat request; (response, True when its body is SSE)."""
        url = self._build_url()
        headers = self._build_headers()

        payload = self._build_payload(messages, stop, kwargs)
        stream = self._use_wire_stream()
        if stream:
            # Wire-level streaming even for invoke(): the deltas are folded
            # back into one message, but their arrival keeps the gateway LB
            # from reaping a reply that runs for minutes.
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}

        logger.debug(
            "MsalChatLLM POST %s (messages=%d, stream=%s)",
            url,
            len(payload["messages"]),
            stream,
        )
        response = self._post_chat(
            url, headers, payload, stream, **run_manager_kwarg(run_manager)
        )
        content_type = (getattr(response, "headers", None) or {}).get("content-type") or ""
        return response, stream and "text/event-stream" in content_type

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        response, is_sse = self._send_chat(messages, stop, kwargs, run_manager)
        if is_sse:
            with response:
                data = self._fold_chat_stream(response)
        else:
            # Buffered call, or a gateway that ignored "stream": true.
            data = response.json()
        return self._chat_result_from_body(data)

    # ------------------------------------------------------------------ #
    # Streaming. Content deltas are yielded as the gateway sends them, so
    # LangChain emits on_chat_model_stream for plain chat models too. Tool
    # calls, usage and the finish reason ride the last chunk, built from the
    # folded body: tool-call arguments are only known to be whole (or cut
    # off, see tool_call_chunks_for) once the stream has ended.
    #
    # Only this class streams this way. With ROCKGPT_CHAT_STREAM off, or in
    # a subclass that brings its own _generate (the services'
    # ReasoningMsalChatLLM sends its own payload) but not its own _stream,
    # _should_stream says no and LangChain takes today's _generate path.
    # ReasoningResponsesChatLLM has its own _stream/_astream.
    # ------------------------------------------------------------------ #
    def _streams_natively(self) -> bool:
        cls = type(self)
        return (
            cls._stream is MsalChatLLM._stream
            and cls._generate is MsalChatLLM._generate
            and self._use_wire_stream()
        )

    def _keeps_generate_path(self) -> bool:
        return type(self)._stream is MsalChatLLM._stream and not self._streams_natively()

    def _should_stream(self, *, async_api: bool, **kwargs: Any) -> bool:
        if self._keeps_generate_path():
            return False
        return super()._should_stream(async_api=async_api, **kwargs)

    def _should_use_protocol_streaming(self, *, async_api: bool, **kwargs: Any) -> bool:
        # langchain-core 1.x only (its v2 event path); never called on 0.3.
        if self._keeps_generate_path():
            return False
        parent = getattr(super(), "_should_use_protocol_streaming", None)
        return bool(parent is not None and parent(async_api=async_api, **kwargs))

    @staticmethod
    def _last_chunk(message: BaseMessage, streamed_text: bool) -> ChatGenerationChunk:
        """The closing chunk: tool calls, usage and metadata, once each.

        Content is repeated only when no delta carried it (a buffered reply),
        or the merged message would double it.
        """
        return ChatGenerationChunk(
            message=AIMessageChunk(
                content="" if streamed_text else (message.content or ""),
                tool_call_chunks=tool_call_chunks_for(message),
                usage_metadata=getattr(message, "usage_metadata", None),
                # Last chunk only: chunk merge concatenates strings, so a
                # repeated model name or finish reason would corrupt them.
                response_metadata=message.response_metadata,
            )
        )

    def _chat_stream_chunks(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]],
        kwargs: Dict[str, Any],
        run_manager: Optional[Any] = None,
    ) -> Iterator[ChatGenerationChunk]:
        response, is_sse = self._send_chat(messages, stop, kwargs, run_manager)
        if not is_sse:
            # A gateway that ignored "stream": true answers with plain JSON.
            message = self._chat_result_from_body(response.json()).generations[0].message
            yield self._last_chunk(message, streamed_text=False)
            return
        streamed_text = False
        with response:
            reader = self._read_chat_stream(response)
            while True:
                try:
                    delta = next(reader)
                except StopIteration as done:
                    body = done.value
                    break
                streamed_text = True
                yield ChatGenerationChunk(message=AIMessageChunk(content=delta))
        message = self._chat_result_from_body(body).generations[0].message
        yield self._last_chunk(message, streamed_text)

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        if self._streams_natively():
            chunks: Iterator[ChatGenerationChunk] = self._chat_stream_chunks(
                messages, stop, kwargs, **run_manager_kwarg(run_manager)
            )
        else:
            # Reached only when called directly (_should_stream keeps LangChain
            # on _generate): one chunk carrying the whole reply.
            message = self._generate(messages, stop, run_manager, **kwargs).generations[0].message
            chunks = iter([self._last_chunk(message, streamed_text=False)])
        for chunk in chunks:
            if run_manager is not None:
                run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk

    async def _astream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ):
        # Same bridge as ReasoningResponsesChatLLM._astream: the blocking SSE
        # read runs in the executor one chunk at a time, in the caller's
        # context (gateway attribution headers), and the executor gets the
        # sync twin of the run manager so a retry can reach the callbacks.
        loop = asyncio.get_running_loop()
        ctx = contextvars.copy_context()
        sync_manager = getattr(run_manager, "get_sync", lambda: run_manager)()
        if self._streams_natively():
            gen = self._chat_stream_chunks(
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
        chunk = self._last_chunk(result.generations[0].message, streamed_text=False)
        if run_manager is not None:
            await run_manager.on_llm_new_token(chunk.text, chunk=chunk)
        yield chunk

    def _chat_result_from_body(self, data: Dict[str, Any]) -> ChatResult:
        """ChatResult from a (buffered or folded) chat/completions body."""
        choices = data.get("choices", [])
        if not choices:
            raise ValueError(f"No choices in MSAL LLM response: {data}")

        msg_data = choices[0].get("message", {})
        content = msg_data.get("content") or ""
        finish_reason = choices[0].get("finish_reason")
        # "length" = the reply hit the output token limit mid-way.
        truncated = finish_reason == "length"

        # Parse tool calls from the response
        raw_tool_calls = msg_data.get("tool_calls") or []
        tool_calls = []
        invalid_tool_calls = []
        for tc in raw_tool_calls:
            fn = tc.get("function", {})
            call, invalid = parse_tool_call(
                tc.get("id", ""), fn.get("name", ""), fn.get("arguments"), truncated
            )
            if call is not None:
                tool_calls.append(call)
            else:
                invalid_tool_calls.append(invalid)

        usage_metadata = _build_usage_metadata(data.get("usage"))
        # The response id and finish reason ("length" = cut off at the token
        # limit), for tracing; only what the gateway actually returned.
        response_metadata = {
            key: value
            for key, value in (
                ("id", data.get("id")),
                ("finish_reason", finish_reason),
                ("model_name", data.get("model") or self.deployment_name),
            )
            if value is not None
        }
        if truncated:
            response_metadata["truncated"] = True
        if usage_metadata is not None:
            message = AIMessage(
                content=content,
                tool_calls=tool_calls,
                invalid_tool_calls=invalid_tool_calls,
                usage_metadata=usage_metadata,
                response_metadata=response_metadata,
            )
        else:
            message = AIMessage(
                content=content,
                tool_calls=tool_calls,
                invalid_tool_calls=invalid_tool_calls,
                response_metadata=response_metadata,
            )
        # llm_output is what LangChain hands to on_llm_end callbacks. Without
        # model_name the AgentOS metrics callback stores a NULL model on every
        # span this class produces, and cost attribution is skipped for them.
        # The gateway echoes the resolved model (e.g. "gpt-4.1-2025-04-14");
        # fall back to the deployment name so the span is never unattributed.
        return ChatResult(
            generations=[ChatGeneration(message=message)],
            llm_output={
                "token_usage": data.get("usage") or {},
                "model_name": data.get("model") or self.deployment_name,
            },
        )


class MsalEmbeddings:
    """
    LangChain-compatible embeddings class that authenticates via MSAL
    client-credential flow.

    Implements the same interface as AzureOpenAIEmbeddings so it can be
    used as a drop-in replacement wherever embeddings are expected.

    The model calls:
        POST {api_base}/openai/deployments/{deployment_name}/embeddings?api-version={api_version}
    """

    def __init__(
        self,
        api_base: str,
        deployment_name: str,
        api_version: str,
        api_key_raw: str,
        # f044: resolved from config, see MsalChatLLM above. This was left at
        # a hardcoded True by the revert, and _resolve_verify treats any
        # non-None value as an explicit caller choice -- so embeddings kept
        # verifying against a CA the image does not carry and every embedding
        # call to the gateway failed.
        verify_ssl: Any = None,
    ) -> None:
        self.api_base = api_base
        self.deployment_name = deployment_name
        self.api_version = api_version
        self.verify_ssl = _resolve_verify(verify_ssl)

        credentials: MsalCredentials = parse_msal_credentials(api_key_raw)
        self._subscription_key: Optional[str] = credentials.subscription_key

        scope: Optional[list] = None
        if credentials.scope:
            from urllib.parse import unquote
            scope = [unquote(credentials.scope)]
        self._token_provider = _token_provider_for(credentials, scope)

    def _build_url(self) -> str:
        return (
            f"{self.api_base.rstrip('/')}/openai/deployments/"
            f"{self.deployment_name}/embeddings"
            f"?api-version={self.api_version}"
        )

    def _build_headers(self) -> Dict[str, str]:
        token = self._token_provider.get_token()
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        }
        if self._subscription_key:
            headers["Ocp-Apim-Subscription-Key"] = self._subscription_key
        headers.update(gateway_attribution_headers())
        return headers

    def _call_api(self, texts: List[str]) -> List[List[float]]:
        url = self._build_url()
        headers = self._build_headers()
        payload = {"input": texts}

        logger.debug("MsalEmbeddings POST %s (%d texts)", url, len(texts))
        response = send_with_retry(
            lambda: gateway_post(
                url,
                headers=headers,
                data=json.dumps(payload),
                verify=_resolve_verify(self.verify_ssl),
                timeout=60,
            ),
            what=f"MsalEmbeddings request to deployment {self.deployment_name}",
        )
        response.raise_for_status()

        data = response.json()
        return [item["embedding"] for item in data["data"]]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents."""
        return self._call_api(texts)

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query string."""
        return self._call_api([text])[0]
