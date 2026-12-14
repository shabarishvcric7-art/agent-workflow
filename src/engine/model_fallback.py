"""Fall back to the app's default model when a reasoning model's gateway call fails.

The policy the platform adopts in this release (agentbuilder-be
agentBuilder ModelFallbackMiddleware, plan 2.2):

* only on a gateway 429, 502, 503 or 504, a timeout or a connection
  failure: never on a 400, a 500 or any other error (the same
  request would fail the same way, or worse, succeed on a model the author
  did not choose for a reason that is not transient);
* never after this turn has streamed tokens: the user has seen part of an
  answer, and a second model would start a different one;
* the user is told: a ``{"code": "model_fallback", "from_model", "to_model",
  "reason"}`` notice rides the final frame.

The multiplexer retries 429/5xx itself first (from 0.6); this runs after
those retries are exhausted.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware

from src.engine import turn_notices
from src.llm_models.context_overflow import is_context_overflow

logger = logging.getLogger(__name__)

# Same policy and reasons as agentbuilder-be src/engine/model_fallback.py
# (test_standalone_runtime_drift compares them on one set of failures):
# 429 -> rate_limited; 502/503/504 or a connection failure -> unavailable; a
# timeout -> timeout; any other status (a 400, a 500) never falls back.
_UNAVAILABLE_STATUSES = frozenset({502, 503, 504})
_CONNECTION_TYPES = frozenset(
    {"ConnectError", "ConnectionError", "APIConnectionError", "ConnectionRefusedError",
     "ConnectionResetError", "RemoteProtocolError", "ProxyError", "SSLError"}
)
_TIMEOUT_TYPES = frozenset(
    {"Timeout", "ReadTimeout", "ConnectTimeout", "WriteTimeout", "PoolTimeout",
     "TimeoutError", "APITimeoutError", "TimeoutException"}
)


def _status(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int):
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


def fallback_reason(exc: BaseException, _depth: int = 0) -> str | None:
    """``rate_limited`` | ``unavailable`` | ``timeout`` when ``exc`` (or what
    it wraps) is a gateway availability failure; None for anything else."""
    if exc is None or _depth > 6:
        return None
    if _depth == 0 and is_context_overflow(exc):
        # A prompt too large for the model -- including multiplexer 0.7.0's
        # typed 429 for a request over the per-minute token limit -- is the
        # context guard's to recover (it compacts), not an outage.
        return None
    status = _status(exc)
    if status is not None:
        if status == 429:
            return "rate_limited"
        if status in _UNAVAILABLE_STATUSES:
            return "unavailable"
        return None
    name = type(exc).__name__
    if name in _TIMEOUT_TYPES:
        return "timeout"
    if name in _CONNECTION_TYPES:
        return "unavailable"
    for sub in getattr(exc, "exceptions", None) or ():
        found = fallback_reason(sub, _depth + 1)
        if found:
            return found
    cause = exc.__cause__ or exc.__context__
    return fallback_reason(cause, _depth + 1) if cause is not None else None


class GatewayFallbackMiddleware(AgentMiddleware):
    """Retry a failed model call once on ``fallback`` under the policy above."""

    def __init__(self, fallback: Any, *, from_model: str | None, to_model: str | None) -> None:
        super().__init__()
        self._fallback = fallback
        self._from = from_model or "the agent's model"
        self._to = to_model or "the app's default model"

    def _may_fall_back(self, exc: Exception, streamed_before: int) -> str | None:
        reason = fallback_reason(exc)
        if reason is None:
            return None
        if turn_notices.streamed() != streamed_before:
            logger.warning(
                "[MODEL_FALLBACK] %s failed (%s) after tokens were streamed; not falling back",
                self._from,
                reason,
            )
            return None
        logger.warning(
            "[MODEL_FALLBACK] %s failed (%s): %s; retrying on %s",
            self._from,
            reason,
            type(exc).__name__,
            self._to,
        )
        turn_notices.add(
            {
                "code": "model_fallback",
                "from_model": self._from,
                "to_model": self._to,
                "reason": reason,
                "text": (
                    f"The model {self._from} "
                    + {"rate_limited": "was rate limited", "unavailable": "was unavailable",
                       "timeout": "timed out"}[reason]
                    + f", so this step was answered by {self._to} instead."
                ),
            }
        )
        return reason

    def wrap_model_call(self, request, handler: Callable):
        streamed_before = turn_notices.streamed()
        try:
            return handler(request)
        except Exception as exc:
            if self._may_fall_back(exc, streamed_before) is None:
                raise
            return handler(request.override(model=self._fallback))

    async def awrap_model_call(self, request, handler: Callable[..., Awaitable]):
        streamed_before = turn_notices.streamed()
        try:
            return await handler(request)
        except Exception as exc:
            if self._may_fall_back(exc, streamed_before) is None:
                raise
            return await handler(request.override(model=self._fallback))
