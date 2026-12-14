from typing import Any, Optional

import requests


class AosMultiplexerError(Exception):
    """Base exception for all Aos Multiplexer errors."""
    pass

class ConfigurationError(AosMultiplexerError):
    """Raised when the configuration is invalid or missing."""
    pass

class ModelGroupNotFoundError(AosMultiplexerError):
    """Raised when requesting a client for a non-existent model group."""
    pass


class ContextWindowExceededError(requests.HTTPError):
    """The gateway rejected the request because the prompt is too large for the model.

    A subclass of ``requests.HTTPError`` -- what a rejected gateway call raised
    before 0.7.0 -- so every existing ``except requests.HTTPError`` handler
    still catches it, with the same message and the same ``.response``. It is
    never resent: the same prompt fails the same way every time.

    ``status`` is the HTTP status (None for a failure reported inside a
    stream), ``code`` the gateway error code when the body has one,
    ``raw_message`` the error message from the body, and ``limit_tokens`` /
    ``requested_tokens`` the counts the message states, else None.
    """

    def __init__(
        self,
        *args: Any,
        model: Optional[str] = None,
        status: Optional[int] = None,
        code: Optional[str] = None,
        raw_message: Optional[str] = None,
        limit_tokens: Optional[int] = None,
        requested_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.model = model
        self.status = status
        self.code = code
        self.raw_message = raw_message
        self.limit_tokens = limit_tokens
        self.requested_tokens = requested_tokens


class ContextWindowExceededStreamError(ContextWindowExceededError, RuntimeError):
    """``ContextWindowExceededError`` for a failure event inside a stream.

    A stream failure raised ``RuntimeError`` before 0.7.0, so this one is a
    ``RuntimeError`` as well and existing handlers of either kind still catch it.
    """


# Pre-rename exception name; see core.py.
KivorMultiplexerError = AosMultiplexerError
