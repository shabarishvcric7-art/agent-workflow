"""Request-scoped browser session id for product-usage telemetry.

The product-event contract requires client and server events from one browser
session to share a single ``session_id`` — the frontend mints it on first load
and sends it as ``X-Session-Id`` on every API call. ``SessionContextMiddleware``
parks it here; :func:`emit_product_event` reads it when building an event.

Header-less callers (Celery, cron, service-to-service, standalone apps) leave
the contextvar unset and fall back to the server-derived pseudo session, so
server-only traffic is still attributable to a user and a day.
"""

from __future__ import annotations

import re
from contextvars import ContextVar, Token
from typing import Optional

# Mirrors the product_events.session_id column width.
_MAX_SESSION_ID_LEN = 128

# A session id is an opaque client-generated token that lands in an indexed
# column and in analytics group-bys. Restricting it to id-safe characters keeps
# junk (and anything log-injection shaped) out of both.
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{8,%d}$" % _MAX_SESSION_ID_LEN)

_session_id: ContextVar[Optional[str]] = ContextVar(
    "product_usage_session_id", default=None
)


def clean_session_id(value: Optional[str]) -> Optional[str]:
    """Return ``value`` if it is a well-formed session id, else ``None``."""
    if not value:
        return None
    candidate = value.strip()
    return candidate if _SESSION_ID_RE.match(candidate) else None


def set_session_id(value: Optional[str]) -> Optional[Token]:
    """Bind a validated session id to this request context."""
    cleaned = clean_session_id(value)
    if cleaned is None:
        return None
    return _session_id.set(cleaned)


def reset_session_id(token: Optional[Token]) -> None:
    """Undo a :func:`set_session_id` (never raises)."""
    if token is None:
        return
    try:
        _session_id.reset(token)
    except (ValueError, LookupError):
        # Reset from a different context — nothing to unwind.
        pass


def get_session_id() -> Optional[str]:
    """The browser session id for the in-flight request, if one was sent."""
    return _session_id.get()


# --- audit attribution -------------------------------------------------------
#
# The entity_change_log triggers read `app.user_id` / `app.session_id` GUCs to
# record WHO made a change. SessionContextMiddleware clears this var at request
# start and resets it at request end (same lifecycle as the session id above),
# the auth dependency fills it once the caller is known, and the after_begin
# session listener in src/db/psql/database.py stamps both onto each Postgres
# transaction via set_config(..., is_local => true), so the values die with the
# transaction and can never leak across pooled connections. The explicit
# clear/reset bracket means a reused or background execution context can never
# attribute a change to the previous request's user.

_audit_user_id: ContextVar[Optional[str]] = ContextVar(
    "audit_user_id", default=None
)


def clear_audit_user_id() -> Token:
    """Start a request with no attributed user; returns the token to reset."""
    return _audit_user_id.set(None)


def reset_audit_user_id(token: Optional[Token]) -> None:
    """Undo a :func:`clear_audit_user_id` (never raises)."""
    if token is None:
        return
    try:
        _audit_user_id.reset(token)
    except (ValueError, LookupError):
        # Reset from a different context — nothing to unwind.
        pass


def set_audit_user_id(value) -> None:
    """Bind the authenticated user's id to this request context (never raises).

    A non-integer value is ignored: the middleware cleared the var at request
    start, so ignoring garbage leaves this request unattributed rather than
    poisoning the trigger's ::INTEGER cast — it can never surface a previous
    request's user.
    """
    try:
        _audit_user_id.set(str(int(value)))
    except (TypeError, ValueError):
        pass


def get_audit_user_id() -> Optional[str]:
    """The authenticated user id for the in-flight request, if known."""
    return _audit_user_id.get()
