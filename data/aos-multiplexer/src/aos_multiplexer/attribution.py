"""Usage attribution headers for the ROK AI Gateway.

The gateway identifies the calling application from the Entra token alone, so
without these headers every AgentOS call is costed to "AgentOS" as a whole.
Inference routes accept optional client-asserted headers that attribute a call
to an agent and a user (ROK AI Gateway Engineering Guide v2, "Usage tracking
and attribution"):

    x-rok-agent-name     (128)  stable, readable name -- required by Rockwell
    x-rok-agent-id       (128)  stable id, never generated per call
    x-rok-agent-version  (64)
    x-rok-user-id        (128)  stable pseudonymous id -- never a name or email
    x-rok-user-email     (256)  the user's email, asked for by Rockwell; the
                                guide has it off by default, so only callers
                                that set it send it

The gateway strips them before forwarding to the model provider. They are
metadata, not authentication.

The identity lives in a ContextVar rather than on the model instance: model
objects are cached and shared across agents and users, while the context
follows the request (asyncio tasks and LangChain's executor hops copy it).
Callers wrap an agent run::

    with gateway_attribution(agent_name="Invoice Checker", agent_id=42,
                             agent_version=3, user_id=17,
                             user_email="jane@example.com"):
        graph.invoke(...)

A nested scope overrides only the fields it is given, so a sub-agent scope that
sets the agent keeps the user of the run that called it. Passing ``None``
clears a field (a service-only call drops the user rather than inventing one);
setting a different ``user_id`` without an email drops the previous user's
email, so one user's email never rides on another's calls.

A client built for one agent can carry that agent itself (MsalChatLLM's
``gateway_agent_*`` fields); it then replaces the context's agent, which is how
a supervisor's sub-agents are told apart inside one request.

When no agent is set, ``AOS_GATEWAY_AGENT_NAME`` names the calling service so
platform calls are still attributed to something readable.
"""

from __future__ import annotations

import os
import re
import unicodedata
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, replace
from typing import Any, Dict, Iterator, Optional

AGENT_NAME_HEADER = "x-rok-agent-name"
AGENT_ID_HEADER = "x-rok-agent-id"
AGENT_VERSION_HEADER = "x-rok-agent-version"
USER_ID_HEADER = "x-rok-user-id"
USER_EMAIL_HEADER = "x-rok-user-email"

# Gateway maximums; it truncates too, but trimming here keeps what we log and
# what it records identical.
_MAX_LENGTH = {
    AGENT_NAME_HEADER: 128,
    AGENT_ID_HEADER: 128,
    AGENT_VERSION_HEADER: 64,
    USER_ID_HEADER: 128,
    USER_EMAIL_HEADER: 256,
}

DEFAULT_AGENT_NAME_ENV = "AOS_GATEWAY_AGENT_NAME"


@dataclass(frozen=True)
class GatewayAttribution:
    agent_name: Optional[str] = None
    agent_id: Optional[str] = None
    agent_version: Optional[str] = None
    user_id: Optional[str] = None
    user_email: Optional[str] = None


_EMPTY = GatewayAttribution()
_current: ContextVar[GatewayAttribution] = ContextVar(
    "aos_gateway_attribution", default=_EMPTY
)

# Distinguishes "not passed" (inherit) from an explicit None (clear).
_KEEP: Any = object()

_CONTROL = re.compile(r"[\x00-\x1f\x7f]+")
_SPACES = re.compile(r"\s+")


def _clean(value: Any, limit: int) -> Optional[str]:
    """A header-safe rendering of ``value``, or None when nothing is left.

    ``requests`` encodes header values as Latin-1 and raises on anything else,
    so an agent named with an accent or emoji would fail the LLM call itself.
    Accents are folded to their base letter and the rest dropped; control
    characters go too, so a CR/LF in a name cannot split the header.
    """
    if value is None:
        return None
    text = unicodedata.normalize("NFKD", str(value))
    text = text.encode("ascii", "ignore").decode("ascii")
    text = _SPACES.sub(" ", _CONTROL.sub(" ", text)).strip()
    return text[:limit].rstrip() or None


def current_gateway_attribution() -> GatewayAttribution:
    return _current.get()


def set_gateway_attribution(
    *,
    agent_name: Any = _KEEP,
    agent_id: Any = _KEEP,
    agent_version: Any = _KEEP,
    user_id: Any = _KEEP,
    user_email: Any = _KEEP,
) -> Token:
    """Merge the given fields over the current attribution.

    Returns the token for :func:`reset_gateway_attribution`. Prefer the
    :func:`gateway_attribution` context manager where the scope is a block.
    """
    changes = {
        name: _clean(value, _MAX_LENGTH[header])
        for name, value, header in (
            ("agent_name", agent_name, AGENT_NAME_HEADER),
            ("agent_id", agent_id, AGENT_ID_HEADER),
            ("agent_version", agent_version, AGENT_VERSION_HEADER),
            ("user_id", user_id, USER_ID_HEADER),
            ("user_email", user_email, USER_EMAIL_HEADER),
        )
        if value is not _KEEP
    }
    current = _current.get()
    if (
        "user_id" in changes
        and "user_email" not in changes
        and changes["user_id"] != current.user_id
    ):
        changes["user_email"] = None
    return _current.set(replace(current, **changes))


def reset_gateway_attribution(token: Token) -> None:
    _current.reset(token)


@contextmanager
def gateway_attribution(
    *,
    agent_name: Any = _KEEP,
    agent_id: Any = _KEEP,
    agent_version: Any = _KEEP,
    user_id: Any = _KEEP,
    user_email: Any = _KEEP,
) -> Iterator[GatewayAttribution]:
    token = set_gateway_attribution(
        agent_name=agent_name,
        agent_id=agent_id,
        agent_version=agent_version,
        user_id=user_id,
        user_email=user_email,
    )
    try:
        yield _current.get()
    finally:
        _current.reset(token)


def gateway_attribution_headers(
    agent_name: Any = None,
    agent_id: Any = None,
    agent_version: Any = None,
) -> Dict[str, str]:
    """The ``x-rok-*`` headers for the current context; empty fields omitted.

    A model client built for one agent passes that agent here: given a name or
    an id, the three agent fields come from the arguments instead of the
    context (never a mix of two agents), and the user (id and email) still
    comes from the context.
    """
    attribution = _current.get()
    if _clean(agent_name, 1) or _clean(agent_id, 1):
        attribution = replace(
            attribution,
            agent_name=_clean(agent_name, _MAX_LENGTH[AGENT_NAME_HEADER]),
            agent_id=_clean(agent_id, _MAX_LENGTH[AGENT_ID_HEADER]),
            agent_version=_clean(agent_version, _MAX_LENGTH[AGENT_VERSION_HEADER]),
        )
    agent_name = attribution.agent_name or _clean(
        os.getenv(DEFAULT_AGENT_NAME_ENV), _MAX_LENGTH[AGENT_NAME_HEADER]
    )
    headers: Dict[str, str] = {}
    for header, value in (
        (AGENT_NAME_HEADER, agent_name),
        (AGENT_ID_HEADER, attribution.agent_id),
        (AGENT_VERSION_HEADER, attribution.agent_version),
        (USER_ID_HEADER, attribution.user_id),
        (USER_EMAIL_HEADER, attribution.user_email),
    ):
        if value:
            headers[header] = value
    return headers
