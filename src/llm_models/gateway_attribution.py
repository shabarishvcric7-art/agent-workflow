"""ROK AI Gateway usage attribution (x-rok-*) for this app's model calls.

Rockwell costs gateway usage per agent and per user from these headers (ROK AI
Gateway Engineering Guide v2, "Usage tracking and attribution"). The headers
are built by ``aos_multiplexer.attribution``; this module decides what goes in
them, the same way the platform does for its own runs:

* a chat turn names the workflow (``workflow-<id>``) and the platform user who
  sent it - their AgentOS user id and email (:func:`chat_turn_attribution`);
* each agent's model client names that agent (``agent-<id>``), so a
  supervisor's sub-agents are told apart inside one turn (:func:`stamp_agent`).

A multiplexer without attribution (an app on an older backend base image)
sends no ``x-rok-*`` headers at all, and one without ``x-rok-user-email`` sends
everything but the email; nothing here ever fails a chat.
"""

import logging
from contextlib import contextmanager, nullcontext
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)

try:
    from aos_multiplexer.attribution import gateway_attribution
except ImportError:  # multiplexer older than 0.5.6: calls go out unattributed
    gateway_attribution = None


def _plain(value: Any) -> bool:
    return (
        isinstance(value, (int, str))
        and not isinstance(value, bool)
        and str(value) != ""
    )


@contextmanager
def chat_turn_attribution(
    workflow_id: Any,
    workflow_name: Optional[str],
    user_id: Any,
    user_email: Optional[str],
) -> Iterator[None]:
    """Attribute this chat turn's gateway calls to the workflow and its user."""
    scope: Any = nullcontext()
    if gateway_attribution is not None:
        fields: dict[str, Any] = {
            "agent_name": workflow_name
            or (f"workflow-{workflow_id}" if _plain(workflow_id) else None),
            "agent_id": f"workflow-{workflow_id}" if _plain(workflow_id) else None,
            "agent_version": None,
            "user_id": user_id if _plain(user_id) else None,
            "user_email": (user_email or "").strip() or None,
        }
        try:
            try:
                scope = gateway_attribution(**fields)
            except TypeError:  # multiplexer older than 0.5.7: no user_email
                fields.pop("user_email")
                scope = gateway_attribution(**fields)
        except Exception:
            logger.debug("Gateway turn attribution not applied", exc_info=True)
            scope = nullcontext()
    with scope:
        yield


def stamp_agent(llm: Any, agent_config: dict[str, Any]) -> Any:
    """A copy of ``llm`` that names ``agent_config``'s agent to the gateway.

    Copied because clients are cached per model and shared between agents.
    Clients without the ``gateway_agent_*`` fields, and agents exported
    without an id, are returned as they are. Never raises.
    """
    if llm is None:
        return llm
    try:
        if "gateway_agent_name" not in (getattr(type(llm), "model_fields", None) or {}):
            return llm
        agent_id = agent_config.get("agent_id")
        if not _plain(agent_id):
            return llm
        stamped = llm.model_copy()
        stamped.gateway_agent_name = str(
            agent_config.get("agent_name") or f"agent-{agent_id}"
        )
        stamped.gateway_agent_id = f"agent-{agent_id}"
        stamped.gateway_agent_version = None
        return stamped
    except Exception:
        logger.debug("Gateway agent attribution not applied", exc_info=True)
        return llm
