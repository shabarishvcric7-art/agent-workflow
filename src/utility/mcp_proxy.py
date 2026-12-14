"""MCP servers reached through the platform gateway.

An app deployed to another cluster cannot resolve the platform's in-cluster
MCP servers (``http://jira-mcp:8000``). When nothing was copied next to it,
the deploy hands the app two settings instead (agent-builder's
``mcpProxyService``):

* ``AOS_MCP_PROXY_ROUTES`` - JSON, server name -> that server's address on
  the platform gateway (``<platform>/mcp-proxy/<ns>/<service>/<port>/...``);
* ``AOS_MCP_PROXY_KEY`` - this deployment's MCP proxy key, which the gateway
  checks on every request and removes before forwarding.

``apply_platform_proxy`` swaps those addresses into the loaded
template_config.json and adds the key as a stored header, once at start.
Every MCP path then picks them up unchanged: the chat client (stored headers
are kept in every auth mode; ``mcp_auth`` also gives a marked server the
platform's TLS settings) and the engines' seeded MCP rows (they send a row's
stored headers too). Without the settings nothing changes.

No imports from the rest of the app, so it loads before anything else reads
the config.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

ROUTES_ENV = "AOS_MCP_PROXY_ROUTES"
KEY_ENV = "AOS_MCP_PROXY_KEY"
KEY_HEADER = "X-AOS-MCP-Proxy-Key"
#: Marks an entry rerouted here (``mcp_auth.PROXIED_MARK``, same literal).
#: Top-level on the entry, so it never reaches the MCP client's settings.
PROXIED_MARK = "via_platform_proxy"


def _routes() -> dict[str, str]:
    raw = os.getenv(ROUTES_ENV, "").strip()
    if not raw:
        return {}
    try:
        routes = json.loads(raw)
    except ValueError:
        logger.error("%s is not valid JSON; MCP servers keep their own URLs", ROUTES_ENV)
        return {}
    if not isinstance(routes, dict):
        return {}
    return {str(k): str(v) for k, v in routes.items() if k and v}


def apply_platform_proxy(app_config: dict[str, Any]) -> list[str]:
    """Reroute the config's MCP servers the deploy proxied; their names."""
    routes = _routes()
    if not routes:
        return []
    key = os.getenv(KEY_ENV, "").strip()
    if not key:
        logger.error(
            "%s is set but %s is not; MCP servers keep their own URLs",
            ROUTES_ENV,
            KEY_ENV,
        )
        return []
    rerouted: list[str] = []
    for entry in app_config.get("mcp_servers") or []:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("server_name") or "")
        url = routes.get(name)
        if not url:
            continue
        config = dict(entry.get("server_config") or {})
        config["url"] = url
        headers = config.get("headers")
        headers = dict(headers) if isinstance(headers, dict) else {}
        for existing in [h for h in headers if str(h).lower() == KEY_HEADER.lower()]:
            headers.pop(existing, None)
        headers[KEY_HEADER] = key
        config["headers"] = headers
        entry["server_config"] = config
        entry["server_url"] = url
        entry[PROXIED_MARK] = True
        rerouted.append(name)
    if rerouted:
        logger.info(
            "MCP servers reached through the platform gateway: %s",
            ", ".join(sorted(rerouted)),
        )
    return rerouted
