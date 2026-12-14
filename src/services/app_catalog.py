"""The workflow's agents, MCP servers, tools and data sources, by name.

Platform-owned (locked in App Studio, replaced with the template's copy at
deploy). Built from the configuration the app was exported with
(data/template_config.json, loaded by app.py at start), so a screen that lists
the workflow's agents or tools shows the workflow as it is and nothing is
written into the app's code. Apps used to hard-code these lists (seed rows,
static cards), and guessing the export's field names returned empty or wrong
lists.

Only names are read. An agent's ``tool_configuration``, an MCP server's
``server_config`` and ``auth_config`` hold credentials; they are never opened.

Export shapes (src/handler/templateExportHandler.py on the platform):

* agent: ``agent_name``, ``agent_description``, ``agent_type``,
  ``tools_names`` (objects ``{"name", "serverName", "globalId", ...schema}``,
  or plain names in older exports) and ``mcp_server`` (names, or one name);
* MCP server: ``server_name``, ``mcp_type``;
* template ``datasource``: ``{"graph": [knowledge bases], "vector": [...]}``,
  possibly as a JSON string, or null.
"""

from __future__ import annotations

import json
from typing import Any

_PLACEHOLDERS = {"", "[]", "{}", "null", "none"}


def _parsed(value: Any) -> Any:
    """A JSON string as what it holds; anything else as it is."""
    if isinstance(value, str):
        text = value.strip()
        if text[:1] in ("[", "{", '"') or text.lower() == "null":
            try:
                return json.loads(text)
            except ValueError:
                return value
    return value


def _name(value: Any) -> str | None:
    value = _parsed(value)
    if not isinstance(value, (str, int)):
        return None
    text = str(value).strip()
    return None if text.lower() in _PLACEHOLDERS else text


def _names(value: Any) -> list[str]:
    """Names out of one name, a list of names, or a JSON string of either."""
    value = _parsed(value)
    items = value if isinstance(value, list) else [value]
    out: list[str] = []
    for item in items:
        name = _name(item)
        if name and name not in out:
            out.append(name)
    return out


def _tool(item: Any) -> tuple[str | None, str | None]:
    """(tool name, MCP server it came from) of one ``tools_names`` entry."""
    item = _parsed(item)
    if isinstance(item, dict):
        global_id = str(item.get("globalId") or "")
        name = _name(item.get("name")) or (_name(global_id.split("::", 1)[1]) if "::" in global_id else None)
        server = _name(item.get("serverName")) or (_name(global_id.split("::", 1)[0]) if "::" in global_id else None)
        return name, server
    return _name(item), None


def _data_sources(datasource: Any) -> list[str]:
    datasource = _parsed(datasource)
    if isinstance(datasource, dict):
        out: list[str] = []
        for kind in ("graph", "vector"):
            for name in _names(datasource.get(kind)):
                if name not in out:
                    out.append(name)
        return out
    return _names(datasource)


def build_catalog(config: dict[str, Any] | None) -> dict[str, Any]:
    """``{"agents", "mcp_servers", "data_sources"}`` of an exported app
    configuration, names only, each list sorted by name."""
    config = config or {}
    template = config.get("template") or {}
    agents: list[dict[str, Any]] = []
    used_by: dict[str, list[str]] = {}
    for entry in config.get("agents") or []:
        if not isinstance(entry, dict):
            continue
        name = _name(entry.get("agent_name"))
        if not name:
            continue
        tools: list[str] = []
        servers = _names(entry.get("mcp_server"))
        listed = _parsed(entry.get("tools_names"))
        for item in listed if isinstance(listed, list) else ([listed] if listed else []):
            tool, server = _tool(item)
            if tool and tool not in tools:
                tools.append(tool)
            if server and server not in servers:
                servers.append(server)
        for server in servers:
            used_by.setdefault(server, [])
            if name not in used_by[server]:
                used_by[server].append(name)
        agents.append({
            "name": name,
            "description": _name(entry.get("agent_description")),
            "type": _name(entry.get("agent_type")),
            "mcp_servers": servers,
            "tools": tools,
        })
    servers_out: dict[str, dict[str, Any]] = {}
    for entry in config.get("mcp_servers") or []:
        if not isinstance(entry, dict):
            continue
        name = _name(entry.get("server_name"))
        if name:
            servers_out[name] = {"name": name, "type": _name(entry.get("mcp_type")), "agents": used_by.get(name, [])}
    for name, agent_names in used_by.items():
        servers_out.setdefault(name, {"name": name, "type": None, "agents": agent_names})
    return {
        "workflow": _name(template.get("template_name")),
        "agents": sorted(agents, key=lambda a: a["name"].lower()),
        "mcp_servers": sorted(servers_out.values(), key=lambda s: s["name"].lower()),
        "data_sources": [{"name": n} for n in sorted(_data_sources(template.get("datasource")), key=str.lower)],
    }
