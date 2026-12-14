"""Hide the params the app fills itself from the schemas the model sees
(CONTEXT-MANAGEMENT-GAPS-PLAN SA-4; the app's counterpart of agentbuilder-be
src/engine/tool_schema_hiding.py).

``ToolConfigurationMiddleware`` writes an agent's stored tool configuration
into each call: a stored secret always, any other stored value when the
model leaves it out. The schema the model is sent still lists those params,
so it pays to read them on every call and sometimes fills them with
placeholders. Here they are removed from the MODEL-facing schema of each
model call only. The registered tools keep their full schema, and that is
what the injector reads (``_schema_params`` / ``tool_call_schema`` of
``request.tool``), so every hidden param is still filled at call time.

A param is hidden only when the injector has a stored, non-blank value for
it at the tool's top level from a datasource bound to the tool, which it then
writes into every call the model makes without it. As on the platform, the
params a model may legitimately choose itself (database, schema, catalog,
container and their spellings) stay visible even when a default is stored;
any other stored setting (a row limit, say) is hidden, so the model can no
longer pick another value for it (the platform's rule). Nested (slot) bindings are left
alone. Setting: ``APP_HIDE_INJECTED_PARAMS`` (on). Any fault offers the
request unchanged.
"""

from __future__ import annotations

import copy
import logging
import re
from collections.abc import Mapping
from typing import Any

from langchain.agents.middleware import AgentMiddleware

from src.engine.tool_configuration import _is_set

logger = logging.getLogger(__name__)

FLAG_ENV = "APP_HIDE_INJECTED_PARAMS"

#: The platform's model-chosen synonym groups (credential_injection
#: _SYNONYM_GROUPS: database, schema, catalog, container).
_MODEL_CHOSEN = frozenset(
    {
        "database", "db", "dbname", "db_name", "database_name",
        "schema", "schema_name",
        "catalog", "catalog_name",
        "container", "container_name", "filesystem", "file_system",
    }
)
_NORMALIZE = re.compile(r"[^a-z0-9]+")


def _model_chosen(name: str) -> bool:
    """The platform's rule: a name or any of its suffix forms
    (``source_database`` -> ``database``) is in a model-chosen group."""
    tokens = _NORMALIZE.sub("_", str(name).lower()).strip("_").split("_")
    return any("_".join(tokens[i:]) in _MODEL_CHOSEN for i in range(len(tokens)))


def strip_params(schema: Mapping[str, Any], hidden) -> dict[str, Any]:
    """A copy of ``schema`` without ``hidden`` in ``properties`` and ``required``."""
    reduced = copy.deepcopy(dict(schema))
    props = reduced.get("properties")
    if isinstance(props, Mapping):
        reduced["properties"] = {k: v for k, v in props.items() if k not in hidden}
    req = reduced.get("required")
    if isinstance(req, list):
        reduced["required"] = [r for r in req if r not in hidden]
    return reduced


def _identity(tool: Any) -> tuple[str, Any]:
    """The name the injector looks the tool up by (ToolConfigurationMiddleware._fill)."""
    metadata = getattr(tool, "metadata", None) or {}
    original = metadata.get("mcp_tool_name") or str(getattr(tool, "name", "") or "")
    identity = f"{metadata['mcp_server']}::{original}" if metadata.get("mcp_server") else original
    return identity, metadata.get("mcp_same_name_servers") or ()


def hidden_params(injector: Any, tool: Any) -> frozenset[str]:
    """Params of ``tool`` the injector fills on every call; empty when unsure."""
    schema = getattr(tool, "args_schema", None)
    if not isinstance(schema, Mapping) or not isinstance(schema.get("properties"), Mapping):
        return frozenset()
    identity, servers = _identity(tool)
    # As on the platform (platform_filled_params): a tool with no bound
    # datasource entry gets nothing hidden; the unbound fallback's settings
    # stay the model's to see.
    candidates = injector._candidates(identity, servers)
    if not candidates or all(
        (cfg.get("datasource_meta") or {}).get("bindings") == [] for cfg in candidates
    ):
        return frozenset()
    stored = injector._stored_for(identity, servers)
    return frozenset(
        name
        for name, value in stored.items()
        if name in schema["properties"] and _is_set(value) and not _model_chosen(name)
    )


class HideInjectedParamsMiddleware(AgentMiddleware):
    """Per model call: each tool whose stored params the injector fills is
    offered with those params left out of its schema."""

    def __init__(self, injector: Any) -> None:
        super().__init__()
        self._injector = injector
        self._copies: dict[int, Any] = {}
        self._failed = False

    def _model_tool(self, tool: Any) -> Any:
        key = id(tool)
        if key not in self._copies:
            hidden = hidden_params(self._injector, tool) if not isinstance(tool, dict) else frozenset()
            self._copies[key] = (
                tool.model_copy(update={"args_schema": strip_params(tool.args_schema, hidden)})
                if hidden
                else tool
            )
            if hidden:
                logger.info("[TOKEN_OPT] hid platform-filled params of %s: %s", tool.name, sorted(hidden))
        return self._copies[key]

    def _apply(self, request):
        try:
            tools = [self._model_tool(t) for t in request.tools or []]
            return request.override(tools=tools)
        except Exception as exc:  # noqa: BLE001 - never break a call over an optimisation
            if not self._failed:
                self._failed = True
                logger.warning(
                    "[TOKEN_OPT] hide_injected_params failed (%s); full schemas sent",
                    type(exc).__name__,
                )
            return request

    def wrap_model_call(self, request, handler):
        return handler(self._apply(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._apply(request))
