"""A tool's stored configuration is filled in at call time, not by the model.

An agent's datasource is saved against the tools that use it: host, port,
database, username, password for a Postgres tool, and so on. The app put that
JSON into the system prompt and asked the model to pass the values back as
arguments. A model that leaves one out gets a validation error instead of a
tool result, which is what happened to ``list_tables``::

    4 validation errors for call[list_tables]
    host      Missing required argument
    database  Missing required argument
    username  Missing required argument
    password  Missing required argument

The platform does not rely on the model for this, and neither does the
execution engine, which is why the same workflow runs on a schedule and fails
in chat. This middleware closes that gap: the stored values are written into
the call as it is made.

Two rules decide what wins. A secret is always the stored one, because a model
cannot know a password and anything it supplies is a guess. Every other value
is the model's if it supplied one, so it can still ask for a different schema
or a different row limit than the datasource was saved with. A stored value
that is blank means "not set" and is never sent, since a tool declaring a list
rejects an empty string.

The call is injected on a copy. LangGraph hands the middleware the live tool
call from the message, and writing into that would put the password into the
conversation state and its trace.
"""

from __future__ import annotations

import copy
import logging
import re
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage

from src.engine.arg_coercion import coerce_args, tool_json_schema

logger = logging.getLogger(__name__)

#: Parameter names whose value is a credential: the stored one always wins.
_SECRET_NAMES = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "token",
        "api_key",
        "apikey",
        "access_key",
        "secret_key",
        "client_secret",
        "private_key",
        "connection_string",
        "connection_uri",
        "database_url",
        "dsn",
        "uri",
    }
)
_SECRET_SUFFIXES = ("_password", "_secret", "_token", "_key", "_dsn", "_uri")
_UNBOUND_SENSITIVE_NAMES = frozenset({
    "host", "hostname", "server", "address", "endpoint", "url", "uri", "dsn",
    "connection_string", "connection_uri", "database_url", "database", "dbname",
    "username", "user", "account", "tenant_id", "client_id", "app_id",
    "application_id", "directory_id", "workspace_url", "sharepoint_url",
})


# A datasource stores its fields under the connector's names (email,
# api_token, base_url); a tool may call the same fields jira_email,
# jira_api_token, jira_base_url. The platform's credential injector
# (src/engine/credential_injection.py) relates the two; these are the same
# rules, so a tool that works in a platform test works in the app.
_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"user", "username", "user_name", "uid", "login"}),
    frozenset({"password", "pwd", "passwd"}),
    frozenset({"host", "hostname", "server", "address"}),
    frozenset({"database", "db", "dbname", "db_name", "database_name"}),
    frozenset({"schema", "schema_name"}),
    frozenset({"catalog", "catalog_name"}),
    frozenset({"token", "access_token", "api_token", "auth_token", "pat", "personal_access_token"}),
    frozenset({"api_key", "apikey"}),
    frozenset({"secret", "client_secret", "app_secret", "application_secret"}),
    frozenset({"client_id", "app_id", "application_id"}),
    frozenset({"tenant_id", "directory_id"}),
    frozenset({"account_name", "storage_account", "storage_account_name"}),
    frozenset({"container", "container_name", "filesystem", "file_system"}),
    frozenset({"uri", "connection_string", "dsn", "connection_uri", "database_url"}),
    frozenset({"url", "base_url", "endpoint", "workspace_url", "server_url", "api_url"}),
)
_SYNONYM_INDEX = {alias: index for index, group in enumerate(_SYNONYM_GROUPS) for alias in group}


def _normalize_key(key: Any) -> str:
    return re.sub(r"[^0-9a-z]+", "_", str(key).lower()).strip("_")


def _suffix_forms(key: Any) -> list[str]:
    """jira_api_token -> [jira_api_token, api_token, token]."""
    tokens = _normalize_key(key).split("_")
    return ["_".join(tokens[i:]) for i in range(len(tokens))]


def _synonym_group(key: Any) -> int | None:
    for form in _suffix_forms(key):
        if form in _SYNONYM_INDEX:
            return _SYNONYM_INDEX[form]
    return None


def _keys_related(param: Any, key: Any) -> bool:
    """True when a tool parameter and a stored key name the same field."""
    p, k = _normalize_key(param), _normalize_key(key)
    if p == k:
        return True
    strip = lambda value: value[: -len("_name")] if value.endswith("_name") else value  # noqa: E731
    if strip(p) == strip(k):
        return True
    if p in _suffix_forms(k)[1:] or k in _suffix_forms(p)[1:]:
        return True
    group_p, group_k = _synonym_group(p), _synonym_group(k)
    return group_p is not None and group_p == group_k


def _param_for(name: str, allowed: set[str] | None, stored: dict[str, Any]) -> tuple[str | None, bool]:
    """The tool parameter a stored key fills, and whether it was renamed.

    Its own name when the tool declares it (or declares nothing readable);
    otherwise the one declared parameter it is related to - never a guess
    between two, and never a parameter stored under its own name."""
    if allowed is None or name in allowed:
        return name, False
    related = [param for param in allowed if param not in stored and _keys_related(param, name)]
    return (related[0], True) if len(related) == 1 else (None, False)


def _is_secret(name: str) -> bool:
    lowered = (name or "").lower()
    return lowered in _SECRET_NAMES or lowered.endswith(_SECRET_SUFFIXES)


def _is_unbound_sensitive(name: str) -> bool:
    normalized = (name or "").lower().replace("-", "_")
    return _is_secret(normalized) or normalized in _UNBOUND_SENSITIVE_NAMES


def _is_set(value: Any) -> bool:
    """False for a value that only means "nothing was configured".

    ``0`` and ``False`` are real settings and are kept; an empty string is the
    shape a form leaves behind when a field was never filled in.
    """
    if value is None:
        return False
    return not (isinstance(value, str) and not value.strip())


def _safe_unbound_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Unbound entries may provide settings, never credentials to arbitrary tools."""
    def filter_value(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: filter_value(nested)
                for key, nested in value.items()
                if key == "datasource_meta" or not _is_unbound_sensitive(str(key))
            }
        if isinstance(value, list):
            return [filter_value(nested) for nested in value]
        return value

    return filter_value(cfg)


def _schema_params(tool: Any) -> set[str] | None:
    """The parameter names the tool declares, or None when none can be read."""
    if tool is None:
        return None
    try:
        schema = getattr(tool, "tool_call_schema", None) or getattr(
            tool, "args_schema", None
        )
        if isinstance(schema, dict):
            return set(schema.get("properties") or {})
        if schema is not None and hasattr(schema, "model_json_schema"):
            return set(schema.model_json_schema().get("properties") or {})
        args = getattr(tool, "args", None)
        return set(args) if isinstance(args, dict) else None
    except Exception:  # noqa: BLE001 - an unreadable schema is not fatal
        logger.debug("Could not read the schema of a tool", exc_info=True)
        return None


class ToolConfigurationMiddleware(AgentMiddleware):
    """Fill each tool call from the configuration stored against that tool."""

    def __init__(
        self, tool_configuration: dict[str, Any] | None, *,
        tool_identities: list[str] | None = None,
    ) -> None:
        super().__init__()
        self._config: dict[str, dict[str, Any]] = {
            str(name): dict(values)
            for name, values in (tool_configuration or {}).items()
            if isinstance(values, dict)
        }
        root_scalars = {
            str(name): value for name, value in (tool_configuration or {}).items()
            if not isinstance(value, (dict, list))
        }
        if root_scalars:
            self._config["__agent__"] = {
                **root_scalars, "datasource_meta": {"bindings": []},
            }
        self._tool_servers: dict[str, set[str]] | None = None
        if tool_identities is not None:
            self._tool_servers = {}
            for identity in tool_identities:
                if "::" in identity:
                    server, bare = identity.split("::", 1)
                    self._tool_servers.setdefault(bare, set()).add(server)
        self._secrets = [
            str(value)
            for values in self._config.values()
            for name, value in values.items()
            if _is_secret(name) and isinstance(value, str) and value.strip()
        ]

    # ------------------------------------------------------------------
    # Injection
    # ------------------------------------------------------------------

    def _candidates(self, tool_name: str, servers=()) -> list[dict[str, Any]]:
        bare = tool_name.split("::")[-1]
        known = set(self._tool_servers.get(bare, ())) if self._tool_servers is not None else set(servers)
        if self._tool_servers is None:
            for key, cfg in self._config.items():
                for binding in (cfg.get("datasource_meta") or {}).get("bindings") or [{"tool": key}]:
                    identity = str(binding.get("tool") or "")
                    if "::" in identity and identity.split("::")[-1].split(":", 1)[0] == bare:
                        known.add(identity.split("::", 1)[0])

        def matches(identity):
            if "::" in identity:
                return identity == tool_name
            return identity == bare and len(known) <= 1 and (
                not known or "::" not in tool_name or tool_name.split("::", 1)[0] in known
            )

        candidates = [
            cfg for key, cfg in self._config.items()
            if any(
                matches(str(binding.get("tool") or ""))
                for binding in (cfg.get("datasource_meta") or {}).get("bindings") or [
                    {"tool": key.rsplit(":", 1)[0] if ":" in key.split("::")[-1] else key}
                ]
            )
        ]
        if not candidates and "::" in tool_name:
            server = tool_name.split("::", 1)[0]
            candidates = [
                cfg for cfg in self._config.values()
                if (cfg.get("datasource_meta") or {}).get("bindings")
                and all(
                    not binding.get("slot")
                    and "::" in str(binding.get("tool") or "")
                    and str(binding.get("tool")).split("::", 1)[0] == server
                    for binding in (cfg.get("datasource_meta") or {}).get("bindings") or []
                )
            ]
        return candidates or [
            _safe_unbound_config(cfg) for cfg in self._config.values()
            if (cfg.get("datasource_meta") or {}).get("bindings") == []
        ]

    def _stored_for(self, tool_name: str, servers=()) -> dict[str, Any]:
        """The configuration saved for this tool.

        Qualified bindings are exact. Legacy bare names remain usable only
        when the selected server identity is unambiguous.
        """
        candidates = [
            cfg for cfg in self._candidates(tool_name, servers)
            if not any(b.get("slot") for b in (cfg.get("datasource_meta") or {}).get("bindings") or [])
        ]
        if "::" in tool_name and candidates and all(
            any(
                str(binding.get("tool") or "") == tool_name
                for binding in (cfg.get("datasource_meta") or {}).get("bindings") or []
            )
            for cfg in candidates
        ):
            return {
                key: value for key, value in candidates[0].items()
                if key != "datasource_meta"
            }
        if len(candidates) > 1 and any(
            not isinstance(cfg.get("datasource_meta"), dict) for cfg in candidates
        ):
            return {
                key: value for key, value in candidates[0].items()
                if key != "datasource_meta"
            }
        return self._consensus(candidates)

    @staticmethod
    def _consensus(candidates: list[dict]) -> dict[str, Any]:
        if not candidates:
            return {}
        return {
            key: value for key, value in candidates[0].items()
            if key != "datasource_meta" and all(cfg.get(key) == value for cfg in candidates)
        }

    @staticmethod
    def _fill_nested(value: Any, stored: dict, schema: dict | None) -> None:
        if isinstance(value, list):
            for item in value:
                ToolConfigurationMiddleware._fill_nested(
                    item, stored, (schema or {}).get("items")
                )
        elif isinstance(value, dict):
            properties = (schema or {}).get("properties")
            if not isinstance(properties, dict):
                return
            for key, item in stored.items():
                if key not in properties:
                    continue
                if _is_set(item) and (_is_secret(key) or not _is_set(value.get(key))):
                    value[key] = item

    def _fill(self, request: Any) -> None:
        call = getattr(request, "tool_call", None)
        if not isinstance(call, dict):
            return
        metadata = getattr(getattr(request, "tool", None), "metadata", None) or {}
        original = metadata.get("mcp_tool_name") or str(call.get("name") or "")
        identity = f"{metadata['mcp_server']}::{original}" if metadata.get("mcp_server") else original
        servers = metadata.get("mcp_same_name_servers") or ()
        stored = self._stored_for(identity, servers)
        args = call.get("args")
        if not isinstance(args, dict):
            args = {}
            call["args"] = args
        allowed = _schema_params(getattr(request, "tool", None))
        schema = None
        tool = getattr(request, "tool", None)
        if tool is not None:
            try:
                raw_schema = getattr(tool, "tool_call_schema", None) or getattr(tool, "args_schema", None)
                if isinstance(raw_schema, dict):
                    schema = raw_schema
                elif raw_schema is not None and hasattr(raw_schema, "model_json_schema"):
                    schema = raw_schema.model_json_schema()
            except Exception:
                logger.debug("Could not read nested tool schema", exc_info=True)
        candidates = self._candidates(identity, servers)
        for slot, value in args.items():
            if not isinstance(value, (dict, list)) or (allowed is not None and slot not in allowed):
                continue
            bound = [
                cfg for cfg in candidates if any(
                    b.get("slot") == slot and (
                        str(b.get("tool")) == identity or (
                            "::" not in str(b.get("tool")) and str(b.get("tool")) == original
                        )
                    )
                    for b in (cfg.get("datasource_meta") or {}).get("bindings") or []
                )
            ]
            nested_schema = ((schema or {}).get("properties") or {}).get(slot)
            if "::" in identity and bound:
                slot_stored = {
                    key: item for key, item in bound[0].items()
                    if key != "datasource_meta"
                }
            else:
                slot_stored = self._consensus(bound)
            self._fill_nested(value, slot_stored, nested_schema)
        filled = []
        for name, value in stored.items():
            if name == "datasource_meta" or not _is_set(value):
                continue
            param, renamed = _param_for(name, allowed, stored)
            if param is None:
                continue
            # A field reached under another name is the connection's own
            # (jira_email from email): the model cannot know it, so the stored
            # one wins, as a secret always does.
            if renamed or _is_secret(param) or not _is_set(args.get(param)):
                args[param] = value
                filled.append(param)
        if filled:
            logger.info(
                "Filled %s on %s from its stored configuration",
                ", ".join(sorted(filled)),
                call.get("name"),
            )

    @staticmethod
    def _missing_required_credential(args: Any, schema: dict, root=None, depth=0) -> bool:
        if depth > 20 or not isinstance(schema, dict):
            return False
        root = root or schema
        ref = schema.get("$ref", "")
        if ref.startswith("#/"):
            target = root
            for part in ref[2:].split("/"):
                target = target.get(part.replace("~1", "/").replace("~0", "~"), {})
            return ToolConfigurationMiddleware._missing_required_credential(args, target, root, depth + 1)
        if isinstance(args, list):
            return any(ToolConfigurationMiddleware._missing_required_credential(
                item, schema.get("items", {}), root, depth + 1
            ) for item in args)
        values = args if isinstance(args, dict) else {}
        required = schema.get("required") or []
        for name, child in (schema.get("properties") or {}).items():
            value = values.get(name)
            if name in required and _is_unbound_sensitive(name) and value in (
                None, "", "<injected-at-call-time>"
            ):
                return True
            if (name in values or name in required) and ToolConfigurationMiddleware._missing_required_credential(
                value, child, root, depth + 1
            ):
                return True
        return False

    def _missing_unbound_credential_error(self, request: Any):
        def contains_secret(value: Any) -> bool:
            if isinstance(value, dict):
                return any(
                    _is_unbound_sensitive(str(key)) or contains_secret(nested)
                    for key, nested in value.items()
                    if key != "datasource_meta"
                )
            if isinstance(value, list):
                return any(contains_secret(nested) for nested in value)
            return False

        unbound = any(
            (cfg.get("datasource_meta") or {}).get("bindings") == []
            and contains_secret(cfg)
            for cfg in self._config.values()
        )
        call = getattr(request, "tool_call", None) or {}
        tool = getattr(request, "tool", None)
        metadata = getattr(tool, "metadata", None) or {}
        bare = metadata.get("mcp_tool_name") or str(call.get("name") or "").split("::")[-1]
        ambiguous = (
            self._tool_servers is not None
            and len(self._tool_servers.get(bare, ())) > 1
            and any(
                key.split(":", 1)[0] == bare or any(
                    binding.get("tool") == bare
                    for binding in (cfg.get("datasource_meta") or {}).get("bindings") or []
                ) for key, cfg in self._config.items()
            )
        )
        server = metadata.get("mcp_server") or (
            str(call.get("name") or "").split("::", 1)[0]
            if "::" in str(call.get("name") or "") else None
        )
        excluded = server and any(
            identity.split("::")[-1].split(":", 1)[0] == bare
            and identity.split("::", 1)[0] != server
            for key, cfg in self._config.items()
            for identity in [
                str(binding.get("tool") or "")
                for binding in (cfg.get("datasource_meta") or {}).get("bindings") or [{"tool": key}]
            ]
            if "::" in identity
        )
        if not (unbound or ambiguous or excluded):
            return None
        try:
            raw = getattr(tool, "tool_call_schema", None) or getattr(tool, "args_schema", None)
            schema = raw if isinstance(raw, dict) else raw.model_json_schema() if raw is not None else {}
        except Exception:
            return None
        args = (getattr(request, "tool_call", None) or {}).get("args") or {}
        if self._missing_required_credential(args, schema):
            call = getattr(request, "tool_call", None) or {}
            name = call.get("name") or "tool"
            return ToolMessage(
                content=(
                    f"Saved credentials for '{name}' have no unambiguous binding "
                    "and were not shared. Rebind the datasource "
                    "to the specific server and tool, then save the agent."
                ),
                tool_call_id=call.get("id", ""),
                name=name,
                status="error",
            )
        return None

    @staticmethod
    def _isolated(request: Any) -> Any:
        """The same request over a copy of its tool call.

        The request wraps the live call dict of the message in state, so
        injecting in place would write the password into the conversation.
        """
        call = getattr(request, "tool_call", None)
        if not isinstance(call, dict):
            return request
        try:
            copied = copy.deepcopy(call)
        except Exception:  # noqa: BLE001 - an exotic argument: copy shallowly
            copied = {**call, "args": dict(call.get("args") or {})}
        override = getattr(request, "override", None)
        if callable(override):
            try:
                return override(tool_call=copied)
            except Exception:  # noqa: BLE001
                logger.debug("Could not override the tool call; cloning", exc_info=True)
        clone = copy.copy(request)
        try:
            clone.tool_call = copied
        except Exception:  # noqa: BLE001 - a frozen request: leave it alone
            return request
        return clone

    def _scrub(self, result: Any) -> Any:
        """A stored secret never travels back inside a tool result."""
        if not self._secrets:
            return result
        for message in result if isinstance(result, list) else [result]:
            content = getattr(message, "content", None)
            if not isinstance(content, str):
                continue
            for secret in self._secrets:
                if secret in content:
                    content = content.replace(secret, "[redacted]")
            message.content = content
        return result

    @staticmethod
    def _coerce_types(request: Any) -> None:
        """Arguments in the types the tool declares: stored settings are text,
        and a tool declaring ``schema_filter: list[str]`` rejected every call
        with the stored ``"aosticketing"`` (src/engine/arg_coercion.py)."""
        tool_call = getattr(request, "tool_call", None)
        args = tool_call.get("args") if isinstance(tool_call, dict) else None
        if not isinstance(args, dict):
            return
        try:
            changed = coerce_args(args, tool_json_schema(getattr(request, "tool", None)))
        except Exception:  # noqa: BLE001 - never break the call over a conversion
            logger.debug("Argument type coercion skipped", exc_info=True)
            return
        if changed:
            logger.info("Tool %s: arguments converted to their declared types: %s",
                        tool_call.get("name"), ", ".join(changed))

    # ------------------------------------------------------------------
    # Middleware hooks
    # ------------------------------------------------------------------

    def wrap_tool_call(self, request: Any, handler):
        request = self._isolated(request)
        self._fill(request)
        error = self._missing_unbound_credential_error(request)
        if error is not None:
            return error
        self._coerce_types(request)
        return self._scrub(handler(request))

    async def awrap_tool_call(self, request: Any, handler):
        request = self._isolated(request)
        self._fill(request)
        error = self._missing_unbound_credential_error(request)
        if error is not None:
            return error
        self._coerce_types(request)
        return self._scrub(await handler(request))


__all__ = ["ToolConfigurationMiddleware"]
