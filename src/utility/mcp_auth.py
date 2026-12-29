"""Per-server authentication for the exported app's MCP calls.

Mirrors the platform's ``src/utility/mcp_auth_headers.py``. Each exported MCP
record carries the server's ``auth_mode``:

* ``platform`` -- the stored headers plus the caller's platform MCP credential
  (``login-token``): first-party servers validate it. Also what an export that
  predates ``auth_mode`` gets, so older bundles behave exactly as before.
* ``static`` -- the stored headers only. A third-party server with its own key;
  the platform credential never leaves for an external host.
* ``obo_provider`` / ``databricks_obo`` -- ``Authorization`` with a token
  minted for THIS user by the server's OBO provider. The app holds no Entra
  session or linked account, so it asks the platform
  (``AGENTOS_PLATFORM_BASE_URL``) with the user's MCP credential, and the
  platform mints it. Cached per (credential, server) until shortly before
  expiry.
* ``oauth_m2m`` -- the same path: the platform returns the token the server's
  provider obtained for the application (OAuth client credentials), which is
  the same for every user.

A server whose credential cannot be produced is left out of that request's
client (the agent runs without its tools) and the reason is logged; it is never
dialled with the wrong credential.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any

import httpx

from src.utility.lynx_gateway import routes_for as lynx_routes_for

logger = logging.getLogger(__name__)

AUTH_MODE_PLATFORM = "platform"
AUTH_MODE_STATIC = "static"
AUTH_MODE_DATABRICKS_OBO = "databricks_obo"
AUTH_MODE_OBO_PROVIDER = "obo_provider"
AUTH_MODE_M2M = "oauth_m2m"
AUTH_MODES = (
    AUTH_MODE_PLATFORM,
    AUTH_MODE_STATIC,
    AUTH_MODE_DATABRICKS_OBO,
    AUTH_MODE_OBO_PROVIDER,
    AUTH_MODE_M2M,
)

LOGIN_TOKEN_HEADER = "login-token"
AUTHORIZATION_HEADER = "Authorization"
OBO_TOKEN_PATH = "/api/v1/agent/builder/mcp/obo-token"
IDENTITY_TOKEN_PATH = "/api/v1/agent/builder/mcp/identity-token"
#: Who the user is and their role group, signed by the platform; the same
#: header the platform's chat path sends on every MCP call.
IDENTITY_TOKEN_HEADER = "X-AgentOS-User-Token"

# (mcp credential, server name) -> (headers, expires_at); expired entries are
# dropped on read and swept on insert.
_cache: dict[tuple[str, str], tuple[dict[str, str], float]] = {}
_lock = threading.Lock()


class McpAuthError(RuntimeError):
    """A server's credential could not be produced for this user."""


def _cache_slack_seconds() -> float:
    try:
        return max(0.0, float(os.getenv("MCP_OBO_CACHE_SLACK_S", "600")))
    except ValueError:
        return 600.0


def normalize_auth_mode(value: Any) -> str:
    """Older exports carry no auth_mode: they keep the platform behaviour."""
    if value in AUTH_MODES:
        return str(value)
    if value in (None, ""):
        return AUTH_MODE_PLATFORM
    logger.warning("Unknown MCP auth_mode %r in the export; treating as static", value)
    return AUTH_MODE_STATIC


def _stored_headers(entry: dict[str, Any]) -> dict[str, str]:
    raw = (entry.get("server_config") or {}).get("headers") or {}
    return dict(raw) if isinstance(raw, dict) else {}


def _drop_header(headers: dict[str, str], name: str) -> None:
    for key in [k for k in headers if str(k).lower() == name.lower()]:
        headers.pop(key, None)


def platform_base_url() -> str:
    return os.getenv("AGENTOS_PLATFORM_BASE_URL", "").strip().rstrip("/")


def _verify_ssl() -> Any:
    """Same TLS policy as the launch-session fetch to the platform."""
    ca_bundle = os.getenv("APP_LAUNCH_UPSTREAM_CA_BUNDLE", "").strip()
    if ca_bundle:
        return ca_bundle
    setting = os.getenv("APP_LAUNCH_UPSTREAM_VERIFY_SSL", "true").strip().lower()
    return setting not in {"0", "false", "no", "off"}


def clear_cache() -> None:
    with _lock:
        _cache.clear()
        _identity_cache.clear()


def _obo_headers(
    entry: dict[str, Any], mcp_login_token: str, *, force_refresh: bool = False
) -> dict[str, str]:
    server_name = str(entry.get("server_name") or "")
    key = (mcp_login_token, server_name)
    now = time.time()
    if not force_refresh:
        with _lock:
            cached = _cache.get(key)
            if cached is not None and cached[1] <= now:
                _cache.pop(key, None)
                cached = None
        if cached and cached[1] > now + _cache_slack_seconds():
            return dict(cached[0])

    base = platform_base_url()
    if not base:
        raise McpAuthError(
            f"MCP server '{server_name}' runs on behalf of the user, but "
            "AGENTOS_PLATFORM_BASE_URL is not configured, so the platform cannot "
            "be asked for the user's token"
        )
    body: dict[str, Any] = {"server_name": server_name, "force_refresh": force_refresh}
    if entry.get("mcp_id") is not None:
        body["mcp_id"] = entry["mcp_id"]
    try:
        with httpx.Client(timeout=20.0, verify=_verify_ssl()) as client:
            response = client.post(
                f"{base}{OBO_TOKEN_PATH}",
                json=body,
                headers={LOGIN_TOKEN_HEADER: mcp_login_token},
            )
    except httpx.HTTPError as exc:
        raise McpAuthError(
            f"Could not reach the platform for MCP server '{server_name}': {exc}"
        ) from exc
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = (response.text or "")[:300]
        mode = entry.get("auth_mode")
        if mode == AUTH_MODE_M2M:
            lead = f"Could not get the application token for MCP server '{server_name}'"
        else:
            who = "Databricks sign-in" if mode == AUTH_MODE_DATABRICKS_OBO else "Sign-in"
            lead = f"{who} required for MCP server '{server_name}'"
        raise McpAuthError(
            f"{lead}: platform answered {response.status_code}: {detail}"
        )
    payload = response.json() or {}
    token = str(payload.get("access_token") or "")
    if not token:
        what = {
            AUTH_MODE_DATABRICKS_OBO: "Databricks token",
            AUTH_MODE_M2M: "application token",
        }.get(entry.get("auth_mode"), "user token")
        raise McpAuthError(
            f"The platform returned no {what} for MCP server '{server_name}'"
        )
    scheme = str(payload.get("token_type") or "Bearer").strip() or "Bearer"

    headers = _stored_headers(entry)
    _drop_header(headers, LOGIN_TOKEN_HEADER)
    _drop_header(headers, AUTHORIZATION_HEADER)
    if _keeps_session_handle(entry):
        headers[LOGIN_TOKEN_HEADER] = mcp_login_token
    headers[AUTHORIZATION_HEADER] = f"{scheme} {token}"
    try:
        expires_at = float(payload.get("expires_at") or now + 3600)
    except (TypeError, ValueError):
        expires_at = now + 3600
    with _lock:
        for dead in [k for k, (_, exp) in _cache.items() if exp <= now]:
            _cache.pop(dead, None)
        _cache[key] = (dict(headers), expires_at)
    logger.info(
        "MCP auth: obtained the user's token for server '%s' (refresh=%s)",
        server_name,
        force_refresh,
    )
    return headers


def _keeps_session_handle(entry: dict[str, Any]) -> bool:
    """Does an on-behalf-of server get the platform credential beside the bearer?

    A ``native`` server runs in the cluster and validates the platform
    session, so it needs ``login-token`` as well as the user's token it
    forwards upstream. A ``global`` server is an external host and never sees
    the credential. An export without ``mcp_type`` predates native
    on-behalf-of servers, when only global ones could be OBO: fail closed.
    """
    kind = str(entry.get("mcp_type") or "").strip().lower()
    return bool(kind) and kind != "global"


def resolve_headers(
    entry: dict[str, Any], mcp_login_token: str | None
) -> dict[str, str] | None:
    """The outbound headers for one exported server, for this user."""
    mode = normalize_auth_mode(entry.get("auth_mode"))
    headers = _stored_headers(entry)
    if mode == AUTH_MODE_PLATFORM:
        if mcp_login_token:
            headers[LOGIN_TOKEN_HEADER] = mcp_login_token
        return headers or None
    if mode == AUTH_MODE_STATIC:
        _drop_header(headers, LOGIN_TOKEN_HEADER)
        return headers or None
    if not mcp_login_token:
        raise McpAuthError(
            f"MCP server '{entry.get('server_name')}' runs on behalf of the user, "
            "but this session carries no platform credential"
        )
    return _obo_headers(entry, mcp_login_token)


# (mcp credential, server name) -> (identity token or "", use until)
_identity_cache: dict[tuple[str, str], tuple[str, float]] = {}
#: After a failed fetch, how long a server goes without the header before the
#: platform is asked again.
_IDENTITY_RETRY_S = 60.0


def _identity_enabled() -> bool:
    raw = (os.getenv("APP_MCP_IDENTITY_TOKEN_ENABLED") or "true").strip().lower()
    return raw not in ("0", "false", "no", "off")


def identity_token(entry: dict[str, Any], mcp_login_token: str | None) -> str | None:
    """The user's ``X-AgentOS-User-Token`` for this server, or None.

    Asked of the platform with the user's MCP credential and cached until
    shortly before it expires. Never raises: without it the call goes out
    exactly as before.
    """
    base = platform_base_url()
    if not mcp_login_token or not base or not _identity_enabled():
        return None
    server_name = str(entry.get("server_name") or "")
    key = (mcp_login_token, server_name)
    now = time.time()
    with _lock:
        cached = _identity_cache.get(key)
    if cached is not None and cached[1] > now:
        return cached[0] or None
    body: dict[str, Any] = {"server_name": server_name}
    if entry.get("mcp_id") is not None:
        body["mcp_id"] = entry["mcp_id"]
    token, use_until = "", now + _IDENTITY_RETRY_S
    try:
        with httpx.Client(timeout=5.0, verify=_verify_ssl()) as client:
            response = client.post(
                f"{base}{IDENTITY_TOKEN_PATH}",
                json=body,
                headers={LOGIN_TOKEN_HEADER: mcp_login_token},
            )
        if response.status_code < 400:
            payload = response.json() or {}
            token = str(payload.get("token") or "")
            expires_at = float(payload.get("expires_at") or 0)
            if token and expires_at > now:
                use_until = expires_at - min(300.0, (expires_at - now) / 2)
            else:
                token = ""
        else:
            logger.info(
                "MCP server '%s': no identity token (platform answered %s)",
                server_name,
                response.status_code,
            )
    except Exception as exc:  # noqa: BLE001 - the call goes out without it
        logger.info("MCP server '%s': no identity token: %s", server_name, exc)
        token = ""
    with _lock:
        for dead in [k for k, (_, until) in _identity_cache.items() if until <= now]:
            _identity_cache.pop(dead, None)
        _identity_cache[key] = (token, use_until)
    return token or None


def server_configs(
    mcp_config: list[dict[str, Any]], mcp_login_token: str | None
) -> dict[str, dict[str, Any]]:
    """The MultiServerMCPClient config for this user, per server auth mode.

    Only the keys the adapter accepts (url, transport, headers) reach the
    connection entry; the export's ``auth_mode`` / ``mcp_id`` stay here.

    A server registered in the Lynx gateway is dialled through it (only its
    ``url`` changes); any other keeps its own address (``lynx_gateway``).
    """
    mcp_json: dict[str, dict[str, Any]] = {}
    # Probes run once for the whole config, in parallel, not per server.
    lynx_routes = lynx_routes_for(
        [entry for entry in mcp_config if entry.get("active", True)]
    )
    for entry in mcp_config:
        if not entry.get("active", True):
            continue
        name = entry.get("server_name")
        config = dict(entry.get("server_config") or {})
        config.pop("headers", None)
        if name in lynx_routes:
            config["url"] = lynx_routes[name]
        try:
            headers = resolve_headers(entry, mcp_login_token)
        except McpAuthError as exc:
            logger.warning("MCP server '%s' left out of this request: %s", name, exc)
            continue
        except Exception as exc:  # never let one server break the client build
            logger.warning("MCP server '%s' left out of this request: %s", name, exc)
            continue
        headers = dict(headers or {})
        _drop_header(headers, IDENTITY_TOKEN_HEADER)
        identity = identity_token(entry, mcp_login_token)
        if identity:
            headers[IDENTITY_TOKEN_HEADER] = identity
        if headers:
            config["headers"] = headers
        if entry.get(PROXIED_MARK):
            # Reached through the platform gateway: the platform's TLS
            # settings apply, as on every other call to the platform.
            factory = platform_client_factory()
            if factory is not None:
                config["httpx_client_factory"] = factory
        mcp_json[name] = config
    return mcp_json


#: Set by ``mcp_proxy.apply_platform_proxy`` on a server it rerouted through
#: the platform gateway (same literal there).
PROXIED_MARK = "via_platform_proxy"


def platform_client_factory():
    """An ``httpx_client_factory`` with the platform's TLS settings, or None.

    None when TLS needs nothing special, so the MCP client keeps its default.
    Otherwise the client the MCP SDK would build (follows redirects, its
    timeouts) with ``_verify_ssl()`` - the platform's certificate is often
    from a private CA.
    """
    verify = _verify_ssl()
    if verify is True:
        return None

    def factory(headers=None, timeout=None, auth=None):
        kwargs: dict[str, Any] = {
            "follow_redirects": True,
            "verify": verify,
            "timeout": timeout if timeout is not None else httpx.Timeout(30.0, read=300.0),
        }
        if headers is not None:
            kwargs["headers"] = headers
        if auth is not None:
            kwargs["auth"] = auth
        return httpx.AsyncClient(**kwargs)

    return factory


# --- guardrail policy header (ported from agentbuilder-be
# src/utility/mcp_auth_headers.py: with_guardrail_policies) -------------------
#: The agent's effective guardrail policies (contract C1, comma-joined sorted
#: ids). First-party MCP servers (kivor-mcp) enforce e.g. read-only SQL from it.
GUARDRAIL_POLICIES_HEADER = "X-Guardrail-Policies"
_HEADER_TRANSPORTS = ("streamable_http", "sse", "http")


def _policy_enforce_off() -> bool:
    """``GUARDRAIL_POLICY_ENFORCE=off|false|0|no|disabled``: stop sending the header. In
    ``observe`` (the default) and ``enforce`` it is sent -- the MCP server
    applies its own mode."""
    value = (os.getenv("GUARDRAIL_POLICY_ENFORCE") or "observe").strip().lower()
    return value in ("off", "false", "0", "no", "disabled")


def guardrail_policy_header_value(policies) -> str:
    """Comma-joined sorted ids. Callers pass the EFFECTIVE set (V5: with the
    implicit no_destructive_actions); permission ids (``allow_*``) restrict
    nothing and are not sent."""
    return ",".join(
        sorted(p for p in (policies or ()) if p and not str(p).startswith("allow_"))
    )


def with_guardrail_policies(
    mcp_json: dict[str, Any],
    policies,
    *,
    skip: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """A copy of ``mcp_json`` whose HTTP connections carry the policy header.

    Returns ``mcp_json`` itself when there are no policies (or the flag is
    off). Entries are copied, never mutated: one client serves every agent.
    """
    value = guardrail_policy_header_value(policies)
    if not value or _policy_enforce_off():
        return mcp_json
    skip = skip or set()
    out: dict[str, Any] = {}
    for name, entry in (mcp_json or {}).items():
        if (
            name in skip
            or not isinstance(entry, dict)
            or entry.get("transport") not in _HEADER_TRANSPORTS
        ):
            out[name] = entry
            continue
        out[name] = {
            **entry,
            "headers": {**(entry.get("headers") or {}), GUARDRAIL_POLICIES_HEADER: value},
        }
    return out


def client_with_guardrail_policies(client, policies):
    """``client`` itself when nothing changes, else a per-agent
    MultiServerMCPClient over the same connections plus the policy header."""
    connections = getattr(client, "connections", None)
    if client is None or not isinstance(connections, dict):
        return client
    scoped = with_guardrail_policies(connections, policies)
    if scoped is connections:
        return client
    from langchain_mcp_adapters.client import MultiServerMCPClient

    return MultiServerMCPClient(scoped)


# --- end guardrail policy header ---------------------------------------------
