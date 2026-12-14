"""Resolve an exported app's MCP addresses to the Tigera Lynx gateway, on the fly.

The app-side twin of the platform's ``src/utility/lynx_gateway.py`` (same
probe, same cache, same fallbacks, same ``[LYNX]`` log lines), so the agents
and workflows of an exported app reach their MCP servers the way the platform's
own do. Nothing here reads the rest of the app: it loads before anything that
builds an MCP connection.

Lynx fronts an MCP as an ``MCPServer`` resource and exposes it at

    http://lynx-gateway.tigera-lynx.svc/mcp-servers/<MCPServer name>

The name is the first label of a cluster-local host:

    http://sharepoint-mcp:8010/mcp
    http://sharepoint-mcp.aos-core.svc.cluster.local:8010
        -> http://lynx-gateway.tigera-lynx.svc/mcp-servers/sharepoint-mcp

Whether an MCP is registered in Lynx is asked of the gateway itself: an unknown
name is answered ``404`` (``route not found``), so any 404 means "not
registered"; any other answer (401/403 for a caller Lynx does not permit, a
405 for a GET, or the MCP's own reply) means the route exists. Treating every
404 alike keeps the check independent of the gateway's error page, and a wrong
"not registered" only sends the call direct, whereas a wrong "registered" would
send it to a route that does not exist. A registered MCP is dialled through the
gateway; anything else keeps its own URL, exactly as before: Lynx off
(``LYNX_ENABLED``), not registered, gateway unreachable or erroring, an
external host, a server the deploy already routed through the platform gateway
(``via_platform_proxy``), an SSE/WebSocket server, or a Service that two rows
point at with different addresses.

The probe is a blocking HTTP call. Its answer is cached for a minute per name;
after the first probe an expired answer is still served at once and refreshed
on a background thread (``MAX_STALE_S`` bounds how old a served answer can be).
Concurrent callers that need an inline probe of the same name share one
(``_flight``). ``prewarm`` runs a config's first probes in parallel. Callers
already build their MCP client in a worker thread
(``MCPClientManager.client_for_token``). The client built at import time probes
inline, so a cold start can wait up to ``PROBE_TIMEOUT_S`` once per MCP (the
first probes of a config run in parallel). If the app's egress to the gateway
is blocked, each cache expiry logs one ``[LYNX][BYPASS]`` warning per MCP.

Two callers use it, one per way an app reaches an MCP server:

* ``mcp_auth.server_configs`` - the chat/agent client, rebuilt per request;
* ``engine_seed`` - the ``mcp_tools`` rows the planner and execution engine
  dial for the app's workflow runs (the engines carry no Lynx logic, so the
  row's address is what they use; it is re-checked before each scheduled run).

Every decision is logged with a ``[LYNX]`` prefix (one line per MCP per probe,
never per call); stored URLs and headers are never logged.

Falling back when the gateway cannot be asked is deliberate (Lynx must not be
a new way for MCP calls to break), but it means an outage of the gateway sends
calls direct instead of through Lynx's policy. Every such bypass is logged at
WARNING with the stable marker ``[LYNX][BYPASS]``, so it can be alerted on.

Fail closed (opt-in, ``LYNX_FAIL_CLOSED``): for an environment where Lynx's policy
must not be skipped. An MCP whose registration cannot be learnt because the gateway
is unreachable or erroring (or the resolver itself failed) is then not dialled
direct: its connection is held at the gateway address, so the call fails (and the
reason is logged, ``[LYNX][CLOSED]``) instead of bypassing Lynx. An MCP the gateway
answered "not registered" for is still direct (Lynx does not govern it), and so are
the cases Lynx never routes (external host, platform-proxied, SSE/WebSocket, shared
Service). It recovers on its own: the answer is re-asked every ``CACHE_TTL_S``.

A run already handed to the engines cannot be re-routed call by call, but the engines
load a node's MCP tools when the node starts, so ``engine_seed.refresh_mcp_urls``
re-run while a scheduled run is in flight (``row_recheck_seconds``) moves the rows,
and with them the nodes still to run, off a gateway that went down.

Keep this module's probe (``_probe``, ``_service_name``, the constants) the same
as the platform's ``src/utility/lynx_gateway.py``; ``test_standalone_lynx_gateway``
fails when they drift.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

ENABLED_ENV = "LYNX_ENABLED"
GATEWAY_URL_ENV = "LYNX_GATEWAY_URL"
FAIL_CLOSED_ENV = "LYNX_FAIL_CLOSED"
ROW_RECHECK_ENV = "LYNX_ROW_RECHECK_SECONDS"
DEFAULT_GATEWAY_URL = "http://lynx-gateway.tigera-lynx.svc"
DEFAULT_ROW_RECHECK_S = 60.0
MIN_ROW_RECHECK_S = 10.0
#: Set by ``mcp_proxy.apply_platform_proxy`` on a server it rerouted through the
#: platform gateway (same literal there); such a server is never routed again.
PROXIED_MARK = "via_platform_proxy"

_MCP_PATH = "mcp-servers"
PROBE_TIMEOUT_S = 1.5
CACHE_TTL_S = 60.0
# An answer older than this is not served any more: the next call probes inline.
MAX_STALE_S = 600.0
_PREWARM_WORKERS = 8
# The MCP SSE client builds the address it POSTs to with urljoin(url, <endpoint the
# server announces>), and the server announces an absolute path ("/messages/?..."):
# behind a path-prefixed address (<gateway>/mcp-servers/<name>) that drops the prefix
# and the POST misses the gateway route. WebSocket is not verified either. Both stay
# on the stored URL until the gateway is shown to carry them.
_UNROUTED_TRANSPORTS = frozenset({"sse", "websocket"})
# A route that does not exist is answered 404 whatever the gateway's error page says.
_NO_ROUTE_STATUS = 404
# RFC 1123 label, as Kubernetes requires of a resource name (max 63 characters).
_K8S_NAME = re.compile(r"^[a-z0-9]([-a-z0-9]{0,61}[a-z0-9])?$")
_CLUSTER_SUFFIXES = (".svc", ".svc.cluster.local")

# name -> (registered, probed_at)
_cache: dict[str, tuple[bool, float]] = {}
# names whose last answer was "the gateway could not be asked" (unreachable, 5xx),
# as opposed to "not registered"
_unavailable: set[str] = set()
# names whose answer is being refreshed on a background thread
_refreshing: set[str] = set()
# one lock per name, so concurrent inline probes of it run once
_flights: dict[str, threading.Lock] = {}
_lock = threading.Lock()
_logged_once: set[str] = set()
_LOGGED_ONCE_MAX = 500


def enabled() -> bool:
    """``LYNX_ENABLED`` true/1/yes/on; off (and nothing probed) otherwise."""
    return (os.getenv(ENABLED_ENV) or "").strip().lower() in ("true", "1", "yes", "on")


def fail_closed() -> bool:
    """``LYNX_FAIL_CLOSED`` true/1/yes/on: never go direct when the gateway cannot be asked."""
    return (os.getenv(FAIL_CLOSED_ENV) or "").strip().lower() in (
        "true",
        "1",
        "yes",
        "on",
    )


def row_recheck_seconds() -> float:
    """How often the engines' rows are re-checked while a run is in flight; 0 = never.

    Not below ``MIN_ROW_RECHECK_S`` (each check probes the gateway and writes
    to the database); an unreadable value means the default.
    """
    raw = (os.getenv(ROW_RECHECK_ENV) or "").strip()
    if not raw:
        return DEFAULT_ROW_RECHECK_S
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_ROW_RECHECK_S
    if value <= 0:
        return 0.0
    return max(value, MIN_ROW_RECHECK_S)


def _gateway_base() -> str:
    return (os.getenv(GATEWAY_URL_ENV) or "").strip() or DEFAULT_GATEWAY_URL


def clear_cache() -> None:
    with _lock:
        _cache.clear()
        _unavailable.clear()
        _refreshing.clear()
        _flights.clear()
        _logged_once.clear()


def _log_once(key: str, level: Any, message: str, *args: Any) -> None:
    """Log ``message`` the first time ``key`` is seen (bounded; for steady states)."""
    with _lock:
        if key in _logged_once or len(_logged_once) >= _LOGGED_ONCE_MAX:
            return
        _logged_once.add(key)
    level(message, *args)


def _now() -> float:
    return time.monotonic()


def _host(server_url: Any) -> str:
    try:
        return (urlparse(str(server_url or "").strip()).hostname or "").lower()
    except ValueError:
        return ""


def _service_name(server_url: Any) -> str | None:
    """The in-cluster Service a URL points at, or None for any other host."""
    host = _host(server_url)
    if not host:
        return None
    if "." not in host:
        return host
    if host.endswith(_CLUSTER_SUFFIXES):
        return host.split(".", 1)[0]
    return None


def _gateway_url(name: str) -> str:
    return f"{_gateway_base().rstrip('/')}/{_MCP_PATH}/{name}"


def _probe(name: str) -> tuple[bool, str]:
    """Ask the gateway whether it has an MCPServer called ``name``.

    A bare GET with no credentials. Returns ``(registered, detail)``; ``detail``
    is what the log line says. Not registered when the gateway answers 404 (no
    such route), when it answers with a server error (it cannot tell us), or when
    it cannot be reached at all (blocked network, DNS, timeout).
    """
    try:
        response = httpx.get(
            _gateway_url(name), timeout=PROBE_TIMEOUT_S, follow_redirects=False
        )
    except Exception as exc:  # noqa: BLE001 - any failure means "not through Lynx"
        return False, f"gateway unreachable ({type(exc).__name__})"
    status = response.status_code
    if status >= 500:
        return False, f"gateway error HTTP {status}"
    if status == _NO_ROUTE_STATUS:
        return False, "no MCPServer of that name in Lynx"
    return True, f"gateway answered HTTP {status}"


def _refresh(name: str) -> bool:
    """Probe ``name`` now, store and log the answer."""
    registered, detail = _probe(name)
    with _lock:
        _cache[name] = (registered, _now())
        if not registered and detail.startswith("gateway"):
            _unavailable.add(name)
        else:
            _unavailable.discard(name)
    if registered:
        logger.info(
            "[LYNX] MCP '%s' -> through the Lynx gateway (%s); rechecked in %ss",
            name,
            detail,
            int(CACHE_TTL_S),
        )
    elif name in _unavailable and fail_closed():
        # The gateway cannot be asked and LYNX_FAIL_CLOSED is on: the call is held
        # at the gateway address and fails there, it is not sent direct.
        logger.warning(
            "[LYNX][CLOSED] MCP '%s' -> held at the Lynx gateway address, not dialled "
            "direct (%s; LYNX_FAIL_CLOSED); rechecked in %ss",
            name,
            detail,
            int(CACHE_TTL_S),
        )
    else:
        # An unreachable or erroring gateway is the case worth noticing: calls go
        # direct, bypassing Lynx's policy. The marker is stable, for alerting.
        bypass = name in _unavailable
        level = logger.warning if bypass else logger.info
        level(
            "%s MCP '%s' -> direct, stored URL (%s); rechecked in %ss",
            "[LYNX][BYPASS]" if bypass else "[LYNX]",
            name,
            detail,
            int(CACHE_TTL_S),
        )
    return registered


def _refresh_in_background(name: str) -> None:
    try:
        _refresh(name)
    except Exception:  # noqa: BLE001 - the answer being served simply stays as it was
        logger.warning(
            "[LYNX] background recheck of MCP '%s' failed", name, exc_info=True
        )
    finally:
        with _lock:
            _refreshing.discard(name)


def _registered(name: str, fresh: bool = False) -> bool:
    """Is ``name`` registered in Lynx? ``fresh`` never serves an expired answer.

    A caller that records the answer somewhere (the engines' rows) asks fresh, so
    a gateway that has gone down is seen at once instead of up to MAX_STALE_S
    later; it runs off the event loop, so the one inline probe is affordable.
    """
    now = _now()
    start_refresh = False
    with _lock:
        hit = _cache.get(name)
        age = now - hit[1] if hit else None
        if hit and age < CACHE_TTL_S:
            return hit[0]
        serve_stale = bool(hit) and not fresh and age < MAX_STALE_S
        if serve_stale:
            # Serve the last answer and refresh it off this thread.
            if name not in _refreshing:
                _refreshing.add(name)
                start_refresh = True
            answer = hit[0]
    if serve_stale:
        if start_refresh:
            threading.Thread(
                target=_refresh_in_background,
                args=(name,),
                name=f"lynx-probe-{name}",
                daemon=True,
            ).start()
        return answer
    return _probe_once(name)  # first time, too old to serve, or asked fresh: ask now


def _flight(name: str) -> threading.Lock:
    with _lock:
        return _flights.setdefault(name, threading.Lock())


def _probe_once(name: str) -> bool:
    """Probe ``name`` inline; callers racing for the same name share one probe."""
    with _flight(name):
        with _lock:
            hit = _cache.get(name)
            if hit and _now() - hit[1] < CACHE_TTL_S:
                return hit[0]  # another caller probed it while this one waited
        return _refresh(name)


def _routable_transport(transport: Any) -> bool:
    return str(transport or "").strip().lower() not in _UNROUTED_TRANSPORTS


def prewarm(servers: Iterable[Any], fresh: bool = False) -> None:
    """Probe, in parallel, every in-cluster MCP that has no usable answer yet.

    ``servers`` holds MCP addresses, each a URL or a ``(url, transport)`` pair,
    so the first probes cost one timeout in total instead of one per MCP. Does
    nothing when Lynx is off or fewer than two probes are needed
    (``gateway_url_for`` does a single one inline anyway). ``fresh`` also probes
    the names whose answer has merely expired.
    """
    if not enabled():
        return
    now = _now()
    usable_for = CACHE_TTL_S if fresh else MAX_STALE_S
    names: list[str] = []
    with _lock:
        for item in servers:
            url, transport = item if isinstance(item, tuple) else (item, None)
            name = _service_name(url)
            if (
                not name
                or not _K8S_NAME.fullmatch(name)
                or not _routable_transport(transport)
                or name in names
            ):
                continue
            hit = _cache.get(name)
            if hit is None or now - hit[1] >= usable_for:
                names.append(name)
    if len(names) < 2:
        return

    def safe(name: str) -> None:
        try:
            _refresh(name)
        except Exception:  # noqa: BLE001 - gateway_url_for will probe it inline
            logger.warning("[LYNX] prewarm of MCP '%s' failed", name, exc_info=True)

    with ThreadPoolExecutor(max_workers=min(_PREWARM_WORKERS, len(names))) as pool:
        list(pool.map(safe, names))


def gateway_url_for(
    server_url: Any, transport: Any = None, fresh: bool = False
) -> str | None:
    """The Lynx URL for this MCP address, or None to dial it directly.

    ``transport`` is the server's transport: SSE and WebSocket servers are never
    routed (see ``_UNROUTED_TRANSPORTS``). ``fresh``: see ``_registered``. With
    ``LYNX_FAIL_CLOSED``, an MCP whose registration could not be learnt (the
    gateway unreachable or erroring) gets the gateway URL as well, so the call
    fails there instead of going direct.
    """
    if not enabled():
        _log_once(
            "disabled",
            logger.info,
            "[LYNX] routing is OFF (LYNX_ENABLED is not true): every MCP is dialled "
            "directly at its stored URL",
        )
        return None
    name = _service_name(server_url)
    if not name or not _K8S_NAME.fullmatch(name):
        host = _host(server_url) or "(no host)"
        _log_once(
            f"skip:{host}",
            logger.info,
            "[LYNX] MCP host '%s' -> direct, stored URL (not an in-cluster service, "
            "never routed)",
            host,
        )
        return None
    if not _routable_transport(transport):
        _log_once(
            f"transport:{name}",
            logger.info,
            "[LYNX] MCP '%s' -> direct, stored URL (%s transport is not routed through "
            "the gateway)",
            name,
            str(transport).strip().lower(),
        )
        return None
    if not _registered(name, fresh):
        with _lock:
            held = name in _unavailable
        if held and fail_closed():
            return _gateway_url(name)  # logged by _refresh as [LYNX][CLOSED]
        return None
    return _gateway_url(name)


def entry_address(entry: dict[str, Any]) -> tuple[str, Any]:
    """An exported MCP entry's ``(url, transport)``, as the app dials it."""
    config = entry.get("server_config") or {}
    url = config.get("url") or entry.get("server_url") or ""
    return str(url), config.get("transport") or entry.get("transport")


def routes_for(
    entries: Iterable[dict[str, Any]], fresh: bool = False
) -> dict[str, str]:
    """``{server_name: gateway URL}`` for the exported entries Lynx should carry.

    Only entries that resolve are returned; every other server keeps the
    address it has. ``fresh`` never serves an expired answer (for callers that
    record the result, such as the engines' rows). Never raises: whatever goes
    wrong here, the caller builds its connections exactly as it did before Lynx
    (or, with ``LYNX_FAIL_CLOSED``, with the in-cluster ones held at the gateway).
    """
    if not enabled():
        _log_once(
            "disabled",
            logger.info,
            "[LYNX] routing is OFF (LYNX_ENABLED is not true): every MCP is dialled "
            "directly at its stored URL",
        )
        return {}
    entries = list(entries or ())  # may be a generator: it is read twice on failure
    try:
        candidates: list[tuple[str, str, Any]] = []
        for entry in entries:
            if not isinstance(entry, dict) or entry.get(PROXIED_MARK):
                continue
            name = entry.get("server_name")
            url, transport = entry_address(entry)
            if name and url:
                candidates.append((str(name), url, transport))

        # A route is one Lynx MCPServer per Service name, and the path lives in
        # its own spec.url. Two rows on one Service with different addresses
        # (another path or port) cannot both be that server: leave them direct.
        addresses: dict[str, set[str]] = defaultdict(set)
        for _name, url, _transport in candidates:
            service = _service_name(url)
            if service:
                addresses[service].add(url.strip())
        ambiguous = {service for service, urls in addresses.items() if len(urls) > 1}
        for service in sorted(ambiguous):
            _log_once(
                f"ambiguous:{service}",
                logger.warning,
                "[LYNX] MCP '%s' -> direct, stored URL (several servers of this app "
                "use that Service at different addresses; Lynx has one route per "
                "Service)",
                service,
            )

        prewarm(
            [
                (url, transport)
                for _name, url, transport in candidates
                if _service_name(url) not in ambiguous
            ],
            fresh,
        )
        routes: dict[str, str] = {}
        for name, url, transport in candidates:
            if _service_name(url) in ambiguous:
                continue
            routed = gateway_url_for(url, transport, fresh)
            if routed:
                routes[name] = routed
        return routes
    except Exception:  # noqa: BLE001 - Lynx must never break building an MCP client
        if fail_closed():
            logger.warning(
                "[LYNX][CLOSED] could not resolve MCP routes; every in-cluster MCP is "
                "held at the Lynx gateway address, not dialled direct (LYNX_FAIL_CLOSED)",
                exc_info=True,
            )
            return _held_routes(entries)
        logger.warning(
            "[LYNX][BYPASS] could not resolve MCP routes; all direct", exc_info=True
        )
        return {}


def _held_routes(entries: Iterable[dict[str, Any]]) -> dict[str, str]:
    """Gateway addresses for every entry Lynx could carry, with no probe (fail closed).

    Used only when resolving failed outright: the entries Lynx never routes
    (external, platform-proxied, SSE/WebSocket) are left out, as always.
    """
    try:
        held: dict[str, str] = {}
        for entry in entries or ():
            if not isinstance(entry, dict) or entry.get(PROXIED_MARK):
                continue
            name = entry.get("server_name")
            url, transport = entry_address(entry)
            service = _service_name(url)
            if (
                name
                and service
                and _K8S_NAME.fullmatch(service)
                and _routable_transport(transport)
            ):
                held[str(name)] = _gateway_url(service)
        return held
    except Exception:  # noqa: BLE001 - nothing more can be done here
        logger.error("[LYNX][CLOSED] could not hold MCP routes either", exc_info=True)
        return {}
