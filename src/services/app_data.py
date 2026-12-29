"""The app's data sources: one way to run a planned query, wherever the app runs.

Platform-owned. App Studio writes this file and ``src/app_queries.py`` from
the approved plan and refuses a build whose copy differs; app code calls the
functions of ``src.app_queries`` and never this module.

The app knows a data source only by its short name (``sales_db``). A query
is SQL (PostgreSQL) or a read (any other data source type: object, filters,
search, fields, order, page; run by the data source's connector):

* **Deployed app**: Agent OS puts the connection in the app's own Secret when
  the app is deployed: ``AOS_DS_<NAME>_URL`` for PostgreSQL, whose query runs
  on the data source itself in a read-only session, and ``AOS_DS_<NAME>_CONFIG``
  for any other type, whose read runs through the connector deployed with the
  app (``data/aos_connectors``).
* **Sandbox preview**: the preview holds no credential and reaches no data
  source. The query is sent to Agent OS (``AGENTOS_PLATFORM_BASE_URL`` +
  ``/data/query``, with the preview's own token), which runs it read-only and
  only on what the app was allowed.

Either way the rows come back the same: dicts keyed by column or field name,
with dates as ISO text, decimals as numbers and UUIDs as text.
"""

from __future__ import annotations

import base64
import datetime as dt
import decimal
import json
import os
import re
import threading
import uuid
from typing import Any, Iterator

from fastapi import HTTPException

SOURCES_ENV = "AOS_DATA_SOURCES"
_URL_ENV = "AOS_DS_{name}_URL"
_CONFIG_ENV = "AOS_DS_{name}_CONFIG"
_TIMEOUT_ENV = "AOS_DATA_STATEMENT_TIMEOUT_MS"
_ROWS_ENV = "AOS_DATA_MAX_ROWS"
_CONNECTORS_DIR = "data/aos_connectors"
_SDK_MODULE = "aos_connector_sdk"


class DataSourceError(HTTPException):
    """A data source is not set up for this app, or a query failed. Raised
    out of a route it becomes that route's error response, so the screen's
    error state shows the reason. The message never holds a connection
    parameter."""

    def __init__(self, message: str, status: int = 502) -> None:
        super().__init__(status_code=status, detail=message)
        self.status = status

    def __str__(self) -> str:
        return str(self.detail)


# --------------------------------------------------------------------------
# The query text (kept identical to the platform's src/app_studio/sql_text.py)
# --------------------------------------------------------------------------

CODE = "code"
SKIP = "skip"
_DOLLAR = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)?\$")
_PARAM = re.compile(r"(?<![:\w]):([A-Za-z_][A-Za-z0-9_]*)")


def pieces(sql: str) -> Iterator[tuple[str, str]]:
    """``(CODE | SKIP, text)`` in order: literals, quoted names and comments are SKIP."""
    text = str(sql or "")
    i, start, n = 0, 0, len(text)

    def flush(end: int):
        if end > start:
            yield CODE, text[start:end]

    while i < n:
        ch = text[i]
        end = None
        if ch == "'" or ch == '"':
            j = i + 1
            while j < n:
                if text[j] == ch:
                    if j + 1 < n and text[j + 1] == ch:
                        j += 2
                        continue
                    break
                j += 1
            end = min(j + 1, n)
        elif text.startswith("--", i):
            j = text.find("\n", i)
            end = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            end = n if j < 0 else j + 2
        elif ch == "$":
            match = _DOLLAR.match(text, i)
            if match:
                j = text.find(match.group(0), match.end())
                end = n if j < 0 else j + len(match.group(0))
        if end is None:
            i += 1
            continue
        yield from flush(i)
        yield SKIP, text[i:end]
        i = start = end
    yield from flush(n)


def parameters(sql: str) -> list[str]:
    body = "".join(part if kind == CODE else " " for kind, part in pieces(sql))
    return list(dict.fromkeys(_PARAM.findall(body)))


def for_driver(sql: str) -> str:
    """``:name`` -> ``%(name)s`` and ``%`` -> ``%%`` (psycopg2's form)."""
    out: list[str] = []
    for kind, part in pieces(sql):
        part = part.replace("%", "%%")
        out.append(_PARAM.sub(r"%(\1)s", part) if kind == CODE else part)
    return "".join(out).strip().rstrip(";")


def plain(value: Any) -> Any:
    """A database value as JSON carries it (the platform does the same)."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if value == value and value not in (float("inf"), float("-inf")) else None
    if isinstance(value, decimal.Decimal):
        if not value.is_finite():
            return None
        return int(value) if value == value.to_integral_value() and value.as_tuple().exponent >= 0 else float(value)
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, dt.timedelta):
        return value.total_seconds()
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return base64.b64encode(bytes(value)).decode("ascii")
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [plain(v) for v in value]
    return str(value)


# --------------------------------------------------------------------------
# What this app was given
# --------------------------------------------------------------------------


def env_name(alias: str) -> str:
    """``sales_db`` -> ``AOS_DS_SALES_DB_URL`` (the platform's rule)."""
    return _URL_ENV.format(name=re.sub(r"[^A-Z0-9]", "_", str(alias).upper()))


def config_env_name(alias: str) -> str:
    """``jira_main`` -> ``AOS_DS_JIRA_MAIN_CONFIG`` (the platform's rule)."""
    return _CONFIG_ENV.format(name=re.sub(r"[^A-Z0-9]", "_", str(alias).upper()))


def sources() -> dict[str, dict[str, Any]]:
    """The data sources this app was given, by name. No credential."""
    try:
        value = json.loads(os.environ.get(SOURCES_ENV) or "{}")
    except ValueError:
        return {}
    return {str(k): v for k, v in value.items() if isinstance(v, dict)} if isinstance(value, dict) else {}


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name) or default)
    except ValueError:
        return default


def _preview() -> tuple[str, str] | None:
    base = (os.environ.get("AGENTOS_PLATFORM_BASE_URL") or "").rstrip("/")
    token = os.environ.get("AOS_PREVIEW_TOKEN") or ""
    if os.environ.get("AOS_APP_MODE") == "preview" and base and token:
        return base, token
    return None


def missing() -> list[str]:
    """The names this app was given no connection for (deployed app only)."""
    if _preview():
        return []
    return [
        alias for alias in sources()
        if not os.environ.get(env_name(alias)) and not os.environ.get(config_env_name(alias))
    ]


# --------------------------------------------------------------------------
# Running a query
# --------------------------------------------------------------------------

_engines: dict[str, Any] = {}
_lock = threading.Lock()


def _engine(alias: str, url: str):
    with _lock:
        engine = _engines.get(alias)
        if engine is None:
            from sqlalchemy import create_engine, event

            engine = create_engine(url, pool_pre_ping=True, pool_recycle=1800, connect_args={"connect_timeout": 10})
            timeout_ms = _int_env(_TIMEOUT_ENV, 30000)

            @event.listens_for(engine, "connect")
            def _read_only(dbapi_connection, _record):  # noqa: ANN001 - SQLAlchemy's hook
                dbapi_connection.set_session(readonly=True)
                if timeout_ms > 0:
                    cursor = dbapi_connection.cursor()
                    cursor.execute("SET statement_timeout = %s", (timeout_ms,))
                    cursor.close()
                    dbapi_connection.commit()

            _engines[alias] = engine
        return engine


def _first_line(exc: Exception) -> str:
    text = str(getattr(exc, "pgerror", None) or getattr(exc, "orig", None) or exc).strip().splitlines()
    return (text[0] if text else exc.__class__.__name__)[:300]


def _direct(alias: str, url: str, sql: str, values: dict[str, Any]) -> list[dict[str, Any]]:
    limit = _int_env(_ROWS_ENV, 10000)
    connection = None
    try:
        connection = _engine(alias, url).raw_connection()
        cursor = connection.cursor()
        cursor.execute(for_driver(sql), values)
        columns = [d[0] for d in cursor.description or []]
        found = cursor.fetchmany(limit) if limit > 0 else cursor.fetchall()
        cursor.close()
    except DataSourceError:
        raise
    except Exception as exc:  # noqa: BLE001 - reported without the connection
        raise DataSourceError(f"The query on {alias} failed: {_first_line(exc)}") from None
    finally:
        if connection is not None:
            try:
                connection.rollback()
            finally:
                connection.close()
    return [{column: plain(value) for column, value in zip(columns, row)} for row in found]


def _through_platform(base: str, token: str, alias: str, name: str, query: str | dict[str, Any], values: dict[str, Any]) -> list[dict[str, Any]]:
    import httpx

    how = {"read": query} if isinstance(query, dict) else {"sql": query}
    try:
        reply = httpx.post(
            f"{base}/data/query",
            headers={"X-AOS-Preview-Token": token},
            json={"datasource": alias, "query": name, **how, "params": plain(values)},
            timeout=_int_env(_TIMEOUT_ENV, 30000) / 1000 + 15,
        )
    except httpx.HTTPError as exc:
        raise DataSourceError(f"The query on {alias} could not reach Agent OS: {exc.__class__.__name__}") from None
    if reply.status_code != 200:
        try:
            detail = reply.json().get("detail")
        except ValueError:
            detail = None
        raise DataSourceError(
            str(detail or f"The query on {alias} was refused ({reply.status_code})."),
            status=reply.status_code if reply.status_code in (400, 403, 404, 409) else 502,
        )
    body = reply.json()
    columns = body.get("columns") or []
    return [dict(zip(columns, row)) for row in body.get("rows") or []]


# --------------------------------------------------------------------------
# A read through the data source's connector (any type but PostgreSQL)
# --------------------------------------------------------------------------

_connectors: dict[str, Any] = {}


def read_parameters(spec: Any) -> list[str]:
    """The ``:name`` parameters a planned read uses (the platform's rule)."""
    out: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, str) and len(value) > 1 and value.startswith(":") and value[1:].replace("_", "a").isalnum():
            out.append(value[1:])
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(spec)
    return list(dict.fromkeys(out))


def _bind(spec: Any, values: dict[str, Any]) -> Any:
    if isinstance(spec, str) and len(spec) > 1 and spec.startswith(":") and spec[1:].replace("_", "a").isalnum():
        return values.get(spec[1:])
    if isinstance(spec, dict):
        return {k: _bind(v, values) for k, v in spec.items()}
    if isinstance(spec, list):
        return [_bind(v, values) for v in spec]
    return spec


def _root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _connector(connector_id: str):
    """The connector deployed with the app, loaded once."""
    import importlib.util
    import sys

    with _lock:
        found = _connectors.get(connector_id)
        if found is not None:
            return found
        folder = os.path.join(_root(), _CONNECTORS_DIR)
        if _SDK_MODULE not in sys.modules:
            spec = importlib.util.spec_from_file_location(_SDK_MODULE, os.path.join(folder, f"{_SDK_MODULE}.py"))
            if spec is None or spec.loader is None:
                raise DataSourceError("This app was deployed without its data source connectors.", status=503)
            module = importlib.util.module_from_spec(spec)
            sys.modules[_SDK_MODULE] = module
            spec.loader.exec_module(module)
        path = os.path.join(folder, re.sub(r"[^a-z0-9_]", "_", connector_id.lower()) + ".py")
        if not os.path.isfile(path):
            raise DataSourceError(
                f"This app was deployed without the {connector_id} connector. Deploy the app again from Agent OS.",
                status=503,
            )
        spec = importlib.util.spec_from_file_location(f"aos_app_connector_{len(_connectors)}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        found = getattr(module, "connector", None)
        if found is None or not callable(getattr(found, "read", None)):
            raise DataSourceError(f"The {connector_id} connector deployed with this app cannot read.", status=503)
        _connectors[connector_id] = found
        return found


def _read_direct(alias: str, settings: str, spec: dict[str, Any], values: dict[str, Any]) -> list[dict[str, Any]]:
    import sys

    try:
        given = json.loads(settings)
    except ValueError:
        raise DataSourceError(f"The connection for the data source '{alias}' is not readable.", status=503) from None
    found = _connector(str(given.get("connector") or ""))
    sdk = sys.modules[_SDK_MODULE]
    limit = _int_env(_ROWS_ENV, 10000)
    try:
        request = sdk.read_request(_bind(spec, values), max_rows=limit if limit > 0 else sdk.MAX_READ_ROWS)
        result = found.read(
            given.get("config") or {}, given.get("optional_conf") or {}, given.get("credentials") or {}, request
        )
    except DataSourceError:
        raise
    except Exception as exc:  # noqa: BLE001 - reported without the connection
        raise DataSourceError(f"The read on {alias} failed: {_first_line(exc)}") from None
    found_rows = [r for r in (result or {}).get("rows") or [] if isinstance(r, dict)]
    return [{str(k): plain(v) for k, v in r.items()} for r in found_rows[: limit if limit > 0 else None]]


def rows(alias: str, name: str, sql: str | dict[str, Any], params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """The rows of one planned query (SQL, or a connector read), as dicts
    keyed by column or field name."""
    wanted = read_parameters(sql) if isinstance(sql, dict) else parameters(sql)
    given = dict(params or {})
    values = {key: given.get(key) for key in wanted}
    preview = _preview()
    if preview:
        return _through_platform(preview[0], preview[1], alias, name, sql, values)
    if isinstance(sql, dict):
        settings = os.environ.get(config_env_name(alias))
        if not settings:
            raise DataSourceError(
                f"This app has no connection for the data source '{alias}'. It is set when the app is deployed from "
                "Agent OS; deploy the app again with that data source chosen.",
                status=503,
            )
        return _read_direct(alias, settings, sql, values)
    url = os.environ.get(env_name(alias))
    if not url:
        raise DataSourceError(
            f"This app has no connection for the data source '{alias}'. It is set when the app is deployed from "
            "Agent OS; deploy the app again with that data source chosen.",
            status=503,
        )
    return _direct(alias, url, sql, values)


def first(alias: str, name: str, sql: str | dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """The first row of one planned query, or None when it returns none."""
    found = rows(alias, name, sql, params)
    return found[0] if found else None
