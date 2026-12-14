"""Seed the runtime engines' database with this app's workflow.

A runtime app's scheduled runs execute their solution graph through the
planner and the execution engine that AgentOS deploys next to the app (the
deploy service keeps both at the platform's image in the app's cluster). Both
engines read the workflow from the platform's agent schema - the plan
(``dag_plan``), the agents (``agent_definition``) and their MCP servers
(``mcp_tools``) - which does not exist in the cluster the app was deployed
to. The export bundle carries those rows; this module writes them into the
engines' database there, so the planner reuses this exact plan and the engine
finds every agent, as they would on the platform.

Idempotent: rows are replaced by the platform's own ids, so a restart or a
redeploy converges instead of duplicating. The database itself is created when
the cluster's Postgres does not have it yet, as are the schema and any tables
the engines have not created; existing tables are left as they are.
Best effort: a failure is logged and the app keeps running; the scheduled run
re-tries the seed before handing the run over, and refuses the run if it still
fails, so a run never starts against a database that does not know the
workflow.

Settings (set by the deploy): ENGINE_DATABASE_URL - the engines' database, the
platform's own URL, whose host resolves to this cluster's Postgres;
ENGINE_DB_SCHEMA - the platform's agent schema (falls back to the app's
POSTGRES_AGENT_SCHEMA / DB_SCHEMA, then ``template_arch``);
ENGINE_RUNTIME_SCHEMA - where the engines keep each run's state (default
``aosticketing``, the name the execution engine's SQL uses literally).
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from sqlalchemy import create_engine, text

from src.utility.lynx_gateway import enabled as lynx_enabled
from src.utility.lynx_gateway import routes_for as lynx_routes_for

logger = logging.getLogger(__name__)

ENGINE_DATABASE_URL_ENV = "ENGINE_DATABASE_URL"
ENGINE_DB_SCHEMA_ENV = "ENGINE_DB_SCHEMA"
#: Schema the engines keep their RUN state in (tickets, the stored graph, the
#: per-step execution rows). Separate from the agent schema above, and named
#: literally in the execution engine's SQL, so the default has to match it.
ENGINE_RUNTIME_SCHEMA_ENV = "ENGINE_RUNTIME_SCHEMA"
_DEFAULT_SCHEMA = "template_arch"
_DEFAULT_RUNTIME_SCHEMA = "aosticketing"
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Tables as the engines' own models define them (planner-agent and
# execution-engine, read from the deployed images). ``IF NOT EXISTS``: when an
# engine has already created a table, its definition wins.
_TABLE_DDL = (
    """
    CREATE TABLE IF NOT EXISTS {schema}.template_definition (
        id INTEGER PRIMARY KEY,
        project_id INTEGER NOT NULL,
        template_name TEXT NOT NULL,
        prompt TEXT,
        agents INTEGER[] NOT NULL DEFAULT '{{}}',
        agent_workflow JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        datasource JSONB,
        guardrails TEXT,
        business_domain TEXT,
        roles TEXT[] NOT NULL DEFAULT '{{}}',
        app_type TEXT NOT NULL DEFAULT 'runtime',
        plan_type TEXT NOT NULL DEFAULT 'static',
        last_updated_at TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS {schema}.agent_definition (
        id INTEGER NOT NULL,
        project_id INTEGER NOT NULL,
        agent_name TEXT NOT NULL,
        system_prompt TEXT,
        guardrails TEXT,
        agent_type TEXT,
        tools_names JSONB NOT NULL DEFAULT '[]'::jsonb,
        agent_pickle_path TEXT,
        additional_conf JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        model TEXT NOT NULL DEFAULT 'openai',
        tool_configuration JSONB,
        mcp_server JSONB NOT NULL DEFAULT '["aos-base-mcp"]'::jsonb,
        agent_source TEXT NOT NULL DEFAULT 'native',
        PRIMARY KEY (id, agent_name)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS {schema}.mcp_tools (
        id INTEGER PRIMARY KEY,
        server_name TEXT NOT NULL UNIQUE,
        server_url TEXT NOT NULL UNIQUE,
        transport TEXT NOT NULL,
        category TEXT NOT NULL DEFAULT 'aos-servers',
        project_id INTEGER NOT NULL,
        mcp_type TEXT,
        headers JSONB,
        auth_mode VARCHAR(32),
        auth_config JSONB
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS {schema}.dag_plan (
        id SERIAL PRIMARY KEY,
        template_id INTEGER NOT NULL,
        plan_id TEXT NOT NULL UNIQUE,
        plan_json JSONB NOT NULL,
        hil_mode TEXT NOT NULL DEFAULT 'app',
        hil_email TEXT,
        created_at TIMESTAMP NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMP NOT NULL DEFAULT NOW()
    )
    """,
)

# Where the execution engine records what every LLM call cost and how long it
# took. The schema name is written literally in its SQL, so it is fixed here
# too. Nothing else creates it in a cluster that has never run the platform:
# without it every LLM call in a deployed app raised UndefinedTable and logged
# a full traceback, and no spend or latency was recorded for any run.
_OBSERVABILITY_SCHEMA = "observability"
_OBSERVABILITY_TABLE_DDL = (
    """
    CREATE TABLE IF NOT EXISTS observability.llm_observability (
        id BIGSERIAL PRIMARY KEY,
        request_id VARCHAR(255) NOT NULL,
        model VARCHAR(255) NOT NULL,
        operation VARCHAR(100),
        prompt_tokens INTEGER,
        completion_tokens INTEGER,
        total_tokens INTEGER,
        estimated_cost_usd DOUBLE PRECISION,
        latency_ms DOUBLE PRECISION,
        caller_function VARCHAR(255),
        caller_module VARCHAR(255),
        input_preview TEXT,
        output_preview TEXT,
        error TEXT,
        success INTEGER,
        created_at TIMESTAMPTZ DEFAULT now()
    )
    """,
)


# The engines' run state. These live in their own schema (the planner's
# POSTGRES_SCHEMA, named literally in the execution engine's SQL), NOT in the
# agent schema above, and the definitions match the platform's own column for
# column - a run writes into them from the first step onwards.
_RUNTIME_TABLE_DDL = (
    """
    CREATE TABLE IF NOT EXISTS {schema}.tickets (
        ticket_id VARCHAR(100) PRIMARY KEY,
        external_ticket_id TEXT,
        project_id INTEGER,
        title TEXT NOT NULL,
        description TEXT,
        ticket_type VARCHAR(50),
        priority VARCHAR(20),
        status VARCHAR(20) NOT NULL,
        source_id VARCHAR(100),
        source TEXT,
        due_in VARCHAR(50),
        due_date TIMESTAMPTZ,
        department VARCHAR(100),
        category TEXT,
        is_new BOOLEAN,
        graphexecution_status VARCHAR(50),
        assignee VARCHAR(255),
        contact VARCHAR(255),
        state VARCHAR(50),
        created_by INTEGER,
        resolved_by INTEGER,
        resolved_at TIMESTAMPTZ,
        closed_by VARCHAR(255),
        closed_at TIMESTAMPTZ,
        estimated_hours NUMERIC,
        actual_hours NUMERIC,
        tags TEXT[],
        metadata JSONB,
        ticket_summary JSONB,
        ai_suggestions JSONB,
        created_at TIMESTAMPTZ DEFAULT now(),
        updated_at TIMESTAMPTZ DEFAULT now(),
        app_id INTEGER
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS {schema}.solution_graph (
        sg_id SERIAL PRIMARY KEY,
        ticket_id VARCHAR(100),
        graph_content JSONB,
        status TEXT,
        type TEXT,
        created_at TIMESTAMPTZ DEFAULT now(),
        updated_at TIMESTAMPTZ DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS {schema}.sg_execution (
        execution_id SERIAL PRIMARY KEY,
        sg_id INTEGER,
        executed_by INTEGER,
        step_name TEXT NOT NULL,
        step_order INTEGER,
        status TEXT,
        step_data JSONB,
        result JSONB,
        error_message TEXT,
        started_at TIMESTAMPTZ,
        completed_at TIMESTAMPTZ,
        executed_at TIMESTAMPTZ DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS {schema}.dag_runs (
        id SERIAL PRIMARY KEY,
        project_id TEXT NOT NULL,
        dag_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        status TEXT NOT NULL,
        start_time TIMESTAMP,
        end_time TIMESTAMP,
        current_hil_id TEXT,
        history JSONB,
        archived_at TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS {schema}.projects (
        project_id SERIAL PRIMARY KEY,
        project_name VARCHAR(255) NOT NULL,
        project_type VARCHAR(100) NOT NULL,
        project_desc TEXT,
        project_admin INTEGER,
        status TEXT,
        features TEXT[],
        llm_configuration JSONB,
        created_at TIMESTAMPTZ DEFAULT now(),
        updated_at TIMESTAMPTZ DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS {schema}.users (
        user_id SERIAL PRIMARY KEY,
        name VARCHAR(255) NOT NULL,
        email VARCHAR(255) NOT NULL,
        password_hash VARCHAR(255) NOT NULL,
        first_name VARCHAR(255),
        last_name VARCHAR(255),
        role_id INTEGER,
        is_active BOOLEAN,
        last_login TIMESTAMPTZ,
        work_number TEXT,
        mobile_number TEXT,
        skills TEXT,
        created_at TIMESTAMPTZ DEFAULT now(),
        updated_at TIMESTAMPTZ DEFAULT now()
    )
    """,
    # Read by the planner while it plans; empty is fine, missing is not.
    """
    CREATE TABLE IF NOT EXISTS {schema}.category_ontology_mappings (
        category VARCHAR(255) PRIMARY KEY,
        ontology_name VARCHAR(255) NOT NULL,
        created_at TIMESTAMP NOT NULL DEFAULT now(),
        updated_at TIMESTAMP NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS {schema}.knowledge_graphs (
        knowledge_graph_id SERIAL PRIMARY KEY,
        project_id INTEGER,
        graph_name TEXT NOT NULL,
        ontology JSONB NOT NULL,
        created_at TIMESTAMPTZ DEFAULT now(),
        updated_at TIMESTAMPTZ DEFAULT now()
    )
    """,
)


def engine_database_url() -> str:
    return (os.getenv(ENGINE_DATABASE_URL_ENV) or "").strip()


def engine_schema() -> str:
    raw = (
        os.getenv(ENGINE_DB_SCHEMA_ENV)
        or os.getenv("POSTGRES_AGENT_SCHEMA")
        or os.getenv("DB_SCHEMA")
        or _DEFAULT_SCHEMA
    ).strip()
    if not _IDENTIFIER.match(raw):
        raise ValueError(f"{ENGINE_DB_SCHEMA_ENV} is not a valid schema name: {raw!r}")
    return raw


def engine_runtime_schema() -> str:
    """Schema the engines write each run into (their POSTGRES_SCHEMA)."""
    raw = (os.getenv(ENGINE_RUNTIME_SCHEMA_ENV) or _DEFAULT_RUNTIME_SCHEMA).strip()
    if not _IDENTIFIER.match(raw):
        raise ValueError(
            f"{ENGINE_RUNTIME_SCHEMA_ENV} is not a valid schema name: {raw!r}"
        )
    return raw


def engine_seed_configured() -> bool:
    """False for an app deployed before the engines travelled with it."""
    return bool(engine_database_url())


def _ensure_database_exists(url: str) -> None:
    """Create the engines' database when the cluster's Postgres has none.

    An app deployed to a cluster whose Postgres is fresh finds no database of
    that name at all, and the connection fails ("database ... does not exist")
    before a single table can be created. The app does the same for its own
    database at start-up; this is that step for the engines'.

    Best effort: if the role may not create databases, the seed's own connect
    reports the real problem rather than this hiding it.
    """
    from sqlalchemy.engine import make_url

    parsed = make_url(url)
    name = parsed.database
    if not name:
        return
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        # Quoting would make it legal SQL, but a name like this in a deploy
        # setting is a mistake worth seeing rather than creating.
        logger.warning("Not creating a database with an unexpected name: %r", name)
        return
    system = create_engine(
        parsed.set(database="postgres"),
        isolation_level="AUTOCOMMIT",
        connect_args={"connect_timeout": 10},
    )
    try:
        with system.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": name}
            ).fetchone()
            if exists:
                return
            conn.execute(text(f'CREATE DATABASE "{name}"'))
            logger.info("Created the engines' database %r", name)
    except Exception:  # noqa: BLE001 - the seed's own connect reports it properly
        logger.warning(
            "Could not create the engines' database %r; the seed will report why",
            name,
            exc_info=True,
        )
    finally:
        system.dispose()


def _json(value: Any) -> str:
    return json.dumps(value if value is not None else {}, default=str)


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value) if value is not None and str(value).strip() != "" else None
    except (TypeError, ValueError):
        return None


def _template_row(app_config: dict[str, Any]) -> dict[str, Any]:
    template = app_config.get("template") or {}
    meta = app_config.get("metadata") or {}
    template_id = _int_or_none(template.get("id")) or _int_or_none(
        meta.get("original_template_id")
    )
    if template_id is None:
        raise ValueError("the export names no template id")
    project_id = _int_or_none(template.get("project_id")) or _int_or_none(
        meta.get("original_project_id")
    )
    if project_id is None:
        raise ValueError("the export names no project id")
    agent_ids = [
        a
        for a in (_int_or_none(x) for x in (template.get("agents") or []))
        if a is not None
    ]
    if not agent_ids:
        agent_ids = [
            a
            for a in (
                _int_or_none(agent.get("agent_id")) for agent in app_config.get("agents") or []
            )
            if a is not None
        ]
    return {
        "id": template_id,
        "project_id": project_id,
        "template_name": str(template.get("template_name") or f"template-{template_id}"),
        "prompt": template.get("prompt"),
        "agents": agent_ids,
        "agent_workflow": _json(template.get("agent_workflow") or {}),
        "datasource": _json(template.get("datasource") or {"graph": [], "vector": []}),
        "guardrails": template.get("guardrails"),
        "business_domain": template.get("business_domain"),
        "roles": [str(r) for r in (template.get("roles") or [])],
        "app_type": str(template.get("app_type") or "runtime"),
        "plan_type": str(template.get("plan_type") or "static"),
    }


#: Fields that hold a whole connection, password included. The export builds
#: one per datasource (the app has no key vault, so its credentials are
#: resolved at export time), but every part of it is also present separately,
#: and the engines read those.
_CONNECTION_STRING_FIELDS = frozenset(
    {"uri", "connection_string", "connection_uri", "dsn", "database_url"}
)


def _without_connection_strings(config: Any) -> Any:
    """``config`` with the assembled connection strings dropped.

    The engines build what they need from host, port, database, username and
    password, so the combined form adds nothing here - and it put the password
    somewhere that was not treated as a secret, which is how it reached a
    prompt and a stored run result in plain text. Everything else is copied
    through untouched, at any depth.
    """
    if isinstance(config, dict):
        return {
            key: _without_connection_strings(value)
            for key, value in config.items()
            if str(key).lower() not in _CONNECTION_STRING_FIELDS
        }
    if isinstance(config, list):
        return [_without_connection_strings(item) for item in config]
    return config


def _agent_rows(app_config: dict[str, Any], project_id: int) -> list[dict[str, Any]]:
    """Agent rows, all under ``project_id`` - the project the engines look up by."""
    rows = []
    for agent in app_config.get("agents") or []:
        agent_id = _int_or_none(agent.get("agent_id"))
        name = agent.get("agent_name")
        if agent_id is None or not name:
            continue
        mcp = agent.get("mcp_server") or ["aos-base-mcp"]
        rows.append(
            {
                "id": agent_id,
                # Always the project the engines will ask for, never the
                # platform's own: see seed_engine_tables.
                "project_id": project_id,
                "agent_name": str(name),
                "system_prompt": agent.get("system_prompt"),
                "guardrails": agent.get("guardrails"),
                "agent_type": agent.get("agent_type"),
                "tools_names": _json(agent.get("tools_names") or []),
                "additional_conf": _json(agent.get("additional_conf") or {}),
                "model": str(agent.get("model") or "openai"),
                # Exported already decrypted; the engine passes plain values
                # through its secret-reference resolver unchanged.
                "tool_configuration": _json(
                    _without_connection_strings(agent.get("tool_configuration") or {})
                ),
                "mcp_server": _json(mcp if isinstance(mcp, list) else [mcp]),
                "agent_source": str(agent.get("agent_source") or "native"),
            }
        )
    return rows


def _mcp_entries(
    app_config: dict[str, Any],
) -> list[tuple[int, str, str, dict[str, Any]]]:
    """``(mcp_id, name, address, entry)`` of each exported server that gets a row."""
    entries = []
    for entry in app_config.get("mcp_servers") or []:
        mcp_id = _int_or_none(entry.get("mcp_id"))
        name = entry.get("server_name")
        config = entry.get("server_config") or {}
        url = config.get("url") or entry.get("server_url")
        if mcp_id is None or not name or not url:
            continue
        entries.append((mcp_id, str(name), str(url), entry))
    return entries


#: What the execution engine needs to dial a Lynx address as streamable HTTP: it
#: reads any other transport as SSE unless the URL ends in ``/mcp``, and a
#: gateway address (``<gateway>/mcp-servers/<name>``) does not.
_ROUTED_TRANSPORT = "streamable_http"


def _row_address(
    entry: dict[str, Any], direct_url: str, routed_url: str | None
) -> tuple[str, str]:
    """The ``(server_url, transport)`` an engine row should hold."""
    if routed_url:
        return routed_url, _ROUTED_TRANSPORT
    config = entry.get("server_config") or {}
    return direct_url, str(config.get("transport") or "streamable_http")


def _mcp_rows(app_config: dict[str, Any], project_id: int) -> list[dict[str, Any]]:
    """MCP rows, all under ``project_id``: the engines filter these by it too.

    A server registered in the Lynx gateway is seeded with its gateway address:
    the engines dial a row's ``server_url`` as it is. Any other keeps its own.
    """
    entries = _mcp_entries(app_config)
    lynx_routes = lynx_routes_for(entry for *_, entry in entries)
    rows = []
    for mcp_id, name, url, entry in entries:
        config = entry.get("server_config") or {}
        headers = config.get("headers")
        server_url, transport = _row_address(entry, url, lynx_routes.get(name))
        rows.append(
            {
                "id": mcp_id,
                "server_name": name,
                "server_url": server_url,
                "transport": transport,
                "category": str(entry.get("category") or "aos-servers"),
                "project_id": project_id,
                "mcp_type": entry.get("mcp_type") or "native",
                "headers": _json(headers) if headers else None,
                "auth_mode": entry.get("auth_mode"),
                "auth_config": _json(entry.get("auth_config") or {}),
            }
        )
    return rows


def refresh_mcp_urls(app_config: dict[str, Any]) -> None:
    """Re-point the seeded MCP rows at each server's address as of now.

    The seed runs once, but whether a server is registered in Lynx changes (and
    the gateway can go down). Before each scheduled run this sets every row's
    ``server_url`` (and the transport that goes with it) to the gateway address
    when the server is registered there and to its own address when it is not,
    asking the gateway afresh rather than trusting an expired answer, so a run
    does not start against a route that has gone away. Does nothing when Lynx
    is off. Best effort: a failure is logged and the rows stay as they are.
    """
    if not lynx_enabled():
        return
    url = engine_database_url()
    if not url:
        return
    try:
        entries = _mcp_entries(app_config)
        if not entries:
            return
        lynx_routes = lynx_routes_for((entry for *_, entry in entries), fresh=True)
        # The rows were seeded under the template's id (see seed_engine_tables):
        # scope the write to it, so an app that shares the engine database and
        # an MCP id never changes another app's row.
        project_id = _template_row(app_config)["id"]
        updates = []
        for mcp_id, name, direct, entry in entries:
            server_url, transport = _row_address(entry, direct, lynx_routes.get(name))
            updates.append(
                {
                    "id": mcp_id,
                    "project_id": project_id,
                    "server_url": server_url,
                    "transport": transport,
                }
            )
        schema = engine_schema()
        engine = create_engine(
            url, pool_pre_ping=True, connect_args={"connect_timeout": 10}
        )
        try:
            with engine.begin() as conn:
                for row in updates:
                    conn.execute(
                        text(
                            f"UPDATE {schema}.mcp_tools SET server_url = :server_url, "
                            "transport = :transport WHERE id = :id AND "
                            "project_id = :project_id AND "
                            "(server_url IS DISTINCT FROM :server_url "
                            "OR transport IS DISTINCT FROM :transport)"
                        ),
                        row,
                    )
        finally:
            engine.dispose()
    except Exception:  # noqa: BLE001 - the rows keep the address they were seeded with
        logger.warning(
            "[LYNX] could not refresh the engines' MCP addresses; the seeded ones stay",
            exc_info=True,
        )


def _plan_row(app_config: dict[str, Any], template_id: int) -> dict[str, Any] | None:
    plan = app_config.get("dag_plan") or {}
    plan_json = plan.get("plan_json")
    if not plan_json:
        return None
    return {
        "template_id": template_id,
        "plan_id": str(plan.get("plan_id") or plan_json.get("plan_id") or f"TEMPLATE-{template_id}-export"),
        "plan_json": _json(plan_json),
        "hil_mode": str(plan.get("hil_mode") or "app"),
        "hil_email": plan.get("hil_email"),
    }


def seed_engine_tables(app_config: dict[str, Any]) -> bool:
    """Write this workflow into the engines' database; True when it is there."""
    url = engine_database_url()
    if not url:
        logger.error(
            "%s is not set; the runtime engines cannot know this workflow",
            ENGINE_DATABASE_URL_ENV,
        )
        return False
    try:
        schema = engine_schema()
        runtime_schema = engine_runtime_schema()
        template = _template_row(app_config)
        # The engines look agents and MCP servers up by the project on the
        # RUN, and a run that carries no orchestration grant - which is every
        # scheduled run, since only the platform can mint one - takes that
        # from the plan's app_id, i.e. this template's id (the execution
        # engine's dag_executor: "project_id": grant.get("project_id") or
        # app_id). Seeded under the workflow's real project instead, every
        # lookup misses, the node is built with no tools at all, and the step
        # still reports success while the agent explains it had no data.
        engine_project_id = template["id"]
        agents = _agent_rows(app_config, engine_project_id)
        mcps = _mcp_rows(app_config, engine_project_id)
        plan = _plan_row(app_config, template["id"])
    except Exception as exc:  # noqa: BLE001 - a bad export must not crash the app
        logger.error("Engine seed skipped: the export is incomplete (%s)", exc)
        return False
    if plan is None:
        logger.error(
            "Engine seed skipped: the export carries no approved plan; plan the "
            "workflow on the platform and redeploy"
        )
        return False

    _ensure_database_exists(url)
    engine = create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": 10})
    try:
        with engine.begin() as conn:
            conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {schema}"))
            for ddl in _TABLE_DDL:
                conn.execute(text(ddl.format(schema=schema)))
            # The engines' run state, in their own schema. Nothing else creates
            # these in a cluster that has never run the platform, and the
            # execution engine writes a row per step from the first one.
            conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {runtime_schema}"))
            for ddl in _RUNTIME_TABLE_DDL:
                conn.execute(text(ddl.format(schema=runtime_schema)))
            # The engine's own LLM telemetry, in the schema its SQL names.
            conn.execute(
                text(f"CREATE SCHEMA IF NOT EXISTS {_OBSERVABILITY_SCHEMA}")
            )
            for ddl in _OBSERVABILITY_TABLE_DDL:
                conn.execute(text(ddl))

            conn.execute(
                text(f"DELETE FROM {schema}.template_definition WHERE id = :id"),
                {"id": template["id"]},
            )
            conn.execute(
                text(
                    f"INSERT INTO {schema}.template_definition (id, project_id, template_name, "
                    "prompt, agents, agent_workflow, datasource, guardrails, business_domain, "
                    "roles, app_type, plan_type, last_updated_at) VALUES (:id, :project_id, "
                    ":template_name, :prompt, :agents, CAST(:agent_workflow AS jsonb), "
                    "CAST(:datasource AS jsonb), :guardrails, :business_domain, :roles, "
                    ":app_type, :plan_type, NOW())"
                ),
                template,
            )

            for row in agents:
                conn.execute(
                    text(f"DELETE FROM {schema}.agent_definition WHERE id = :id"),
                    {"id": row["id"]},
                )
                conn.execute(
                    text(
                        f"INSERT INTO {schema}.agent_definition (id, project_id, agent_name, "
                        "system_prompt, guardrails, agent_type, tools_names, additional_conf, "
                        "model, tool_configuration, mcp_server, agent_source) VALUES (:id, "
                        ":project_id, :agent_name, :system_prompt, :guardrails, :agent_type, "
                        "CAST(:tools_names AS jsonb), CAST(:additional_conf AS jsonb), :model, "
                        "CAST(:tool_configuration AS jsonb), CAST(:mcp_server AS jsonb), "
                        ":agent_source)"
                    ),
                    row,
                )

            for row in mcps:
                # The same server may already sit there under a stale row from
                # an earlier export; the name and URL are unique, the id is
                # the platform's, so all three must point at this row.
                conn.execute(
                    text(
                        f"DELETE FROM {schema}.mcp_tools WHERE id = :id OR server_name = "
                        ":server_name OR server_url = :server_url"
                    ),
                    row,
                )
                conn.execute(
                    text(
                        f"INSERT INTO {schema}.mcp_tools (id, server_name, server_url, "
                        "transport, category, project_id, mcp_type, headers, auth_mode, "
                        "auth_config) VALUES (:id, :server_name, :server_url, :transport, "
                        ":category, :project_id, :mcp_type, CAST(:headers AS jsonb), "
                        ":auth_mode, CAST(:auth_config AS jsonb))"
                    ),
                    row,
                )

            # The planner takes the newest plan for the template: this one.
            conn.execute(
                text(f"DELETE FROM {schema}.dag_plan WHERE template_id = :template_id"),
                {"template_id": plan["template_id"]},
            )
            conn.execute(
                text(
                    f"INSERT INTO {schema}.dag_plan (template_id, plan_id, plan_json, "
                    "hil_mode, hil_email) VALUES (:template_id, :plan_id, "
                    "CAST(:plan_json AS jsonb), :hil_mode, :hil_email)"
                ),
                plan,
            )
    except Exception:  # noqa: BLE001 - logged; the caller decides what to refuse
        logger.exception(
            "Engine seed failed for template %s in schema %s", template["id"], schema
        )
        return False
    finally:
        engine.dispose()
    logger.info(
        "Engine seed done: template %s, %d agent(s), %d MCP server(s), plan %s "
        "in %s; run state in %s",
        template["id"],
        len(agents),
        len(mcps),
        plan["plan_id"],
        schema,
        runtime_schema,
    )
    return True
