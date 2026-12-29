"""
Standalone Exported Template Application
This application is auto-generated from a template export and runs independently.
"""

import asyncio
import hashlib
import importlib
import json
import logging
import os
import sys
from collections.abc import AsyncGenerator, Generator
from contextlib import ExitStack, asynccontextmanager
from html import escape as html_escape
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import parse_qsl, urlencode
from uuid import NAMESPACE_URL, uuid4, uuid5

import aiofiles
import httpx
import redis
import uvicorn
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    StreamingResponse,
)
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphBubbleUp
from pydantic import BaseModel
from sqlalchemy import create_engine, or_
from sqlalchemy.orm import Session, sessionmaker
import time

load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("logs/app.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def _is_prompt_marketplace_tool_name(tool_name: Any) -> bool:
    if not tool_name:
        return False
    normalized = str(tool_name).lower().replace("-", "_").replace(" ", "_")
    return (
        "search_prompt_marketplace" in normalized or "prompt_marketplace" in normalized
    )


def _parse_prompt_marketplace_payload(content: Any) -> dict[str, Any] | None:
    if isinstance(content, dict):
        return content
    if isinstance(content, list):
        content = "\n".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        )
    if not isinstance(content, str) or not content.strip():
        return None

    try:
        parsed = json.loads(content)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            parsed = json.loads(content[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


def _extract_prompt_marketplace_tool_payload(
    messages: list[Any],
) -> dict[str, Any] | None:
    for message in reversed(messages or []):
        tool_name = getattr(message, "name", None) or getattr(
            message, "tool_name", None
        )
        if not _is_prompt_marketplace_tool_name(tool_name):
            continue
        # A failed search is the tool's error text, not results: a JSON body
        # inside it must not become a "search completed" answer.
        if getattr(message, "status", None) == "error":
            continue

        content = getattr(message, "content", None)
        parsed = _parse_prompt_marketplace_payload(content)
        if parsed:
            return parsed
    return None


def _build_prompt_marketplace_json_response(
    messages: list[Any] | None = None,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if payload is None:
        payload = _extract_prompt_marketplace_tool_payload(messages or [])
    if not payload:
        return None

    prompts = payload.get("prompts")
    if prompts is None:
        prompts = payload.get("results", [])
    if not isinstance(prompts, list):
        prompts = []

    result = {
        "results": prompts,
        "total_found": payload.get("total_found", len(prompts)),
        "message": payload.get("message")
        or "Prompt marketplace search completed successfully",
    }
    return {
        "text_response": {
            "format": "json",
            "data": json.dumps(result, ensure_ascii=False),
        },
        "chart_response": {},
        "diagram_response": {},
        "image_response": {},
        "graph_response": [],
        "jsx_artifact_response": {},
        "kg_response": None,
    }


# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

# Import database models and utilities from local standalone modules
from src.db.psql.database import init_database
from src.db.psql.schemas.builder.models import (
    AppUser,
    Base,
    EventChat,
    Events,
    Workspace,
)
from src.handler.event_handler import EventHandler
from src.models.event_models import (
    ChatFeedbackRequest,
    ChatFeedbackResponse,
    ChatPinRequest,
    CreateEventRequest,
    CreateEventResponse,
    EventBase,
    EventChatMessage,
    EventChatResponse,
    EventListResponse,
)
from src.models.workflow_models import (
    ExecuteWorkflowRequest,
    ExecuteWorkflowResponse,
    HILOption,
    HILPayload,
    HILRespondRequest,
    HILRespondResponse,
    WorkflowStatus,
    WorkflowStatusResponse,
)
from src.services.app_schedule import (
    APP_SCHEDULE_ENV,
    AppScheduleRunner,
    build_trigger,
    load_schedule,
    schedule_owner,
)
from src.services.engine_runs import (
    build_execution_message,
    kafka_configured,
    publish_execution,
    store_run_credential,
)
from src.services.engine_seed import (
    engine_seed_configured,
    refresh_mcp_urls,
    seed_engine_tables,
)
from src.services.workflow_completion import WorkflowCompletionService
from src.services.workflow_hil import WorkflowHILService
from src.services.workflow_redis import WorkflowRedisService, node_states
from src.utility.auth import (
    create_access_token,
    hash_password,
    verify_access_token,
    verify_password,
)
from src.utility import mcp_auth
from src.utility.lynx_gateway import enabled as lynx_enabled
from src.utility.lynx_gateway import row_recheck_seconds as lynx_row_recheck_seconds
from src.utility.mcp_proxy import apply_platform_proxy
from src.services import artifacts_app as artifacts_rt  # html artifacts
from src.engine import guardrail_layout  # guardrail contract (guardrail-v1)
from src.engine import harness_flags  # harness upgrade flags (ITMLEDSI-9261)
from src.engine import platform_notes  # C-17: notes as tool results
from src.engine import done_checks  # C-16 / C-165 / C-175: the done-check gate
from src.engine import agent_tasks  # C-159 / C-160: tasks on an agent
from src.engine import delegate  # C-20: a helper with a brief and a typed report
from src.engine import task_steps  # C-161: several tasks as separate steps
from src.engine import plain_text_reply  # C-12: the reply is plain text
from src.engine import agent_ask  # C-21: ask_user for a lone agent
from src.engine import turn_spend  # ITMLEDSI-9263: the hand-off limit (turn_spend_block)
from src.engine import member_report  # C-45: the member's typed report (member_typed_report)
from src.engine import member_visuals  # C-46: visuals by ref (member_visual_passthrough)
from src.engine import turn_notices
from src.engine.supervisor_planning import (
    SUPERVISOR_NODE,
    SUPERVISOR_TODO_SYSTEM_PROMPT,
    SUPERVISOR_TURN_KEY,
    SupervisorAgentState,
    SupervisorAskUserMiddleware,
    SupervisorCallLimitMiddleware,
    SupervisorGraphState,
    SupervisorTurnMiddleware,
    agent_node_destinations,
    ask_of,
    bump_stat,
    create_ask_user_tool,
    create_supervisor_handoff_tool,
    frame_node_fields,
    is_answer_lane,
    resolve_supervisor_features,
    start_turn_stats,
    stream_lanes_for,
    stream_node_tags_enabled,
    supervisor_history_token_budget,
    supervisor_planning_addon,
    supervisor_reasoning_effort,
    supervisor_recursion_limit,
    supervisor_run_limit,
    wrap_agent_node,
)
from src.engine.run_to_completion import SupervisorRunToCompletionMiddleware
# The module itself, for names only a newer copy has (item 17): read with
# getattr so the app runs against either version.
import src.engine.supervisor_planning as supervisor_planning_module
from src.engine.tool_call_reask import ToolCallReaskMiddleware
from src.engine import agent_runtime
from src.engine.agent_skills import (
    exported_skills,
    make_load_skill_tool,
    skill_tool_names,
    skills_prompt_section,
)
from src.utility import memory_policy
from src.agent_memory import recall as memory_recall
from src.agent_memory import remember as memory_remember
from src.utility.state_trimmer import STORED_QUERY_KEY, trim_to_qa, turn_count, use_done_checks

# The trimmer imports nothing from src: it gets the done-check module from
# here, so a stored answer records the tools whose result was evidence
# (aos_tools_read) for the next turns' grounding check (architect review F2).
use_done_checks(done_checks)
from src.utility.mcp_token import decrypt_mcp_token, encrypt_mcp_token
from src.utility import app_redis_keys
from src.utility.app_token import (
    APP_ACCESS_TOKEN_ENV,
    app_access_tokens_enabled,
    verify_app_access_token,
)
from src.utility.json_parser import AgentResponseParser
from src.utility.security_utils.telemetry_redaction import redact_text
from src.utility.stream_events import (
    TODO_TOOL_NAME,
    append_trace_event,
    extract_reasoning,
    extract_text,
    parse_todos,
    redact_tool_start_inputs,
    serialize_tool_input,
)

# --- String constants (SonarQube S1192) ---
_ERR_UNAUTHORIZED_WORKSPACE = "Unauthorized access to workspace"
_PARAM_FILTER_USER_ID = "Filter by user ID"
_PARAM_OFFSET_PAGINATION = "Offset for pagination"
_ERR_WORKFLOW_NOT_READY = "Workflow services not ready"

def _log_runtime_capabilities() -> None:
    """Record which multiplexer this image ships, and what it can therefore do.

    The bundled multiplexer silently sat two minor versions behind the platform
    for months: reasoning was simply absent, with no error to notice. One line at
    startup turns that class of drift into something greppable.
    """
    try:
        from importlib.metadata import PackageNotFoundError, version

        import aos_multiplexer

        # Published as "kivor-multiplexer" from 0.5.x; "aos-multiplexer" before.
        try:
            mx_version = version("kivor-multiplexer")
        except PackageNotFoundError:
            mx_version = version("aos-multiplexer")
        has_reasoning = hasattr(aos_multiplexer, "ReasoningResponsesChatLLM")
        logger.info(
            "[STARTUP] aos-multiplexer %s (reasoning client: %s) from %s",
            mx_version,
            "available" if has_reasoning else "MISSING",
            aos_multiplexer.__file__,
        )
        if not has_reasoning:
            logger.warning(
                "[STARTUP] This image ships aos-multiplexer %s, which has no "
                "ReasoningResponsesChatLLM. Reasoning models cannot be used and "
                "'thinking' will never appear. Rebuild standalone-backend-base "
                "against the multiplexer 'rockwell' branch (>=0.4).",
                mx_version,
            )
    except Exception:
        logger.exception("[STARTUP] Could not determine aos-multiplexer version")


_log_runtime_capabilities()

# Initialize database
init_database()

# Database setup
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./data/chat_history.db")
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Create all tables
Base.metadata.create_all(bind=engine)

# create_all never alters existing tables: backfill the trace column for
# deployments that predate trace persistence. Idempotent, Postgres only.
if engine.dialect.name == "postgresql":
    try:
        from sqlalchemy import text as _sql_text

        from src.db.psql.schemas.builder.models import AGENT_SCHEMA as _agent_schema

        with engine.begin() as _conn:
            _conn.execute(
                _sql_text(
                    f'ALTER TABLE "{_agent_schema}".event_chat '
                    "ADD COLUMN IF NOT EXISTS trace JSONB"
                )
            )
    except Exception:
        logging.getLogger(__name__).exception("trace column backfill failed")


def _backfill_event_owners(engine_obj, schema: str) -> None:
    """Give conversations saved by older app versions their owner, at boot.

    Those versions created events without a user_id, and a conversation with
    no owner is refused (``_assert_event_visible_to``). The rule of
    scripts/backfill_events_user_id.py: the owner is the one user of all the
    conversation's messages, every one of which carries it. No messages, or
    several users, stays ownerless (refused, except to a user who wrote in it).
    Idempotent: only rows still
    NULL are touched. Never fails boot.

    Every worker runs it at import: once no conversation is ownerless it is one
    probe of events, and the aggregate only reads the ownerless ones' messages.
    On Postgres the transaction waits at most 3s for a lock (30s in all), so a
    busy table never holds up boot.
    """
    from sqlalchemy import text as _sql_text

    try:
        with engine_obj.begin() as conn:
            if conn.dialect.name == "postgresql":
                conn.execute(_sql_text("SET LOCAL lock_timeout = '3s'"))
                conn.execute(_sql_text("SET LOCAL statement_timeout = '30s'"))
            ownerless = conn.execute(
                _sql_text(
                    f'SELECT 1 FROM "{schema}".events '  # nosec B608 - app config, no input
                    "WHERE user_id IS NULL LIMIT 1"
                )
            ).first()
            if ownerless is None:
                return
            result = conn.execute(
                _sql_text(
                    f'UPDATE "{schema}".events AS e '  # nosec B608 - app config, no input
                    "SET user_id = ("
                    f'SELECT MIN(c.user_id) FROM "{schema}".event_chat c '
                    "WHERE c.event_id = e.event_id) "
                    "WHERE e.user_id IS NULL AND e.event_id IN ("
                    f'SELECT event_id FROM "{schema}".event_chat '
                    "WHERE event_id IN ("
                    f'SELECT event_id FROM "{schema}".events WHERE user_id IS NULL) '
                    "GROUP BY event_id "
                    "HAVING COUNT(DISTINCT user_id) = 1 AND COUNT(*) = COUNT(user_id))"
                )
            )
        if result.rowcount:
            logger.info(
                "[STARTUP] Gave %s older conversations their owner", result.rowcount
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("[STARTUP] Conversation owner backfill skipped: %s", exc)


if engine.dialect.name == "postgresql":
    from src.db.psql.schemas.builder.models import AGENT_SCHEMA as _OWNER_SCHEMA

    _backfill_event_owners(engine, _OWNER_SCHEMA)

# Load template configuration
CONFIG_PATH = Path(__file__).parent / "data" / "template_config.json"


def load_config() -> dict[str, Any]:
    """Load template configuration from the exported local JSON file."""
    try:
        with open(CONFIG_PATH, encoding="utf-8") as f:
            return json.load(f)

    except Exception as e:
        logger.exception(f"Failed to load configuration: {e}")
        raise


# Global configuration
APP_CONFIG = load_config()
# In-cluster MCP servers of a platform this app cannot resolve: their gateway
# addresses, when the deploy set them (src/utility/mcp_proxy.py). Before
# anything reads mcp_servers - the chat client and the engines' seed alike.
apply_platform_proxy(APP_CONFIG)
TEMPLATE_CONFIG = APP_CONFIG["template"]
AGENTS_CONFIG = APP_CONFIG["agents"]
MCP_CONFIG = APP_CONFIG.get("mcp_servers", [])

# --- html artifacts (plans/HTML-ARTIFACTS-PLAN.md) ----------------------------
# The core (src/artifacts/) is copied in by the export; its tables go in this
# app's database. On only with ARTIFACTS_ENABLED and the workflow's exported
# artifacts_enabled; fail-open (src/services/artifacts_app.py).
from src.db.psql.schemas.builder.models import AGENT_SCHEMA as _ARTIFACTS_SCHEMA

ARTIFACTS_ON = artifacts_rt.init(
    session_factory=SessionLocal,
    engine=engine,
    template_config=APP_CONFIG,
    agent_schema=_ARTIFACTS_SCHEMA,
)
# --- end html artifacts --------------------------------------------------------

# Knowledge Base wiring (parity with the main app's engine): kg_names baked at
# export time from TemplateDefinition.datasource.graph; the KG tools live on
# aos-base-mcp, which every export includes.
KG_TOOL_NAMES = (
    "query_knowledge_graph",
    "get_graph_entities",
    "list_knowledge_graphs",
)


def _template_knowledge_graphs() -> list:
    graphs = (TEMPLATE_CONFIG.get("datasource") or {}).get("graph") or []
    return [g for g in graphs if isinstance(g, str) and g.strip()]


def _kg_prompt_section(knowledge_graphs: list) -> str:
    quoted = ", ".join(f'"{name}"' for name in knowledge_graphs)
    return (
        "---\n## KNOWLEDGE BASE\n"
        f"This app is connected to knowledge graph(s): {quoted}.\n"
        "Consult them for organizational knowledge (SOPs, incidents, database "
        "schemas, domain entities) before answering domain questions: call "
        "query_knowledge_graph(kg_name, question) for natural-language questions, "
        "or get_graph_entities(kg_name, entity_type) to browse contents. "
        "If these tools are unavailable, answer from your other tools and context."
    )


# --- guardrail guardian (contract guardrail-v1) ------------------------------
def _guardrail_policy_for(agent_config: dict) -> tuple[list, str, str]:
    """(policies, text, version_hash) from the export.

    The export bakes the resolved policy as ``guardrail_policy``
    ({policies, text, version_hash}); older exports carry only the guardrail
    text, which then reaches the judge but enforces no policies of their own.
    ``policies`` is the DERIVED set: the guardian applies effective_policies
    (V5: the implicit no_destructive_actions applies to old exports too).
    """
    baked = agent_config.get("guardrail_policy")
    if isinstance(baked, dict):
        return (
            list(baked.get("policies") or []),
            str(baked.get("text") or ""),
            str(baked.get("version_hash") or ""),
        )
    text = "\n\n".join(
        str(part).strip()
        for part in (
            agent_config.get("guardrails"),
            agent_config.get("additional_guardrails"),
        )
        if part and str(part).strip()
    )
    return [], text, ""


def _build_guardian_middleware(agent_config: dict, tools: list, agent_llm, scope):
    from src.engine.guardian import GuardianMiddleware

    policies, text, version_hash = _guardrail_policy_for(agent_config)
    hint_keys = ("readOnlyHint", "destructiveHint", "openWorldHint", "idempotentHint")
    annotations, descriptions = {}, {}
    for tool in tools or ():
        name = getattr(tool, "name", None)
        if not name:
            continue
        descriptions[name] = str(getattr(tool, "description", "") or "")[:500]
        meta = getattr(tool, "metadata", None)
        if isinstance(meta, dict):
            hints = {k: meta[k] for k in hint_keys if meta.get(k) is not None}
            if hints:
                annotations[name] = hints
    return GuardianMiddleware(
        project_id=None,
        caller_role=None,
        policies=policies,
        guardrail_text=text,
        version_hash=version_hash,
        tool_annotations=annotations,
        tool_descriptions=descriptions,
        tool_original_names={
            tool.name: (tool.metadata or {}).get("mcp_tool_name") or tool.name
            for tool in tools or ()
            if getattr(tool, "name", None)
        },
        hil_enabled=False,  # no approval UI / endpoint in deployed apps
        session_scope=str(scope or ""),
        # GUARDIAN_JUDGE_MODEL wins when set; else judge with the agent's model.
        judge_llm=None if os.getenv("GUARDIAN_JUDGE_MODEL") else agent_llm,
    )


# --- end guardrail guardian --------------------------------------------------

REDIS_HOST =os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = os.getenv("REDIS_PORT", "6379")
REDIS_DB = os.getenv("REDIS_CELERY_DB", "0")
MCP_SESSION_REDIS_HOST = os.getenv(
    "MCP_SESSION_REDIS_HOST", "redis.aos-infra.svc.cluster.local"
)
MCP_SESSION_REDIS_PORT = int(os.getenv("MCP_SESSION_REDIS_PORT", "6379"))
MCP_SESSION_REDIS_DB = int(os.getenv("MCP_SESSION_REDIS_DB", "3"))
MCP_SESSION_REDIS_USERNAME = os.getenv("MCP_SESSION_REDIS_USERNAME")
MCP_SESSION_REDIS_PASSWORD = os.getenv("MCP_SESSION_REDIS_PASSWORD")
MCP_SESSION_REDIS_TLS = os.getenv("MCP_SESSION_REDIS_TLS", "false").lower() == "true"

# Workflow feature configuration
# AOS_APP_ID and EVENTHUB_URL / MQTT coords are baked into template_config.json
# at export time (from the agentbuilder-be environment). Runtime env vars are
# accepted as overrides for local development / re-deployment.
EVENTHUB_URL = os.getenv("EVENTHUB_URL") or APP_CONFIG["metadata"].get(
    "eventhub_url", ""
)
# Workflow routing uses exported template_id as the app identifier.
AOS_APP_ID = int(APP_CONFIG["metadata"]["original_template_id"])
# Everything this app keeps in Redis sits under one per-app prefix (the
# template id and the deployed name): the platform and other apps share the
# Redis host and number their conversations from 1 too.
REDIS_KEY_PREFIX = app_redis_keys.configure(AOS_APP_ID, artifacts_rt.app_slug(APP_CONFIG))
MQTT_HOST = (
    os.getenv("EMQX_HOST")
    or os.getenv("MQTT_BROKER")
    or APP_CONFIG["metadata"].get("emqx_host", "localhost")
)
MQTT_PORT = int(
    os.getenv("EMQX_PORT")
    or os.getenv("MQTT_PORT")
    or APP_CONFIG["metadata"].get("emqx_port", 1883)
)
WORKFLOW_REDIS_HOST = os.getenv("WORKFLOW_REDIS_HOST", REDIS_HOST)
WORKFLOW_REDIS_PORT = int(os.getenv("WORKFLOW_REDIS_PORT", REDIS_PORT))
WORKFLOW_REDIS_DB = int(os.getenv("WORKFLOW_REDIS_DB", "6"))
WORKFLOW_REDIS_PASSWORD = os.getenv("WORKFLOW_REDIS_PASSWORD", None)
WORKFLOW_REDIS_TTL = int(os.getenv("WORKFLOW_REDIS_TTL_SECONDS", "86400"))
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "true").lower() == "true"
# Leave this as "/" for gateway-fronted (path-routed) apps: the gateway route
# rewrites the cookie path with `proxy_cookie_path / /<app>/`, so emitting the
# base href here would make nginx re-prefix it to /<app>/<app>/ — a path no
# request matches, which silently drops the session cookie. Override only for a
# deployment that has no such rewrite in front of it.
COOKIE_PATH = os.getenv("COOKIE_PATH", "/") or "/"
# ...and a DISTINCT NAME keeps the platform's cookie from shadowing this one,
# which the path alone does not prevent. On a path-routed app the browser holds
# both `login-token=<platform>; Path=/` and the app's own cookie, and sends BOTH
# on every /<app>/api/... request. Browsers order the more specific path first
# (RFC 6265), and the ASGI layer parses duplicates into a dict where the LAST
# value wins — so the platform's token replaced the app's and every
# cookie-authenticated call 401'd. Verified in-cluster: app cookie alone -> 200,
# app cookie followed by a platform cookie -> 401.
APP_COOKIE_NAME = os.getenv("APP_COOKIE_NAME", "agentos-app-token")
# Cookie name issued by app builds before the rename; still accepted on read so
# a session established just before a redeploy is not forcibly logged out.
LEGACY_COOKIE_NAME = "login-token"

# Conversation state. In-process until lifespan opens the Redis checkpointer
# (_open_checkpointer); stays in-process, with an ERROR, if it cannot.
memory_saver = MemorySaver()
_sse_tasks: set[asyncio.Task] = set()

# Checkpoint lifetime, as on the platform (agentbuilder-be
# src/utility/langgraph_setup.py): 7 days, refreshed on read; 0 disables expiry.
_CHECKPOINT_TTL_ENV = "AB_CHECKPOINT_TTL_MINUTES"
_DEFAULT_CHECKPOINT_TTL_MINUTES = 7 * 24 * 60.0


def _checkpoint_ttl_config() -> dict | None:
    """TTL config for ``AsyncRedisSaver``; None = no expiry. An unparseable
    value warns and uses the default: a typo must never stop the app."""
    minutes = _DEFAULT_CHECKPOINT_TTL_MINUTES
    raw = os.getenv(_CHECKPOINT_TTL_ENV)
    if raw is not None and raw.strip():
        try:
            minutes = float(raw)
            if minutes != minutes or minutes in (float("inf"), float("-inf")):
                raise ValueError(raw)
        except ValueError:
            logger.warning(
                "Invalid %s=%r; using %s minutes",
                _CHECKPOINT_TTL_ENV,
                raw,
                _DEFAULT_CHECKPOINT_TTL_MINUTES,
            )
            minutes = _DEFAULT_CHECKPOINT_TTL_MINUTES
    if minutes <= 0:
        return None
    return {"default_ttl": minutes, "refresh_on_read": True}


def _checkpoint_redis_url() -> str:
    from src.db.redis_connection import redis_url

    return redis_url(REDIS_HOST, REDIS_PORT, os.getenv("APP_CHECKPOINT_REDIS_DB", "0"))


async def _open_checkpointer() -> None:
    """Keep conversation state in Redis (plan 4.3; audit X5): the platform's
    AsyncRedisSaver, its keys under this app's prefix. Without it every thread
    lives in this process, is lost on a restart and is never freed.

    Falls back to the in-process saver, with an ERROR, when the package is
    missing (an image built from an older standalone-backend-base) or Redis
    cannot host it. ``APP_CHECKPOINT_STORE=memory`` keeps the in-process saver.
    """
    global memory_saver
    if (os.getenv("APP_CHECKPOINT_STORE") or "redis").strip().lower() == "memory":
        logger.info("[CHECKPOINT] in-process saver (APP_CHECKPOINT_STORE=memory)")
        return
    try:
        from langgraph.checkpoint.redis import AsyncRedisSaver
    except ImportError:
        logger.error(
            "[CHECKPOINT] langgraph-checkpoint-redis is not installed (rebuild "
            "standalone-backend-base); conversations live in this process and "
            "are lost on restart"
        )
        return
    try:
        saver = AsyncRedisSaver(
            redis_url=_checkpoint_redis_url(),
            ttl=_checkpoint_ttl_config(),
            checkpoint_prefix=app_redis_keys.key("checkpoint"),
            checkpoint_write_prefix=app_redis_keys.key("checkpoint_write"),
        )
        await asyncio.wait_for(saver.asetup(), timeout=15)
    except Exception:
        logger.error(
            "[CHECKPOINT] Redis checkpointer unavailable; conversations live in "
            "this process and are lost on restart",
            exc_info=True,
        )
        return
    memory_saver = saver
    ttl = _checkpoint_ttl_config()
    logger.info(
        "[CHECKPOINT] Redis checkpointer, prefix %s, ttl %s",
        app_redis_keys.key("checkpoint"),
        f"{ttl['default_ttl']:g} min" if ttl else "none",
    )


#: Behaviour switches reported as set (or "default", the code default) where
#: the app has no resolver of its own for them.
_RAW_BEHAVIOUR_ENV = (
    "SUPERVISOR_AGENT_DESCRIPTIONS",
    "SUPERVISOR_AGENT_TIMEOUT_SECONDS",
    "SUPERVISOR_AGENT_THREAD_EXCHANGES",
    "SUPERVISOR_MAX_PARALLEL",
    "SUPERVISOR_RESULT_MAX_CHARS",
    "GUARDIAN_JUDGE_MODE",
    "GUARDIAN_JUDGE_MODEL",
    "GUARDRAIL_DESTRUCTIVE_DEFAULT",
    "REPEATED_TOOL_FAILURE_LIMIT",
    "TOOL_OUTPUT_CLAMP_CHARS",
    "TOOL_ARTIFACT_MAX_CHARS",
    "TOOL_RESULT_STORE_TTL_SECONDS",
    "TOOL_RESULT_STORE_REDIS_DB",
    "APP_TOOL_RETRIEVAL_TOP_K",
    "APP_TOOL_RETRIEVAL_MIN_TOOLS",
    "APP_TOOL_RESULT_CLAMP_CHARS",
    "APP_TOOL_RESULT_PREVIEW_CHARS",
    "BASIC_TIER_REASONING_EFFORT",
    "ROCKGPT_RESPONSES_API_VERSION",
    "SCHEDULE_ALLOW_OVERLAP",
)


def behaviour_flags() -> dict[str, Any]:
    """Every behaviour switch the app reads, with the value it resolves to
    (plan 0.5). Names and values only: no credential, host or secret is in
    it. A value that cannot be resolved reads ``"<error>"``; never raises."""

    def safe(fn):
        try:
            return fn()
        except Exception:
            return "<error>"

    from dataclasses import asdict

    from src.engine.guardian import confirm_mode, guardian_mode, policy_enforce_mode
    from src.engine.run_to_completion import enforcement_mode, keep_answer_enabled
    from src.llm_models.model_tiers import show_thinking, tiers_enabled

    flags: dict[str, Any] = {
        "supervisor_features": safe(
            lambda: asdict(_app_supervisor_features(TEMPLATE_CONFIG))
        ),
        "SUPERVISOR_RUN_LIMIT": safe(supervisor_run_limit),
        # ITMLEDSI-8949 switches (read through the module: an older copy
        # lacks them and reports "<error>").
        "SUPERVISOR_SPLIT_MIXED_TRANSFER": safe(
            lambda: supervisor_planning_module.split_mixed_transfer_enabled()
        ),
        "SUPERVISOR_FANOUT_KEEPS_STEP": safe(
            lambda: supervisor_planning_module.fanout_keeps_step_enabled()
        ),
        "SUPERVISOR_MAX_HANDOFFS_PER_AGENT": safe(
            lambda: supervisor_planning_module.max_handoffs_per_agent()
        ),
        "SUPERVISOR_RESULT_READ_CHARS": safe(
            lambda: supervisor_planning_module.supervisor_result_read_chars()
        ),
        "SUPERVISOR_REASONING_EFFORT": safe(supervisor_reasoning_effort),
        # CONTEXT-MANAGEMENT-GAPS-PLAN SA-2 (the supervisor's context guard).
        "SUPERVISOR_CLEAR_OLD_RESULTS": safe(
            lambda: importlib.import_module(
                "src.engine.supervisor_context_guard"
            ).supervisor_clear_old_results_enabled()
        ),
        "SUPERVISOR_CLEAR_KEEP": safe(
            lambda: importlib.import_module(
                "src.engine.supervisor_context_guard"
            ).supervisor_clear_keep()
        ),
        # None from the resolver: the strongest member agent's model.
        "SUPERVISOR_DEFAULT_MODEL": safe(lambda: _supervisor_default_model() or "member"),
        "RUN_TO_COMPLETION": safe(enforcement_mode),
        "RUN_TO_COMPLETION_KEEP_ANSWER": safe(keep_answer_enabled),
        "GUARDRAIL_LAYOUT_V2": safe(guardrail_layout.layout_v2_enabled),
        "GUARDIAN_MODE": safe(guardian_mode),
        "GUARDRAIL_POLICY_ENFORCE": safe(policy_enforce_mode),
        "GUARDIAN_CONFIRM_MODE": safe(confirm_mode),
        "memory_mode": safe(
            lambda: memory_policy.resolve_memory_mode(template_config=TEMPLATE_CONFIG)
        ),
        "MEMORY_RETENTION_DAYS": safe(memory_policy.retention_days),
        "MEMORY_STRIP_STORED_TURNS": safe(memory_policy.strip_stored_turns_enabled),
        "MEMORY_REMEMBER_TOOL": safe(lambda: memory_remember.enabled()),
        "MEMORY_RECALL_MIN_SIMILARITY": safe(memory_recall.min_similarity),
        "APP_MEMORY_SCOPE": safe(memory_policy.memory_scope),
        "APP_THREAD_TRIM": safe(_thread_trim_enabled),
        "APP_MEMBER_MIDDLEWARE": safe(lambda: memory_policy.env_bool("APP_MEMBER_MIDDLEWARE", True)),
        "APP_TOOL_RESULT_STORE": safe(lambda: memory_policy.env_bool("APP_TOOL_RESULT_STORE", True)),
        "APP_TOOL_RESULT_REDIS": safe(lambda: memory_policy.env_bool("APP_TOOL_RESULT_REDIS", True)),
        "APP_MODEL_FALLBACK": safe(lambda: memory_policy.env_bool("APP_MODEL_FALLBACK", True)),
        "APP_CONTEXT_GUARD": safe(lambda: memory_policy.env_bool("APP_CONTEXT_GUARD", True)),
        "APP_PROMPT_CACHE_KEY": safe(lambda: memory_policy.env_bool("APP_PROMPT_CACHE_KEY", True)),
        "APP_STABLE_RUN_ID": safe(lambda: memory_policy.env_bool("APP_STABLE_RUN_ID", True)),
        "APP_TOOL_RETRIEVAL": safe(lambda: memory_policy.env_bool("APP_TOOL_RETRIEVAL", True)),
        "APP_HIDE_INJECTED_PARAMS": safe(
            lambda: memory_policy.env_bool("APP_HIDE_INJECTED_PARAMS", True)
        ),
        "APP_LIBRARY_SUMMARIZER": safe(
            lambda: memory_policy.env_bool("APP_LIBRARY_SUMMARIZER", False)
        ),
        "APP_MCP_TOOL_LIST_TIMEOUT_S": safe(_tool_list_timeout_s),
        "APP_MCP_TOOL_LIST_CACHE_S": safe(_tool_list_ttl_s),
        "APP_MCP_TOOL_LIST_FAILURE_CACHE_S": safe(_tool_list_failure_ttl_s),
        "checkpointer": type(memory_saver).__name__,
        "AB_CHECKPOINT_TTL_MINUTES": safe(
            lambda: (_checkpoint_ttl_config() or {}).get("default_ttl", 0)
        ),
        "redis_key_prefix": REDIS_KEY_PREFIX,
        "artifacts": ARTIFACTS_ON,
        "SHOW_THINKING": safe(show_thinking),
        "ENABLE_DEEP_THINKING": safe(tiers_enabled),
        "runtime_profile": safe(agent_runtime.runtime_profile),
    }
    for name in _RAW_BEHAVIOUR_ENV:
        flags[name] = os.getenv(name) or "default"
    return flags


def _log_behaviour_flags() -> None:
    """One INFO line at startup with every switch's resolved value."""
    try:
        logger.info(
            "[STARTUP] behaviour flags %s",
            json.dumps(behaviour_flags(), sort_keys=True, default=str),
        )
    except Exception:
        logger.exception("[STARTUP] behaviour flags could not be logged")

# ---------------------------------------------------------------------------
# Workflow service singletons (initialised in lifespan)
# ---------------------------------------------------------------------------
_workflow_redis: WorkflowRedisService | None = None
_workflow_hil: WorkflowHILService | None = None
_workflow_completion: WorkflowCompletionService | None = None
_app_schedule: AppScheduleRunner | None = None
# Owner recorded on this app's scheduled tickets; app-specific because the
# ticket store is shared by every deployed app.
SCHEDULE_OWNER = schedule_owner(AOS_APP_ID)


_SCHEDULE_SESSION_PATH = "/api/v1/agent/builder/auth/launch/schedule-session"
_TOKEN_EXCHANGE_PATH = "/api/v1/agent/builder/auth/launch/token-exchange"
#: Sign-in redirect: where GET /sessions/authorize sends the browser, and where
#: POST /sessions/token redeems the code it brings back.
_SIGN_IN_AUTHORIZE_PATH = "/api/v1/agent/builder/auth/launch/authorize"
_CODE_EXCHANGE_PATH = "/api/v1/agent/builder/auth/launch/code-exchange"
#: Where the schedule as edited or paused from Run History is kept; every
#: replica reads it before a run, so a change on one applies to all.
SCHEDULE_STATE_KEY = f"workflow:app:{AOS_APP_ID}:schedule_state"
#: Overlap policy: a slot is recorded as SKIPPED while the previous scheduled
#: run is still going. SCHEDULE_ALLOW_OVERLAP=true lets runs overlap instead.
SCHEDULE_ALLOW_OVERLAP = (os.getenv("SCHEDULE_ALLOW_OVERLAP") or "").strip().lower() in {
    "1",
    "true",
    "yes",
}
_ACTIVE_RUN_STATUSES = {"IN_PROGRESS", "AWAITING_HIL"}
#: A run the engines never picked up stops blocking the schedule after this.
PENDING_STALE_SECONDS = 1800
#: A run whose engine died without saying so stops blocking the schedule after
#: this. Only a workflow-level event ends a run, so an engine killed mid-run
#: leaves it IN_PROGRESS with nothing left to send the event that would close
#: it; without a cut-off that one run would skip every slot from then on.
RUNNING_STALE_SECONDS = 7200
# User id scheduled runs are recorded under (their conversation and memory
# belong to the schedule, not a person); 0 is never a real user.
SCHEDULE_USER_ID = 0


#: The app's Redis-backed tool-result store, built on first use (SA-3).
_TOOL_RESULT_STORES: dict[str, Any] = {}


def _app_has_redis() -> bool:
    """Whether this app keeps its conversations in Redis: the checkpointer
    opened on Redis at startup (_open_checkpointer). It has not when Redis
    was unreachable then, the package is missing, or
    ``APP_CHECKPOINT_STORE=memory``."""
    return not isinstance(memory_saver, MemorySaver)


def _tool_result_redis():
    """Bytes client for the tool-result store: the app's Redis host, DB
    ``TOOL_RESULT_STORE_REDIS_DB`` (7, as on the platform), short timeouts.
    May raise; the store then keeps results in this process."""
    from src.db.redis_connection import redis_password, redis_username

    return redis.Redis(
        host=REDIS_HOST,
        port=int(REDIS_PORT),
        db=int(os.getenv("TOOL_RESULT_STORE_REDIS_DB", "7")),
        username=redis_username,
        password=redis_password,
        decode_responses=False,  # values are compressed bytes
        socket_timeout=2,
        socket_connect_timeout=2,
    )


def _app_tool_result_store():
    """Where large tool results are kept (CONTEXT-MANAGEMENT-GAPS-PLAN SA-3).

    With Redis (``_app_has_redis``) and ``APP_TOOL_RESULT_REDIS`` on (the
    default): the app's Redis, every key under this app's prefix
    (``<prefix>toolres:<thread>:<handle>``, 24 h), so a result survives a
    restart, is shared by the replicas, and no other app on the same Redis
    can read it. An in-process copy serves reads within the process and is
    the fallback while Redis fails (writes and reads degrade, never raise).
    Otherwise: in this process only, as before.
    """
    from src.engine.tool_result_store import ToolResultStore, shared_store

    if not (memory_policy.env_bool("APP_TOOL_RESULT_REDIS", True) and _app_has_redis()):
        return shared_store()
    store = _TOOL_RESULT_STORES.get("redis")
    if store is None:
        store = ToolResultStore(
            redis_factory=_tool_result_redis, key_prefix=app_redis_keys.key("toolres:")
        )
        _TOOL_RESULT_STORES["redis"] = store
    return store


def _tool_output_clamp(agent_config: dict | None = None):
    """The member agents' tool-output clamp. A result above
    ``APP_TOOL_RESULT_CLAMP_CHARS`` (40,000) is kept in the app's tool-result
    store: the agent is shown ``APP_TOOL_RESULT_PREVIEW_CHARS`` (12,000) of it
    and reads the rest with ``read_tool_output``. The store is the app's
    Redis when it has one (``_app_tool_result_store``), else this process.

    ``APP_TOOL_RESULT_STORE=false`` cuts the result at
    ``TOOL_OUTPUT_CLAMP_CHARS`` instead and drops the rest.

    C-167 (harness flag ``honest_result_pointers`` on ``agent_config``): the
    clamp records what the agent was shown of each result and a cut says
    "shown N of M characters". C-13 (``workspace_offload``): a result over
    2,000 lines or 50 KB is saved too, read by numbered lines and searched.
    """
    from src.engine import harness_flags
    from src.engine.tool_output_clamp import ToolOutputClampMiddleware

    honest = harness_flags.harness_flag("honest_result_pointers", agent_config)
    workspace = harness_flags.harness_flag("workspace_offload", agent_config)
    if not memory_policy.env_bool("APP_TOOL_RESULT_STORE", True):
        return ToolOutputClampMiddleware(honest=honest, workspace=workspace)
    from src.engine.tool_result_store import ToolResultContext

    def chars(name: str, default: int) -> int:
        try:
            return max(1_000, int(os.getenv(name, "")))
        except ValueError:
            return default

    return ToolOutputClampMiddleware(
        max_chars=chars("APP_TOOL_RESULT_CLAMP_CHARS", agent_runtime.TOOL_RESULT_CLAMP_CHARS),
        preview_chars=chars(
            "APP_TOOL_RESULT_PREVIEW_CHARS", agent_runtime.TOOL_RESULT_PREVIEW_CHARS
        ),
        result_context=ToolResultContext(_app_tool_result_store()),
        honest=honest,
        workspace=workspace,
    )


def _with_member_guards(middleware: list, agent_config: dict, agent_llm, tools: list) -> list:
    """An agent's middleware with the platform's member guards (plan 2.19,
    agentbuilder-be AgentBuilder._build_middleware): the consecutive-failure
    circuit breaker outermost of these (outside ToolConfigurationMiddleware,
    so fingerprints never see an injected value), then the list as given with
    summarisation at ~80% of the model's context window (only with
    ``APP_LIBRARY_SUMMARIZER=true``; the context guard replaces it), tool
    retry (not run_command) and the tool-output clamp ahead of the
    model-call limit.

    ``APP_MEMBER_MIDDLEWARE=false`` returns ``middleware`` unchanged.
    """
    if not memory_policy.env_bool("APP_MEMBER_MIDDLEWARE", True):
        return middleware
    from langchain.agents.middleware import (
        ModelCallLimitMiddleware,
        SummarizationMiddleware,
        ToolRetryMiddleware,
    )

    from src.engine import harness_flags as _harness_flags  # C-19
    from src.engine.tool_call_circuit_breaker import ToolCallCircuitBreakerMiddleware
    from src.llm_models.model_tiers import (
        agent_model_name,
        context_window_for_model,
        max_output_tokens_for_model,
    )

    guards: list = []
    # CONTEXT-MANAGEMENT-GAPS-PLAN SA-1: the context guard (_context_guard)
    # replaces the library summariser, which drops the user's question when
    # it fires inside a tool loop. APP_LIBRARY_SUMMARIZER=true restores it.
    if agent_llm is not None and memory_policy.env_bool("APP_LIBRARY_SUMMARIZER", False):
        model_name = agent_model_name(agent_config)
        # 0.8 of the room left once the reply's maximum is reserved (plan 2.11).
        trigger = agent_runtime.summarize_trigger_tokens(
            context_window_for_model(model_name), max_output_tokens_for_model(model_name)
        )
        guards.append(SummarizationMiddleware(model=agent_llm, trigger=("tokens", trigger)))
    # Outside the retry, inside the breaker: what the retry may not retry
    # reaches the model as an error message, and the breaker counts it.
    guards.append(agent_runtime.tool_error_message_middleware())
    # A transport timeout on a long run_command must not re-run it.
    retry_tools = [
        t.name
        for t in tools
        if ((getattr(t, "metadata", None) or {}).get("mcp_tool_name") or t.name)
        != "run_command"
    ]
    # Transport errors only (plan 1.12): a tool that ran and failed may have
    # acted, so it is never run again.
    retry = {
        "max_retries": agent_runtime.TOOL_RETRY_MAX_RETRIES,
        "retry_on": agent_runtime.is_transport_error,
        "on_failure": "continue",
    }
    if len(retry_tools) == len(tools):
        guards.append(ToolRetryMiddleware(**retry))
    elif retry_tools:
        guards.append(ToolRetryMiddleware(**retry, tools=retry_tools))
    clamp = _tool_output_clamp(agent_config)
    guards.append(clamp)
    from src.engine import harness_flags

    if harness_flags.harness_flag("workspace_offload", agent_config):
        # C-13: the same cap for a tool error written outside the clamp (the
        # error-message middleware), just outside it.
        from src.engine.tool_output_clamp import ToolErrorCapMiddleware

        guards.insert(
            0,
            ToolErrorCapMiddleware(
                max_chars=clamp._max_chars,
                preview_chars=clamp._preview_chars,
                result_context=clamp._context,
                honest=clamp._honest,
                workspace=True,
            ),
        )

    if harness_flags.harness_flag("batched_context_clearing", agent_config):
        # C-135: old tool results cleared from the request in one large
        # batch, only when it pays for the cache rewrite; never in a short
        # run, never without a handle (agentbuilder-be _build_middleware). The
        # app had no clearing before.
        from src.engine.context_clearing import BatchedClearingMiddleware

        guards.append(
            BatchedClearingMiddleware(
                result_context=clamp._context,
                agent_name=str(agent_config.get("agent_name") or "")
                .lower()
                .replace(" ", "_")
                .replace("-", "_")
                or None,
            )
        )
    if harness_flags.harness_flag("honest_result_pointers", agent_config):
        # C-167: the results of one model step share one character budget;
        # what does not fit arrives as head, tail and the stored handle
        # (agentbuilder-be AgentBuilder._build_middleware).
        from src.engine.result_pointers import StepResultBudgetMiddleware

        guards.append(
            StepResultBudgetMiddleware(
                result_context=getattr(clamp, "_context", None),
                min_budget_chars=getattr(clamp, "_max_chars", 0),
            )
        )
    out: list = [
        ToolCallCircuitBreakerMiddleware(
            max_consecutive_failures=agent_runtime.CIRCUIT_BREAKER_IDENTICAL_FAILURES,
            # C-19 (harness flag repeat_stopper_retry): "try a different
            # approach"; a second firing turns the tools off for one answer.
            retry_wording=_harness_flags.harness_flag("repeat_stopper_retry", agent_config),
        )
    ]
    placed = False
    for item in middleware:
        if not placed and isinstance(item, ModelCallLimitMiddleware):
            out.extend(guards)
            placed = True
        out.append(item)
    if not placed:
        out.extend(guards)
    return out


def _context_guard(agent_config: dict, model_name: str | None, middleware: list):
    """The context guard for one agent (CONTEXT-MANAGEMENT-GAPS-PLAN SA-1;
    agentbuilder-be AgentBuilder._build_middleware), or None.

    Sized from ``model_name``, the model the agent actually runs on. It
    stores cleared results in the clamp's store (none when
    ``APP_TOOL_RESULT_STORE=false``: a cleared result then keeps a preview),
    and reads only replies named like this agent's graph. Attached just
    before the gateway fallback, so a fallback model's size rejection is
    recovered too. ``APP_CONTEXT_GUARD=false`` leaves it out; a guard that
    cannot be built is left out with a warning, never an error.
    """
    if not memory_policy.env_bool("APP_CONTEXT_GUARD", True):
        return None
    try:
        from src.engine import harness_flags
        from src.engine.context_guard import ContextGuardMiddleware
        from src.engine.tool_output_clamp import ToolOutputClampMiddleware

        result_context = next(
            (
                getattr(item, "_context", None)
                for item in middleware
                if isinstance(item, ToolOutputClampMiddleware)
            ),
            None,
        )
        return ContextGuardMiddleware(
            model_name=model_name,
            result_context=result_context,
            # create_agent names this agent's replies with it (load_agent).
            agent_name=agent_config["agent_name"].lower().replace(" ", "_").replace("-", "_"),
            # C-14 (harness flag checkpoint_compaction): compact at 85 %, keep
            # ~15k recent tokens, write an updated checkpoint.
            checkpoint=harness_flags.harness_flag("checkpoint_compaction", agent_config),
        )
    except Exception as exc:  # noqa: BLE001 - an agent without the guard runs as before
        logger.warning("[CONTEXT_GUARD] not attached (%s)", type(exc).__name__)
        return None


def _run_id(session_id: str, agent_config: dict) -> str:
    """The run id written into an agent's system prompt (SA-4). Stable for a
    conversation and agent, so the prompt, and the provider's prompt cache,
    stay the same from turn to turn; seeded with the app's prefixed thread id,
    so two apps' conversation 7 differ. ``APP_STABLE_RUN_ID=false``: a new id
    per build, as before."""
    if not memory_policy.env_bool("APP_STABLE_RUN_ID", True):
        return str(uuid4())
    agent = agent_config.get("agent_id") or agent_config.get("agent_name") or ""
    return str(uuid5(NAMESPACE_URL, f"{app_redis_keys.thread_id(session_id)}:{agent}"))


def _claude_prompt_cache_on() -> bool:
    """C-136: whether the Claude client writes cache breakpoints
    (FOUNDRY_ANTHROPIC_CACHE, on unless switched off). Off, a parallel
    hand-off has no cache write to wait for, so no first-token wait.
    Unreadable: on, the platform's rule."""
    try:
        from src.llm_models.foundry_anthropic import _CACHE_ENV_FLAG, _env_enabled

        return _env_enabled(_CACHE_ENV_FLAG)
    except Exception:  # noqa: BLE001 - the platform's rule
        return True


def _tool_retrieval(
    tools: list, lenient: list, prompt: str | None, also_allowed=None, frozen: bool = False
):
    """Tool retrieval for one agent (SA-4; src/engine/tool_retrieval.py), or
    None. Attached from ``APP_TOOL_RETRIEVAL_MIN_TOOLS`` (12) MCP tools on.
    Candidates are the agent's MCP tools only: a tool the app adds itself
    (no ``mcp_server``: skills, artifacts, memory), a knowledge-graph or skill
    tool attached leniently, and a tool the author's prompt names are never
    left out. ``APP_TOOL_RETRIEVAL=false`` leaves it out; a fault, too."""
    if not memory_policy.env_bool("APP_TOOL_RETRIEVAL", True):
        return None
    try:
        from src.engine import tool_retrieval

        mcp_tools = [t for t in tools if (getattr(t, "metadata", None) or {}).get("mcp_server")]
        if len(mcp_tools) < tool_retrieval.setting_int(
            tool_retrieval.MIN_TOOLS_ENV, tool_retrieval.DEFAULT_MIN_TOOLS
        ):
            return None
        kept = set(lenient or ())
        candidates = [
            t.name
            for t in mcp_tools
            if t.name not in tool_retrieval.ALWAYS_INCLUDE
            and t.name not in kept
            and ((t.metadata or {}).get("mcp_tool_name") or t.name) not in kept
        ]
        return tool_retrieval.ToolRetrievalMiddleware(
            tools=tools,
            candidates=candidates,
            always_include=tool_retrieval.named_in_prompt(tools, prompt),
            top_k=tool_retrieval.setting_int(
                tool_retrieval.TOP_K_ENV, tool_retrieval.DEFAULT_TOP_K
            ),
            also_allowed=also_allowed,  # C-160
            **({"frozen": True} if frozen else {}),  # C-22
        )
    except Exception as exc:  # noqa: BLE001 - every tool, as without retrieval
        logger.warning("[TOKEN_OPT] tool retrieval not attached (%s)", type(exc).__name__)
        return None


def _servers_needing_sign_in() -> list[str]:
    """Active MCP servers that authenticate as a signed-in user, by name."""
    return [
        str(entry.get("server_name") or entry.get("url") or "?")
        for entry in MCP_CONFIG
        if entry.get("active", True)
        and mcp_auth.normalize_auth_mode(entry.get("auth_mode"))
        != mcp_auth.AUTH_MODE_STATIC
    ]


async def _schedule_sign_in() -> dict[str, Any]:
    """The run credential for one scheduled run, from the platform.

    Nobody is signed in when a scheduled run starts. The app presents the API
    token it was deployed with - the same token an external system uses
    against this app, held in APP_ACCESS_TOKEN only when deployed with a
    schedule - and names its workflow. The platform checks the token against
    the workflow's current deployment and answers with the short-lived MCP
    credential a launch gives, which the run uses the way a chat turn uses
    the signed-in user's.
    """
    token = os.getenv(APP_ACCESS_TOKEN_ENV, "").strip()
    base = _pinned_platform_base()
    if not token or not base:
        raise RuntimeError(
            "this app has no schedule sign-in (APP_ACCESS_TOKEN / "
            "AGENTOS_PLATFORM_BASE_URL not set); redeploy it with its schedule"
        )
    # Must be this deployment's own token: a redeploy rotates both the token
    # and the hash, so a mismatch means the app is running stale settings.
    if not verify_app_access_token(token):
        raise RuntimeError(
            "this app's APP_ACCESS_TOKEN is not the one of its deployment "
            "(APP_ACCESS_TOKEN_HASH differs); redeploy it with its schedule"
        )
    async with httpx.AsyncClient(
        timeout=15.0, verify=_platform_verify_ssl(), follow_redirects=False
    ) as client:
        response = await client.post(
            f"{base}{_SCHEDULE_SESSION_PATH}",
            headers={"X-App-Token": token},
            json={"template_id": APP_CONFIG["metadata"]["original_template_id"]},
        )
    if response.status_code != 200:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = None
        raise RuntimeError(
            f"schedule sign-in refused ({response.status_code}): {detail or response.text[:200]}"
        )
    data = (response.json() or {}).get("data") or {}
    token = data.get("mcp_login_token")
    if not token:
        raise RuntimeError("schedule sign-in returned no credential")
    _replicate_mcp_session(token, data.get("mcp_session_record"))
    return data


def _open_run_event(run_id: str, title: str) -> int:
    """The conversation a scheduled run is recorded in (ticket_id = run id)."""
    template_id = APP_CONFIG["metadata"]["original_template_id"]
    with SessionLocal() as db:
        event = Events(
            template_id=template_id,
            app_id=template_id,
            project_id=APP_CONFIG["metadata"]["original_project_id"],
            user_id=SCHEDULE_USER_ID,
            ticket_id=run_id,
            title=title[:200],
            description="Scheduled run",
            status="open",
            priority="medium",
            source="schedule",
        )
        db.add(event)
        db.commit()
        db.refresh(event)
        return event.event_id


def _progress_line(frame: dict[str, Any]) -> dict[str, Any] | None:
    """One Run History progress line for a plan checklist or tool call frame."""
    data = frame.get("data") or {}
    if frame.get("event") == "todo":
        todos = data.get("todos") or []
        done = sum(1 for t in todos if t.get("status") == "completed")
        message = f"Plan: {done}/{len(todos)} done - " + "; ".join(
            str(t.get("content")) for t in todos
        )
    elif frame.get("event") == "tool_start":
        message = f"Called {data.get('tool')}"
    else:
        return None
    return {"timestamp": "", "type": frame["event"], "message": message}


async def _run_outcome(event_id: int) -> tuple[str, Any, list[dict[str, Any]]]:
    """How a finished run ended (its last ``done`` or ``error`` frame) and
    what it did on the way, from the run's frame buffer."""
    import redis.asyncio as aioredis

    client = aioredis.from_url(get_redis_url())
    try:
        raw_frames = await client.lrange(app_redis_keys.events_buffer(event_id), 0, -1)
    finally:
        await client.aclose()
    frames = []
    for raw in raw_frames or []:
        try:
            frames.append(json.loads(raw))
        except (TypeError, ValueError):
            continue
    progress = [line for line in map(_progress_line, frames) if line]
    for frame in reversed(frames):
        if frame.get("event") == "done":
            return "COMPLETED", (frame.get("data") or {}).get("response"), progress
        if frame.get("event") == "error":
            error = (frame.get("data") or {}).get("error") or "The run failed"
            return "FAILED", error, progress
    return "FAILED", "The run ended without an answer", progress


def _is_runtime_app() -> bool:
    return (TEMPLATE_CONFIG.get("app_type") or "chat") == "runtime"


_engines_seeded = False


def _ensure_engines_seeded() -> bool:
    """Seed the engines' database with this workflow once; retried until it holds."""
    global _engines_seeded
    if _engines_seeded:
        return True
    if not engine_seed_configured():
        logger.error(
            "ENGINE_DATABASE_URL is not set; the runtime engines cannot know this "
            "workflow. Redeploy the app."
        )
        return False
    _engines_seeded = seed_engine_tables(APP_CONFIG)
    return _engines_seeded


def _parse_iso(value: Any):
    from datetime import datetime, timezone

    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


async def _unfinished_scheduled_run() -> dict[str, Any] | None:
    """The scheduled run still going, if any - the reason the next slot is skipped.

    A run that is no longer going anywhere does not block the schedule forever:
    one the engines never picked up stops counting after PENDING_STALE_SECONDS,
    and one whose engine died without reporting it stops counting after
    RUNNING_STALE_SECONDS.
    """
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc)
    for record in await _workflow_redis.list_recent():
        if record.get("trigger") != "schedule":
            continue
        status = record.get("status")
        limit = None
        if status in _ACTIVE_RUN_STATUSES:
            limit = RUNNING_STALE_SECONDS
        elif status == "PENDING":
            limit = PENDING_STALE_SECONDS
        if limit is None:
            continue
        started = _parse_iso(record.get("submitted_at"))
        if started is None or (now - started).total_seconds() < limit:
            # No timestamp to judge by means the run is treated as live, which
            # errs towards not running two copies of the same workflow.
            return record
    return None


def _env_schedule() -> dict[str, Any] | None:
    """The schedule this deploy shipped (APP_SCHEDULE), or None."""
    return load_schedule(os.getenv(APP_SCHEDULE_ENV))


async def _lynx_row_guard(interval: float) -> None:
    """Re-check the engines' MCP addresses every ``interval`` s while a run is in flight.

    The engines dial the address in their ``mcp_tools`` rows and load a node's
    tools when that node starts. A run is handed over once, so without this a
    gateway that goes down mid-run would stay in every row until the next
    run. While a scheduled run is going, this moves the rows back to the
    servers' own addresses (or to the gateway again once it is back), so the
    nodes still to start are not sent to a dead route. A call already in
    progress when the gateway fails is not helped.
    """
    while True:
        await asyncio.sleep(interval)
        try:
            if await _unfinished_scheduled_run() is not None:
                await asyncio.to_thread(refresh_mcp_urls, APP_CONFIG)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - a guard that stops guards nothing
            logger.warning(
                "[LYNX] in-flight recheck of the engines' MCP addresses failed",
                exc_info=True,
            )


async def _load_schedule_state() -> dict[str, Any] | None:
    """The schedule as last edited or paused from Run History, for THIS deploy.

    A redeploy ships a new APP_SCHEDULE; a state saved against an older one is
    dropped, so the platform's newer schedule wins over stale edits.
    """
    state = await _workflow_redis.get_json(SCHEDULE_STATE_KEY)
    if not isinstance(state, dict):
        return None
    if state.get("deployed_schedule") != _env_schedule():
        logger.info("Schedule changes from an earlier deploy discarded; the deployed schedule applies")
        return None
    return state


async def _save_schedule_state(schedule: dict[str, Any], paused: bool) -> dict[str, Any]:
    from datetime import datetime, timezone

    state = {
        "schedule": schedule,
        "paused": bool(paused),
        "deployed_schedule": _env_schedule(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    await _workflow_redis.set_json(SCHEDULE_STATE_KEY, state)
    return state


async def _run_scheduled_workflow(
    title: str, task: str | None, scheduled_for: str
) -> str:
    """Run one scheduled slot and record it for Run History.

    A runtime app hands the run to the planner and execution engine deployed
    next to it, which execute the solution graph node by node. A chat app runs
    the turn inside this process, as it always has.
    """
    if _is_runtime_app():
        return await _run_scheduled_workflow_via_engines(title, task, scheduled_for)
    return await _run_scheduled_workflow_in_app(title, task, scheduled_for)


async def _run_scheduled_workflow_via_engines(
    title: str, task: str | None, scheduled_for: str
) -> str:
    """Hand one scheduled slot to the runtime engines deployed next to this app.

    The same message the platform sends for a run: one Kafka message to the
    planner, which reuses this workflow's plan and forwards it to the
    execution engine. The ticket id is the run's id in Run History; status and
    per-step progress arrive over MQTT (WorkflowCompletionService) as the
    engine executes the solution graph. A run that cannot be handed over is
    recorded as FAILED with the reason - never quietly run another way.
    """
    template_id = int(APP_CONFIG["metadata"]["original_template_id"])
    plan_json = (APP_CONFIG.get("dag_plan") or {}).get("plan_json") or {}
    previous = None if SCHEDULE_ALLOW_OVERLAP else await _unfinished_scheduled_run()
    ticket_id, payload = build_execution_message(
        template_id=template_id,
        project_id=int(APP_CONFIG["metadata"]["original_project_id"]),
        title=title,
        description=task or title,
        plan_type=str(TEMPLATE_CONFIG.get("plan_type") or "static"),
        app_type="runtime",
        datasource=TEMPLATE_CONFIG.get("datasource") or None,
        model=str(plan_json.get("model") or "openai"),
        requested_by=SCHEDULE_USER_ID,
    )
    await _workflow_redis.create(
        ticket_id,
        owner_user_id=SCHEDULE_OWNER,
        title=title,
        description=task,
        trigger="schedule",
        scheduled_for=scheduled_for,
    )
    if previous is not None:
        # Overlap policy: one scheduled run at a time. The slot is recorded,
        # so Run History shows it was skipped and why.
        reason = (
            f"Skipped: the previous scheduled run {previous.get('ticket_id')} is still "
            f"{str(previous.get('status') or '').lower().replace('_', ' ')}"
        )
        logger.info("Scheduled run %s not started - %s", ticket_id, reason)
        await _workflow_redis.update_status(ticket_id, "SKIPPED", error=reason)
        return ticket_id
    try:
        if not kafka_configured():
            raise RuntimeError(
                "KAFKA_BOOTSTRAP_SERVERS is not set; redeploy this app so it can "
                "reach the runtime engines"
            )
        if not plan_json:
            raise RuntimeError(
                "this workflow was exported without an approved plan; plan it on "
                "the platform and redeploy"
            )
        if not await asyncio.to_thread(_ensure_engines_seeded):
            raise RuntimeError(
                "the runtime engines' database does not know this workflow yet "
                "(ENGINE_DATABASE_URL; see the app log)"
            )
        # Lynx: the engines dial the seeded address, so point it at the
        # gateway (or back at the server) as of this run. Best effort.
        await asyncio.to_thread(refresh_mcp_urls, APP_CONFIG)
        # First-party MCP servers accept only a platform session, and the
        # engine sends the run's login token to them. Nobody is signed in, so
        # the app trades its own API token for that session - the same
        # handshake the chat path uses - and the run carries it.
        needs_sign_in = _servers_needing_sign_in()
        if needs_sign_in:
            try:
                sign_in = await _schedule_sign_in()
            except Exception as exc:
                raise RuntimeError(
                    f"Not run: {', '.join(needs_sign_in)} need a sign-in and {exc}"
                ) from exc
            token = sign_in.get("mcp_login_token")
            payload["ticket_data"]["auth_token"] = token
            if sign_in.get("user_id") is not None:
                payload["ticket_data"]["requested_by"] = sign_in["user_id"]
            # The engine takes the credential from Redis, not from the message:
            # it reads auth_token:<id> before calling any MCP server. Left
            # there now, so the servers that need a signed-in user accept this
            # run's tool calls instead of answering "Access denied".
            ttl = (sign_in.get("mcp_session_record") or {}).get("ttl_seconds")
            await asyncio.to_thread(
                store_run_credential, ticket_id, template_id, token, ttl
            )
        await _workflow_hil.add_ticket(ticket_id)
        await publish_execution(payload, key=str(AOS_APP_ID))
    except Exception as exc:  # noqa: BLE001 - a run that cannot start is recorded, never raised
        logger.exception("Scheduled run %s could not be handed to the engines", ticket_id)
        await _workflow_redis.update_status(ticket_id, "FAILED", error=str(exc))
        return ticket_id
    logger.info("Scheduled run %s handed to the runtime engines", ticket_id)
    return ticket_id


#: ITMLEDSI-9263 (turn_spend_block): the markers of a turn the supervisor
#: ended at a limit, and the limit each names in Run History.
_TURN_LIMIT_MARKERS = (
    (turn_spend.METADATA_KEY_SPEND_LIMIT, "the token limit for one turn"),
    (supervisor_planning_module.METADATA_KEY_RUN_LIMIT, "the model-call limit for one turn"),
)


def _turn_limit_stop(messages: list) -> str | None:
    """The limit that ended this turn, from the supervisor's marker on the
    last message (never from the answer's text); None when no limit ended
    it. ITMLEDSI-9263 issue #4: the model-call limit's marker is read
    whatever harness flag ``turn_spend_block`` says (a 75-call stop is not a
    finished run); the token block's marker only with the flag on, the only
    time the block exists."""
    if not messages:
        return None
    spend_on = harness_flags.supervisor_flag(turn_spend.FLAG)
    marks = getattr(messages[-1], "additional_kwargs", None) or {}
    for key, limit in _TURN_LIMIT_MARKERS:
        if key == turn_spend.METADATA_KEY_SPEND_LIMIT and not spend_on:
            continue
        if marks.get(key):
            return limit
    return None


def _limit_stop_error(limit: str) -> str:
    return (
        f"The run stopped at {limit} before the work was finished. "
        "The partial answer is kept with this run."
    )


async def _run_scheduled_workflow_in_app(
    title: str, task: str | None, scheduled_for: str
) -> str:
    """Run one scheduled slot inside this app (chat apps) and record it.

    The same runner as a chat turn (the workflow's agents under its
    supervisor), with the schedule's task as the message and the deploying
    user's run credential for MCP servers that need a signed-in user.
    """
    run_id = f"run-{uuid4().hex[:16]}"
    await _workflow_redis.create(
        run_id,
        owner_user_id=SCHEDULE_OWNER,
        title=title,
        description=task,
        trigger="schedule",
        scheduled_for=scheduled_for,
    )
    await _workflow_redis.update_status(run_id, "IN_PROGRESS")
    try:
        sign_in: dict[str, Any] = {}
        needs_sign_in = _servers_needing_sign_in()
        if needs_sign_in:
            try:
                sign_in = await _schedule_sign_in()
            except Exception as exc:
                # Running without them would quietly give a different answer.
                raise RuntimeError(
                    f"Not run: {', '.join(needs_sign_in)} need a sign-in and {exc}"
                ) from exc
        event_id = await asyncio.to_thread(_open_run_event, run_id, title)
        limit_stop = await template_builder_sse(
            event_id=event_id,
            user_id=SCHEDULE_USER_ID,
            query=task or title,
            session_id=run_id,
            mcp_login_token=sign_in.get("mcp_login_token"),
        )
        status, outcome, progress = await _run_outcome(event_id)
    except Exception as exc:  # noqa: BLE001 - a failed run is recorded, never raised
        logger.exception("Scheduled run %s failed", run_id)
        await _workflow_redis.update_status(run_id, "FAILED", error=str(exc))
        return run_id
    if status == "COMPLETED" and limit_stop:
        # ITMLEDSI-9263 (turn_spend_block): a slot the supervisor stopped at
        # a turn limit did not finish its work: FAILED, its answer kept.
        await _workflow_redis.update_status(
            run_id,
            "FAILED",
            result=outcome,
            error=_limit_stop_error(limit_stop),
            progress=progress,
        )
    elif status == "COMPLETED":
        await _workflow_redis.update_status(
            run_id, status, result=outcome, progress=progress
        )
    else:
        await _workflow_redis.update_status(
            run_id, status, error=str(outcome), progress=progress
        )
    return run_id


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):  # noqa: ARG001
    global _workflow_redis, _workflow_hil, _workflow_completion, _app_schedule
    lynx_guard_task = None
    await _open_checkpointer()
    _log_behaviour_flags()
    _workflow_redis = WorkflowRedisService(
        host=WORKFLOW_REDIS_HOST,
        port=WORKFLOW_REDIS_PORT,
        db=WORKFLOW_REDIS_DB,
        ttl_seconds=WORKFLOW_REDIS_TTL,
        password=WORKFLOW_REDIS_PASSWORD,
        app_id=AOS_APP_ID,
    )
    _workflow_hil = WorkflowHILService(
        app_id=AOS_APP_ID,
        mqtt_host=MQTT_HOST,
        mqtt_port=MQTT_PORT,
        redis=_workflow_redis,
    )
    _workflow_completion = WorkflowCompletionService(
        app_id=AOS_APP_ID,
        mqtt_host=MQTT_HOST,
        mqtt_port=MQTT_PORT,
        redis=_workflow_redis,
        hil_service=_workflow_hil,
    )
    await _workflow_hil.start()
    await _workflow_completion.start()
    logger.info("Workflow services started")
    # Only a deploy-with-schedule sets APP_SCHEDULE; without it nothing starts.
    schedule_cfg = _env_schedule()
    if schedule_cfg:
        try:
            # The schedule as last edited or paused from Run History, if any,
            # replaces the deployed one; a redeploy resets it.
            state = None
            try:
                state = await _load_schedule_state()
            except Exception:  # noqa: BLE001 - Redis down: start from the deployed schedule
                logger.exception("Kept schedule state unavailable; using the deployed schedule")
            if state and state.get("schedule"):
                schedule_cfg = state["schedule"]
            _app_schedule = AppScheduleRunner(
                schedule_cfg,
                app_id=AOS_APP_ID,
                run=_run_scheduled_workflow,
                claim=_workflow_redis.claim,
                refresh=_load_schedule_state,
            )
            _app_schedule.start(paused=bool(state and state.get("paused")))
        except ImportError:
            # Image built from a base without APScheduler: run without the
            # schedule rather than refuse to start.
            _app_schedule = None
            logger.error(
                "APP_SCHEDULE is set but APScheduler is not installed; "
                "rebuild the backend base image. Scheduled runs are off."
            )
        except Exception:
            # A schedule that parses but cannot be built must not stop the app.
            _app_schedule = None
            logger.exception("APP_SCHEDULE could not be started; scheduled runs are off.")
    if schedule_cfg and _is_runtime_app():
        # Seed the engines' database with this workflow now, off the event
        # loop, so the first slot does not wait for it; a failure is retried
        # before each run.
        asyncio.get_running_loop().run_in_executor(None, _ensure_engines_seeded)
        # Lynx: keep the engines' MCP addresses right while a run is in flight.
        recheck = lynx_row_recheck_seconds()
        if lynx_enabled() and recheck > 0 and engine_seed_configured():
            lynx_guard_task = asyncio.create_task(_lynx_row_guard(recheck))
    # Daily HTML-artifact retention sweep: runs whether or not the feature is
    # on, so expired pages still go; one replica per day (Redis lock).
    artifact_sweep_task = None
    try:
        from src.db.redis_connection import login_db as _artifact_lock_redis

        artifact_sweep_task = artifacts_rt.start_sweeper(
            app_redis_keys.PrefixedLockClient(_artifact_lock_redis)
        )
    except Exception:
        logger.exception("Artifact retention sweep failed to start")
    yield
    if lynx_guard_task is not None:
        lynx_guard_task.cancel()
    if artifact_sweep_task is not None:
        artifact_sweep_task.cancel()
    if _app_schedule is not None:
        _app_schedule.stop()
    await _workflow_completion.stop()
    await _workflow_hil.stop()
    await _workflow_redis.close()
    logger.info("Workflow services stopped")


# FastAPI app
app = FastAPI(
    title=TEMPLATE_CONFIG["template_name"],
    description="Standalone application exported from template",
    version="1.0.0",
    lifespan=lifespan,
    # FastAPI 0.132+ rejects a JSON body sent without a Content-Type; keep
    # accepting it, as the platform does.
    strict_content_type=False,
)

# CORS middleware
#: Absolute ceiling on a session, regardless of how often it is refreshed
#: (f108). 12 hours by default; the previous behaviour was unbounded.
_SESSION_MAX_LIFETIME_SECONDS = int(
    os.getenv("APP_SESSION_MAX_LIFETIME_SECONDS", str(12 * 60 * 60))
)


def _user_is_active(user_id) -> bool:
    """True when the account still exists and is active (f108).

    Token verification is signature+exp only and never touches the database, so
    without this a disabled or deleted user's stolen token kept renewing itself
    indefinitely.
    """
    if user_id is None:
        return False
    session = SessionLocal()
    try:
        user = session.query(AppUser).filter(AppUser.id == int(user_id)).first()
        return bool(user and getattr(user, "is_active", False))
    except Exception:
        # Fail OPEN on a transient DB error: the token was already validated by
        # signature and expiry, so a database blip must not log every active
        # user out mid-refresh. A genuinely disabled or deleted account stops
        # refreshing as soon as the database is reachable again -- the small
        # window during an outage is an acceptable trade for not breaking every
        # live session when the DB hiccups.
        logger.warning(
            "Could not verify account status for user_id=%s during refresh; "
            "allowing this refresh (token already signature+exp valid)",
            user_id,
        )
        return True
    finally:
        session.close()


def _allowed_cors_origins() -> list[str]:
    """Origins permitted to make credentialed cross-origin requests (f103).

    Empty by default: an exported app is normally same-origin, and the previous
    wildcard was what turned an unrelated same-site app into a token thief. Set
    APP_CORS_ALLOWED_ORIGINS to a comma-separated list when a genuine
    cross-origin front end needs access.
    """
    raw = (os.getenv("APP_CORS_ALLOWED_ORIGINS") or "").strip()
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


app.add_middleware(
    CORSMiddleware,
    # f103: allow_origins=["*"] with allow_credentials=True does NOT fall back
    # to the browser's "no wildcard with credentials" rule -- Starlette's
    # allow-all path REFLECTS the request Origin and sets
    # Access-Control-Allow-Credentials: true. Combined with
    # /auth/session/bootstrap returning the raw session token in a GET JSON
    # body, a sibling origin under the same co-hosted gateway domain could read
    # a victim's token outright. Take the origins from configuration.
    allow_origins=_allowed_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


#: Shown instead of a stored secret in the TOOL CONFIGURATION prompt section.
_SECRET_PLACEHOLDER = "<filled-in-at-call-time>"


def _masked_tool_config(tool_config: dict[str, Any]) -> dict[str, Any]:
    """The tool configuration with every stored secret replaced.

    ToolConfigurationMiddleware supplies the real value at call time, so the
    prompt has no reason to carry a password, and a prompt that carries one
    can have it echoed back in an answer.
    """
    from src.engine.tool_configuration import _is_secret

    masked: dict[str, Any] = {}
    for tool_name, values in (tool_config or {}).items():
        if not isinstance(values, dict):
            masked[tool_name] = values
            continue
        masked[tool_name] = {
            key: (_SECRET_PLACEHOLDER if _is_secret(key) and value else value)
            for key, value in values.items()
        }
    return masked


# --- MCP tool listing (plan 1.20; platform agentBuilder._load_mcp_tools_resilient
# and mcp_server_utils.get_tools_cached) -----------------------------------------
# Each server is listed on its own, with a timeout, so one unreachable server
# never strips an agent of the other servers' tools. Lists are cached per
# connection (URL, transport and headers, so per user credential and guardrail
# header): successes for 300 s, failures for 60 s, so a dead server costs one
# timeout a minute rather than one per agent per turn.
_TOOL_LIST_CACHE_MAX = 256
_tool_list_cache: dict[str, tuple[float, Any]] = {}


def _env_seconds(name: str, default: float) -> float:
    """A non-negative number of seconds from env; ``default`` when unset or invalid."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using %s", name, raw, default)
        return default
    return value if value >= 0 else default


def _tool_list_timeout_s() -> float:
    return _env_seconds("APP_MCP_TOOL_LIST_TIMEOUT_S", 8.0)


def _tool_list_ttl_s() -> float:
    return _env_seconds("APP_MCP_TOOL_LIST_CACHE_S", 300.0)


def _tool_list_failure_ttl_s() -> float:
    return _env_seconds("APP_MCP_TOOL_LIST_FAILURE_CACHE_S", 60.0)


def _tool_list_cache_key(connection: Any) -> str | None:
    """Hash of everything that decides what a server answers, or None.

    Only URL transports are cached (a stdio command is a local process).
    """
    if not isinstance(connection, dict) or not connection.get("url"):
        return None
    if connection.get("transport") == "stdio":
        return None
    material = {
        "url": str(connection.get("url")),
        "transport": str(connection.get("transport") or ""),
        # The identity token rotates every ~25 min; it does not change the answer.
        "headers": {
            str(k): str(v)
            for k, v in (connection.get("headers") or {}).items()
            if str(k).lower() != "x-agentos-user-token"
        },
    }
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode("utf-8")).hexdigest()


def _cached_tool_copies(tools: list) -> list:
    """Copies the caller may tag: the cached tools' metadata is never edited."""
    return [tool.model_copy(update={"metadata": dict(tool.metadata or {})}) for tool in tools]


async def _list_server_tools(client: Any, server_name: str) -> list:
    """``client.get_tools(server_name=...)`` with a timeout and the cache in front.

    Raises what the listing raised (a timeout as TimeoutError); a failure is
    cached too, and raised again from the cache until it expires.
    """
    connections = getattr(client, "connections", None)
    key = _tool_list_cache_key(
        connections.get(server_name) if isinstance(connections, dict) else None
    )
    now = time.monotonic()
    cached = _tool_list_cache.get(key) if key else None
    if cached is not None and cached[0] > now:
        if isinstance(cached[1], BaseException):
            raise cached[1]
        return _cached_tool_copies(cached[1])
    timeout = _tool_list_timeout_s()
    try:
        tools = await asyncio.wait_for(
            client.get_tools(server_name=server_name), timeout=timeout or None
        )
    except asyncio.TimeoutError as exc:
        failure: BaseException = TimeoutError(
            f"no tool list from '{server_name}' within {timeout:g} s"
        )
        _remember_tool_list(key, failure, _tool_list_failure_ttl_s())
        raise failure from exc
    except Exception as exc:
        _remember_tool_list(key, exc, _tool_list_failure_ttl_s())
        raise
    _remember_tool_list(key, list(tools), _tool_list_ttl_s())
    return _cached_tool_copies(tools)


def _remember_tool_list(key: str | None, value: Any, ttl: float) -> None:
    if not key or ttl <= 0:
        return
    now = time.monotonic()
    if len(_tool_list_cache) >= _TOOL_LIST_CACHE_MAX:
        for stale in [k for k, (expires, _) in _tool_list_cache.items() if expires <= now]:
            _tool_list_cache.pop(stale, None)
        while len(_tool_list_cache) >= _TOOL_LIST_CACHE_MAX:
            _tool_list_cache.pop(next(iter(_tool_list_cache)))
    _tool_list_cache[key] = (now + ttl, value)


class ToolAccessError(ValueError):
    """An agent's saved tools cannot be bound: the turn fails with this message."""


def _exception_summary(exc: BaseException) -> str:
    """One redacted line: the type, then the message (a connection error can
    reproduce a credentialed URL)."""
    message = " ".join(str(redact_text(str(exc)) or "").split())[:400]
    name = type(exc).__name__
    return f"{name}: {message}" if message else name


# --- end MCP tool listing ---------------------------------------------------------


class AgentBuilder:
    """Builds agents from JSON configuration matching original AgentBuilder"""

    def __init__(self, mcp_client: MultiServerMCPClient | None = None):
        self.mcp_client = mcp_client
        # MCP servers that could not be listed this turn, as user notices.
        self.tool_load_failures: list[dict[str, Any]] = []
        from src.observability.model_metadata import tag_model_metadata

        # Tagged so the run metrics can name (and the platform price) the model.
        self.llm = tag_model_metadata(self._initialize_llm())
        # Per-agent clients are cached by model name: agents sharing a model
        # share one client, but distinct models get distinct clients.
        self._llm_by_model: dict[str, Any] = {}

    def _llm_for_agent(self, agent_config: dict[str, Any]):
        """LLM for this agent's configured model, or the shared default.

        Falls back to ``self.llm`` when the export recorded no model (older
        exports) or when routing is not possible, so behaviour degrades to
        today's rather than failing the run.
        """
        from src.llm_models.model_tiers import agent_model_name, build_agent_llm

        model_name = agent_model_name(agent_config)
        if not model_name:
            return self.llm
        # Keyed on effort too: the supervisor shares a model with an agent
        # but not its effort (see _supervisor_llm).
        cache_key = f"{model_name}|{agent_config.get('reasoning_effort') or ''}"
        if cache_key in self._llm_by_model:
            return self._llm_by_model[cache_key]
        try:
            routed = build_agent_llm(
                agent_config, temperature=float(os.getenv("TEMPERATURE", "0.1"))
            )
        except Exception:
            logger.exception(
                "Could not build LLM for model %s; using the default", model_name
            )
            routed = None
        if routed is None:
            logger.warning(
                "Agent %s selected model %s but it could not be routed; "
                "using the default LLM",
                agent_config.get("agent_name"),
                model_name,
            )
            return self.llm
        logger.info(
            "Agent %s routed to its configured model %s",
            agent_config.get("agent_name"),
            model_name,
        )
        from src.observability.model_metadata import tag_model_metadata

        routed = tag_model_metadata(routed)
        self._llm_by_model[cache_key] = routed
        return routed

    def _effective_model_name(self, agent_config: dict[str, Any]) -> str | None:
        """The model the agent actually runs on: its configured model, or the
        app's default model's name when routing fell back to ``self.llm``."""
        from src.llm_models.model_tiers import agent_model_name

        if self._llm_for_agent(agent_config) is not self.llm:
            return agent_model_name(agent_config)
        default = self.llm
        return (
            getattr(default, "deployment_name", None)
            or getattr(default, "model_name", None)
            or os.getenv("MODEL_NAME")
            or os.getenv("OPENAI_MODEL")
        )

    def _fallback_middleware(self, agent_config: dict[str, Any], agent_llm: Any):
        """GatewayFallbackMiddleware to the app's default model for a
        reasoning model (item 11; the platform's rule: only reasoning models
        fall back), or None. ``APP_MODEL_FALLBACK=false`` turns it off."""
        if not memory_policy.env_bool("APP_MODEL_FALLBACK", True):
            return None
        from src.llm_models.model_tiers import agent_model_name, reasoning_family

        model_name = agent_model_name(agent_config)
        if not reasoning_family(model_name) or agent_llm is None:
            return None
        default = self.llm
        # Routing failed: the agent already runs on the default model.
        if default is None or self._llm_for_agent(agent_config) is default:
            return None
        to_model = (
            getattr(default, "deployment_name", None)
            or getattr(default, "model_name", None)
            or os.getenv("MODEL_NAME")
            or os.getenv("OPENAI_MODEL")
        )
        if to_model and str(to_model) == model_name:
            return None
        from src.engine.model_fallback import GatewayFallbackMiddleware

        return GatewayFallbackMiddleware(default, from_model=model_name, to_model=to_model)

    def _initialize_llm(self):
        """Initialize LLM from environment configuration - matches original implementation"""
        try:
            # Get LLM provider from config (default from agent config or env)
            llm_provider = os.getenv("LLM_PROVIDER", "openai")

            # Dynamically import the LLM module based on provider
            llm_module_path = f"src.llm_models.{llm_provider}"

            try:
                model_utils = importlib.import_module(llm_module_path).ModelUtils
                # Initialize with model from config or environment
                model_name = os.getenv("MODEL_NAME", os.getenv("OPENAI_MODEL"))
                temperature = float(os.getenv("TEMPERATURE", "0.1"))

                if model_name:
                    return model_utils(
                        model_name=model_name, temperature=temperature
                    ).llm
                else:
                    return model_utils(temperature=temperature).llm

            except (ImportError, AttributeError) as import_err:
                logger.exception(f"Could not import {llm_module_path}: {import_err}")
                logger.info("Falling back to direct OpenAI initialization")

                # Fallback to direct initialization. No hard-coded model name:
                # silently substituting a small model for the configured one is
                # worse than failing, because it looks like a quality problem
                # rather than a config problem.
                if llm_provider == "openai":
                    from langchain_openai import AzureChatOpenAI

                    fallback_model = os.getenv("MODEL_NAME") or os.getenv(
                        "OPENAI_MODEL"
                    )
                    if not fallback_model:
                        raise ValueError(
                            "No chat model configured: set ROKGPT_DEPLOYMENT_NAME "
                            "(preferred) or MODEL_NAME/OPENAI_MODEL. Refusing to "
                            "guess a model."
                        ) from import_err

                    return AzureChatOpenAI(
                        model=fallback_model,
                        temperature=float(os.getenv("TEMPERATURE", "0.1")),
                        openai_api_key=os.environ.get("AZURE_API_KEY"),
                        azure_endpoint=os.environ.get("AZURE_API_BASE"),
                        api_version=os.environ.get("AZURE_API_VERSION"),
                    )
                else:
                    # Final fallback
                    from langchain_openai import ChatOpenAI

                    return ChatOpenAI(
                        model=os.getenv("OPENAI_MODEL", "gpt-4o"),
                        temperature=float(os.getenv("TEMPERATURE", "0.1")),
                    )

        except Exception as e:
            logger.exception(f"Failed to initialize LLM: {e}")
            # Emergency fallback
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(model="gpt-4o", temperature=0.1)

    def _compose_react_prompt(
        self,
        system_prompt: str,
        guardrails: str | None,
        tool_config: dict,
        agent_type: str | None = None,
        additional_prompt: str = "",
        additional_guardrails: str = "",
        guardrail_policy=None,
        response_format: str | None = None,
        skills_section: str = "",
        planning: bool = True,
        protocol_v3: bool = False,
        plain_format: str | None = None,
    ) -> str:
        """Compose ReAct prompt exactly like original.

        ``protocol_v3`` (C-30, harness flag core_protocol_v3): the contract
        layout uses core protocol v3 (the legacy layout has no protocol).

        With ``guardrail_policy`` (and GUARDRAIL_LAYOUT_V2 on) the guardrail
        contract layout is returned instead; see src/engine/guardrail_layout.py.
        ``response_format`` replaces the generic RESPONSE FORMAT PROTOCOL: a
        lone agent gets the turn's format block, so it has one, not two.
        ``skills_section``: the AVAILABLE SKILLS index, after the format block
        as on the platform.
        ``planning=False``: the agent's todo list is off
        (``additional_conf.todos == "off"``); the contract layout's core
        protocol then has no planning section (the legacy layout has none).
        ``plain_format`` (C-12, harness flag ``plain_text_reply``): the short
        reply text of an agent that answers in plain text; it replaces the
        format block, ``response_format`` included (see load_agent).
        """

        RESPONSE_FORMAT_INSTRUCTIONS = """
        ---
        ## **RESPONSE FORMAT PROTOCOL**

        When responding to users, structure your response as a JSON object with the following keys:

        1. **text_response** (required): Standard text response
           - Format: {"format": "markdown", "data": "your response here"}

        2. **chart_response** (optional): For data visualizations
           - Leave as empty object {} if not needed
           - If needed, include chart data and configuration

        3. **diagram_response** (optional): For visual diagrams
           - Leave as empty object {} if not needed

        4. **image_response** (optional): For images
           - Leave as empty object {} if not needed

        **Example Response Structure:**
        ```json
        {
          "text_response": {
            "format": "markdown",
            "data": "Here's the explanation..."
          },
          "chart_response": {},
          "diagram_response": {},
          "image_response": {}
        }
        ```
        ---
        """

        DEPLOYMENT_INSTRUCTIONS = """
        ---
        ## **DEPLOYMENT TOOL PROTOCOL - MANDATORY RUNTIME DETECTION**

        **STEP 1: ANALYZE USER'S DEPLOYMENT REQUEST**

        Before calling ANY deployment tool, analyze the user's message for these keywords:

        **Kubernetes Keywords**: "kubernetes", "k8s", "kube", "cluster", "pod", "kubectl"
        **Docker Keywords**: "docker", "container"

        **STEP 2: SET RUNTIME PARAMETER CORRECTLY**

        1. If message contains Kubernetes keywords, use `runtime=\"k8s\"`
        2. If message contains only Docker keywords, use `runtime=\"docker\"`
        3. If unclear, default to `runtime=\"docker\"`

        **STEP 3: CALL CORRECT TOOLS**

        **For Kubernetes (runtime=\"k8s\")**:
        1. Call generate_kubernetes_manifests(image=..., name=..., port=...)
        2. Call deployment_tool(runtime="k8s", kube_deployment_yaml=..., kube_service_yaml=...)

        **For Docker (runtime=\"docker\")**:
        1. Call deployment_tool(runtime="docker", image=..., docker_run_command=...)
        ---
        """

        # Tool configuration when available. Secrets are shown as a
        # placeholder: ToolConfigurationMiddleware writes the real value
        # into the call, so the model never needs one and can never echo
        # one back in an answer.
        tool_section = (
            "---\n## TOOL CONFIGURATION\n"
            "The following JSON configuration is already applied to "
            "these tools. A value shown as "
            f"{_SECRET_PLACEHOLDER} is filled in when the tool runs, so "
            "call the tool without it.\n"
            f"```json\n{json.dumps(_masked_tool_config(tool_config), indent=2)}\n```"
            if tool_config
            else ""
        )
        normalized_agent_type = (agent_type or "").casefold()
        include_deployment_protocol = (
            "deployment" in normalized_agent_type
            or "devops" in normalized_agent_type
            or "dev ops" in normalized_agent_type
        )

        format_block = (plain_format or response_format or RESPONSE_FORMAT_INSTRUCTIONS).strip()
        # --- guardrail contract (guardrail-v1) ---------------------------
        if guardrail_policy is not None and guardrail_layout.layout_v2_enabled():
            addenda = [tool_section, format_block, skills_section]
            if include_deployment_protocol:
                addenda.append(DEPLOYMENT_INSTRUCTIONS.strip())
            if protocol_v3:
                return guardrail_layout.compose(
                    guardrail_policy, system_prompt, addenda, planning=planning, protocol_v3=True
                )
            if not planning:
                return guardrail_layout.compose(
                    guardrail_policy, system_prompt, addenda, planning=False
                )
            return guardrail_layout.compose(guardrail_policy, system_prompt, addenda)
        # --- end guardrail contract --------------------------------------

        prompt_sections = ["---\n## SYSTEM OBJECTIVE\n" + system_prompt.strip()]

        # Add additional prompt if present
        if additional_prompt:
            prompt_sections.append(
                "---\n## BUSINESS GUIDELINES\n" + additional_prompt.strip()
            )

        if tool_section:
            prompt_sections.append(tool_section)

        prompt_sections.append(format_block)
        if skills_section:
            prompt_sections.append(skills_section.strip())

        if include_deployment_protocol:
            prompt_sections.append(DEPLOYMENT_INSTRUCTIONS.strip())

        prompt = "\n\n".join(section for section in prompt_sections if section)

        # Add guardrails
        if guardrails and guardrails.strip():
            prompt += f"\n\n---\n## GUARDRAILS\n{guardrails.strip()}"

        if additional_guardrails:
            prompt += f"\n\n---\n## AGENT GUARDRAILS\n{additional_guardrails.strip()}"

        return prompt

    def record_tool_load_failure(self, server_name: str, exc: BaseException) -> None:
        """Note that an MCP server could not be listed, once per server
        (agentbuilder-be AgentBuilder.record_tool_load_failure)."""
        if any(item.get("server") == server_name for item in self.tool_load_failures):
            return
        is_auth = isinstance(exc, mcp_auth.McpAuthError)
        self.tool_load_failures.append(
            {
                "code": "mcp_sign_in_required" if is_auth else "mcp_server_unavailable",
                "server": server_name,
                "message": _exception_summary(exc),
            }
        )

    def tool_load_notices(self) -> list[dict[str, Any]]:
        """User-facing notices for servers that did not load this turn, worded
        as the platform words them (they ride the ``done`` frame's ``notices``)."""
        notices = []
        for failure in self.tool_load_failures:
            if failure.get("code") == "mcp_sign_in_required":
                text = (
                    f"Tool server '{failure['server']}' runs as you and could not "
                    f"be used in this run, so its tools were not offered to the "
                    f"agent. {failure['message']}"
                )
            else:
                text = (
                    f"Tool server '{failure['server']}' was unavailable during "
                    f"this run, so its tools were not offered to the agent. "
                    f"{failure['message']}"
                )
            notices.append({**failure, "severity": "warning", "text": text})
        return notices

    async def _get_agent_tools(
        self, agent_config: dict[str, Any], lenient_names: list[str] | None = None
    ) -> list:
        """The agent's saved MCP tools, plus ``lenient_names`` when present.

        Every server is listed on its own (see _list_server_tools); one that
        fails is skipped and recorded as a notice. A saved tool that cannot be
        bound raises ToolAccessError: the turn fails with that message rather
        than run without the tool. An agent saved with no tools binds none
        (the platform's rule); the Knowledge Base and skill tools in
        ``lenient_names`` still attach when their server offers them.
        """
        agent_tool_names = agent_config.get("tools_names") or []
        lenient = list(lenient_names or [])
        if _template_knowledge_graphs():
            lenient.extend(n for n in KG_TOOL_NAMES if n not in lenient)
        if not agent_tool_names and not lenient:
            return []
        agent_name = agent_config.get("agent_name") or "This agent"
        if not self.mcp_client:
            if agent_tool_names:
                raise ToolAccessError(
                    f"Agent '{agent_name}' cannot run: this app has no tool "
                    "servers configured for the tools it was saved with."
                )
            return []
        # --- guardrail policy header (contract guardrail-v1) -------------
        # The agent's EFFECTIVE policies (exported derived set + the V5
        # implicit no_destructive_actions) ride its MCP connections as
        # X-Guardrail-Policies (kivor-mcp enforces e.g. read-only SQL).
        from src.engine.guardian import effective_policies

        client = mcp_auth.client_with_guardrail_policies(
            self.mcp_client, effective_policies(_guardrail_policy_for(agent_config)[0])
        )
        # --- end guardrail policy header ---------------------------------
        mcp_tools = []
        server_names = list(client.connections)
        catalogs = await asyncio.gather(
            *(_list_server_tools(client, server_name) for server_name in server_names),
            return_exceptions=True,
        )
        for server_name, loaded in zip(server_names, catalogs):
            if isinstance(loaded, asyncio.CancelledError):
                raise loaded
            if isinstance(loaded, BaseException):
                logger.warning(
                    "Skipping MCP server '%s' during tool load: %s",
                    server_name,
                    _exception_summary(loaded),
                )
                self.record_tool_load_failure(server_name, loaded)
                continue
            for tool in loaded:
                tool.metadata = {
                    **(tool.metadata or {}),
                    "mcp_server": server_name,
                    "mcp_tool_name": tool.name,
                }
                # A failure the server reports (isError -> ToolException)
                # reaches the model as an error ToolMessage with the tool's
                # text, once; the adapter sets no handler, so it would raise.
                tool.handle_tool_error = True
            mcp_tools.extend(loaded)
        by_name = {}
        for tool in mcp_tools:
            by_name.setdefault(tool.name, []).append(tool)
        for name, matches in by_name.items():
            servers = sorted({t.metadata["mcp_server"] for t in matches})
            for tool in matches:
                tool.metadata["mcp_same_name_servers"] = servers
        tool_map = {name: matches[-1] for name, matches in by_name.items()}
        qualified = {f"{t.metadata['mcp_server']}::{t.name}": t for t in mcp_tools}
        tools = []
        missing: list[str] = []
        for tool_config in agent_tool_names:
            tool_name = (
                tool_config.get("name")
                if isinstance(tool_config, dict)
                else tool_config
            )
            server = tool_config.get("serverName") if isinstance(tool_config, dict) else None
            if not server and isinstance(tool_config, dict) and "::" in str(tool_config.get("globalId") or ""):
                server = tool_config["globalId"].split("::", 1)[0]
            tool = qualified.get(f"{server}::{tool_name}") if server else tool_map.get(tool_name)
            if tool is None and server and server not in client.connections and len(by_name.get(tool_name, [])) == 1:
                logger.warning("Legacy MCP server '%s' no longer configured; using unique tool '%s'", server, tool_name)
                tool = tool_map[tool_name]
            if not server and len(by_name.get(tool_name, [])) > 1:
                logger.warning("Legacy MCP tool '%s' uses catalog precedence", tool_name)
            if (
                tool is None
                and server
                and server not in client.connections
                and len(by_name.get(tool_name, [])) > 1
            ):
                raise ToolAccessError(
                    f"Saved MCP selection '{server}::{tool_name}' is ambiguous "
                    "because that server is no longer configured; edit the agent "
                    "and select the intended server."
                )
            if tool is not None:
                tools.append(tool)
                logger.info(f"Added tool '{tool_name}' to agent")
            else:
                missing.append(str(tool_name))
        if missing:
            failed = sorted({f["server"] for f in self.tool_load_failures})
            logger.warning(
                "Agent %s: saved tool(s) unavailable: %s (failed servers: %s)",
                agent_name,
                ", ".join(missing),
                ", ".join(failed) or "none",
            )
            # Tool names stay out of the user's message, as on the platform.
            reason = (
                " (tool server " + ", ".join(f"'{s}'" for s in failed) + " could not be reached)"
                if failed
                else ""
            )
            raise ToolAccessError(
                f"Agent '{agent_name}' cannot run: {len(missing)} of the tools it "
                f"was saved with are unavailable{reason}. Try again shortly, or "
                "ask the app owner to check the agent's tools."
            )
        selected_names = {tool.name for tool in tools}
        for name in lenient:
            if name in tool_map and name not in selected_names:
                tools.append(tool_map[name])
                selected_names.add(name)
                logger.info("Attached lenient tool '%s'", name)

        for index, tool in enumerate(tools):
            if sum(t.name == tool.name for t in tools) > 1 or len(by_name.get(tool.name, [])) > 1:
                identity = f"{tool.metadata['mcp_server']}::{tool.name}"
                suffix = hashlib.sha256(identity.encode()).hexdigest()[:12]
                tools[index] = tool.model_copy(update={
                    "name": f"{tool.name[:48]}__{suffix}",
                    "description": f"{tool.description}\nMCP binding: {identity}",
                })

        logger.info(
            f"Loaded {len(tools)} tools for agent {agent_config['agent_name']}"
        )
        return tools

    async def load_agent(
        self,
        agent_config: dict[str, Any],
        session_id: str,
        additional_prompt: str = "",
        extra_addenda: list[str] | None = None,
        artifact_scope: dict[str, Any] | None = None,
        response_format: str | None = None,
        extra_tools: list | None = None,
        extra_prompt: str = "",
        ask_user: str | None = None,
        member: bool = False,
    ):
        """Load a single agent from configuration exactly like original.

        ``artifact_scope`` (set by the chat turn, never by the model) attaches
        the HTML artifact tools and their prompt add-on. ``response_format``:
        the lone agent's format block (see _compose_react_prompt).
        ``extra_tools`` / ``extra_prompt``: turn tools set by the chat turn
        (a lone agent's recall_memory) and their trusted prompt add-on.
        ``ask_user``: C-21, who can answer the agent's ask_user (``chat`` /
        ``unattended``, agent_ask); None (a member): no ask_user.
        ``member``: the agent runs in the app's workflow (the platform's
        ``_workflow_member``). Derived done checks never run, member or
        not (done_checks.run_config, ITMLEDSI-9261 follow-up T1).
        """
        try:
            # Exported skills (item 9): index in the prompt, instructions
            # through load_skill, their tools attached leniently.
            skills = exported_skills(agent_config)
            # C-159 / C-160 (harness flag agent_tasks): the agent's declared
            # tasks, an index in the prompt and load_task, as on the platform.
            tasks = (
                agent_tasks.parse_tasks(agent_config.get("additional_conf"))
                if harness_flags.harness_flag(agent_tasks.FLAG, agent_config)
                else []
            )
            skills_section = "\n\n".join(
                s for s in (skills_prompt_section(skills), agent_tasks.tasks_prompt_section(tasks)) if s
            )
            # Plan ITMLEDSI-8949 B2: the agent's own todo-list switch, as on
            # the platform (AgentBuilder.todos_enabled).
            todos_on = _agent_todos_enabled(agent_config)
            # C-134(a) (harness flag member_brief_only): a member of a
            # several-agent workflow answers the supervisor in plain text.
            brief_member = bool(member) and harness_flags.supervisor_flag("member_brief_only")
            # C-12 (harness flag plain_text_reply): the agent answers in plain
            # text unless it relies on a visual key (its saved tools and its
            # skills' tools in view); the turn reads the same value off it.
            plain_reply = plain_text_reply.plain_text_reply_on(
                agent_config,
                # A lone agent carries the workflow objective as an addendum.
                system_prompt="\n".join(
                    [agent_config.get("system_prompt") or "", *(extra_addenda or [])]
                ),
                tool_names=[
                    *(agent_config.get("tools_names") or []),
                    *skill_tool_names(skills),
                ],
                member=brief_member,
            )
            visual_reply = (agent_config.get("additional_conf") or {}).get(
                "visualization"
            ) is not False
            plain_format = (
                plain_text_reply.reply_prompt(
                    visualization=visual_reply, planning=todos_on, member=brief_member
                )
                if plain_reply
                else None
            )
            composed_prompt, helper_composed = "", None  # C-20
            # --- guardrail contract (guardrail-v1) -----------------------
            contract_layout = guardrail_layout.layout_v2_enabled()
            untrusted_items: list[tuple[str, str]] = []
            # C-32 (harness flag stable_system_prompt): the objective as
            # composed (moved last before the agent is built) and the session
            # ids, sent as a platform message instead. None / "": flag off.
            layout_objective: str | None = None
            session_context = ""
            if contract_layout:
                objective_text = agent_config["system_prompt"]
                guidelines = agent_config.get("additional_prompt", "") or ""
                # C-33 (harness flag fence_outside_only): the business
                # guidelines are the builder's own text, so instructions: a
                # part of the objective, not fenced data.
                if guidelines.strip() and harness_flags.harness_flag(
                    "fence_outside_only", agent_config
                ):
                    section = "---\n## BUSINESS GUIDELINES\n" + guidelines.strip()
                    objective_text = (
                        f"{objective_text.rstrip()}\n\n{section}"
                        if (objective_text or "").strip()
                        else section
                    )
                    guidelines = ""
                untrusted_items = [
                    ("business guidelines (marketplace prompt)", guidelines),
                    ("additional context", additional_prompt or ""),
                ]
                v3_on = harness_flags.harness_flag("core_protocol_v3", agent_config)
                contract_kwargs = dict(
                    system_prompt=objective_text,
                    guardrails=None,
                    tool_config=agent_config.get("tool_configuration", {}),
                    agent_type=agent_config.get("agent_type"),
                    guardrail_policy=guardrail_layout.agent_policy(
                        agent_config, TEMPLATE_CONFIG
                    ),
                    response_format=response_format,
                    skills_section=skills_section,
                    **({"protocol_v3": True} if v3_on else {}),
                )
                if plain_reply:
                    contract_kwargs["plain_format"] = plain_format
                system_prompt = self._compose_react_prompt(
                    **contract_kwargs,
                    **({} if todos_on else {"planning": False}),
                )
                composed_prompt = system_prompt
                # C-20: the helper has no todo list: its prompt has no
                # planning section (the platform does the same).
                if todos_on and (
                    harness_flags.harness_flag(delegate.FLAG, agent_config)
                    or task_steps.enabled(tasks, agent_config)
                ):
                    helper_kwargs = dict(contract_kwargs)
                    if plain_reply:
                        # C-12: no todo list, so no timing sentence either.
                        helper_kwargs["plain_format"] = plain_text_reply.reply_prompt(
                            visualization=visual_reply, planning=False
                        )
                    helper_composed = self._compose_react_prompt(
                        **helper_kwargs, planning=False
                    )
                session_ids = (
                    f"## Use the following session id\n{session_id}\n"
                    f"## Use the following run id\n{_run_id(session_id, agent_config)}"
                )
                if harness_flags.harness_flag("stable_system_prompt", agent_config):
                    layout_objective = objective_text
                    session_context = session_ids
                    session_ids = ""
                for addendum in [*(extra_addenda or []), session_ids]:
                    system_prompt = guardrail_layout.insert_before_reminder(
                        system_prompt, addendum
                    )
            # --- end guardrail contract ------------------------------------
            else:
                # Compose the full prompt
                system_prompt = self._compose_react_prompt(
                    system_prompt=agent_config["system_prompt"],
                    guardrails=agent_config.get("guardrails"),
                    tool_config=agent_config.get("tool_configuration", {}),
                    agent_type=agent_config.get("agent_type"),
                    additional_prompt=agent_config.get("additional_prompt", "")
                    or additional_prompt,
                    additional_guardrails=agent_config.get("additional_guardrails", ""),
                    response_format=response_format,
                    skills_section=skills_section,
                    **({"plain_format": plain_format} if plain_reply else {}),
                )

                # Add session and run IDs
                system_prompt += f"\n\n## Use the following session id\n{session_id}"
                system_prompt += f"\n## Use the following run id\n{_run_id(session_id, agent_config)}"

            # Load tools from MCP client
            tools = await self._get_agent_tools(
                agent_config, lenient_names=skill_tool_names(skills)
            )
            if skills:
                tools.append(make_load_skill_tool(skills))
            task_tools = agent_tasks.resolve_task_tools(tasks, tools) if tasks else {}
            if tasks:
                tools.append(
                    agent_tasks.make_load_task_tool(
                        tasks,
                        task_tools,
                        checks_on=harness_flags.harness_flag("done_check_gate", agent_config),
                    )
                )
            # C-160: a loaded task's tools are offered whatever retrieval picked.
            # C-161: a task step's own tools too (its run's scope).
            chosen_task_tools = (
                (
                    lambda messages: agent_tasks.tools_for_chosen(messages, tasks, task_tools)
                    | delegate.step_tools()
                )
                if tasks
                else None
            )

            # HTML artifacts: the four tools + prompt add-on, only with a
            # scope from the turn (feature + workflow toggle on). Added before
            # the guardian is built so it knows them by name.
            artifact_tools = artifacts_rt.tools_for_scope(artifact_scope)
            if artifact_tools:
                tools = [*tools, *artifact_tools]
                addon = artifacts_rt.prompt_addon()
                if contract_layout:
                    system_prompt = guardrail_layout.insert_before_reminder(
                        system_prompt, addon
                    )
                else:
                    system_prompt = f"{system_prompt}\n\n{addon}"
            if extra_tools:
                tools = [*tools, *extra_tools]
            if extra_prompt:
                if contract_layout:
                    system_prompt = guardrail_layout.insert_before_reminder(
                        system_prompt, extra_prompt
                    )
                else:
                    system_prompt = f"{system_prompt}\n\n{extra_prompt}"

            # Name the attached knowledge graphs only when their tools actually
            # resolved — a prompt pointing at unavailable tools just misleads.
            kg_graphs = _template_knowledge_graphs()
            if kg_graphs and any(tool.name in KG_TOOL_NAMES for tool in tools):
                if contract_layout:
                    untrusted_items.append(("knowledge base", _kg_prompt_section(kg_graphs)))
                else:
                    system_prompt += f"\n\n{_kg_prompt_section(kg_graphs)}"

            # Agent Loop parity with the main app: plan-then-act checklist
            # (write_todos, streamed as 'todo' frames) plus run-to-completion
            # enforcement so a final answer with open todos gets nudged back.
            from langchain.agents.middleware import (
                ModelCallLimitMiddleware,
                TodoListMiddleware,
            )

            from src.engine import final_step  # C-166 / C-19
            from src.engine.repeated_tool_failure import RepeatedToolFailureMiddleware
            from src.engine.run_to_completion import RunToCompletionMiddleware
            from src.engine.tool_configuration import ToolConfigurationMiddleware

            # An agent with additional_conf.todos == "off" gets no todo list
            # (run-to-completion stays: the platform keeps it for every agent).
            notes_as_tool_results = harness_flags.harness_flag(
                "notes_as_tool_results", agent_config
            )
            # C-16 / C-165 / C-175 (harness flags): the done-check gate,
            # before run-to-completion so its after_model runs after the todo
            # gate's (at most one note per reply).
            done_check_list = done_checks.build_checks(
                gate=harness_flags.harness_flag("done_check_gate", agent_config),
                numbers=harness_flags.harness_flag("number_check", agent_config),
                grounded=harness_flags.harness_flag("grounded_answer_check", agent_config),
                config=done_checks.run_config(agent_config.get("additional_conf"), member=member),
            )
            # A task's done checks are builder checks: done_check_gate as well.
            task_checks = (
                agent_tasks.task_done_checks(tasks)
                if harness_flags.harness_flag("done_check_gate", agent_config)
                else {}
            )
            # C-161 (harness flag task_steps): in a turn that ran steps, each
            # task that ran has a result or a stated reason, and the answer
            # gets one part per task, as on the platform.
            steps_on = task_steps.enabled(tasks, agent_config)
            if steps_on:
                task_checks = task_steps.gate_checks(task_checks)
            middleware = [
                *([_agent_todo_middleware(agent_config)] if todos_on else []),
                *(
                    [done_checks.DoneCheckMiddleware(
                        done_check_list,
                        tool_names=[getattr(t, "name", None) for t in tools],
                        task_checks=task_checks,
                        chosen_tasks=(
                            (lambda messages: task_steps.chosen(messages, tasks))
                            if steps_on
                            else (lambda messages: agent_tasks.chosen_tasks(messages, tasks))
                            if task_checks
                            else None
                        ),
                        run_limit=agent_runtime.AGENT_MODEL_CALL_LIMIT,
                    )]
                    if done_check_list or task_checks
                    else []
                ),
                # C-17 (harness flag): nudges, the wrap-up and re-asks reach
                # the model as tool results, not as user-role messages.
                RunToCompletionMiddleware(run_limit=agent_runtime.AGENT_MODEL_CALL_LIMIT,
                                          notes_as_tool_results=notes_as_tool_results,
                                          # C-23 (harness flag): no "mark it
                                          # completed" way out of the nudge.
                                          no_escape_line=harness_flags.harness_flag(
                                              "nudge_no_escape_line", agent_config
                                          )),
                # A cut-off or invalid tool call goes back to the model (item
                # 16). after_model hooks run last-first: after the call limit
                # has counted the call, before run-to-completion reads the
                # reply as a final answer.
                # C-10: its before_model also settles an invalid call nothing
                # answers (platform_notes.settle_invalid_calls).
                ToolCallReaskMiddleware(notes_as_tool_results=notes_as_tool_results),
                # C-166 / C-19 (harness flags forced_final_step,
                # repeat_stopper_retry): the last allowed call (or the one
                # after a repeat stopper's second firing) runs with
                # tool_choice none and its reply ends the run; both off:
                # langchain's limit, as today.
                final_step.call_limit_middleware(
                    run_limit=agent_runtime.AGENT_MODEL_CALL_LIMIT,
                    limit_on=harness_flags.harness_flag(final_step.FLAG, agent_config),
                    repeat_on=harness_flags.harness_flag(
                        final_step.RETRY_FLAG, agent_config
                    ),
                    notes_as_tool_results=notes_as_tool_results,
                ),
                RepeatedToolFailureMiddleware(),
            ]
            if isinstance(middleware[-2], final_step.FinalStepCallLimitMiddleware):
                # C-166 / C-19 on: the limit's after_model must run first
                # (after_model hooks run last-first), so a forced answer ends
                # the run before a "STOP calling" note can follow it. The
                # platform's stack has the same order. Both flags off: as today.
                middleware[-2], middleware[-1] = middleware[-1], middleware[-2]
            # Honour the model the builder picked for THIS agent. Sharing one
            # env-derived LLM across every agent silently ignored that choice.
            # Its copy names this agent to the ROK AI Gateway (x-rok-agent-*).
            from src.llm_models.gateway_attribution import stamp_agent
            from src.llm_models.model_tiers import apply_prompt_cache_key

            routed_llm = self._llm_for_agent(agent_config)
            # SA-4: the agent's prompt cache key, on its own copy of the client.
            agent_llm = apply_prompt_cache_key(
                stamp_agent(routed_llm, agent_config), agent_config, shared=routed_llm
            )
            # The platform's member stack (plan 2.19): circuit breaker,
            # summarisation, tool retry and the tool-output clamp.
            middleware = _with_member_guards(middleware, agent_config, agent_llm, tools)
            # SA-1: the context guard, inner to the member guards, outer to
            # the gateway fallback (agentbuilder-be _build_middleware).
            guard = _context_guard(
                agent_config, self._effective_model_name(agent_config), middleware
            )
            if guard is not None:
                middleware.append(guard)
            fallback = self._fallback_middleware(agent_config, agent_llm)
            if fallback is not None:
                middleware.append(fallback)
            # --- guardrail guardian (contract guardrail-v1) -------------------
            # Gates every tool call before stored tool config is injected
            # (outermost). No approval UI here: confirm verdicts are blocks.
            middleware.insert(
                0,
                _build_guardian_middleware(
                    agent_config, tools, self._llm_for_agent(agent_config), session_id
                ),
            )
            # --- end guardrail guardian ---------------------------------------
            # The datasource saved against a tool is written into the call
            # here. Asking the model to copy it out of the prompt failed the
            # moment it left one field out, which a tool with required
            # connection parameters rejects before it runs.
            stored_tool_config = agent_config.get("tool_configuration") or {}
            if stored_tool_config:
                tool_identities = []
                for tool in tools:
                    metadata = tool.metadata or {}
                    name = metadata.get("mcp_tool_name") or tool.name
                    server = metadata.get("mcp_server")
                    tool_identities.append(f"{server}::{name}" if server else name)
                middleware.append(ToolConfigurationMiddleware(
                    stored_tool_config, tool_identities=tool_identities
                ))
                injector = middleware[-1]  # SA-4: the hiding reads its stored values
            if contract_layout and any(text for _, text in untrusted_items):
                # Untrusted text never enters the system message.
                middleware.append(
                    guardrail_layout.UntrustedContextMiddleware(untrusted_items)
                )
            if session_context:
                # C-32: the session ids, out of the system prompt; outermost,
                # so every model-call wrapper sees the request the model gets.
                middleware.insert(0, guardrail_layout.SessionContextMiddleware(session_context))
            # SA-4: per model call and innermost, so they shape only what the
            # model is offered: this question's tools, and schemas without
            # the params the injector fills. Registered tools stay whole.
            # C-22 (harness flag frozen_tool_set): one tool set per turn (a
            # loaded task's tools still join), offered in name order.
            frozen_tools = harness_flags.harness_flag("frozen_tool_set", agent_config)
            retrieval = _tool_retrieval(
                tools,
                [*skill_tool_names(skills), *KG_TOOL_NAMES],
                agent_config.get("system_prompt"),
                also_allowed=chosen_task_tools,
                frozen=frozen_tools,
            )
            if retrieval is not None:
                middleware.append(retrieval)
            described_hidden = None
            if stored_tool_config and memory_policy.env_bool("APP_HIDE_INJECTED_PARAMS", True):
                from src.engine.tool_schema_hiding import HideInjectedParamsMiddleware, hidden_params

                middleware.append(HideInjectedParamsMiddleware(injector))
                described_hidden = lambda t, _injector=injector: hidden_params(_injector, t)  # noqa: E731
            if frozen_tools:
                from src.engine import tool_retrieval as frozen_retrieval

                if retrieval is not None:
                    # Outermost: a left-out tool's first call gets its description
                    # (without the params the injector fills, as the model is offered).
                    middleware.insert(
                        0,
                        frozen_retrieval.HiddenToolCallMiddleware(
                            retrieval, hidden_params=described_hidden
                        ),
                    )
                middleware.append(frozen_retrieval.SortedToolsMiddleware())

            graph_name = (
                agent_config["agent_name"].lower().replace(" ", "_").replace("-", "_")
            )
            delegate_on = harness_flags.harness_flag(delegate.FLAG, agent_config)
            if delegate_on or steps_on:
                # C-20: a helper on this agent's own tools and middleware (the
                # same instances: same rules, same stored results), depth 1,
                # as on the platform. Never the tools that reach the user.
                # C-161 runs each task step on it, scoped to the task's tools.
                user_facing = {t.name for t in artifact_tools or []}
                helper_prompt = delegate.without_sections(
                    delegate.rebase_prompt(
                        system_prompt,
                        composed_prompt,
                        helper_composed,
                        guardrail_layout.REMINDERS,
                    ),
                    [artifacts_rt.prompt_addon() if artifact_tools else None],
                )
                helper = create_agent(
                    model=agent_llm,
                    tools=[
                        *platform_notes.without_reserved_tools(
                            [t for t in tools if t.name not in user_facing]
                        ),
                        delegate.make_report_tool(),
                    ],
                    system_prompt=guardrail_layout.objective_last(
                        guardrail_layout.insert_before_reminder(
                            helper_prompt, delegate.HELPER_SECTION
                        )
                        if contract_layout
                        else f"{helper_prompt}\n\n{delegate.HELPER_SECTION}",
                        layout_objective,
                    ),
                    # Re-review R17: with notes as tool results, a reply made
                    # with no tools bound is marked for every note sender.
                    middleware=_with_spend_count(
                        platform_notes.with_no_tools_mark(delegate.helper_middleware(middleware))
                        if notes_as_tool_results
                        else delegate.helper_middleware(middleware),
                        member,
                        helper=True,
                    ),
                    name=f"{graph_name}_helper",
                )
            if steps_on:
                tools = [
                    *tools,
                    task_steps.make_run_tasks_tool(
                        helper,
                        tasks,
                        task_tools,
                        agent_run_limit=agent_runtime.AGENT_MODEL_CALL_LIMIT,
                        agent_name=agent_config.get("agent_name"),
                    ),
                ]
                system_prompt = (
                    guardrail_layout.insert_before_reminder(
                        system_prompt, task_steps.TASK_STEPS_SECTION
                    )
                    if contract_layout
                    else f"{system_prompt}\n\n{task_steps.TASK_STEPS_SECTION}"
                )
            if delegate_on:
                tools = [
                    *tools,
                    delegate.make_delegate_tool(
                        helper,
                        agent_run_limit=agent_runtime.AGENT_MODEL_CALL_LIMIT,
                        agent_name=agent_config.get("agent_name"),
                    ),
                ]
                system_prompt = (
                    guardrail_layout.insert_before_reminder(
                        system_prompt, delegate.DELEGATE_SECTION
                    )
                    if contract_layout
                    else f"{system_prompt}\n\n{delegate.DELEGATE_SECTION}"
                )
            if delegate_on or steps_on:
                # The helpers' model calls and tokens count against this run.
                middleware.append(delegate.DelegateMiddleware())
            # C-21 (harness flag agent_ask_user): ask_user for the lone agent,
            # as on the platform; never a member or a helper.
            if ask_user:
                system_prompt = agent_ask.bind(
                    agent_config,
                    tools,
                    middleware,
                    system_prompt,
                    lambda p, section: guardrail_layout.insert_before_reminder(p, section)
                    if contract_layout
                    else f"{p}\n\n{section}",
                    mode=ask_user,
                )
            # C-45 (harness flag member_typed_report): a workflow member's
            # question to its supervisor (D-9, agent_ask.MEMBER_MODE_BOUND);
            # member is True only in a several-agent workflow.
            system_prompt = agent_ask.bind_member(
                tools,
                middleware,
                system_prompt,
                lambda p, section: guardrail_layout.insert_before_reminder(p, section)
                if contract_layout
                else f"{p}\n\n{section}",
                member=bool(member),
            )

            # C-32: the builder's objective last (a no-op with the flag off).
            system_prompt = guardrail_layout.objective_last(system_prompt, layout_objective)
            # Create agent
            agent = create_agent(
                model=agent_llm,
                # C-17: the platform note's tool name is reserved.
                tools=platform_notes.without_reserved_tools(tools),
                system_prompt=system_prompt,
                # Re-review R17: with notes as tool results, a reply made with
                # no tools bound is marked for every note sender (last, so it
                # sees the tools the call is really made with).
                # C-45: the tool collector wraps tool calls only, so its place
                # among the model-call wrappers changes nothing.
                middleware=_with_spend_count(
                    _with_tool_collector(
                        platform_notes.with_no_tools_mark(middleware)
                        if notes_as_tool_results
                        else middleware,
                        member,
                    ),
                    member,
                ),
                name=graph_name,
            )
            # C-12: the turn builds the response object from plain text.
            agent.aos_plain_text_reply = plain_reply
            # C-136: tools picked per model call differ between parallel
            # hand-offs, so a hand-off has no shared prefix to wait for.
            agent.per_call_tools = retrieval is not None
            # Never log the composed prompt: it can carry sensitive content.
            return agent

        except Exception as e:
            logger.exception(
                f"Failed to load agent {agent_config.get('agent_name')}: {e}"
            )
            raise


class MCPClientManager:
    """Manages MCP client initialization"""

    @staticmethod
    def _server_configs(mcp_login_token: str | None = None) -> dict[str, Any]:
        """Server config map, with the caller's credential per server auth mode.

        First-party (``platform``) servers authenticate every tool call against
        the platform session presented in the ``login-token`` header; the
        token is per-user-session, so it is merged here rather than baked into
        MCP_CONFIG at export time. ``static`` servers get their exported
        headers only, and an on-behalf-of server gets a bearer the platform
        mints for this user -- see ``src/utility/mcp_auth.py``.
        May block on HTTP for that last kind; async callers use
        ``client_for_token_async``.
        """
        return mcp_auth.server_configs(MCP_CONFIG, mcp_login_token)

    @staticmethod
    def initialize_mcp_client() -> MultiServerMCPClient | None:
        """Initialize MCP client with servers from config"""
        try:
            if not MCP_CONFIG:
                logger.warning("No MCP servers configured")
                return None

            mcp_json = MCPClientManager._server_configs()
            if mcp_json:
                logger.info(f"Initializing MCP client with {len(mcp_json)} servers")
                return MultiServerMCPClient(mcp_json)
            return None
        except Exception as e:
            logger.exception(f"Failed to initialize MCP client: {e}")
            return None

    @staticmethod
    def _build_client_for_token(
        mcp_login_token: str | None,
    ) -> MultiServerMCPClient | None:
        """Synchronous body of ``client_for_token``; may block on HTTP."""
        if not mcp_login_token:
            return mcp_client
        try:
            mcp_json = MCPClientManager._server_configs(mcp_login_token)
            if not mcp_json:
                return None
            return MultiServerMCPClient(mcp_json)
        except Exception as e:
            logger.exception(f"Failed to build session MCP client: {e}")
            # The unauthenticated client, not None: agent loading proceeds and
            # the MCP layer decides — identical failure surface to today.
            return mcp_client

    @staticmethod
    async def client_for_token(
        mcp_login_token: str | None,
    ) -> MultiServerMCPClient | None:
        """MCP client that authenticates as the calling user's session.

        Without a token (local app logins, or a launch that predates the
        platform issuing MCP credentials) the unauthenticated global client is
        returned — the MCP servers then deny tool access, which is the intended
        outcome: only sessions launched from AgentOS carry MCP access.

        Built off the event loop: an on-behalf-of server means a blocking HTTP
        round trip to the platform for this user's token, and a
        request handler must not freeze every other session for it.
        """
        return await asyncio.to_thread(
            MCPClientManager._build_client_for_token, mcp_login_token
        )


# Global MCP client
mcp_client = MCPClientManager.initialize_mcp_client()


def get_db() -> Generator[Session, None, None]:
    """Get database session.

    MUST yield, not return: FastAPI only runs teardown for generator
    dependencies. A plain `return` leaves the Session open for the life of the
    process, and because the engine is autocommit=False the first SELECT opens a
    transaction that is never committed - the connection then sits
    `idle in transaction` forever, holding locks that block later DDL (e.g. the
    ALTER TABLE run at startup) and exhausting max_connections.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class SSEChatRequest(BaseModel):
    """Request body for standalone SSE chat POST endpoint."""

    template_id: int | None = None
    event_id: int | None = None
    project_id: int | None = None
    user_id: int = 1
    query: str
    workspace_id: int | None = None
    category_id: int | None = None
    # Set when the user sends a message an artifact page proposed (ui/message):
    # {"artifact_id", "version", "data"}. Recorded as a 'message' interaction
    # and given to this turn's artifact context (contract §3).
    artifact_ref: dict[str, Any] | None = None
    # "off": this turn reads and writes no long-term memory (incognito);
    # any other value is ignored (src/utility/memory_policy.py).
    memory: str | None = None


class LoginRequest(BaseModel):
    identifier: str
    password: str


class LoginResponse(BaseModel):
    status: str
    access_token: str
    token_type: str = "bearer"
    user: dict[str, Any]
    data: dict[str, Any] | None = None


class ExternalSessionRequest(BaseModel):
    """Body of POST /sessions. The token may travel here or in X-App-Token."""

    app_token: str | None = None
    # Free-text label for the calling system, kept on the session for logs.
    client_name: str | None = None
    # No longer accepted: naming a user by email let anyone holding the app
    # token act as anyone. Kept only to refuse it with a pointer to
    # POST /sessions/token, where Microsoft or the user's own AgentOS sign-in
    # vouches for the user.
    user: str | None = None


class WorkspaceCreateRequest(BaseModel):
    name: str
    template_id: int
    project_id: int
    description: str | None = None


class WorkspaceUpdateRequest(BaseModel):
    name: str | None = None
    description: str | None = None
    is_active: bool | None = None


class WorkspaceContextUpdateRequest(BaseModel):
    context: dict[str, Any]


def get_redis_url() -> str:
    from src.db.redis_connection import redis_url

    return redis_url(REDIS_HOST, REDIS_PORT, REDIS_DB)


def _session_token(request: Request) -> str:
    """This app's session token from the request, or ''.

    Order: this app's own cookie, then the legacy cookie name, then the
    Authorization header. The legacy cookie name is tried before the header but
    after the app's own, because on a path-routed app it also matches the
    platform's cookie, which would fail verification against this app's key.

    f098: the Authorization header used to be checked FIRST. An HttpOnly
    SameSite=Lax cookie carrying the same token already existed -- a cookie-only
    design was half-built -- but Bearer-first meant the JS-readable copy in
    sessionStorage won, so any XSS upgraded from same-origin session-riding to a
    fully portable, refreshable credential usable from anywhere. Preferring the
    cookie makes the HttpOnly copy the one that counts; the header stays
    supported for non-browser clients that have no cookie jar.
    """
    cookie_token = request.cookies.get(APP_COOKIE_NAME) or request.cookies.get(
        LEGACY_COOKIE_NAME, ""
    )
    if cookie_token:
        return cookie_token

    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header.split(" ", 1)[1].strip()
        if token:
            return token
    return ""


def get_current_user(request: Request) -> dict[str, Any]:
    token = _session_token(request)
    payload = verify_access_token(token) if token else {}
    if not payload.get("user_id"):
        raise HTTPException(status_code=401, detail="User ID not found in token")
    return payload


def _workspace_to_dict(workspace: Workspace) -> dict[str, Any]:
    return {
        "id": workspace.id,
        "user_id": workspace.user_id,
        "project_id": workspace.project_id,
        "app_id": getattr(workspace, "app_id", workspace.template_id),
        "template_id": workspace.template_id,
        "event_id": workspace.event_id,
        "name": workspace.name,
        "description": workspace.description,
        "context": workspace.context,
        "launch_url": None,
        "is_active": workspace.is_active,
        "created_at": (
            workspace.created_at.isoformat() if workspace.created_at else None
        ),
        "updated_at": (
            workspace.updated_at.isoformat() if workspace.updated_at else None
        ),
    }


# ==================== Authentication API Endpoints ====================


#: A real hash of a value nobody can submit, so an unknown username costs the
#: same password-verification time an existing one does.
_TIMING_EQUALISER_HASH = hash_password("standalone-login-timing-equaliser")


@app.post(
    "/api/v1/agent/builder/auth/login",
    responses={401: {"description": "Unauthorized"}},
)
@app.post(
    "/api/v1/auth/login",
    responses={401: {"description": "Unauthorized"}},
)
@app.post(
    "/auth/login",
    responses={401: {"description": "Unauthorized"}},
)
async def login(
    request: LoginRequest,
    response: Response,
    db: Annotated[Session, Depends(get_db)],
) -> LoginResponse:
    """Authenticate against the standalone app's local user table."""
    user = (
        db.query(AppUser)
        .filter(
            or_(
                AppUser.username == request.identifier,
                AppUser.email == request.identifier,
            )
        )
        .first()
    )
    # Short-circuiting on `not user` returned before any hashing, so an unknown
    # username answered in ~1ms and a real one in ~100ms — the response time
    # alone sorted a wordlist into real and fake accounts, which is the platform
    # login's finding 5 in a second place. Hash unconditionally against a
    # stand-in so both cost the same; the message was already generic.
    password_ok = verify_password(
        request.password,
        user.password_hash if user else _TIMING_EQUALISER_HASH,
    )
    if not user or not user.is_active or not password_ok:
        raise HTTPException(
            status_code=401, detail="Invalid username or password"
        )

    token = create_access_token(
        {
            "user_id": user.id,
            "username": user.username,
            # f108: stamp the original sign-in time so the refresh chain has an
            # absolute ceiling it cannot slide past.
            "auth_time": int(time.time()),
        }
    )
    user_data = {
        "user_id": user.id,
        "username": user.username,
        "email": user.email,
        "full_name": user.full_name,
        "project_id": APP_CONFIG["metadata"]["original_project_id"],
        "template_id": APP_CONFIG["metadata"]["original_template_id"],
        "role": "Admin",
    }
    # Header name is unchanged — the SPA reads it — only the COOKIE is renamed.
    response.headers["login-token"] = token
    response.set_cookie(
        key=APP_COOKIE_NAME,
        value=token,
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax",
        path=COOKIE_PATH,
    )
    return LoginResponse(
        status="success",
        access_token=token,
        user=user_data,
        data=user_data,
    )


@app.get("/api/v1/auth/csrf")
@app.get("/api/v1/agent/builder/auth/csrf")
@app.get("/auth/csrf")
async def csrf_token() -> dict[str, str]:
    return {"csrf_token": "standalone-csrf-token"}


def _set_login_cookie(response: Response, token: str) -> None:
    response.headers["login-token"] = token
    response.headers["x-csrf-token"] = "standalone-csrf-token"
    response.set_cookie(
        key=APP_COOKIE_NAME,
        value=token,
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax",
        path=COOKIE_PATH,
    )


def _replicate_mcp_session(
    session_handle: str, session_record: dict[str, Any] | None
) -> None:
    """Store a platform-issued MCP session in this cluster's local Redis."""
    if not session_record:
        logger.warning(
            "Launch payload has no MCP session record; target-cluster MCP "
            "authentication may be unavailable with an older platform backend."
        )
        return

    signed_token = session_record.get("token")
    try:
        ttl_seconds = int(session_record.get("ttl_seconds", 0))
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=502, detail="Launch session has an invalid MCP session TTL"
        ) from exc
    if not isinstance(signed_token, str) or not signed_token or ttl_seconds <= 0:
        raise HTTPException(
            status_code=502, detail="Launch session has an invalid MCP session record"
        )

    try:
        target_redis = redis.Redis(
            host=MCP_SESSION_REDIS_HOST,
            port=MCP_SESSION_REDIS_PORT,
            db=MCP_SESSION_REDIS_DB,
            username=MCP_SESSION_REDIS_USERNAME,
            password=MCP_SESSION_REDIS_PASSWORD,
            ssl=MCP_SESSION_REDIS_TLS,
            socket_connect_timeout=3,
            socket_timeout=3,
        )
        pipeline = target_redis.pipeline(transaction=True)
        pipeline.hset(session_handle, "token", signed_token)
        pipeline.expire(session_handle, ttl_seconds)
        pipeline.execute()
    except redis.RedisError as exc:
        logger.exception("Could not replicate the MCP session to target Redis")
        raise HTTPException(
            status_code=502,
            detail="Target-cluster MCP authentication is temporarily unavailable",
        ) from exc


def _provision_launch_user(claims: dict[str, Any]) -> None:
    """Give the launching platform user a row in THIS app's own database.

    ``_user_is_active`` -- the f108 gate on every token refresh -- looks the
    caller up by primary key in this app's ``AppUser`` table and returns False
    when the row is absent. The app never created those rows itself: they
    arrived from the platform copying its user table into the app's database at
    deploy time.

    That copy only ever worked while the platform and the app resolved
    ``postgres.aos-infra.svc.cluster.local`` to the same server. Deployed into a
    different cluster the name means the *target* cluster's Postgres, so the
    users landed in a database the app never opens, and the first refresh
    signed the user out with "Account is no longer active". Provisioning here
    removes the cross-cluster write: the app has already verified this platform
    token, and it is the only party that can reach its own database.

    Never raises. A launch that cannot write this row still signs the user in --
    the session simply expires at its first refresh instead of lasting -- because
    failing the launch outright is a worse outcome than a shortened session, and
    launch is the only way into these apps.

    The row is password-less by construction: ``password_hash`` stays NULL and
    ``verify_password`` rejects a NULL hash, so a platform identity can never be
    used against the local username/password form. Launch stays the only way in.
    """
    raw_user_id = claims.get("user_id")
    try:
        user_id = int(raw_user_id)
    except (TypeError, ValueError):
        logger.warning(
            "Launch payload user_id %r is not an integer; skipping local "
            "account provisioning",
            raw_user_id,
        )
        return

    session = SessionLocal()
    try:
        username = (claims.get("username") or "").strip() or f"user-{user_id}"
        email = (claims.get("email") or "").strip() or None

        existing = session.query(AppUser).filter(AppUser.id == user_id).first()
        if existing:
            # Refresh what the platform is authoritative for, and re-enable:
            # the platform just authenticated them, so a stale is_active=False
            # here would lock out someone the platform considers current.
            existing.email = email or existing.email
            existing.is_active = True
            session.commit()
            return

        # `username` is UNIQUE. A local account may already hold this name --
        # a seeded admin most obviously -- and it is not the same person, so
        # take a distinct name rather than colliding or hijacking that row.
        clash = (
            session.query(AppUser)
            .filter(AppUser.username == username, AppUser.id != user_id)
            .first()
        )
        if clash:
            username = f"{username}-{user_id}"

        session.add(
            AppUser(
                id=user_id,
                username=username,
                email=email,
                full_name=(claims.get("username") or None),
                password_hash=None,
                is_active=True,
            )
        )
        session.commit()
        logger.info(
            "Provisioned local account for platform user %s (username=%r)",
            user_id,
            username,
        )
    except Exception:
        session.rollback()
        logger.exception(
            "Could not provision a local account for platform user %s; this "
            "session will work until its first refresh",
            user_id,
        )
    finally:
        session.close()


def _standalone_launch_payload(agentos_payload: dict[str, Any]) -> dict[str, Any]:
    source = agentos_payload.get("data") or agentos_payload
    user_id = source.get("user_id")
    if user_id is None:
        raise HTTPException(status_code=502, detail="Launch session missing user_id")

    token_payload = {
        "user_id": user_id,
        "username": source.get("username") or "launch-user",
        "email": source.get("email") or "",
        "role": source.get("role") or "User",
        "project_id": source.get("project_id")
        or APP_CONFIG["metadata"]["original_project_id"],
        "template_id": source.get("template_id")
        or APP_CONFIG["metadata"]["original_template_id"],
        "workspace_id": source.get("workspace_id"),
        # Carried as a claim so the cookie-only server_consume flow can still
        # hand it to the SPA from /auth/session/bootstrap.
        "return_url": source.get("return_url"),
    }

    # Before the token is minted, not after: the refresh gate looks this row up
    # by user_id, so a session issued without it works exactly once.
    _provision_launch_user(token_payload)

    # The platform issues an MCP session credential alongside the launch
    # payload (`mcp_login_token`; older platforms send only `login_token`,
    # which works the same but expires sooner). First-party MCP servers now
    # require it on every tool call. It rides INSIDE the app session token as
    # an encrypted claim — the session token is browser-readable, so the raw
    # platform handle must never appear in it, nor in this endpoint's response.
    # Sessions from the app's LOCAL login never get this claim: local users
    # did not authenticate with AgentOS, so their MCP calls are denied
    # platform-side. Launching from AgentOS is what grants MCP access.
    claims = dict(token_payload)
    # The platform's product-event session for this launch: the app's chat
    # events are filed under it (telemetry_relay), not a per-day pseudo one.
    telemetry_session_id = source.get("telemetry_session_id")
    if telemetry_session_id:
        claims["telemetry_session_id"] = str(telemetry_session_id)[:128]
    platform_mcp_token = source.get("mcp_login_token") or source.get("login_token") or ""
    if platform_mcp_token:
        _replicate_mcp_session(
            platform_mcp_token,
            source.get("mcp_session_record"),
        )
        encrypted = encrypt_mcp_token(platform_mcp_token)
        if encrypted:
            claims["mcp_tok"] = encrypted
        if not source.get("mcp_login_token"):
            logger.warning(
                "Launch payload had no mcp_login_token (older platform?); "
                "using the launch session token for MCP access — it expires "
                "on the platform's session timeout rather than the app's."
            )
    else:
        logger.warning(
            "Launch payload carried no platform token; MCP tool calls from "
            "this session will be denied by the MCP servers."
        )

    # f108: platform-bridged sessions get the same absolute ceiling as local
    # logins; without an auth_time the refresh chain would be unbounded.
    claims = {**claims, "auth_time": int(time.time())}
    local_token = create_access_token(claims)
    return {
        "login_token": local_token,
        "csrf_token": "standalone-csrf-token",
        **token_payload,
    }


_LAUNCH_SESSION_PATH = "/api/v1/agent/builder/auth/launch/session/"
_LAUNCH_ACCESS_PATH = "/api/v1/agent/builder/auth/launch/access"
_DATASOURCE_ACCESS_CODE = "datasource_access_required"

# Verdicts of the platform's access check, keyed by (user_id, template_id,
# platform session fingerprint): (allowed, detail, checked_at). A share revoked
# on the platform stops this app within PLATFORM_ACCESS_RECHECK_SECONDS, not at
# the next launch; the check itself is one small GET per window per session.
#
# The platform session is part of the key because the platform's answer is
# about that session as much as about the user: a 401 means "this handle is
# gone". Keyed by user alone, one stale tab's 401 was replayed to the same
# user's fresh launch - a valid session told it had expired, without the
# platform being asked - until the window ran out.
_platform_access_cache: dict[tuple[str, str, str], tuple[bool, Any, float]] = {}

# Verdicts are kept this long after they were last checked, so the "last
# verdict stands" rule still has one to stand on during a platform outage
# (the app's own sessions last a day), then dropped: every launch adds a key.
_PLATFORM_ACCESS_CACHE_RETENTION_SECONDS = 24 * 3600


def _platform_access_recheck_seconds() -> int:
    raw = os.getenv("PLATFORM_ACCESS_RECHECK_SECONDS", "300").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 300


def _platform_access_key(
    session_payload: dict[str, Any], template_id: Any, platform_token: str
) -> tuple[str, str, str]:
    """Cache key for one platform session's verdict on one app.

    A fingerprint, not the handle itself: the handle is a live platform
    credential and has no business sitting in a long-lived dict.
    """
    fingerprint = hashlib.sha256(platform_token.encode("utf-8")).hexdigest()
    return (
        str((session_payload or {}).get("user_id")),
        str(template_id),
        fingerprint,
    )


def _remember_platform_access(
    key: tuple[str, str, str], allowed: bool, detail: Any, now: float
) -> None:
    _platform_access_cache[key] = (allowed, detail, now)
    cutoff = now - max(
        _PLATFORM_ACCESS_CACHE_RETENTION_SECONDS, _platform_access_recheck_seconds()
    )
    for stale in [k for k, v in _platform_access_cache.items() if v[2] < cutoff]:
        _platform_access_cache.pop(stale, None)


def _platform_verify_ssl() -> Any:
    verify_ssl_setting = (
        os.getenv("APP_LAUNCH_UPSTREAM_VERIFY_SSL", "true").strip().lower()
    )
    ca_bundle = os.getenv("APP_LAUNCH_UPSTREAM_CA_BUNDLE", "").strip()
    return ca_bundle or verify_ssl_setting not in {"0", "false", "no", "off"}


async def _assert_platform_access(
    session_payload: dict[str, Any], template_id: Any
) -> None:
    """The person behind this session must still be allowed, on the platform,
    to run this app: every agent shared with them AND every datasource those
    agents bind (owner, admins, a named share, or an Entra group share).

    This app runs the agents on credentials baked into its bundle and has no
    AgentOS tables, so it asks the platform that launched it - the same
    question the launch exchange already answered once - with the platform
    session handle the launch left in the app session (``mcp_tok``). The
    answer is cached per platform session for PLATFORM_ACCESS_RECHECK_SECONDS.

    Fail-closed on a definitive answer (403: the structured refusal is passed
    through so the UI can name the datasources; 401: the platform session is
    gone, relaunch). On a transport failure the last verdict stands; with no
    verdict yet the turn proceeds (the launch passed the same gate moments
    ago) and the failure is logged.

    Sessions from the app's LOCAL login carry no platform handle: they never
    launched through AgentOS and are the exporter's own audience, so they are
    not checked here. Unpinned deployments (no AGENTOS_PLATFORM_BASE_URL)
    cannot ask and are not checked either; both cases are logged once per
    process so the deployment can see it.
    """
    platform_token = decrypt_mcp_token((session_payload or {}).get("mcp_tok") or "")
    if not platform_token:
        return
    base = _pinned_platform_base()
    if not base:
        if not getattr(_assert_platform_access, "_warned_unpinned", False):
            logger.warning(
                "AGENTOS_PLATFORM_BASE_URL is not set; per-turn platform access "
                "re-checks are disabled for launched sessions"
            )
            _assert_platform_access._warned_unpinned = True  # type: ignore[attr-defined]
        return

    key = _platform_access_key(session_payload, template_id, platform_token)
    now = time.time()
    cached = _platform_access_cache.get(key)
    if cached and now - cached[2] < _platform_access_recheck_seconds():
        allowed, detail, _ = cached
        if not allowed:
            raise HTTPException(status_code=403, detail=detail)
        return

    try:
        async with httpx.AsyncClient(
            timeout=10.0, verify=_platform_verify_ssl(), follow_redirects=False
        ) as client:
            upstream = await client.get(
                f"{base}{_LAUNCH_ACCESS_PATH}",
                params={"template_id": template_id},
                cookies={"login-token": platform_token},
            )
    except httpx.HTTPError as exc:
        logger.warning("Platform access re-check unreachable: %s", exc)
        if cached and not cached[0]:
            raise HTTPException(status_code=403, detail=cached[1]) from exc
        return

    if upstream.status_code == 200:
        _remember_platform_access(key, True, None, now)
        return
    if upstream.status_code in (401, 403):
        try:
            detail = upstream.json().get("detail")
        except ValueError:
            detail = None
        if upstream.status_code == 401:
            detail = (
                "Your AgentOS session has expired. Close this app and launch it "
                "again from the AgentOS workspace."
            )
        elif not detail:
            detail = "You are no longer allowed to run this app."
        logger.warning(
            "[AUTHZ] platform refused user=%s template=%s: %s",
            key[0],
            key[1],
            detail if isinstance(detail, str) else (detail or {}).get("message"),
        )
        _remember_platform_access(key, False, detail, now)
        raise HTTPException(status_code=403, detail=detail)
    # Any other answer (5xx, an older platform without the route -> 404) is
    # not a decision: keep the last verdict, log once per window.
    logger.warning(
        "Platform access re-check answered %s for user=%s template=%s; keeping "
        "the previous verdict",
        upstream.status_code,
        key[0],
        key[1],
    )
    if cached and not cached[0]:
        raise HTTPException(status_code=403, detail=cached[1])
    _remember_platform_access(key, True, None, now)



def _pinned_platform_base() -> str:
    """Platform base URL pinned at deploy time.

    When set, launch codes are only ever exchanged against this host and any
    browser-supplied upstream URL is reduced to its launch code — a crafted
    upstream pointing at an attacker server can no longer mint a session.
    """
    return os.getenv("AGENTOS_PLATFORM_BASE_URL", "").strip().rstrip("/")


def _resolve_launch_upstream(launch_code: str, upstream: str | None) -> str:
    pinned_base = _pinned_platform_base()
    if pinned_base:
        return f"{pinned_base}{_LAUNCH_SESSION_PATH}{launch_code}"

    # f092: the legacy branch below validated a BROWSER-SUPPLIED upstream with
    # only an http(s) prefix and a SUBSTRING check, so
    # https://attacker.example/api/v1/agent/builder/auth/launch/session/x passed.
    # The app then fetched that URL and minted a REAL locally-signed token from
    # whatever user_id and role the attacker's JSON returned -- unauthenticated
    # session minting with an arbitrary role, on a customer-facing app. The
    # pinning mitigation failed open by construction: _put_env drops empty
    # values, the template compose file never sets the pin, and direct-IP
    # deployments leave it blank deliberately.
    #
    # The newer consume_launch_redirect already hard-fails without the pin
    # (:1202-1207). Do the same here rather than trusting a caller-supplied
    # origin: an unpinned deployment cannot safely bridge a session at all.
    raise HTTPException(
        status_code=503,
        detail=(
            "AGENTOS_PLATFORM_BASE_URL is not configured. Launch sessions "
            "require a pinned platform base; a caller-supplied upstream is not "
            "accepted."
        ),
    )


async def _fetch_launch_session_payload(launch_code: str, upstream: str) -> dict[str, Any]:
    verify_ssl_setting = (
        os.getenv("APP_LAUNCH_UPSTREAM_VERIFY_SSL", "true").strip().lower()
    )
    ca_bundle = os.getenv("APP_LAUNCH_UPSTREAM_CA_BUNDLE", "").strip()
    verify_ssl: Any = ca_bundle or verify_ssl_setting not in {"0", "false", "no", "off"}

    if verify_ssl is False:
        logger.warning(
            "Launch session upstream SSL verification is disabled "
            "by APP_LAUNCH_UPSTREAM_VERIFY_SSL"
        )

    try:
        async with httpx.AsyncClient(
            timeout=15.0, verify=verify_ssl, follow_redirects=False
        ) as client:
            upstream_response = await client.get(upstream)
    except httpx.HTTPError as exc:
        logger.warning(
            "Launch session upstream failed for code %s: %s", launch_code, exc
        )
        raise HTTPException(
            status_code=502, detail="Failed to consume launch session"
        ) from exc

    if upstream_response.status_code >= 400:
        logger.warning(
            "Launch session upstream rejected code %s: %s",
            launch_code,
            upstream_response.text,
        )
        raise HTTPException(
            status_code=upstream_response.status_code,
            detail="Launch link is invalid or expired",
        )

    try:
        agentos_payload = upstream_response.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=502, detail="Launch session upstream returned invalid JSON"
        ) from exc

    return _standalone_launch_payload(agentos_payload)


@app.get(
    "/api/v1/agent/builder/auth/launch/session/{launch_code}",
    responses={
        400: {"description": "Invalid or missing launch session upstream"},
        502: {"description": "Failed to consume launch session upstream"},
    },
)
@app.get(
    "/api/v1/auth/launch/session/{launch_code}",
    responses={
        400: {"description": "Invalid or missing launch session upstream"},
        502: {"description": "Failed to consume launch session upstream"},
    },
)
@app.get(
    "/auth/launch/session/{launch_code}",
    responses={
        400: {"description": "Invalid or missing launch session upstream"},
        502: {"description": "Failed to consume launch session upstream"},
    },
)
async def consume_launch_session(
    launch_code: str,
    response: Response,
    upstream: Annotated[str | None, Query()] = None,
) -> dict[str, Any]:
    """Legacy query-param launch: SPA hands over the code it read from the URL."""
    resolved_upstream = _resolve_launch_upstream(launch_code, upstream)
    payload = await _fetch_launch_session_payload(launch_code, resolved_upstream)
    _set_login_cookie(response, payload["login_token"])
    return {"status": "success", "data": payload, **payload}


def _sanitize_next_path(next_path: str | None) -> str:
    r"""Only same-origin absolute paths survive; anything else falls back to /app/.

    f107: ``/\evil.com`` used to pass all three predicates -- it starts with
    "/", does not start with "//", and has no "://" -- and per the WHATWG URL
    spec every major browser normalises the backslash to a slash, so
    ``location.replace("/\evil.com")`` resolves as the protocol-relative
    ``//evil.com``. That is the textbook bypass of exactly the check the "//"
    test was there to perform, and it fired right after a genuine sign-in, which
    is the ideal position for a phishing hand-off.

    Backslashes are now rejected outright, along with control characters that
    browsers strip before parsing (``\t``, ``\n``, ``\r`` inside a URL are
    removed, which can reassemble a blocked prefix).
    """
    if not next_path:
        return "/app/"

    candidate = next_path
    if "\\" in candidate or any(ch in candidate for ch in "\t\n\r"):
        return "/app/"

    if (
        candidate.startswith("/")
        and not candidate.startswith("//")
        and "://" not in candidate.split("?", 1)[0]
    ):
        return candidate
    return "/app/"


# The bridge behaviour, served as a FILE rather than inlined into the page.
#
# `script-src 'self'` — the policy the platform gateway applies to every app
# path — allows a same-origin script file but blocks an inline <script>, and
# this app cannot loosen it from its own response: a browser enforces EVERY
# CSP delivered with a document, so the effective policy is their
# intersection and a second, more permissive one changes nothing. Hashing the
# script does not scale either: the destination used to be generated into the
# source, so the bytes — and the hash — differed for every deployment.
#
# Served as a file the body is byte-identical for every app, needs no gateway
# change, and survives the next policy revision.
_LAUNCH_BRIDGE_JS = """(function () {
  var script = document.currentScript;
  var next = (script && script.getAttribute("data-next")) || "/app/";
  var done = function () { window.location.replace(next); };
  // Relative to the DOCUMENT, not to this file: fetch() resolves against the
  // document base URL, which is the consume page
  // (<base>api/v1/agent/builder/auth/launch/consume/<code>), so `../../`
  // still lands on <base>api/v1/agent/builder/auth/ under either app layout.
  // The backend cannot build an absolute path here — nginx strips the app
  // base href before proxying, so it never sees which subpath it serves.
  fetch("../../session/bootstrap", { credentials: "same-origin" })
    .then(function (r) { return r.ok ? r.json() : null; })
    .then(function (body) {
      var p = (body && (body.data || body)) || null;
      if (!p || !p.login_token) { return; }
      sessionStorage.setItem("loginToken", p.login_token);
      sessionStorage.setItem("csrfToken", p.csrf_token || "");
      sessionStorage.setItem("user_id", String(p.user_id));
      sessionStorage.setItem("username", p.username || "");
      sessionStorage.setItem("user_type", p.role || "User");
      if (p.project_id !== null && p.project_id !== undefined) {
        sessionStorage.setItem("project_id", String(p.project_id));
      }
      if (p.template_id !== null && p.template_id !== undefined) {
        sessionStorage.setItem("template_id", String(p.template_id));
      }
      if (p.workspace_id !== null && p.workspace_id !== undefined) {
        sessionStorage.setItem("workspace_id", String(p.workspace_id));
      }
      if (p.return_url) {
        sessionStorage.setItem("returnUrl", p.return_url);
      }
      sessionStorage.setItem("permissions", JSON.stringify(
        { user_access: true, audits_reports: true, logout: true }));
    })
    .catch(function () {})
    .finally(done);
})();
"""


@app.get("/api/v1/agent/builder/auth/launch/bridge.js", include_in_schema=False)
@app.get("/api/v1/auth/launch/bridge.js", include_in_schema=False)
@app.get("/auth/launch/bridge.js", include_in_schema=False)
async def launch_bridge_script() -> Response:
    """The launch bridge's behaviour, as a script the CSP will actually run."""
    return Response(
        content=_LAUNCH_BRIDGE_JS,
        media_type="application/javascript",
        # Not cached: it is fetched once per launch, and a stale copy after a
        # backend upgrade would be a login failure nobody could reproduce.
        headers={"Cache-Control": "no-store"},
    )


def _launch_bridge_html(next_path: str) -> str:
    """Bridge page: seed sessionStorage from the cookie, then enter the app.

    The script is REFERENCED, never inlined — see ``_LAUNCH_BRIDGE_JS`` for
    why. The destination rides in a data attribute so the file stays constant.

    The src is *relative* on purpose. nginx strips the app base href before
    proxying (``location <base>api/`` -> ``proxy_pass .../api/``), so the
    backend cannot see whether it is serving ``/app/`` or ``/<app>/`` and
    cannot build an absolute path. Resolved against this page's own URL
    (``<base>api/v1/agent/builder/auth/launch/consume/<code>``), ``../``
    lands on ``<base>api/v1/agent/builder/auth/launch/`` under either layout.

    Navigation happens in `finally`: a failed bootstrap must still leave the
    user at the app (the cookie is set, so the SPA can recover) rather than
    stranded on a blank bridge page.
    """
    target = html_escape(next_path, quote=True)
    return f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Signing in…</title></head>
<body>
Signing in…
<script src="../bridge.js" data-next="{target}"></script>
</body>
</html>"""


@app.get(
    "/api/v1/agent/builder/auth/launch/consume/{launch_code}",
    responses={
        400: {"description": "Launch consume failed"},
        500: {"description": "AGENTOS_PLATFORM_BASE_URL is not configured"},
        502: {"description": "Failed to consume launch session upstream"},
    },
)
@app.get(
    "/api/v1/auth/launch/consume/{launch_code}",
    responses={
        400: {"description": "Launch consume failed"},
        500: {"description": "AGENTOS_PLATFORM_BASE_URL is not configured"},
        502: {"description": "Failed to consume launch session upstream"},
    },
)
@app.get(
    "/auth/launch/consume/{launch_code}",
    responses={
        400: {"description": "Launch consume failed"},
        500: {"description": "AGENTOS_PLATFORM_BASE_URL is not configured"},
        502: {"description": "Failed to consume launch session upstream"},
    },
)
async def consume_launch_redirect(
    launch_code: str,
    next_path: Annotated[str | None, Query(alias="next")] = None,
) -> HTMLResponse:
    """Server-side launch consume: the one-time code stays out of the SPA URL.

    Exchanges the code against the pinned platform base, sets the HttpOnly
    session cookie, then serves a bridge page that seeds sessionStorage and
    navigates to a clean app URL.

    Why a bridge page and not a bare 302: the app frontend ships as a *shared
    prebuilt image* that is versioned independently of this backend (the
    backend's source is re-copied on every app build; the frontend image is
    not). A 302 to a clean URL only logs the user in if the SPA knows to
    bootstrap from the cookie, so older frontends — which only understand
    ?agentos_launch_code — would land on /login instead. The bridge seeds the
    same sessionStorage keys every frontend version already reads, so the flow
    no longer depends on which frontend image an app was deployed with.

    The session is fetched over the just-set cookie rather than embedded here,
    so no credential appears in the URL *or* in this page's source.
    """
    if not _pinned_platform_base():
        # The platform only mints consume URLs for apps deployed with the
        # pinned base; reaching this without one is a deployment defect.
        raise HTTPException(
            status_code=500, detail="AGENTOS_PLATFORM_BASE_URL is not configured"
        )
    resolved_upstream = _resolve_launch_upstream(launch_code, None)
    payload = await _fetch_launch_session_payload(launch_code, resolved_upstream)
    response = HTMLResponse(content=_launch_bridge_html(_sanitize_next_path(next_path)))
    _set_login_cookie(response, payload["login_token"])
    return response


@app.get("/api/v1/agent/builder/auth/session/bootstrap")
@app.get("/api/v1/auth/session/bootstrap")
@app.get("/auth/session/bootstrap")
async def session_bootstrap(
    request: Request,
    token: Annotated[dict[str, Any], Depends(get_current_user)],
) -> dict[str, Any]:
    """Return the cookie-established session so the SPA can seed sessionStorage.

    Same-origin only, requires the HttpOnly login cookie (or auth header) set by
    the consume redirect — the browser URL never carries any credential.
    """
    raw_token = _session_token(request)
    data = {
        "login_token": raw_token,
        "csrf_token": "standalone-csrf-token",
        "user_id": token["user_id"],
        "username": token.get("username") or "",
        "email": token.get("email") or "",
        "role": token.get("role") or "User",
        "project_id": token.get("project_id")
        or APP_CONFIG["metadata"]["original_project_id"],
        "template_id": token.get("template_id")
        or APP_CONFIG["metadata"]["original_template_id"],
        "workspace_id": token.get("workspace_id"),
        "return_url": token.get("return_url"),
    }
    return {"status": "success", "data": data}


@app.get("/api/v1/auth/user")
@app.get("/api/v1/agent/builder/auth/user")
@app.get("/auth/user")
async def current_user(
    token: Annotated[dict[str, Any], Depends(get_current_user)] = None
) -> dict[str, Any]:
    return {
        "status": "success",
        "data": {
            "user_id": token["user_id"],
            "username": token.get("username", "admin"),
            "project_id": APP_CONFIG["metadata"]["original_project_id"],
            "template_id": APP_CONFIG["metadata"]["original_template_id"],
            "role": "Admin",
        },
    }


@app.post("/api/v1/auth/refresh")
@app.post("/api/v1/agent/builder/auth/refresh")
@app.post("/auth/refresh")
async def refresh_token(
    response: Response,
    token: Annotated[dict[str, Any], Depends(get_current_user)],
) -> dict[str, Any]:
    """Renew a session token, bounded by an absolute lifetime (f108).

    This used to mint a brand-new token carrying only user_id and username, with
    a fresh 24h exp on every call and no iat, jti or original-auth timestamp --
    sliding expiry with no ceiling. A stolen cookie or bearer token refreshed
    once a day was valid forever, and since verification is signature+exp only
    and the handler never consults the user table, a deleted or disabled
    account's token kept renewing. Every victim recovery path failed.

    The original authentication time now rides in the token and is carried
    forward, so the chain cannot outlive APP_SESSION_MAX_LIFETIME_SECONDS. The
    user is also re-checked, so deactivation ends the chain.
    """
    auth_time = int(token.get("auth_time") or 0)
    if auth_time and (int(time.time()) - auth_time) > _SESSION_MAX_LIFETIME_SECONDS:
        raise HTTPException(
            status_code=401,
            detail="Session has reached its maximum lifetime; sign in again",
        )

    if not _user_is_active(token.get("user_id")):
        raise HTTPException(status_code=401, detail="Account is no longer active")

    refreshed_claims = {
        "user_id": token["user_id"],
        "username": token.get("username", "admin"),
        # Preserve the original sign-in time across the whole chain.
        "auth_time": auth_time or int(time.time()),
    }
    if token.get("telemetry_session_id"):
        refreshed_claims["telemetry_session_id"] = token["telemetry_session_id"]
    refreshed = create_access_token(refreshed_claims)
    response.headers["login-token"] = refreshed
    response.set_cookie(
        APP_COOKIE_NAME,
        refreshed,
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax",
        path=COOKIE_PATH,
    )
    return {"status": "success", "access_token": refreshed}


@app.post("/api/v1/auth/logout")
@app.post("/api/v1/agent/builder/auth/logout")
@app.post("/auth/logout")
async def logout(response: Response) -> dict[str, str]:
    response.delete_cookie(APP_COOKIE_NAME, path=COOKIE_PATH)
    # Also clear a cookie left by a pre-rename build of this app, or logout
    # would appear to succeed while the legacy fallback still authenticates.
    response.delete_cookie(LEGACY_COOKIE_NAME, path=COOKIE_PATH)
    return {"status": "success", "message": "Logged out successfully"}


# ==================== External integration sessions ====================
#
# The second handshake. The first (launch codes above) lets a person who is
# signed in to AgentOS open this app; it needs the platform on both ends. A
# system OUTSIDE AgentOS has no platform session to bridge, so it presents the
# app's own API token instead - issued once per deploy by the platform, handed
# to the workflow owner alone, and known to this app only as a SHA-256 hash in
# APP_ACCESS_TOKEN_HASH (see src/utility/app_token.py). A valid token buys an
# ordinary session token: the same signed blob every other endpoint already
# accepts as ``Authorization: Bearer``, so nothing below this section changes.
#
# What such a session is NOT: a platform identity. It carries no ``mcp_tok``
# claim, exactly like a local username/password login, so first-party MCP
# servers that require the platform credential deny its tool calls, and the
# per-turn platform access re-check does not apply to it.
#
# Unless the caller names a user (``user``: their AgentOS email). Then the app
# asks the platform, with the same token, for that user's session; the
# platform runs the launch's access check on them and answers with the
# launch's MCP credential, so the session is a launch session in all but how
# it started - the user's own identity, ``mcp_tok``, the per-turn re-check,
# and on-behalf-of MCP servers acting as them.

#: Local account every external-integration session runs as. Password-less by
#: construction, like platform-provisioned users: the app token is the only
#: way into it.
_EXTERNAL_SESSION_USERNAME = "external-integration"
_EXTERNAL_SESSION_ROLE = "Integration"
#: Fixed, reserved primary key for that account. The users table holds both
#: autoincrement rows (the seeded admin) and rows inserted under explicit
#: platform ids (_provision_launch_user), and a Postgres sequence never
#: advances past an explicit insert - so an autoincremented id here could
#: collide with a platform user's, or be claimed by one later and hand that
#: person the integration's events. Far above any platform id, well inside
#: INTEGER.
_EXTERNAL_SESSION_USER_ID = 2_000_000_000
_EXTERNAL_SESSION_TTL_SECONDS = int(
    os.getenv("APP_EXTERNAL_SESSION_TTL_SECONDS", "86400")
)
_APP_TOKEN_HEADER = "x-app-token"

#: What an external integration is told about on POST /sessions.
#:
#: Deliberately NOT every route the app registers. A caller that has just
#: exchanged its token wants the handful of calls that make up the job -- open
#: a workspace, ask a question, follow the answer, read the history back -- not
#: the login and launch handshakes it will never use, nor the token exchange it
#: has already completed. The full surface stays discoverable through OpenAPI
#: for anyone who needs it.
#:
#: Paths are given as this app sees them, WITHOUT the deployment's base path:
#: nginx strips that before proxying, so the app genuinely cannot know whether
#: it is served at /app/ or /deployment-180/. The caller joins them to the same
#: base it just called /sessions on, which ``base_hint`` says in words.
#:
#: Kept in step with the real routes by test_standalone_external_sessions.py,
#: which fails if any path or method here is not registered on the app.
_EXTERNAL_API_CATALOGUE: list[dict[str, Any]] = [
    {
        "name": "create_workspace",
        "method": "POST",
        "path": "/api/v1/agent/builder/workspace/create",
        "description": (
            "Create a workspace to group a conversation under. Optional: chat "
            "works without one."
        ),
        "body": {
            "required": ["name", "project_id", "template_id"],
            "optional": ["description"],
            "hint": "project_id and template_id are returned in data above.",
        },
    },
    {
        "name": "list_workspaces",
        "method": "GET",
        "path": "/api/v1/agent/builder/workspace/list",
        "description": "Workspaces belonging to this session's user.",
        "query": {"optional": ["project_id", "app_id", "is_active", "limit", "offset"]},
    },
    {
        "name": "send_message",
        "method": "POST",
        "path": "/api/v1/agent/builder/templates/sse/chat",
        "description": (
            "Ask the agent something. Answers with the event_id of the "
            "conversation; omit event_id to start a new one, pass it to "
            "continue. The agent replies in the background -- follow it with "
            "stream_answer, or poll chat_history."
        ),
        "body": {
            "required": ["query"],
            "optional": ["event_id", "workspace_id", "category_id"],
            "hint": "user_id is taken from the session and ignored in the body.",
        },
    },
    {
        "name": "stream_answer",
        "method": "GET",
        "path": "/api/v1/agent/builder/templates/sse/chat",
        "description": (
            "Server-sent events for one conversation as the answer is produced. "
            "Send Accept: text/event-stream. Frames: token, tool_start, "
            "tool_end, done, error."
        ),
        "query": {
            "required": ["event_id"],
            "optional": ["replay"],
            "hint": "replay=true resends buffered frames so a reconnect catches up.",
        },
    },
    {
        "name": "chat_history",
        "method": "GET",
        "path": "/api/v1/agent/builder/events/{event_id}/chats",
        "description": (
            "Messages of one conversation, oldest first. The agent's reply is "
            "the row whose username is 'Agent', with the text at "
            "message.text_response.data."
        ),
        "query": {"optional": ["limit", "offset", "user_id"]},
    },
    {
        "name": "list_conversations",
        "method": "GET",
        "path": "/api/v1/agent/builder/events/list",
        "description": "Conversations this session can see, newest first.",
        "query": {
            "optional": [
                "project_id",
                "user_id",
                "limit",
                "offset",
                "event_id",
                "status",
                "priority",
            ]
        },
    },
    {
        "name": "refresh_session",
        "method": "POST",
        "path": "/api/v1/auth/refresh",
        "description": (
            "Renew this session before expires_at, bounded by the app's "
            "absolute session lifetime. Presenting the app token again also "
            "works and starts a fresh session."
        ),
    },
]


def _external_api_catalogue() -> dict[str, Any]:
    """The catalogue as it is returned, with the notes a caller needs."""
    return {
        "auth": {
            "header": "Authorization: Bearer <access_token>",
            "note": (
                "Every endpoint below takes the session token from POST /sessions "
                "or POST /sessions/token."
            ),
        },
        "base_hint": (
            "Paths are relative to this app's base URL -- the same one you "
            "called /sessions on."
        ),
        "endpoints": _EXTERNAL_API_CATALOGUE,
    }


def _presented_app_token(request: Request, body: ExternalSessionRequest | None) -> str:
    """The token from the X-App-Token header, else from the JSON body."""
    header = (request.headers.get(_APP_TOKEN_HEADER) or "").strip()
    if header:
        return header
    return ((body.app_token if body else None) or "").strip()


def _provision_external_session_user() -> int:
    """The id of this app's external-integration account, creating it on first use.

    One row per deployment, shared by every external session: the callers are
    systems, not people, and what the row exists for is the checks that key on
    ``user_id`` - ``_user_is_active`` on refresh and the per-user ownership of
    events and chats - not to tell integrations apart (``client_name`` on the
    session does that in the logs).
    """
    session = SessionLocal()
    try:
        user = (
            session.query(AppUser)
            .filter(
                or_(
                    AppUser.id == _EXTERNAL_SESSION_USER_ID,
                    AppUser.username == _EXTERNAL_SESSION_USERNAME,
                )
            )
            .first()
        )
        if user is None:
            user = AppUser(
                id=_EXTERNAL_SESSION_USER_ID,
                username=_EXTERNAL_SESSION_USERNAME,
                email=None,
                full_name="External integration",
                password_hash=None,
                is_active=True,
            )
            session.add(user)
            session.commit()
            session.refresh(user)
            logger.info("Provisioned the external-integration account")
        elif not user.is_active:
            # Only the app token admits this account, and a deploy rotates
            # that; a stale is_active=False here would lock integrations out.
            user.is_active = True
            session.commit()
        return int(user.id)
    except Exception as exc:
        session.rollback()
        logger.exception("Could not provision the external-integration account")
        raise HTTPException(
            status_code=503,
            detail="External sessions are temporarily unavailable",
        ) from exc
    finally:
        session.close()


#: A user session is a launch session (``_standalone_launch_payload``), so it
#: lasts what ``create_access_token`` gives one by default.
_USER_SESSION_TTL_SECONDS = 86400

#: The grants POST /sessions/token takes: OAuth 2.0 Token Exchange (RFC 8693)
#: for a Microsoft token, and the authorization code a sign-in redirect brought
#: back (RFC 6749 + PKCE, RFC 7636).
_TOKEN_EXCHANGE_GRANT = "urn:ietf:params:oauth:grant-type:token-exchange"
_AUTHORIZATION_CODE_GRANT = "authorization_code"
_ISSUED_TOKEN_TYPE = "urn:ietf:params:oauth:token-type:access_token"
#: subject_token_type values accepted: an Entra access token is both.
_SUBJECT_TOKEN_TYPES = {
    "urn:ietf:params:oauth:token-type:access_token",
    "urn:ietf:params:oauth:token-type:jwt",
}


async def _platform_user_session(
    app_token: str, path: str, fields: dict[str, str]
) -> dict[str, Any]:
    """The platform's session for a user, for the app's API token.

    ``path`` is the platform's token exchange (``fields``: the Microsoft
    token) or its code exchange (``fields``: the sign-in code, its PKCE
    verifier and redirect URL). Either way the platform checks the API token
    against the workflow's current deployment, finds the user - the one the
    Microsoft token names, or the one who approved the sign-in - and runs the
    same access check as a launch (the workflow's Entra groups and every
    agent and datasource under it). Its answer is the launch's MCP credential
    for that user, with the user's company sign-in attached so on-behalf-of
    MCP servers act as them.
    """
    base = _pinned_platform_base()
    if not base:
        raise HTTPException(
            status_code=503,
            detail=(
                "User sessions need AGENTOS_PLATFORM_BASE_URL; redeploy this "
                "app from AgentOS"
            ),
        )
    try:
        async with httpx.AsyncClient(
            timeout=20.0, verify=_platform_verify_ssl(), follow_redirects=False
        ) as client:
            response = await client.post(
                f"{base}{path}",
                headers={"X-App-Token": app_token},
                json={
                    "template_id": APP_CONFIG["metadata"]["original_template_id"],
                    **fields,
                },
            )
    except httpx.HTTPError as exc:
        logger.warning("Platform user-session request failed: %s", exc)
        raise HTTPException(
            status_code=503, detail="AgentOS is not reachable; try again"
        ) from exc
    if response.status_code in (401, 403):
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = None
        raise HTTPException(
            status_code=response.status_code,
            detail=detail or "Not allowed to open a session for this user",
        )
    if response.status_code != 200:
        logger.warning(
            "Platform user-session request answered %s: %s",
            response.status_code,
            response.text[:200],
        )
        raise HTTPException(
            status_code=502, detail="AgentOS could not open a session for this user"
        )
    data = (response.json() or {}).get("data") or {}
    if not data.get("mcp_login_token") or data.get("user_id") is None:
        raise HTTPException(
            status_code=502, detail="AgentOS returned no session for this user"
        )
    return data


async def _platform_token_exchange(app_token: str, subject_token: str) -> dict[str, Any]:
    """The platform's session for the user ``subject_token`` (a Microsoft token) names."""
    return await _platform_user_session(
        app_token, _TOKEN_EXCHANGE_PATH, {"subject_token": subject_token}
    )


async def _platform_code_exchange(
    app_token: str, code: str, code_verifier: str, redirect_uri: str
) -> dict[str, Any]:
    """The platform's session for the user who approved the sign-in ``code`` came from."""
    return await _platform_user_session(
        app_token,
        _CODE_EXCHANGE_PATH,
        {"code": code, "code_verifier": code_verifier, "redirect_uri": redirect_uri},
    )


async def _open_user_session(
    request: Request, data: dict[str, Any], client_name: str
) -> dict[str, Any]:
    """A session that IS the user the platform answered for (POST /sessions/token).

    Built from the platform's answer exactly like a launch's, so everything
    downstream treats it as one: the user's row in this app's database, the
    per-turn platform access re-check, and their MCP credential (``mcp_tok``)
    on every tool call, which is what lets on-behalf-of MCP servers act as
    the user.
    """
    launch = _standalone_launch_payload({"data": data})
    issued_at = int(time.time())
    logger.info(
        "External user session opened for user_id=%s client=%r sso=%s from %s",
        data.get("user_id"),
        client_name or "-",
        data.get("sso_seeded"),
        request.client.host if request.client else "unknown",
    )
    return {
        "status": "success",
        "access_token": launch["login_token"],
        "issued_token_type": _ISSUED_TOKEN_TYPE,
        "token_type": "bearer",
        "expires_in": _USER_SESSION_TTL_SECONDS,
        "data": {
            "user_id": launch["user_id"],
            "username": launch["username"],
            "email": launch["email"],
            "role": launch["role"],
            "client_name": client_name or None,
            "project_id": launch["project_id"],
            "template_id": launch["template_id"],
            "expires_at": issued_at + _USER_SESSION_TTL_SECONDS,
            # False: no company sign-in could be attached (Entra would not
            # redeem the Microsoft token, or the user approved from a session
            # without one and none is cached), so on-behalf-of MCP servers
            # cannot act as them.
            "sso_available": bool(data.get("sso_seeded")),
        },
        "api": _external_api_catalogue(),
    }


@app.post(
    "/api/v1/agent/builder/sessions",
    responses={
        401: {"description": "Invalid app token"},
        400: {"description": "A user was named; use POST /sessions/token"},
        503: {"description": "External sessions unavailable or not enabled"},
    },
)
@app.post(
    "/api/v1/sessions",
    responses={
        401: {"description": "Invalid app token"},
        400: {"description": "A user was named; use POST /sessions/token"},
        503: {"description": "External sessions unavailable or not enabled"},
    },
)
@app.post(
    "/sessions",
    responses={
        401: {"description": "Invalid app token"},
        400: {"description": "A user was named; use POST /sessions/token"},
        503: {"description": "External sessions unavailable or not enabled"},
    },
)
async def create_external_session(
    request: Request,
    body: ExternalSessionRequest | None = None,
) -> dict[str, Any]:
    """Exchange the app's API token for a session, for callers outside AgentOS.

    Present the token as ``X-App-Token: <token>`` (or ``{"app_token": ...}``
    in the body). The answer carries ``access_token``; send it as
    ``Authorization: Bearer <access_token>`` on every other endpoint, and pass
    the returned ``user_id`` wherever a request body or query takes one.
    Renew with ``POST /api/v1/auth/refresh`` like any other session, subject
    to the same absolute lifetime.

    The session is the shared external-integration account. To act as a
    person, exchange their Microsoft token at ``POST /sessions/token``
    instead; naming a user here (``user``) is refused.

    No cookie is set: the callers are servers, and a cookie on a
    machine-to-machine response would only ever be a foot-gun.
    """
    if not app_access_tokens_enabled():
        raise HTTPException(
            status_code=503,
            detail=(
                "External sessions are not enabled for this deployment; "
                "redeploy it from AgentOS to issue an API token"
            ),
        )
    presented = _presented_app_token(request, body)
    if not verify_app_access_token(presented):
        logger.warning(
            "[AUTHZ] external session refused: invalid app token from %s",
            request.client.host if request.client else "unknown",
        )
        raise HTTPException(status_code=401, detail="Invalid app token")

    client_name = ((body.client_name if body else None) or "").strip()[:120]
    if ((body.user if body else None) or "").strip():
        # Anyone holding the app token could name anyone: the user must be
        # vouched for by Microsoft, or sign in to AgentOS themselves, instead.
        raise HTTPException(
            status_code=400,
            detail=(
                "Sessions for a named user are opened at POST /sessions/token, "
                "with the user's Microsoft token (grant_type="
                f"{_TOKEN_EXCHANGE_GRANT}) or the code a sign-in at "
                "GET /sessions/authorize brought back (grant_type="
                f"{_AUTHORIZATION_CODE_GRANT}); 'user' is not accepted"
            ),
        )

    user_id = _provision_external_session_user()
    issued_at = int(time.time())
    claims: dict[str, Any] = {
        "user_id": user_id,
        "username": _EXTERNAL_SESSION_USERNAME,
        "role": _EXTERNAL_SESSION_ROLE,
        "auth_source": "app_token",
        "project_id": APP_CONFIG["metadata"]["original_project_id"],
        "template_id": APP_CONFIG["metadata"]["original_template_id"],
        # f108: the refresh chain's absolute ceiling, same as every login.
        "auth_time": issued_at,
    }
    if client_name:
        claims["client_name"] = client_name
    access_token = create_access_token(
        claims, expires_in_seconds=_EXTERNAL_SESSION_TTL_SECONDS
    )
    logger.info(
        "External session opened for client=%r from %s",
        client_name or "-",
        request.client.host if request.client else "unknown",
    )
    data = {
        "user_id": user_id,
        "username": _EXTERNAL_SESSION_USERNAME,
        "role": _EXTERNAL_SESSION_ROLE,
        "client_name": client_name or None,
        "project_id": claims["project_id"],
        "template_id": claims["template_id"],
        "expires_at": issued_at + _EXTERNAL_SESSION_TTL_SECONDS,
    }
    return {
        "status": "success",
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": _EXTERNAL_SESSION_TTL_SECONDS,
        "data": data,
        # What to call next. An integration has no other way to find out:
        # the app's OpenAPI lives at the backend root, which the gateway
        # does not forward.
        "api": _external_api_catalogue(),
    }


def _oauth_error(status_code: int, error: str, description: str) -> JSONResponse:
    """An OAuth 2.0 error answer (RFC 6749 section 5.2), never cached."""
    return JSONResponse(
        status_code=status_code,
        content={"error": error, "error_description": description},
        headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
    )


async def _token_request_fields(request: Request) -> dict[str, str]:
    """The request's fields: form-encoded (the OAuth standard) or JSON."""
    raw = await request.body()
    content_type = (request.headers.get("content-type") or "").lower()
    if "application/json" in content_type:
        try:
            parsed = json.loads(raw or b"{}")
        except ValueError:
            return {}
        if not isinstance(parsed, dict):
            return {}
        return {str(k): str(v) for k, v in parsed.items() if v is not None}
    return dict(parse_qsl(raw.decode("utf-8", "replace"), keep_blank_values=True))


_TOKEN_ROUTE_RESPONSES = {
    400: {"description": "Unsupported grant or a missing field"},
    401: {"description": "Invalid app token, Microsoft token or code"},
    403: {"description": "The user may not run this app"},
    503: {"description": "External sessions unavailable or not enabled"},
}


@app.post("/api/v1/agent/builder/sessions/token", responses=_TOKEN_ROUTE_RESPONSES)
@app.post("/api/v1/sessions/token", responses=_TOKEN_ROUTE_RESPONSES)
@app.post("/sessions/token", responses=_TOKEN_ROUTE_RESPONSES)
async def exchange_user_token(request: Request) -> Any:
    """A session for one of your users, by OAuth 2.0. Two grants.

    Users signed in with Microsoft - token exchange. Get, on-behalf-of the
    signed-in user, an Entra token for ``api://<agentos-client-id>/access_as_user``
    (your app must be pre-authorized on the AgentOS registration, or
    admin-consented), then post, form-encoded or as JSON::

        grant_type=urn:ietf:params:oauth:grant-type:token-exchange
        subject_token=<that Entra token>
        subject_token_type=urn:ietf:params:oauth:token-type:access_token
        client_secret=<this app's API token>   (or the X-App-Token header)
        client_name=<optional label for logs>

    Any other user - sign-in redirect. Send their browser to
    ``GET /sessions/authorize`` (redirect URL registered when the workflow
    was deployed); it comes back to that URL with ``code``. Then post::

        grant_type=authorization_code
        code=<the code>
        redirect_uri=<the same redirect URL>
        code_verifier=<your PKCE verifier>
        client_secret=<this app's API token>   (or the X-App-Token header)

    AgentOS finds the user - the one the Microsoft token names, or the one
    who signed in and approved - and runs the same access check as a launch.
    The answer's ``access_token`` is that user's session - send it as
    ``Authorization: Bearer`` like any other - and on-behalf-of MCP servers
    run as them. No cookie is set.
    """
    if not app_access_tokens_enabled():
        return _oauth_error(
            503,
            "temporarily_unavailable",
            "External sessions are not enabled for this deployment; redeploy it "
            "from AgentOS to issue an API token",
        )
    fields = await _token_request_fields(request)
    grant_type = fields.get("grant_type")
    if grant_type == _TOKEN_EXCHANGE_GRANT:
        subject_token = (fields.get("subject_token") or "").strip()
        if not subject_token:
            return _oauth_error(400, "invalid_request", "subject_token is required")
        subject_type = (fields.get("subject_token_type") or "").strip()
        if subject_type and subject_type not in _SUBJECT_TOKEN_TYPES:
            return _oauth_error(
                400,
                "invalid_request",
                "subject_token_type must be urn:ietf:params:oauth:token-type:access_token",
            )
    elif grant_type == _AUTHORIZATION_CODE_GRANT:
        missing = [
            name
            for name in ("code", "redirect_uri", "code_verifier")
            if not (fields.get(name) or "").strip()
        ]
        if missing:
            return _oauth_error(
                400, "invalid_request", f"{', '.join(missing)} required"
            )
    else:
        return _oauth_error(
            400,
            "unsupported_grant_type",
            f"grant_type must be {_TOKEN_EXCHANGE_GRANT} or {_AUTHORIZATION_CODE_GRANT}",
        )
    presented = (
        request.headers.get(_APP_TOKEN_HEADER) or fields.get("client_secret") or ""
    ).strip()
    if not verify_app_access_token(presented):
        logger.warning(
            "[AUTHZ] %s refused: invalid app token from %s",
            grant_type,
            request.client.host if request.client else "unknown",
        )
        return _oauth_error(401, "invalid_client", "Invalid app token")

    client_name = (fields.get("client_name") or "").strip()[:120]
    try:
        if grant_type == _TOKEN_EXCHANGE_GRANT:
            data = await _platform_token_exchange(
                presented, fields["subject_token"].strip()
            )
        else:
            data = await _platform_code_exchange(
                presented,
                fields["code"].strip(),
                fields["code_verifier"].strip(),
                fields["redirect_uri"].strip(),
            )
        answer = await _open_user_session(request, data, client_name)
    except HTTPException as exc:
        error = {
            401: "invalid_grant",
            403: "access_denied",
            503: "temporarily_unavailable",
        }.get(exc.status_code, "server_error")
        return _oauth_error(exc.status_code, error, str(exc.detail))
    return JSONResponse(
        content=answer, headers={"Cache-Control": "no-store", "Pragma": "no-cache"}
    )


#: What GET /sessions/authorize passes on to AgentOS; anything else is dropped.
_AUTHORIZE_PARAMS = (
    "response_type",
    "redirect_uri",
    "code_challenge",
    "code_challenge_method",
    "state",
)
_AUTHORIZE_ROUTE_RESPONSES = {
    302: {"description": "To AgentOS, where the user signs in and approves"},
    503: {"description": "Sign-in unavailable for this deployment"},
}


@app.get("/api/v1/agent/builder/sessions/authorize", responses=_AUTHORIZE_ROUTE_RESPONSES)
@app.get("/api/v1/sessions/authorize", responses=_AUTHORIZE_ROUTE_RESPONSES)
@app.get("/sessions/authorize", responses=_AUTHORIZE_ROUTE_RESPONSES)
async def authorize_user_sign_in(request: Request) -> Any:
    """Start a sign-in redirect: send the user's browser here.

    For systems whose users do not sign in with Microsoft. Query::

        response_type=code
        redirect_uri=<a URL registered when the workflow was deployed>
        code_challenge=<BASE64URL(SHA256(code_verifier))>
        code_challenge_method=S256
        state=<your anti-forgery value>

    The browser goes on to AgentOS: the user signs in there if they have to,
    approves, and comes back to ``redirect_uri`` with ``code`` and ``state``
    (or ``error``). AgentOS checks ``redirect_uri`` against the deployment's
    registered URLs and sends the browser nowhere if it is not one of them.
    Redeem the code at ``POST /sessions/token``.
    """
    if not app_access_tokens_enabled():
        return _oauth_error(
            503,
            "temporarily_unavailable",
            "External sessions are not enabled for this deployment; redeploy it "
            "from AgentOS to issue an API token",
        )
    base = _pinned_platform_base()
    if not base:
        return _oauth_error(
            503,
            "temporarily_unavailable",
            "Sign-in needs AGENTOS_PLATFORM_BASE_URL; redeploy this app from AgentOS",
        )
    query = {
        name: request.query_params[name]
        for name in _AUTHORIZE_PARAMS
        if request.query_params.get(name) is not None
    }
    query["template_id"] = str(APP_CONFIG["metadata"]["original_template_id"])
    return RedirectResponse(
        f"{base}{_SIGN_IN_AUTHORIZE_PATH}?{urlencode(query)}",
        status_code=302,
        headers={"Cache-Control": "no-store"},
    )


# ==================== Workspace Services API Endpoints ====================


@app.post(
    "/api/v1/agent/builder/workspace/create",
    status_code=201,
    responses={400: {"description": "Bad Request"}},
)
@app.post(
    "/workspace/create",
    status_code=201,
    responses={400: {"description": "Bad Request"}},
)
async def create_workspace(
    workspace_data: WorkspaceCreateRequest,
    token: Annotated[dict[str, Any], Depends(get_current_user)] = None,
    db: Annotated[Session, Depends(get_db)] = None,
) -> dict[str, Any]:
    user_id = int(token["user_id"])
    name = workspace_data.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Workspace name cannot be empty")

    existing = (
        db.query(Workspace)
        .filter(
            Workspace.user_id == user_id,
            Workspace.name == name,
        )
        .first()
    )
    if existing:
        raise HTTPException(
            status_code=400,
            detail=f"Workspace with name '{name}' already exists for this user",
        )

    event_record = Events(
        template_id=workspace_data.template_id,
        app_id=workspace_data.template_id,
        project_id=workspace_data.project_id,
        user_id=user_id,
        title=name,
        description=workspace_data.description or "Workspace chat session",
        status="open",
        priority="medium",
        source="workspace",
    )
    db.add(event_record)
    db.flush()

    workspace = Workspace(
        user_id=user_id,
        project_id=workspace_data.project_id,
        app_id=workspace_data.template_id,
        template_id=workspace_data.template_id,
        event_id=event_record.event_id,
        name=name,
        description=workspace_data.description,
        context={},
        is_active=True,
    )
    db.add(workspace)
    db.commit()
    db.refresh(workspace)
    return {
        "status": "success",
        "message": "Workspace created successfully",
        "data": _workspace_to_dict(workspace),
    }


@app.get("/api/v1/agent/builder/workspace/list")
@app.get("/workspace/list")
async def list_workspaces(
    project_id: Annotated[
        int | None, Query(description="Filter by application ID")
    ] = None,
    app_id: Annotated[
        int | None, Query(description="Filter by application ID (alias for project_id)")
    ] = None,
    is_active: Annotated[
        bool | None, Query(description="Filter by active status")
    ] = None,
    limit: Annotated[
        int, Query(ge=1, le=10000, description="Maximum number of records to return")
    ] = 50,
    offset: Annotated[int, Query(ge=0, description="Number of records to skip")] = 0,
    token: Annotated[dict[str, Any], Depends(get_current_user)] = None,
    db: Annotated[Session, Depends(get_db)] = None,
) -> dict[str, Any]:
    user_id = int(token["user_id"])
    query = db.query(Workspace).filter(Workspace.user_id == user_id)
    if project_id is not None:
        query = query.filter(Workspace.project_id == project_id)
    if app_id is not None:
        query = query.filter(Workspace.template_id == app_id)
    if is_active is not None:
        query = query.filter(Workspace.is_active == is_active)

    total = query.count()
    rows = (
        query.order_by(Workspace.updated_at.desc(), Workspace.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return {
        "status": "success",
        "data": [_workspace_to_dict(row) for row in rows],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@app.get(
    "/api/v1/agent/builder/workspace/{workspace_id}",
    responses={
        403: {"description": "Forbidden", 404: {"description": "Not Found"}},
        404: {"description": "Not Found"},
    },
)
@app.get(
    "/workspace/{workspace_id}",
    responses={
        403: {"description": "Forbidden", 404: {"description": "Not Found"}},
        404: {"description": "Not Found"},
    },
)
async def get_workspace(
    workspace_id: int,
    token: Annotated[dict[str, Any], Depends(get_current_user)] = None,
    db: Annotated[Session, Depends(get_db)] = None,
) -> dict[str, Any]:
    workspace = db.query(Workspace).filter(Workspace.id == workspace_id).first()
    if not workspace:
        raise HTTPException(
            status_code=404, detail=f"Workspace with ID {workspace_id} not found"
        )
    if workspace.user_id != int(token["user_id"]):
        raise HTTPException(status_code=403, detail=_ERR_UNAUTHORIZED_WORKSPACE)
    return {"status": "success", "data": _workspace_to_dict(workspace)}


@app.put(
    "/api/v1/agent/builder/workspace/{workspace_id}",
    responses={
        400: {
            "description": "Bad Request",
            403: {"description": "Forbidden"},
            404: {"description": "Not Found"},
        },
        403: {"description": "Forbidden"},
        404: {"description": "Not Found"},
    },
)
@app.put(
    "/workspace/{workspace_id}",
    responses={
        400: {
            "description": "Bad Request",
            403: {"description": "Forbidden"},
            404: {"description": "Not Found"},
        },
        403: {"description": "Forbidden"},
        404: {"description": "Not Found"},
    },
)
async def update_workspace(
    workspace_id: int,
    workspace_data: WorkspaceUpdateRequest,
    token: Annotated[dict[str, Any], Depends(get_current_user)] = None,
    db: Annotated[Session, Depends(get_db)] = None,
) -> dict[str, Any]:
    workspace = db.query(Workspace).filter(Workspace.id == workspace_id).first()
    if not workspace:
        raise HTTPException(
            status_code=404, detail=f"Workspace with ID {workspace_id} not found"
        )
    if workspace.user_id != int(token["user_id"]):
        raise HTTPException(status_code=403, detail=_ERR_UNAUTHORIZED_WORKSPACE)

    if workspace_data.name is not None:
        name = workspace_data.name.strip()
        if not name:
            raise HTTPException(
                status_code=400, detail="Workspace name cannot be empty"
            )
        duplicate = (
            db.query(Workspace)
            .filter(
                Workspace.user_id == workspace.user_id,
                Workspace.name == name,
                Workspace.id != workspace_id,
            )
            .first()
        )
        if duplicate:
            raise HTTPException(
                status_code=400,
                detail=f"Workspace with name '{name}' already exists for this user",
            )
        workspace.name = name
    if workspace_data.description is not None:
        workspace.description = workspace_data.description
    if workspace_data.is_active is not None:
        workspace.is_active = workspace_data.is_active

    db.commit()
    db.refresh(workspace)
    return {
        "status": "success",
        "message": "Workspace updated successfully",
        "data": _workspace_to_dict(workspace),
    }


@app.put(
    "/api/v1/agent/builder/workspace/{workspace_id}/context",
    responses={
        403: {"description": "Forbidden", 404: {"description": "Not Found"}},
        404: {"description": "Not Found"},
    },
)
@app.put(
    "/workspace/{workspace_id}/context",
    responses={
        403: {"description": "Forbidden", 404: {"description": "Not Found"}},
        404: {"description": "Not Found"},
    },
)
async def update_workspace_context(
    workspace_id: int,
    context_data: WorkspaceContextUpdateRequest,
    token: Annotated[dict[str, Any], Depends(get_current_user)] = None,
    db: Annotated[Session, Depends(get_db)] = None,
) -> dict[str, Any]:
    workspace = db.query(Workspace).filter(Workspace.id == workspace_id).first()
    if not workspace:
        raise HTTPException(
            status_code=404, detail=f"Workspace with ID {workspace_id} not found"
        )
    if workspace.user_id != int(token["user_id"]):
        raise HTTPException(status_code=403, detail=_ERR_UNAUTHORIZED_WORKSPACE)

    workspace.context = context_data.context
    db.commit()
    db.refresh(workspace)
    return {
        "status": "success",
        "message": "Workspace context updated successfully",
        "data": _workspace_to_dict(workspace),
    }


@app.delete(
    "/api/v1/agent/builder/workspace/{workspace_id}",
    responses={
        403: {"description": "Forbidden", 404: {"description": "Not Found"}},
        404: {"description": "Not Found"},
    },
)
@app.delete(
    "/workspace/{workspace_id}",
    responses={
        403: {"description": "Forbidden", 404: {"description": "Not Found"}},
        404: {"description": "Not Found"},
    },
)
async def delete_workspace(
    workspace_id: int,
    hard_delete: Annotated[
        bool, Query(description="If true, permanently delete; if false, soft delete")
    ] = False,
    token: Annotated[dict[str, Any], Depends(get_current_user)] = None,
    db: Annotated[Session, Depends(get_db)] = None,
) -> dict[str, Any]:
    workspace = db.query(Workspace).filter(Workspace.id == workspace_id).first()
    if not workspace:
        raise HTTPException(
            status_code=404, detail=f"Workspace with ID {workspace_id} not found"
        )
    if workspace.user_id != int(token["user_id"]):
        raise HTTPException(status_code=403, detail=_ERR_UNAUTHORIZED_WORKSPACE)

    if hard_delete:
        db.delete(workspace)
        message = "Workspace permanently deleted"
    else:
        workspace.is_active = False
        message = "Workspace deleted successfully"
    db.commit()
    return {"status": "success", "message": message}


# ==================== Event Management API Endpoints ====================


@app.post(
    "/events/create",
    dependencies=[Depends(get_current_user)],
    responses={
        400: {
            "description": "Bad Request",
            500: {"description": "Internal Server Error"},
        },
        500: {"description": "Internal Server Error"},
    },
)
async def create_event(
    request: CreateEventRequest,
    db: Annotated[Session, Depends(get_db)],
    session_payload: Annotated[dict[str, Any], Depends(get_current_user)],
) -> CreateEventResponse:
    """
    Create a new event, owned by the caller.

    Args:
        request: Event creation request with template_id, project_id, status;
            its user_id is ignored
        db: Database session

    Returns:
        CreateEventResponse with event_id and status
    """
    # The caller owns what they create, whatever user_id the body names.
    owner_id = _require_own_user_id(session_payload, None)
    try:
        event_handler = EventHandler(db)

        result = await event_handler.create_event(
            template_id=request.template_id,
            user_id=owner_id,
            project_id=request.project_id,
            status=request.status,
            category_id=request.category_id,
        )

        if isinstance(result, int):
            # Success - got event ID
            return CreateEventResponse(
                status="success",
                event_id=result,
                message=f"Event created successfully with ID {result}",
            )
        else:
            # Error response
            raise HTTPException(
                status_code=400, detail=result.get("content", "Failed to create event")
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error in create_event endpoint: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get(
    "/api/v1/agent/builder/events/list",
    dependencies=[Depends(get_current_user)],
    responses={500: {"description": "Internal Server Error"}},
)
@app.get(
    "/events/list",
    responses={500: {"description": "Internal Server Error"}},
)
async def list_events(
    session_payload: Annotated[dict[str, Any], Depends(get_current_user)],
    project_id: Annotated[int | None, Query(description="Filter by app ID")] = None,
    user_id: Annotated[int | None, Query(description=_PARAM_FILTER_USER_ID)] = None,
    limit: Annotated[
        int, Query(ge=1, le=100, description="Number of events to return")
    ] = 20,
    offset: Annotated[int, Query(ge=0, description=_PARAM_OFFSET_PAGINATION)] = 0,
    event_id: Annotated[
        int | None, Query(description="Filter by specific event ID")
    ] = None,
    status: Annotated[str | None, Query(description="Filter by status")] = None,
    priority: Annotated[str | None, Query(description="Filter by priority")] = None,
    db: Annotated[Session, Depends(get_db)] = None,
) -> EventListResponse:
    """
    List all events with optional filtering and pagination.

    Args:
        project_id: Filter by application ID
        user_id: Filter by user ID
        limit: Maximum number of events to return
        offset: Offset for pagination
        event_id: Filter by specific event ID
        status: Filter by event status
        priority: Filter by priority
        db: Database session

    Returns:
        EventListResponse with list of events and metadata
    """
    try:
        # f097: user_id was an OPTIONAL caller-supplied filter, and when omitted
        # the table layer skipped the filter entirely -- so the default listing
        # returned every user's events. Pin it to the caller; the query
        # parameter is no longer an identity claim.
        user_id = _require_own_user_id(session_payload, user_id)

        event_handler = EventHandler(db)

        events, total_count = await event_handler.get_paginated_events(
            limit=limit,
            offset=offset,
            project_id=project_id,
            user_id=user_id,
            status=status,
            priority=priority,
            event_id=event_id,
        )

        # Convert to EventBase models
        event_models = []
        for event in events:
            event_models.append(
                EventBase(
                    id=event.get("event_id"),
                    project_id=event.get("project_id"),
                    user_id=event.get("user_id"),
                    title=event.get("title"),
                    description=event.get("description"),
                    ticket_id=event.get("ticket_id"),
                    status=event.get("status"),
                    priority=event.get("priority"),
                    source=event.get("source"),
                    created_at=event.get("created_at"),
                    updated_at=event.get("updated_at"),
                    template_id=event.get("template_id"),
                    category_id=event.get("category_id"),
                )
            )

        return EventListResponse(
            status="success",
            data=event_models,
            metadata={
                "total": total_count,
                "limit": limit,
                "offset": offset,
                "filters_applied": {
                    "project_id": project_id,
                    "user_id": user_id,
                    "status": status,
                    "priority": priority,
                    "event_id": event_id,
                },
            },
        )

    except Exception as e:
        logger.exception(f"Error in list_events endpoint: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Failed to retrieve events: {str(e)}"
        )


@app.get(
    "/api/v1/agent/builder/events/chats",
    dependencies=[Depends(get_current_user)],
    responses={
        404: {
            "description": "Not Found",
            500: {"description": "Internal Server Error"},
        },
        500: {"description": "Internal Server Error"},
    },
)
@app.get(
    "/api/v1/agent/builder/events/{event_id}/chats",
    dependencies=[Depends(get_current_user)],
    responses={
        404: {
            "description": "Not Found",
            500: {"description": "Internal Server Error"},
        },
        500: {"description": "Internal Server Error"},
    },
)
@app.get(
    "/events/{event_id}/chats",
    dependencies=[Depends(get_current_user)],
    responses={
        404: {
            "description": "Not Found",
            500: {"description": "Internal Server Error"},
        },
        500: {"description": "Internal Server Error"},
    },
)
async def list_event_chats(
    event_id: int,
    session_payload: Annotated[dict[str, Any], Depends(get_current_user)],
    limit: Annotated[
        int, Query(ge=1, le=200, description="Number of chats to return")
    ] = 50,
    offset: Annotated[int, Query(ge=0, description=_PARAM_OFFSET_PAGINATION)] = 0,
    db: Annotated[Session, Depends(get_db)] = None,
) -> EventChatResponse:
    """
    List all chat messages for a specific event.

    Args:
        event_id: Event ID to get chats for; must be the caller's own conversation
        limit: Maximum number of chats to return
        offset: Offset for pagination
        db: Database session

    Returns:
        EventChatResponse with list of chat messages and metadata
    """
    try:
        # 404 if missing, 403 unless the caller owns it.
        _assert_event_visible_to(db, event_id, (session_payload or {}).get("user_id"))

        event_handler = EventHandler(db)

        # Get chats and total count
        chats, total_count = await event_handler.get_event_chats(
            event_id=event_id, limit=limit, offset=offset
        )

        # Convert to EventChatMessage models - each chat record becomes TWO messages
        chat_models = []
        for chat in chats:
            # 1. User question message
            chat_models.append(
                EventChatMessage(
                    id=chat.get("id"),
                    event_id=chat.get("event_id"),
                    user_id=chat.get("user_id"),
                    username="user",
                    message=chat.get("user_question", ""),
                    timestamp=chat.get("created_at"),
                    is_system=False,
                    item_type="chat",
                )
            )

            # 2. Agent response message
            agent_response = chat.get("agent_response", {})
            if agent_response:
                chat_models.append(
                    EventChatMessage(
                        id=chat.get("id"),
                        event_id=chat.get("event_id"),
                        user_id=chat.get("user_id"),
                        username="Agent",
                        message=agent_response,  # This is the full JSON response
                        # Tool inputs masked again on the way out: a row
                        # written before identity masking still holds a
                        # connector's login there.
                        trace=redact_tool_start_inputs(chat.get("trace")),
                        timestamp=chat.get("created_at"),
                        is_liked=chat.get("user_feedback"),
                        is_pinned=chat.get("is_pinned", False),
                        is_system=True,
                        item_type="chat",
                    )
                )

        return EventChatResponse(
            status="success",
            event_id=event_id,
            data=chat_models,
            metadata={
                "total": total_count,
                "limit": limit,
                "offset": offset,
            },
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error in list_event_chats endpoint: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Failed to retrieve event chats: {str(e)}"
        )


# ==================== Category Management API Endpoints ====================


@app.get("/health")
async def health_check():
    """Lightweight health check."""
    return {"status": "healthy"}


@app.get("/api/v1/agent/builder/metadata")
@app.get("/metadata")
async def app_metadata() -> dict[str, Any]:
    return {
        "template_name": TEMPLATE_CONFIG["template_name"],
        "version": "1.0.0",
        "agents_loaded": len(AGENTS_CONFIG),
        "categories_count": len(APP_CONFIG.get("categories", [])),
        "export_version": APP_CONFIG["metadata"]["export_version"],
        "original_template_id": APP_CONFIG["metadata"]["original_template_id"],
        "original_project_id": APP_CONFIG["metadata"]["original_project_id"],
        # "chat" or "runtime"; the UI picks its layout from this.
        "app_type": TEMPLATE_CONFIG.get("app_type") or "chat",
        "endpoints": {
            "sse_stream": "/sse/chat?event_id={event_id}",
            "sse_chat": "/sse/chat",
            "categories": "/categories",
            "category_details": "/categories/{category_id}",
            "events": "/events/list",
            "event_chats": "/events/{event_id}/chats",
            "health": "/health",
            "catalog": "/app/catalog",
        },
    }


@app.get("/api/v1/agent/builder/app/catalog", dependencies=[Depends(get_current_user)])
@app.get("/app/catalog", dependencies=[Depends(get_current_user)])
async def app_catalog() -> dict[str, Any]:
    """The workflow's agents (with their MCP servers and tools), its MCP servers and its data sources, by name."""
    from src.services.app_catalog import build_catalog

    return build_catalog(APP_CONFIG)


@app.get(
    "/api/v1/agent/builder/categories",
    dependencies=[Depends(get_current_user)],
    responses={500: {"description": "Internal Server Error"}},
)
@app.get(
    "/categories",
    dependencies=[Depends(get_current_user)],
    responses={500: {"description": "Internal Server Error"}},
)
async def list_categories():
    """
    List all categories available in this standalone application

    Returns:
        List of categories with their metadata
    """
    try:
        categories = APP_CONFIG.get("categories", [])

        # Enhance category info with file counts and directory status
        enhanced_categories = []
        for category in categories:
            category_id = category.get("category_id")
            category_name = category.get("category_name", "")
            workspace_templates = category.get("workspace_templates", [])

            # Check if category directory exists
            category_dir = (
                Path(__file__).parent
                / "data"
                / "categories"
                / f"category_{category_id}_{category_name}"
            )
            dir_exists = category_dir.exists()

            # Count actual files
            actual_files = []
            if dir_exists:
                for file_name in workspace_templates:
                    file_path = category_dir / file_name
                    if file_path.exists():
                        actual_files.append(file_name)

            enhanced_categories.append(
                {
                    "category_id": category_id,
                    "category_name": category_name,
                    "context": category.get("context", {}),
                    "workspace_templates": workspace_templates,
                    "file_count": len(workspace_templates),
                    "available_files": len(actual_files),
                    "directory_exists": dir_exists,
                    "files_available": actual_files,
                }
            )

        return {
            "status": "success",
            "total_categories": len(enhanced_categories),
            "categories": enhanced_categories,
            "metadata": {
                "template_id": APP_CONFIG["metadata"]["original_template_id"],
                "template_name": TEMPLATE_CONFIG["template_name"],
            },
        }
    except Exception as e:
        logger.exception(f"Error listing categories: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to retrieve categories: {str(e)}"
        )


@app.get(
    "/api/v1/agent/builder/categories/{category_id}",
    dependencies=[Depends(get_current_user)],
    responses={
        404: {
            "description": "Not Found",
            500: {"description": "Internal Server Error"},
        },
        500: {"description": "Internal Server Error"},
    },
)
@app.get(
    "/categories/{category_id}",
    dependencies=[Depends(get_current_user)],
    responses={
        404: {
            "description": "Not Found",
            500: {"description": "Internal Server Error"},
        },
        500: {"description": "Internal Server Error"},
    },
)
async def get_category_details(category_id: int):
    """
    Get details for a specific category including file contents

    Args:
        category_id: ID of the category to retrieve

    Returns:
        Category details with file information
    """
    try:
        categories = APP_CONFIG.get("categories", [])
        category = next(
            (cat for cat in categories if cat.get("category_id") == category_id), None
        )

        if not category:
            raise HTTPException(
                status_code=404, detail=f"Category {category_id} not found"
            )

        category_name = category.get("category_name", "")
        workspace_templates = category.get("workspace_templates", [])

        # Load file information
        category_dir = (
            Path(__file__).parent
            / "data"
            / "categories"
            / f"category_{category_id}_{category_name}"
        )

        files_info = []
        if category_dir.exists():
            for file_name in workspace_templates:
                file_path = category_dir / file_name
                if file_path.exists():
                    try:
                        file_size = file_path.stat().st_size
                        files_info.append(
                            {
                                "file_name": file_name,
                                "file_size": file_size,
                                "exists": True,
                                "path": str(
                                    file_path.relative_to(Path(__file__).parent)
                                ),
                            }
                        )
                    except Exception as e:
                        files_info.append(
                            {"file_name": file_name, "exists": False, "error": str(e)}
                        )
                else:
                    files_info.append({"file_name": file_name, "exists": False})

        return {
            "status": "success",
            "category": {
                "category_id": category_id,
                "category_name": category_name,
                "context": category.get("context", {}),
                "workspace_templates": workspace_templates,
                "files": files_info,
                "directory_path": (
                    str(category_dir.relative_to(Path(__file__).parent))
                    if category_dir.exists()
                    else None
                ),
            },
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error getting category {category_id}: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to retrieve category: {str(e)}"
        )


# ==================== Chat Feedback and Pin API Endpoints ====================


@app.post("/events/chats/feedback")
async def update_chat_feedback(
    request: ChatFeedbackRequest,
    db: Annotated[Session, Depends(get_db)],
    session_payload: Annotated[dict[str, Any], Depends(get_current_user)] = None,
) -> ChatFeedbackResponse:
    # f099: this did update_record("id", chat_id, ...) with the WHERE built
    # solely on the caller-supplied id, so any account could rewrite anyone's
    # feedback. The sibling read path already filters by user.
    _assert_chat_owned_by(db, request.chat_id, (session_payload or {}).get("user_id"))
    """
    Update feedback (like/dislike) for a specific chat message.

    Args:
        request: ChatFeedbackRequest with chat_id and feedback (True=like, False=dislike)
        db: Database session

    Returns:
        ChatFeedbackResponse with status and message
    """
    try:
        event_handler = EventHandler(db)
        success = await event_handler.update_chat_feedback(
            chat_id=request.chat_id, feedback=request.feedback
        )

        if success:
            return ChatFeedbackResponse(
                status="success", message="Chat feedback updated successfully"
            )
        else:
            return ChatFeedbackResponse(
                status="failure", message="Failed to update chat feedback"
            )
    except Exception as e:
        logger.exception(f"Error in update_chat_feedback endpoint: {str(e)}")
        return ChatFeedbackResponse(
            status="failure", message=f"Failed to update chat feedback: {str(e)}"
        )


@app.post("/events/chats/pin", dependencies=[Depends(get_current_user)])
async def pin_chat_message(
    request: ChatPinRequest,
    db: Annotated[Session, Depends(get_db)],
) -> ChatFeedbackResponse:
    """
    Pin or unpin a chat message.

    Args:
        request: ChatPinRequest with chat_id and status (True=pin, False=unpin)
        db: Database session

    Returns:
        ChatFeedbackResponse with status and message
    """
    try:
        event_handler = EventHandler(db)
        success = await event_handler.pin_chat_message(
            chat_id=request.chat_id, status=request.status
        )

        if success:
            action = "pinned" if request.status else "unpinned"
            return ChatFeedbackResponse(
                status="success", message=f"Chat message {action} successfully"
            )
        else:
            return ChatFeedbackResponse(
                status="failure", message="Failed to update chat message pin status"
            )
    except Exception as e:
        logger.exception(f"Error in pin_chat_message endpoint: {str(e)}")
        return ChatFeedbackResponse(
            status="failure",
            message=f"Failed to update chat message pin status: {str(e)}",
        )


@app.get(
    "/events/chats/pinned",
    responses={500: {"description": "Internal Server Error"}},
)
async def list_pinned_chat_messages(
    session_payload: Annotated[dict[str, Any], Depends(get_current_user)],
    limit: Annotated[
        int, Query(ge=1, le=200, description="Number of pinned chats to return")
    ] = 50,
    offset: Annotated[int, Query(ge=0, description=_PARAM_OFFSET_PAGINATION)] = 0,
    user_id: Annotated[
        int | None, Query(description="Optional; must be the caller's own ID")
    ] = None,
    db: Annotated[Session, Depends(get_db)] = None,
) -> EventChatResponse:
    """
    List the caller's pinned chat messages across all events.
    Only returns records where is_pinned is True.

    This endpoint returns pinned chat messages from all events that belong to the caller,
    sorted chronologically by their timestamp (most recent first).

    Args:
        limit: Maximum number of records to return (default: 50, max: 200)
        offset: Number of records to skip for pagination (default: 0)
        user_id: Optional; another user's ID returns 403
        db: Database session

    Returns:
        EventChatResponse with pinned chat messages and metadata
    """
    # The token is the only source of identity: a user_id naming someone else
    # is refused, and none means the caller.
    user_id = _require_own_user_id(session_payload, user_id)
    try:
        event_handler = EventHandler(db)

        # Get pinned chats for this user across all events
        chats, total_count = await event_handler.get_pinned_chats_by_user(
            user_id=user_id, limit=limit, offset=offset
        )

        # Transform chats into EventChatMessage models
        chat_models = []
        for chat in chats:
            # Only include agent responses (pinned messages are agent responses)
            chat_models.append(
                EventChatMessage(
                    id=chat.get("id"),
                    event_id=chat.get("event_id"),
                    user_id=chat.get("user_id"),
                    username="Agent",
                    message=chat.get("agent_response", ""),
                    timestamp=chat.get("created_at"),
                    is_liked=chat.get("user_feedback"),
                    is_pinned=chat.get("is_pinned", False),
                    is_system=True,
                    item_type="chat",
                )
            )

        return EventChatResponse(
            status="success",
            event_id=None,  # Not specific to any event
            data=chat_models,
            metadata={
                "total": total_count,
                "limit": limit,
                "offset": offset,
                "user_id": user_id,
            },
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error listing pinned chats for user: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Failed to retrieve pinned chats: {str(e)}"
        )


@app.post("/events/media/refresh", dependencies=[Depends(get_current_user)])
async def refresh_media_url(
    media_id: Annotated[
        int, Query(..., description="Media ID to refresh URL for")
    ] = ...,
    db: Annotated[Session, Depends(get_db)] = None,
) -> dict[str, Any]:
    """
    Refresh the presigned URL for a media file.

    This endpoint fetches media details from the database and generates
    a new presigned URL with extended expiry time (7 days).

    Args:
        media_id: The ID of the media file to refresh
        db: Database session

    Returns:
        Dictionary with status, message, and updated media information
    """
    try:
        event_handler = EventHandler(db)

        # Call business logic in EventHandler
        result = await event_handler.refresh_media_presigned_url(media_id)

        return result

    except Exception as e:
        logger.exception(f"Error refreshing media URL: {str(e)}")
        return {"status": "failed", "message": f"Failed to refresh media URL: {str(e)}"}


# ── SSE helper functions ───────────────────────────────────────────────────────


def _extract_token_from_chunk(chunk: Any) -> str:
    """Extract a text token string from a LangChain stream chunk."""
    if not chunk:
        return ""
    content = chunk.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


def _serialize_tool_input(tool_input: Any) -> str:
    """Serialize a tool input value for a tool_start frame.

    Delegates to the shared sanitizer. The previous ``str(tool_input)``
    fallback fired on LangGraph's injected ToolRuntime and put the entire run
    — checkpointer reference, memory addresses, thread and checkpoint ids, the
    whole message history — into a frame the browser reads. Exported apps
    stream the same frames as the platform, so they carried the same defect.
    """
    return serialize_tool_input(tool_input)


def _extract_tool_output(raw_output: Any) -> str:
    """Normalize a tool output value to a plain string."""
    if raw_output is None:
        return ""
    if hasattr(raw_output, "content"):
        content = raw_output.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(
                block.get("text") if isinstance(block, dict) else str(block)
                for block in content
            )
        return json.dumps(content)
    if isinstance(raw_output, dict):
        return (
            raw_output.get("content")
            or raw_output.get("output")
            or json.dumps(raw_output)
        )
    return str(raw_output)


def _answer_text(response: Any) -> str:
    """A reply's ``text_response.data`` as text.

    An agent can return its result as an object there (a Decision Board flow
    returns its board state that way). Slicing that object for memory raised
    ``unhashable type: 'slice'``, which dropped the conversation history and
    recalled memory from the next turn. An object is kept as its JSON.
    """
    if not isinstance(response, dict):
        return ""
    text_response = response.get("text_response")
    if not isinstance(text_response, dict):
        return ""
    data = text_response.get("data")
    if isinstance(data, str):
        return data
    if data is None:
        return ""
    try:
        return json.dumps(data, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(data)


#: Set on a saved reply whose turn ran with ``memory: "off"``.
MEMORY_MODE_KEY = "memory_mode"


def _build_episodic_context(
    event_id: int, session_local, skip: int = 0
) -> str | None:
    """Fetch last 10 chat exchanges for this event and format as conversation history.

    ``skip``: the newest exchanges left out because the thread still holds
    them (memory modes ``conversation`` / ``on_demand``).
    """
    ep_db = session_local()
    try:
        ep_query = (
            ep_db.query(EventChat)
            .filter(EventChat.event_id == event_id)
            .order_by(EventChat.created_at.desc())
        )
        if skip > 0:
            ep_query = ep_query.offset(skip)
        ep_records = ep_query.limit(10).all()
        if not ep_records:
            return None
        lines = ["## Conversation History"]
        for chat in reversed(ep_records):
            resp = chat.agent_response or {}
            if isinstance(resp, str):
                try:
                    resp = json.loads(resp)
                except Exception:
                    resp = {}
            # A ``memory: "off"`` turn is shown in the chat but never read
            # back as history (item 10; the platform does not record it).
            if isinstance(resp, dict) and resp.get("memory_mode") == "off":  # MEMORY_MODE_KEY
                continue
            lines.append(f"User: {chat.user_question}")
            if isinstance(resp, dict):
                lines.append(f"Assistant: {_answer_text(resp)[:400]}")
        if len(lines) == 1:
            return None
        return "\n".join(lines)
    finally:
        ep_db.close()


async def _build_semantic_context(
    mem_store: Any, user_id: str, template_id: str, query: str
) -> str | None:
    """Search semantic memory and return a recalled-context block or None.

    Entries older than ``MEMORY_RETENTION_DAYS`` are left out.
    """
    sem_hits = await mem_store.search_memory(
        user_id=user_id,
        template_id=template_id,
        query=query,
        since=memory_policy.retention_cutoff_iso(),
    )
    if not sem_hits:
        return None
    seen: set[str] = set()
    lines = ["## Recalled from previous conversations:"]
    for hit in sem_hits:
        key = hit[:80].lower().strip()
        if key not in seen:
            seen.add(key)
            lines.append(f"- {hit}")
    return "\n".join(lines)


async def _load_category_context(category_id: int, app_config: dict) -> str:
    """Load workspace-template files for the given category and return a context prompt."""
    try:
        categories = app_config.get("categories", [])
        category = next(
            (cat for cat in categories if cat.get("category_id") == category_id), None
        )
        if not category:
            return ""
        category_name = category.get("category_name", "")
        workspace_templates = category.get("workspace_templates", [])
        category_dir = (
            Path(__file__).parent
            / "data"
            / "categories"
            / f"category_{category_id}_{category_name}"
        )
        if not workspace_templates or not category_dir.exists():
            return ""
        prompt = f"\n\n## CATEGORY CONTEXT - {category_name}:\n"
        for file_name in workspace_templates:
            file_path = category_dir / file_name
            if not file_path.exists():
                continue
            async with aiofiles.open(file_path, "r", encoding="utf-8") as handle:
                prompt += f"\n### File: {file_name}\n{await handle.read()}\n"
        return prompt
    except Exception as exc:
        logger.exception("Error loading category context: %s", exc)
        return ""


def _semantic_memory_store() -> Any:
    """The app's semantic store (Milvus in DEV_MODE, else Azure AI Search)."""
    from src.agent_memory import SemanticMemoryStore

    return SemanticMemoryStore()


async def _retrieve_memory_context(
    event_id: int,
    user_id: str,
    template_id: str,
    query: str,
    session_local: Any,
    memory_mode: str = memory_policy.ALWAYS,
    thread_turns: int = 0,
) -> tuple[list[str], Any]:
    """Retrieve episodic and semantic memory; returns (context_parts, mem_store).

    By ``memory_mode`` (src/utility/memory_policy.py): ``off`` reads nothing
    and returns no store; ``conversation`` / ``on_demand`` read only this
    conversation's chat rows older than the ``thread_turns`` the thread still
    holds, no semantic search, and only ``on_demand`` gets the store (to
    write); ``always`` reads as before. ``mem_store`` is None when nothing may
    be written to the semantic store.
    """
    parts: list[str] = []
    mem_store = None
    if not memory_policy.reads_episodic(memory_mode):
        return parts, mem_store
    try:
        skip = thread_turns if memory_policy.skips_thread_turns(memory_mode) else 0
        # Sync SQL: off the event loop.
        ep_context = await asyncio.to_thread(
            _build_episodic_context, event_id, session_local, skip
        )
        if ep_context:
            parts.append(ep_context)
        # Every integration shares one account, so long-term memory would carry
        # one integration's turns into another's answers. No store: nothing is
        # recalled here, and the caller skips the write.
        if str(user_id) == str(_EXTERNAL_SESSION_USER_ID):
            return parts, None
        if memory_policy.writes_semantic(memory_mode):
            mem_store = _semantic_memory_store()
        if memory_policy.reads_semantic(memory_mode) and mem_store is not None:
            sem_context = await _build_semantic_context(
                mem_store, user_id, template_id, query
            )
            if sem_context:
                parts.append(sem_context)
    except Exception as exc:
        logger.exception("[MEMORY] retrieval failed event_id=%s: %s", event_id, exc)
    return parts, mem_store


def _routing_description_only(agent_config: dict[str, Any]) -> bool:
    """C-04 (harness flag member_routing_description, read per member), as
    agentbuilder-be: a member with a routing description is handed over by
    that description alone, without its tool names. Off, or on any error:
    today's line."""
    try:
        return harness_flags.harness_flag("member_routing_description", agent_config)
    except Exception:
        logger.warning("member_routing_description unreadable; tool line kept", exc_info=True)
        return False


def _build_handoff_description(agent_config: dict[str, Any]) -> str:
    """Capability line for a supervisor handoff tool (mirror of
    agentbuilder-be agentHandler._build_handoff_description).

    Default handoff tools carry only the (mangled) agent name, so the
    supervisor routes blind and confuses similarly-named agents. Keying the
    description on the agent's actual tool inventory gives a deterministic
    routing signal no matter how the agents are named.

    An author-written routing description (``additional_conf.routing``,
    plan 2.9, exported with the agent) leads it: "Delegate to {name}. Use
    when: ... Do not use when: ...", then the tool line;
    with C-04 (member_routing_description) on for the member, without it.
    ``SUPERVISOR_AGENT_DESCRIPTIONS=false`` switches the description off
    (default on).
    """
    name = agent_config.get("agent_name") or "this agent"
    agent_type = (agent_config.get("agent_type") or "").strip()
    tools = agent_config.get("tools_names") or []
    tool_names = sorted(
        {t.get("name") for t in tools if isinstance(t, dict) and t.get("name")}
    )
    routing = (
        _routing_of(agent_config)
        if os.getenv("SUPERVISOR_AGENT_DESCRIPTIONS", "").strip().lower()
        not in ("false", "0", "no", "off")
        else None
    )
    if routing:
        head = f"Delegate to {name}."
        if routing.get("use_when"):
            head += f" Use when: {routing['use_when'].rstrip('.')}."
        if routing.get("not_when"):
            head += f" Do not use when: {routing['not_when'].rstrip('.')}."
        if not tool_names or _routing_description_only(agent_config):
            return head
        return f"{head} It can use these tools: {', '.join(tool_names[:15])}."
    head = f"Delegate to {name}"
    if agent_type:
        head += f" ({agent_type})"
    head += "."
    if not tool_names:
        return head
    shown = ", ".join(tool_names[:15])
    return (
        f"{head} It can use these tools: {shown}. "
        "Route tasks that need these specific capabilities to this agent."
    )


def _handoff_listed_tools(agent_config: dict[str, Any]) -> list[str]:
    """C-40 (harness flag handoff_brief_v2): the tool names the member's
    hand-off description shows the supervisor (_build_handoff_description's
    tool line: the first 15, sorted), which it may pass in ``use_tools``.
    [] when the description shows none: no tools, or a routing description
    with C-04 (member_routing_description) on for the member."""
    tools = agent_config.get("tools_names") or []
    tool_names = sorted(
        {t.get("name") for t in tools if isinstance(t, dict) and t.get("name")}
    )
    if not tool_names:
        return []
    routing = (
        _routing_of(agent_config)
        if os.getenv("SUPERVISOR_AGENT_DESCRIPTIONS", "").strip().lower()
        not in ("false", "0", "no", "off")
        else None
    )
    if routing and _routing_description_only(agent_config):
        return []
    return tool_names[:15]


_ROUTING_FIELDS = ("use_when", "not_when")
_ROUTING_MAX_CHARS = 600


def _agent_todos_enabled(agent_config: dict[str, Any]) -> bool:
    """Whether this agent gets the todo list (write_todos). False only when
    its ``additional_conf.todos`` is ``"off"`` (agentbuilder-be
    src/engine/todo_setting.todos_off); read leniently, never an error."""
    conf = agent_config.get("additional_conf") if isinstance(agent_config, dict) else None
    value = conf.get("todos") if isinstance(conf, dict) else None
    if isinstance(value, str) and value.strip().lower() == "off":
        return False
    # ITMLEDSI-9261 C-03 (harness flag todos_multi_step_only, on for every
    # agent created on the new harness): as on the platform, the list stays
    # only when marked multi-step, when the prompt names write_todos, or when
    # the agent holds several tasks not run as checked steps.
    if harness_flags.harness_flag("todos_multi_step_only", agent_config):
        from src.engine import prompt_tasks

        return prompt_tasks.keeps_todo_list(
            conf,
            agent_config.get("system_prompt") if isinstance(agent_config, dict) else None,
            steps_on=harness_flags.harness_flag("task_steps", agent_config),
        )
    return True


def _routing_of(agent_config: dict[str, Any]) -> dict[str, str] | None:
    """The agent's ``additional_conf.routing`` ({"use_when", "not_when"}),
    read leniently like agentbuilder-be agent_routing.routing_of: a value that
    does not validate (not an object, unknown field, not text, over 600
    characters) is ignored with a warning, never an error at run time."""
    conf = agent_config.get("additional_conf")
    value = conf.get("routing") if isinstance(conf, dict) else None
    if value is None:
        return None
    ok = isinstance(value, dict) and all(k in _ROUTING_FIELDS for k in value)
    cleaned: dict[str, str] = {}
    for field in _ROUTING_FIELDS if ok else ():
        text = value.get(field)
        if text is None:
            text = ""
        if not isinstance(text, str):
            ok = False
            break
        text = " ".join(text.split())
        if len(text) > _ROUTING_MAX_CHARS:
            ok = False
            break
        cleaned[field] = text
    if not ok:
        logger.warning(
            "Ignoring the routing description of agent %s",
            agent_config.get("agent_name"),
        )
        return None
    return cleaned if any(cleaned.values()) else None


def _workflow_supervisor_model(template_config: dict | None) -> str | None:
    """The workflow's own supervisor model, ``agent_workflow.supervisor_model``
    on the exported workflow (plan 2.7). Anything that is not a non-empty
    string reads as unset."""
    workflow = (template_config or {}).get("agent_workflow")
    if isinstance(workflow, str):
        try:
            workflow = json.loads(workflow)
        except ValueError:
            return None
    if not isinstance(workflow, dict):
        return None
    value = workflow.get("supervisor_model")
    return value.strip() if isinstance(value, str) and value.strip() else None


def _supervisor_default_model() -> str | None:
    """The platform's default supervisor model (item 17): its rule when the
    shared supervisor_planning has it (unset -> gpt-5.4; ``member`` or empty
    -> None, the strongest member's model), else ``SUPERVISOR_DEFAULT_MODEL``
    as set. A default this deployment cannot route falls through to the
    member model in _supervisor_llm."""
    setting = getattr(supervisor_planning_module, "supervisor_default_model_setting", None)
    if setting is not None:
        model, _source = setting()
        return model
    return os.getenv("SUPERVISOR_DEFAULT_MODEL", "").strip() or None


def _supervisor_llm(
    agent_builder: "AgentBuilder",
    agents_config: list,
    workflow_model: str | None = None,
):
    """LLM for the supervisor node. The model is the first usable one of
    (plan 2.7, mirror of agentbuilder-be AgentHandler._supervisor_llm):

    1. the workflow's ``agent_workflow.supervisor_model`` (``workflow_model``);
    2. ``SUPERVISOR_DEFAULT_MODEL``;
    3. the strongest model among the agents (model_tiers.best_agent_model).

    A configured model that cannot be routed here is skipped with a warning.
    The supervisor decomposes, routes and decides when work is finished, so
    it must be at least as capable as anything it directs. The effort is not
    the strongest: SUPERVISOR_REASONING_EFFORT sets it (see
    supervisor_planning). Falls back to the app's default LLM.
    """
    from src.llm_models.model_tiers import agent_model_name, best_agent_model

    candidates = [
        ("workflow setting", workflow_model, True),
        ("SUPERVISOR_DEFAULT_MODEL", _supervisor_default_model(), True),
        (
            "best agent model",
            best_agent_model([agent_model_name(a) for a in agents_config]),
            False,
        ),
    ]
    effort = supervisor_reasoning_effort()
    for source, best, configured in candidates:
        if not best:
            continue
        agent_config = next(
            (a for a in agents_config if agent_model_name(a) == best),
            {"agent_name": "supervisor", "model_name": best},
        )
        if effort:
            agent_config = {**agent_config, "reasoning_effort": effort}
        llm = agent_builder._llm_for_agent(agent_config)
        if configured and llm is agent_builder.llm:
            logger.warning(
                "Supervisor model %s (%s) could not be routed; trying the next option",
                best,
                source,
            )
            continue
        logger.info("Supervisor model: %s (%s)", best, source)
        return llm
    return agent_builder.llm


def _close_with_answer_middleware():
    """SupervisorCloseWithAnswerMiddleware when the shared supervisor_planning
    has it (item 17), else None (the older file: the old prompts apply)."""
    cls = getattr(supervisor_planning_module, "SupervisorCloseWithAnswerMiddleware", None)
    return cls() if cls is not None else None


def _supervisor_addon(
    features: Any, close_with_answer: bool, max_handoffs: int | None = None
) -> str:
    """The planning addon, asking for the answer with the closing todo
    update when the close-with-answer middleware is attached; with harness
    flag ``plan_with_earlier_turns`` (C-47, ITMLEDSI-9263) with the
    earlier-turns line in place of "plan from the current request only", with ``supervisor_todo_rules_in_tool``
    (C-44) without the todo choreography its write_todos description carries;
    ``max_handoffs`` (C-42, :func:`_supervisor_handoff_cap`) is the cap its
    acceptance-check rule quotes."""
    # Passed only when on, so the flag off calls exactly as before.
    extra: dict[str, Any] = {
        name: True
        for flag, name in (
            ("plan_with_earlier_turns", "earlier_turns"),
            ("supervisor_todo_rules_in_tool", "todo_rules_in_tool"),
        )
        if harness_flags.supervisor_flag(flag)
    }
    if max_handoffs is not None:
        extra["max_handoffs"] = max_handoffs
    if close_with_answer:
        try:
            return supervisor_planning_addon(features, close_with_answer=True, **extra)
        except TypeError:
            pass
    return supervisor_planning_addon(features, **extra)


def _agent_todo_middleware(agent_config: dict[str, Any]):
    """An agent's TodoListMiddleware: langchain's prompts, or under harness
    flag ``todo_blocked_marks_completed`` (ITMLEDSI-9261 C-35(b)) a
    description that says a blocked item is marked completed with the
    reason, as the completion nudge does."""
    from langchain.agents.middleware import TodoListMiddleware

    describe = getattr(supervisor_planning_module, "library_todo_tool_description", None)
    description = (
        describe(
            blocked_completes=harness_flags.harness_flag(
                "todo_blocked_marks_completed", agent_config
            )
        )
        if describe is not None
        else None
    )
    return TodoListMiddleware(tool_description=description) if description else TodoListMiddleware()


def _supervisor_todo_middleware(features: Any, close_with_answer: bool):
    """The supervisor's TodoListMiddleware: the platform's prompt rule when the
    shared file has it (None = the library's prompt), else the app's. Harness
    flags ``supervisor_todo_description`` (C-35(c)) and
    ``todo_blocked_marks_completed`` (C-35(b)) give it a tool description
    that matches the planning rules and the completion nudge; with
    ``supervisor_todo_rules_in_tool`` (C-44, ITMLEDSI-9263) that description
    carries the todo choreography and the prompt only the finishing rule."""
    from langchain.agents.middleware import TodoListMiddleware

    # Passed only when on, so the flag off calls exactly as before.
    moved = (
        {"todo_rules_in_tool": True}
        if harness_flags.supervisor_flag("supervisor_todo_rules_in_tool")
        else {}
    )
    kwargs: dict[str, Any] = {}
    describe = getattr(supervisor_planning_module, "supervisor_todo_tool_description", None)
    if describe is not None:
        description = describe(
            close_with_answer=close_with_answer,
            own_description=harness_flags.supervisor_flag("supervisor_todo_description"),
            blocked_completes=harness_flags.supervisor_flag("todo_blocked_marks_completed"),
            **moved,
        )
        if description:
            kwargs["tool_description"] = description
    prompt_for = getattr(supervisor_planning_module, "supervisor_todo_system_prompt", None)
    if prompt_for is not None:
        try:
            prompt = prompt_for(features, close_with_answer=close_with_answer, **moved)
        except TypeError:
            prompt = prompt_for(features)
        if prompt:
            kwargs["system_prompt"] = prompt
        return TodoListMiddleware(**kwargs)
    if features.plan_when_needed:
        kwargs["system_prompt"] = SUPERVISOR_TODO_SYSTEM_PROMPT
    return TodoListMiddleware(**kwargs)


def _app_supervisor_features(template_config: dict | None) -> Any:
    """The workflow's supervisor features as the app can run them (item 17).

    ``midrun_messages`` is turned off: a deployed app has no queue to take a
    message sent while a turn runs (its UI sends nothing then), so the
    switch would only add prompt text about messages that never arrive.
    Every other switch is supported by the app's build and runs as resolved.
    """
    import dataclasses

    features = resolve_supervisor_features(template_config)
    if getattr(features, "midrun_messages", False):
        features = dataclasses.replace(features, midrun_messages=False)
    return features


def _with_tool_collector(middleware: list, member: bool = False) -> list:
    """C-45 (harness flag ``member_typed_report``; mirror of agentbuilder-be
    AgentBuilder._with_tool_collector): a workflow member records the tools
    it calls into its run's open collector, last in its list (the innermost
    tool-call wrapper). It changes no call. Off, or not a member (a helper is
    built from the member's list before this is added): the list as it was."""
    if not member or not harness_flags.supervisor_flag(member_report.FLAG):
        return middleware
    return [*middleware, member_report.ToolRunCollectorMiddleware()]


def _with_spend_count(middleware: list, member: bool = False, helper: bool = False) -> list:
    """ITMLEDSI-9263 hand-off limit (harness flag ``turn_spend_block``; mirror
    of agentbuilder-be AgentBuilder._with_spend_count): a workflow member
    counts its model calls into its run's open counter, last in its list
    (the innermost model-call wrapper). Exported-app agents have no
    per-member token budget of their own (pre-existing); the member run's
    share of the block ends it (review B-M1: one closing call, then the run
    ends). Off, or not a member (review round 2 B2-M2: a lone agent gets no
    extra after_model node nor state key, as on the platform): the list as
    it was. ``helper``: the member's helper delegate, which shares the
    member's counter but does not set its ``last`` call (review round 3)."""
    if not member or not harness_flags.supervisor_flag(turn_spend.FLAG):
        return middleware
    return [*middleware, turn_spend.SpendCountMiddleware(helper=helper)]


def _handoff_tools_for(
    agents_array: list,
    features=None,
    max_handoffs=None,
    spend_limit=None,
    for_each_bound=False,
    brief_v2=False,
    by_reference=False,
) -> list:
    """One capability-described handoff tool per agent. create_supervisor
    uses these instead of its name-only defaults when a handoff tool is
    supplied for every agent. Under SUPERVISOR_BATCH_TODOS they also accept
    a write_todos call in the same response (see supervisor_planning).
    ``features``: the workflow's SupervisorFeatures (task arguments).
    ``max_handoffs``: the per-agent cap (C-42); None is today's.
    ``for_each_bound``: run_for_each is bound (C-157); a run_for_each call
    beside a transfer is answered, not dropped (review B-M3).
    ``brief_v2`` (C-40, harness flag handoff_brief_v2; mirror of
    agentbuilder-be agentHandler._handoff_tools_for): each tool also takes
    out_of_scope, and use_tools for a member whose description lists its
    tools; every transfer's use_tools is checked against its own member's
    bound tools. ``by_reference`` (C-150, harness flag handoff_by_reference;
    with brief_v2): a member that binds read_tool_output also takes handles
    of this turn's stored answers."""
    member_tools = _member_tools_of(agents_array) if brief_v2 else None
    readers = _member_readers_of(agents_array) if brief_v2 and by_reference else None
    return [
        create_supervisor_handoff_tool(
            agent_name=agent.name,
            description=getattr(agent, "handoff_description", None)
            or f"Delegate a task to {agent.name}.",
            features=features,
            **({"max_handoffs": max_handoffs} if max_handoffs is not None else {}),
            **({"spend_limit": spend_limit} if spend_limit is not None else {}),
            **({"for_each_bound": True} if for_each_bound else {}),
            **({"brief_v2": True, "member_tools": member_tools} if brief_v2 else {}),
            **({"by_reference": True, "readers": readers} if readers is not None else {}),
        )
        for agent in agents_array
    ]


def _member_readers_of(agents_array: list) -> frozenset:
    """C-150 (mirror of agentbuilder-be agentHandler._member_readers_of): the
    members that bind read_tool_output, so a handle they are given can be
    read; an imported member never."""
    return frozenset(
        agent.name
        for agent in agents_array
        if not getattr(agent, "imported_source", None)
        and supervisor_planning_module.member_reads_results(agent)
    )


def _member_tools_of(agents_array: list) -> dict:
    """C-40: per member name, the names its use_tools may take mapped to its
    bound tools (supervisor_planning.member_tool_names); a member that lists
    no tools has none."""
    found = {}
    for agent in agents_array:
        if getattr(agent, "imported_source", None):
            continue
        names = supervisor_planning_module.member_tool_names(
            agent, getattr(agent, "handoff_listed_tools", None)
        )
        if names:
            found[agent.name] = names
    return found


def _supervisor_handoff_cap(agents_array) -> int | None:
    """C-42 (ITMLEDSI-9263; mirror of agentbuilder-be
    agentHandler._supervisor_handoff_cap): with harness flag
    ``handoff_cap_from_budget`` on, the per-agent transfer cap
    ``max(SUPERVISOR_MAX_HANDOFFS_PER_AGENT, SUPERVISOR_RUN_LIMIT // members)``;
    None with it off (today's fixed cap). The prompt and the transfer tools
    resolve it from the same members, so the supervisor is told the cap that
    is enforced. It is a backstop behind the turn spend block: it applies
    only when ``turn_spend_block`` is on too."""
    if not (
        harness_flags.supervisor_flag("handoff_cap_from_budget")
        and harness_flags.supervisor_flag(turn_spend.FLAG)
    ):
        return None
    return supervisor_planning_module.handoff_cap(len(agents_array or []))


def _supervisor_spend_limit(agents_array) -> int | None:
    """ITMLEDSI-9263 hand-off limit (mirror of agentbuilder-be
    agentHandler._supervisor_spend_limit): with harness flag
    ``turn_spend_block`` on, the turn's token block; exported-app members
    have no budget of their own, so the base is the default member budget.
    None with it off."""
    if not harness_flags.supervisor_flag(turn_spend.FLAG):
        return None
    return turn_spend.spend_limit([None for _ in agents_array or []])


def _supervisor_result_store() -> tuple[list, Any]:
    """Where an oversized member result goes (plan 2.12; mirror of
    agentbuilder-be agentHandler._supervisor_result_store): the reader tool
    the supervisor gets, and the function wrap_agent_node stores a result
    with (``(text, handle_seed, config) -> handle``). The app's tool-result
    store (``_app_tool_result_store``: its Redis under its prefix when it has
    one), scoped by the run's thread_id like a tool result. The supervisor's
    context guard stores the member results it cuts here too (``spill.context``,
    SA-2). ``([], None)`` when it cannot be built: results then stay whole."""
    try:
        from src.engine.tool_result_store import ToolResultContext, handle_for, make_read_tool

        context = ToolResultContext(_app_tool_result_store())
    except Exception:
        logger.warning("Supervisor result store unavailable", exc_info=True)
        return [], None

    def spill(
        text: str, handle_seed: str, config: Any, *, need_shared: bool = False
    ) -> str | None:
        handle = handle_for(handle_seed)
        # False: only this process holds it (Redis down). The handle still
        # bounds the result; a caller that can keep the text inline instead
        # asks for need_shared.
        if context.store.put(context.scope(config), handle, text) is False and need_shared:
            return None
        return handle

    spill.context = context
    # The supervisor reads up to SUPERVISOR_RESULT_READ_CHARS per call, so one
    # read fetches the rest of a cut result; members keep 16,000.
    return [
        make_read_tool(
            context, max_length=supervisor_planning_module.supervisor_result_read_chars()
        )
    ], spill


def _supervisor_context_guard(model, agents_array, result_spill) -> list:
    """The supervisor's context guard (CONTEXT-MANAGEMENT-GAPS-PLAN SA-2;
    agentbuilder-be agentHandler._supervisor_context_guard), or ``[]`` when
    ``APP_CONTEXT_GUARD`` is off or it cannot be built. Sized from the
    supervisor's model; ``SUPERVISOR_CLEAR_OLD_RESULTS`` /
    ``SUPERVISOR_CLEAR_KEEP`` from the environment, never the workflow's
    switches."""
    if not memory_policy.env_bool("APP_CONTEXT_GUARD", True):
        return []
    try:
        from src.engine.supervisor_context_guard import (
            SupervisorContextGuardMiddleware,
            supervisor_clear_keep,
            supervisor_clear_old_results_enabled,
        )

        return [
            SupervisorContextGuardMiddleware(
                model_name=(
                    getattr(model, "deployment_name", None)
                    or getattr(model, "model_name", None)
                    or os.getenv("MODEL_NAME")
                    or os.getenv("OPENAI_MODEL")
                ),
                member_names=[a.name for a in agents_array],
                result_context=getattr(result_spill, "context", None),
                clear_old_results=supervisor_clear_old_results_enabled(),
                keep=supervisor_clear_keep(),
            )
        ]
    except Exception as exc:  # noqa: BLE001 - never the reason a workflow cannot run
        logger.warning("[CONTEXT_GUARD] supervisor guard not attached (%s)", type(exc).__name__)
        return []


def _apply_supervisor_cache_key(llm: Any) -> Any:
    """The supervisor's client with ``prompt_cache_key`` set (SA-4; the
    platform's string ``workflow:{template_id}:supervisor``), on a copy: the
    client is the one cached per model and shared with the agents.
    ``APP_PROMPT_CACHE_KEY=false`` leaves it unset. Never raises."""
    if llm is None:
        return llm
    try:
        if not memory_policy.env_bool("APP_PROMPT_CACHE_KEY", True):
            return llm
        if "prompt_cache_key" not in (getattr(type(llm), "model_fields", None) or {}):
            return llm
        keyed = llm.model_copy()
        keyed.prompt_cache_key = f"workflow:{AOS_APP_ID}:supervisor"
        return keyed
    except Exception:
        logger.debug("Supervisor prompt_cache_key not applied", exc_info=True)
        return llm


_AGENT_CALLING_ADDON = (
    "\n # Important Instruction for Agents\n"
    "Agents will already have tool configurations assigned to them. "
    "Focus on answering the user's query using the appropriate Agents. "
    "If you encounter configuration-related errors, proceed with calling the Agent with the User Query."
)


def _agent_calling_addon() -> str:
    """The supervisor's "Important Instruction for Agents" text.

    C-34 / C-35(e) (ITMLEDSI-9261): it tells the supervisor to call a member
    "with the User Query", but a member sees only the task it is handed.
    ``drop_agent_calling_addon`` on: nothing is sent. Off: today's text.
    """
    if harness_flags.supervisor_flag("drop_agent_calling_addon"):
        return ""
    return _AGENT_CALLING_ADDON


def _supervisor_system_prompt(
    prompt: str, features: Any, close_with_answer: bool, max_handoffs: int | None = None
) -> str:
    """The planning supervisor's system prompt: ``prompt`` with the planning
    addon, which a guardrail-contract prompt already carries. Harness flag
    ``supervisor_addon_once`` off (today): skipped only when the prompt ends
    with the v1 reminder. On (C-31, ITMLEDSI-9261): added only when the
    prompt does not already contain it, whatever its closing reminder."""
    addon = _supervisor_addon(features, close_with_answer, max_handoffs)
    if harness_flags.supervisor_flag("supervisor_addon_once"):
        return prompt if addon.strip() in prompt else prompt + addon
    return prompt if prompt.endswith(guardrail_layout.REMINDERS) else prompt + addon


def _create_planning_supervisor(
    agents_array, model, prompt, extra_tools=None, features=None
):
    """create_supervisor equivalent whose supervisor node is built like the
    app's own agents: plan-then-act (TodoListMiddleware — the plan is a
    write_todos call, streamed to the UI as 'todo' frames) plus
    run-to-completion (a final answer with open todos jumps back to the
    model). Mirror of agentbuilder-be agentHandler._create_planning_supervisor.

    The outer state carries ``supervisor_turn`` (SupervisorGraphState), so the
    supervisor's todos and its model-call count survive a handoff and
    completion is enforced after the first one (plan 2.3). ``features``: the
    workflow's SupervisorFeatures, resolved once by the caller; None reads
    the environment.

    ``result_contract``: an oversized member result is stored in the app's
    tool-result store and the supervisor reads it through read_tool_output
    (``_supervisor_result_store``). The context guard is innermost
    (``_supervisor_context_guard``, SA-2). Not mirrored: mid-run messages (the
    app has no queue to take them from, so that middleware is never attached
    and the feature is inert here).
    """
    from langgraph.graph import END, START, StateGraph
    from langgraph_supervisor.supervisor import _make_call_agent

    from src.engine import final_step  # C-166: the forced final step

    if features is None:
        features = _app_supervisor_features(None)
    close_with_answer = _close_with_answer_middleware()
    # SupervisorSplitTransferMiddleware (ITMLEDSI-8949 H1) when the shared
    # supervisor_planning has it and SUPERVISOR_SPLIT_MIXED_TRANSFER is on
    # (default off): a transfer next to another tool then runs after that
    # tool, with its result kept.
    split_cls = getattr(supervisor_planning_module, "SupervisorSplitTransferMiddleware", None)
    split_on = getattr(supervisor_planning_module, "split_mixed_transfer_enabled", None)
    split_transfers = split_cls() if split_cls and split_on and split_on() else None
    if features.midrun_messages:
        logger.warning(
            "[SUPERVISOR] midrun_messages is on but has no effect in a "
            "deployed app (no message queue)"
        )
    run_limit = supervisor_run_limit()
    # C-42: one cap for the addon, the transfer tools and their refusal.
    handoff_cap = _supervisor_handoff_cap(agents_array)
    # ITMLEDSI-9263 turn_spend_block: one token block for the transfer tools,
    # the member nodes (the ledger) and the limit middleware.
    spend_limit = _supervisor_spend_limit(agents_array)
    # C-40 (harness flag handoff_brief_v2): the brief shape, task hand-offs only.
    brief_v2 = features.task_handoffs and harness_flags.supervisor_flag("handoff_brief_v2")
    # C-45 (harness flag member_typed_report): the member's typed report, under
    # the result contract only.
    typed_report = features.result_contract and harness_flags.supervisor_flag(
        "member_typed_report"
    )
    # C-150 (harness flag handoff_by_reference): answers by handle, on top of
    # C-40 and C-45, and only when some member can read a handle
    # (APP_TOOL_RESULT_STORE=false: no reader, the answer stays inline).
    by_reference = (
        brief_v2
        and typed_report
        and harness_flags.supervisor_flag("handoff_by_reference")
        and bool(_member_readers_of(agents_array))
    )
    # C-46 (harness flag member_visual_passthrough): a member's visuals by
    # ref, on top of C-45 and only with the store (wrap_agent_node checks it).
    visual_passthrough = typed_report and harness_flags.supervisor_flag(
        member_visuals.FLAG
    )
    # C-134(b) (harness flag member_brief_only): a conversation the supervisor
    # chose to share (brief_context) without its internal traffic. With
    # brief_context off every transfer shares the full conversation, the
    # workflow's own choice, kept as it is.
    brief_only = features.task_handoffs and features.brief_context and harness_flags.supervisor_flag("member_brief_only")
    # result_contract (2.12): an oversized member result is stored and the
    # supervisor reads it through read_tool_output.
    result_tools, result_spill = (
        _supervisor_result_store() if features.result_contract else ([], None)
    )
    # ask_user (2.16): the supervisor's own tool; members never get it.
    ask_tools = [create_ask_user_tool()] if features.ask_user else []
    # C-157 (harness flag for_each_step): run_for_each, its dispatcher and one
    # item node per member, as on the platform; only with turn_spend_block on
    # too (its items count toward the token block).
    for_each = None
    if harness_flags.supervisor_flag("for_each_step") and spend_limit is not None:
        from src.engine import supervisor_for_each as for_each
    supervisor_agent = create_agent(
        model=model,
        tools=[
            *(extra_tools or []),
            *result_tools,
            *ask_tools,
            *_handoff_tools_for(
                agents_array, features, handoff_cap, spend_limit,
                for_each_bound=for_each is not None,
                brief_v2=brief_v2,
                by_reference=by_reference,
            ),
            *(
                [
                    for_each.create_for_each_tool(
                        agent_names=[agent.name for agent in agents_array],
                        spend_limit=spend_limit,
                    )
                ]
                if for_each is not None
                else []
            ),
        ],
        # A guardrail-contract prompt already carries the planning addon
        # ahead of its closing GUARDRAIL REMINDER.
        system_prompt=_supervisor_system_prompt(
            prompt, features, close_with_answer is not None, handoff_cap
        ),
        # supervisor_turn in and out: todos and the call count survive a
        # handoff.
        state_schema=SupervisorAgentState,
        middleware=[
            # C-157: first, a for-each job its turn left open is closed with
            # the rows it has, before anything reads the thread.
            *([for_each.ForEachCloseMiddleware()] if for_each is not None else []),
            SupervisorTurnMiddleware(),
            # SUPERVISOR_SPLIT_MIXED_TRANSFER (default off): right after the
            # turn middleware (see SupervisorSplitTransferMiddleware).
            *([split_transfers] if split_transfers is not None else []),
            # plan_when_needed: a todo prompt that does not contradict the
            # planning addon about batching (the library's does).
            _supervisor_todo_middleware(features, close_with_answer is not None),
            SupervisorRunToCompletionMiddleware(
                run_limit=run_limit,
                agent_names=[
                    getattr(agent, "registry_name", None) or agent.name
                    for agent in agents_array
                ],
                known_names=[agent.name for agent in agents_array] + [SUPERVISOR_NODE],
                turn_key=SUPERVISOR_TURN_KEY,
                on_event=bump_stat,
                notes_as_tool_results=harness_flags.supervisor_flag("notes_as_tool_results"),
                no_escape_line=harness_flags.supervisor_flag("nudge_no_escape_line"),
                # ITMLEDSI-9261 N1: the forced final call is no call for the
                # wrap-up after a cut.
                final_step_on=harness_flags.supervisor_flag(final_step.FLAG),
            ),
            # A cut-off handoff goes back to the model (item 16); its
            # after_model runs before run-to-completion's.
            ToolCallReaskMiddleware(
                notes_as_tool_results=harness_flags.supervisor_flag("notes_as_tool_results")
            ),
            # C-10: after the re-ask, an invalid call nothing answers is taken
            # off its reply (platform_notes.settle_invalid_calls).
            platform_notes.InvalidCallSettleMiddleware(),
            # ask_user: ends the turn after the call is counted and before
            # the completion check (see SupervisorAskUserMiddleware).
            *([SupervisorAskUserMiddleware()] if features.ask_user else []),
            # Last with an after_model: it runs first, so no jump skips the count.
            # C-166 (harness flag forced_final_step): the last allowed call
            # answers with tool_choice none and ends the turn.
            # The keyword only when the flag is on: off, the call is today's.
            SupervisorCallLimitMiddleware(
                run_limit=run_limit,
                **(
                    # The wrap-up note as an internal human message: after a
                    # handoff the last reply is not one the supervisor made.
                    {"final_step": final_step.FinalStep(run_limit=run_limit, limit_on=True)}
                    if harness_flags.supervisor_flag(final_step.FLAG)
                    else {}
                ),
                # The token block's stop: plain text, the run limit's own way.
                **({"spend_limit": spend_limit} if spend_limit is not None else {}),
            ),
            # Last (before_model only): the answer written with the closing
            # todo update ends the turn (item 17; newer supervisor_planning).
            *([close_with_answer] if close_with_answer is not None else []),
            # SA-2: the context guard, innermost so it sizes what is sent
            # (todo prompt included). Nothing changes under its threshold.
            *_supervisor_context_guard(model, agents_array, result_spill),
        ],
        name="supervisor",
    )
    builder = StateGraph(
        for_each.ForEachGraphState if for_each is not None else SupervisorGraphState
    )
    builder.add_node(
        supervisor_agent,
        destinations=tuple(agent.name for agent in agents_array)
        + ((for_each.DISPATCH_NODE,) if for_each is not None else ())
        + (END,),
    )
    builder.add_edge(START, supervisor_agent.name)
    from src.llm_models.model_tiers import _is_claude

    cache_anchor = harness_flags.supervisor_flag("handoff_cache_anchor")  # C-136

    def _member_node(agent, **item):
        # Routed by Command instead of a static edge: back to the
        # supervisor, or to END on a direct-return transfer; a member
        # failure or timeout comes back to the supervisor as a reply it
        # can act on (see supervisor_planning.wrap_agent_node). ``item``:
        # C-157's item mode.
        return wrap_agent_node(
            _make_call_agent(
                agent,
                "last_message",
                add_handoff_back_messages=True,
                supervisor_name="supervisor",
            ),
            agent.name,
            supervisor_agent.name,
            features=features,
            result_spill=None if item else result_spill,
            cache_anchor=cache_anchor,
            first_token_gate=cache_anchor
            and _is_claude(getattr(agent, "selected_model", None))
            and not getattr(agent, "per_call_tools", False)
            and _claude_prompt_cache_on(),
            **({"spend_limit": spend_limit} if spend_limit is not None else {}),
            **({"brief_v2": True} if brief_v2 else {}),
            **({"typed_report": True} if typed_report else {}),
            **({"by_reference": True} if by_reference else {}),
            **({"visual_passthrough": True} if visual_passthrough else {}),
            **({"brief_only": True} if brief_only else {}),
            **item,
        )

    for agent in agents_array:
        builder.add_node(
            agent.name,
            _member_node(agent),
            destinations=agent_node_destinations(supervisor_agent.name),
        )
    if for_each is not None:
        for_each.add_for_each_nodes(
            builder,
            [
                (agent.name, _member_node(agent, for_each=for_each.ITEM_HOOKS), None)
                for agent in agents_array
            ],
            supervisor_name=supervisor_agent.name,
            result_spill=result_spill,
            spend_limit=spend_limit,
        )
    return builder


async def _load_agents_for_sse(
    agent_builder: Any,
    agents_config: list[dict],
    event_id: int,
    combined_prompt: str,
    extra_addenda: list[str] | None = None,
    artifact_scope: dict[str, Any] | None = None,
    response_format: str | None = None,
    single_agent_tools: list | None = None,
    single_agent_prompt: str = "",
    single_agent_ask: str | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    """Load all agents; returns (agents_array, agents_config_dict).

    ``artifact_scope``: the turn's HTML-artifact scope. A lone agent IS the
    app and always gets the tools; in a multi-agent app the supervisor has
    them, and a sub-agent only when its own exported toggle
    (``additional_conf.artifacts_enabled``) is on, as on the platform.
    ``response_format``: the lone agent's format block (members keep theirs).
    ``single_agent_tools`` / ``single_agent_prompt``: a lone agent's turn tools
    (recall_memory, remember) and their add-ons; members never get them.
    ``single_agent_ask``: C-21, who can answer a lone agent's ask_user.
    """
    agents_array: list[Any] = []
    agents_config_dict: dict[str, Any] = {}
    single = len(agents_config) == 1
    for agent_config in agents_config:
        try:
            agent_scope = None
            if artifact_scope and (
                single
                or artifacts_rt.flag(
                    (agent_config.get("additional_conf") or {}).get("artifacts_enabled")
                )
            ):
                agent_scope = {**artifact_scope, "node": agent_config.get("agent_name")}
            agent = await agent_builder.load_agent(
                agent_config,
                session_id=str(event_id),
                additional_prompt=combined_prompt,
                extra_addenda=extra_addenda,
                artifact_scope=agent_scope,
                response_format=response_format if single else None,
                extra_tools=single_agent_tools if single else None,
                extra_prompt=single_agent_prompt if single else "",
                **({"ask_user": single_agent_ask} if single and single_agent_ask else {}),
                # Derived done checks never run (ITMLEDSI-9261 follow-up T1);
                # member is passed on and no longer changes the checks.
                member=not single,
            )
            # Capability-based handoff description read back in _handoff_tools_for.
            agent.handoff_description = _build_handoff_description(agent_config)
            agent.handoff_listed_tools = _handoff_listed_tools(agent_config)  # C-40
            # The name the plan's [Agent Name] todos use (completion nudges).
            agent.registry_name = agent_config.get("agent_name")
            # C-136: which route the member's model takes (first-token gate).
            from src.llm_models.model_tiers import agent_model_name

            agent.selected_model = agent_model_name(agent_config)
            agents_array.append(agent)
            # Masked like the system prompt's copy (agentHandler sends
            # redact_sensitive): ToolConfigurationMiddleware writes the stored
            # secret into every call, and a plaintext connection string in the
            # user turn gets it refused by the ROKGPT gateway.
            agents_config_dict[agent_config["agent_name"]] = _masked_tool_config(
                agent_config.get("tool_configuration", {})
            )
        except ToolAccessError:
            # A saved tool is unavailable: the turn fails with that message
            # (plan 1.20) rather than run the workflow without the agent.
            raise
        except Exception as exc:
            logger.exception(
                "Failed to load agent %s: %s", agent_config.get("agent_name"), exc
            )
    return agents_array, agents_config_dict


def _save_chat_and_enrich(
    event_id: int,
    user_id: int,
    query: str,
    response_json: dict[str, Any],
    app_config: dict[str, Any],
    session_local: Any,
    trace: list[dict[str, Any]] | None = None,
) -> int | None:
    """Persist the chat record (response and trace included); returns chat_id.

    Sync: callers run it in a thread. It no longer queues the Celery
    ``enrich_interaction`` task: an app deploys no worker, so the queue only
    grew, and the task rewrote the two fields this row is saved with.
    """
    db = session_local()
    try:
        event_record = db.query(Events).filter(Events.event_id == event_id).first()
        if not event_record:
            event_record = Events(
                event_id=event_id,
                template_id=app_config["metadata"]["original_template_id"],
                app_id=app_config["metadata"]["original_template_id"],
                project_id=app_config["metadata"]["original_project_id"],
                user_id=user_id,
                title=f"Chat Session {event_id}",
                description="Auto-generated chat session",
                status="open",
                priority="medium",
                source="sse",
            )
            db.add(event_record)
            db.commit()
        chat_record = EventChat(
            event_id=event_id,
            user_id=user_id,
            project_id=app_config["metadata"]["original_project_id"],
            app_id=app_config["metadata"]["original_template_id"],
            user_question=query,
            agent_response=response_json,
            trace=trace or None,
        )
        db.add(chat_record)
        db.commit()
        db.refresh(chat_record)
        chat_id = chat_record.id
        try:
            from src.utility.event_chat_cache import invalidate_event_chats

            invalidate_event_chats(event_id)
        except Exception:
            logger.exception("Chat cache invalidation failed event_id=%s", event_id)
        return chat_id
    finally:
        db.close()


async def _sse_close_publisher(redis_pub: Any) -> None:
    """Safely close a Redis publisher connection."""
    if redis_pub is None:
        return
    try:
        await redis_pub.aclose()
    except Exception:
        pass


async def _sse_publish(
    redis_pub: Any,
    pub_channel: str,
    event_name: str,
    data: dict[str, Any],
    trace: list[dict[str, Any]] | None = None,
) -> None:
    """Publish a single named event to Redis for SSE consumers.

    When ``trace`` is given, non-token frames are also accumulated on it for
    durable persistence alongside the final response.
    """
    try:
        if trace is not None:
            append_trace_event(trace, event_name, data)
        frame = json.dumps({"event": event_name, "data": data})
        await redis_pub.publish(pub_channel, frame)
        # Replay buffer so clients can reattach mid-run. Tail-capped + TTL'd
        # (mirrors the main app's _AgentSsePublisher).
        buffer_key = f"{pub_channel}:events"
        pipe = redis_pub.pipeline()
        pipe.rpush(buffer_key, frame)
        pipe.ltrim(buffer_key, -500, -1)
        pipe.expire(buffer_key, 3600)
        await pipe.execute()
    except Exception as exc:
        logger.exception("SSE publish failed event=%s: %s", event_name, exc)


def _failed_tool_end(event: dict) -> dict | None:
    """``on_tool_error`` as the ``on_tool_end`` to publish, or None for an
    interrupt (the call is waiting, not over). Only our own words go to the
    client: an exception's text can hold addresses, tokens or headers."""
    error = (event.get("data") or {}).get("error")
    if isinstance(error, GraphBubbleUp):
        return None
    kind = type(error).__name__
    if kind in ("McpConnectionLost", "McpCallTimeout", "McpServerNoAnswer"):
        text = str(error)  # ours: the tool's name and what happened
    elif kind == "CancelledError":
        text = "The tool was stopped before it finished."
    else:
        text = f"The tool failed ({kind})."
    return {**event, "data": {"output": text}}


async def _handle_tool_end_event(
    event: dict[str, Any],
    session_id: str,
    redis_pub: Any,
    pub_channel: str,
    trace: list[dict[str, Any]] | None = None,
    lanes: dict[str, str] | None = None,
    turn_artifacts: Any = None,
) -> dict[str, Any] | None:
    """Handle an on_tool_end stream event and return any prompt-marketplace payload.

    A created/updated HTML artifact also gets its own ``artifact`` frame (same
    lane fields) and is remembered on ``turn_artifacts`` for the done envelope.
    """
    # write_todos was surfaced as a 'todo' event; skip its generic end.
    if event.get("name") == TODO_TOOL_NAME:
        return None
    raw_output = event["data"].get("output")
    output = _extract_tool_output(raw_output)
    payload = None
    # A failed search (status "error", the tool's own text) carries no results.
    if _is_prompt_marketplace_tool_name(event.get("name")) and (
        getattr(raw_output, "status", None) != "error"
    ):
        parsed = _parse_prompt_marketplace_payload(output)
        if parsed:
            payload = parsed
    fields = frame_node_fields(event, lanes)
    if fields:
        # A lane needs the name to pair the end with its start chip.
        fields = {"tool": event.get("name"), **fields}
    await _sse_publish(
        redis_pub,
        pub_channel,
        "tool_end",
        {"output": output[:800], "message_id": session_id, **fields},
        trace=trace,
    )
    artifact_payload = artifacts_rt.artifact_frame(
        event.get("name"), output, session_id, fields
    )
    if artifact_payload is not None:
        await _sse_publish(
            redis_pub, pub_channel, "artifact", artifact_payload, trace=trace
        )
        if turn_artifacts is not None:
            turn_artifacts.add(artifact_payload)
    return payload


def _accumulate_usage(usage: dict[str, Any], event: dict[str, Any]) -> None:
    """Add an on_chat_model_end event's usage_metadata into the running total.

    Fail-open, lightweight stand-in for the main app's metrics callback:
    token counts and call counts only, no pricing (cost_usd stays None).
    """
    try:
        meta = getattr(event["data"].get("output"), "usage_metadata", None) or {}
        usage["llm_calls"] += 1
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            usage[key] += meta.get(key) or 0
    except Exception:
        logger.exception("Usage accumulation failed")


async def _publish_model_chunk(
    event: dict[str, Any],
    session_id: str,
    redis_pub: Any,
    pub_channel: str,
    token_buf: list[str],
    trace: list[dict[str, Any]],
    lanes: dict[str, str] | None = None,
) -> None:
    """Emit one streamed model chunk as 'thinking' and/or 'token' frames."""
    chunk = event["data"].get("chunk")
    # Which lane produced the chunk (supervisor / agent); empty when the run
    # has no lanes or tagging is off, so the frame is unchanged.
    fields = frame_node_fields(event, lanes)
    # Reasoning summary streams as a separate 'thinking' event so the
    # UI can show it apart from the final answer.
    reasoning = extract_reasoning(chunk)
    if reasoning or _extract_token_from_chunk(chunk):
        # The user has seen output: no model fallback from here (item 11).
        turn_notices.mark_streamed()
    if reasoning:
        await _sse_publish(
            redis_pub,
            pub_channel,
            "thinking",
            {"text": reasoning, "message_id": session_id, **fields},
            trace=trace,
        )
    token = _extract_token_from_chunk(chunk)
    if token:
        # An agent lane's text is its own work, not the answer: the answer is
        # read from the graph state after the run or streamed by the
        # supervisor lane.
        if is_answer_lane(fields):
            token_buf.append(token)
        await _sse_publish(
            redis_pub,
            pub_channel,
            "token",
            {"token": token, "message_id": session_id, **fields},
        )


async def _publish_tool_start(
    event: dict[str, Any],
    session_id: str,
    redis_pub: Any,
    pub_channel: str,
    token_buf: list[str],
    trace: list[dict[str, Any]],
    lanes: dict[str, str] | None = None,
) -> None:
    """Emit a tool_start frame — or a 'todo' frame for the checklist tool.

    Either way the answer lane's token buffer is cleared: text streamed
    before a tool call is preamble, not part of the final answer. An agent
    lane's tool call leaves the buffer alone.
    """
    tool_input = event["data"].get("input", {})
    fields = frame_node_fields(event, lanes)
    # The plan-then-act checklist rides in as a write_todos tool call;
    # emit it as a dedicated 'todo' event instead of a generic chip.
    if event["name"] == TODO_TOOL_NAME:
        todos = parse_todos(tool_input)
        if todos is not None:
            await _sse_publish(
                redis_pub,
                pub_channel,
                "todo",
                {"todos": todos, "message_id": session_id, **fields},
                trace=trace,
            )
            if is_answer_lane(fields):
                token_buf.clear()
            return
    # An artifact page is never streamed: its chip shows {title, bytes}.
    artifact_input = artifacts_rt.redacted_tool_input(event["name"], tool_input)
    await _sse_publish(
        redis_pub,
        pub_channel,
        "tool_start",
        {
            "tool": event["name"],
            "input": (
                artifact_input
                if artifact_input is not None
                else _serialize_tool_input(tool_input)
            ),
            "message_id": session_id,
            **fields,
        },
        trace=trace,
    )
    if is_answer_lane(fields):
        token_buf.clear()


def _chat_run_metrics(user_id: int, event_id: int, session_id: str) -> Any:
    """The platform's metrics callback for one chat turn, or None.

    Records the turn as the platform records a workflow chat (entry point
    ``template_chat``) and, at finalize, hands it to the relay that reports it
    to the platform (``src.observability``). None when this deployment has no
    telemetry key, and on any error: telemetry never stops a chat.
    """
    try:
        from src.observability import telemetry_relay

        if not telemetry_relay.enabled():
            return None
        from src.observability.context import RunContext
        from src.observability.metrics_callback import AosMetricsCallback

        return AosMetricsCallback(
            RunContext(
                # The platform stamps the project and workflow snapshot from
                # its own record of this deployment.
                project_id=None,
                user_id=user_id,
                entry_point="template_chat",
                template_id=AOS_APP_ID,
                event_id=str(event_id),
                thread_id=str(event_id),
                message_id=session_id,
            )
        )
    except Exception:
        logger.exception("Chat run metrics could not be started")
        return None


def _chat_user_email(user_id: Any) -> str | None:
    """The signed-in user's email (synced from the platform at launch), or None."""
    session = SessionLocal()
    try:
        user = session.query(AppUser).filter(AppUser.id == int(user_id)).first()
        return (user.email or None) if user else None
    except Exception:
        logger.debug("Could not read the email of user %s", user_id, exc_info=True)
        return None
    finally:
        session.close()


def _finish_chat_run_metrics(metrics: Any, error: Any = None) -> None:
    """Close the turn's metrics; never raises (finalize is fail-open)."""
    if metrics is None:
        return
    metrics.finalize(status="error" if error is not None else "ok", error=error)


async def _stream_agent_events(
    supervisor_app: Any,
    config_query: str,
    event_id: int,
    session_id: str,
    redis_pub: Any,
    pub_channel: str,
    callbacks: list[Any] | None = None,
    turn_artifacts: Any = None,
    query: str | None = None,
    token_buf: list[str] | None = None,
    trace: list[dict[str, Any]] | None = None,
) -> tuple[list[str], dict[str, Any] | None, list[dict[str, Any]], dict[str, Any]]:
    """Stream all LangGraph events and publish token/thinking/todo/tool/usage
    frames to Redis.

    ``callbacks`` ride the run config (invoke-config only, as on the platform:
    a callback on the model as well would count every call twice).
    ``query``: the user's own text, kept as the stored turn (_turn_message).
    ``token_buf`` / ``trace``: the caller's lists, filled as the run goes, so
    a stopped turn can still save its partial answer.

    Returns ``(token_buf, prompt_marketplace_payload, trace, usage)``.
    """
    token_buf = token_buf if token_buf is not None else []
    trace = trace if trace is not None else []
    usage: dict[str, Any] = {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "llm_calls": 0,
        "cost_usd": None,
        "unpriced": True,
    }
    prompt_marketplace_payload: dict[str, Any] | None = None
    # Supervisor apps carry their lane names; single agents have none and
    # their frames stay untagged (see supervisor_planning.frame_node_fields).
    lanes = getattr(supervisor_app, "stream_lanes", None)
    run_config: dict[str, Any] = {
        "configurable": {"thread_id": app_redis_keys.thread_id(event_id)},
        # A supervisor app carries a limit that follows its run limit.
        "recursion_limit": getattr(supervisor_app, "aos_recursion_limit", None) or 500,
    }
    if callbacks:
        run_config["callbacks"] = callbacks
    async for event in supervisor_app.astream_events(
        {
            "messages": [
                _turn_message(config_query, query)
                if query is not None
                else {"role": "user", "content": config_query}
            ]
        },
        run_config,
        version="v2",
    ):
        event_type = event["event"]
        if event_type == "on_chat_model_stream":
            # MU-7: nor is a guardrail judge's (guardian_judge.JUDGE_TAG,
            # spelled out: an app's judge may be older or newer than this file).
            if delegate.is_helper_event(event) or "aos_guardrail_judge" in (event.get("tags") or ()):
                # C-20: a helper's text is its work for the agent, never the
                # answer (its usage still counts, on_chat_model_end).
                continue
            await _publish_model_chunk(
                event, session_id, redis_pub, pub_channel, token_buf, trace, lanes
            )
        elif event_type == "on_chat_model_end":
            _accumulate_usage(usage, event)
            await _sse_publish(
                redis_pub,
                pub_channel,
                "usage",
                {"usage": dict(usage), "message_id": session_id},
            )
        elif event_type == "on_tool_start":
            await _publish_tool_start(
                event, session_id, redis_pub, pub_channel, token_buf, trace, lanes
            )
        elif event_type == "on_tool_end":
            result = await _handle_tool_end_event(
                event,
                session_id,
                redis_pub,
                pub_channel,
                trace=trace,
                lanes=lanes,
                turn_artifacts=turn_artifacts,
            )
            if result is not None:
                prompt_marketplace_payload = result
        elif event_type == "on_tool_error":
            # A call that raised has no on_tool_end: close its chip too.
            ended = _failed_tool_end(event)
            if ended is not None:
                await _handle_tool_end_event(
                    ended,
                    session_id,
                    redis_pub,
                    pub_channel,
                    trace=trace,
                    lanes=lanes,
                    turn_artifacts=turn_artifacts,
                )
        elif (
            event_type == "on_custom_event"
            and event.get("name") == memory_recall.MEMORY_RECALL_EVENT
        ):
            # What recall_memory found (item 10), as on the platform.
            data = event.get("data") if isinstance(event.get("data"), dict) else {}
            await _sse_publish(
                redis_pub,
                pub_channel,
                memory_recall.MEMORY_RECALL_EVENT,
                {**data, "message_id": session_id},
                trace=trace,
            )
        elif (
            event_type == "on_custom_event"
            and event.get("name") == memory_remember.MEMORY_SAVED_EVENT
        ):
            # A note the remember tool saved, as on the platform.
            data = event.get("data") if isinstance(event.get("data"), dict) else {}
            await _sse_publish(
                redis_pub,
                pub_channel,
                memory_remember.MEMORY_SAVED_EVENT,
                {
                    "title": data.get("title") or None,
                    "preview": str(data.get("preview") or ""),
                    "message_id": session_id,
                },
                trace=trace,
            )
    return token_buf, prompt_marketplace_payload, trace, usage


async def _store_memory_after_response(
    mem_store: Any,
    user_id: str,
    template_id: str,
    event_id: int,
    query: str,
    response_json: dict[str, Any],
    chat_id: Any = None,
) -> None:
    """Store the current Q&A exchange in semantic memory, linked to its
    conversation (``event_id``) and, when the turn was saved, its chat row."""
    try:
        answer_text = _answer_text(response_json)
        store_text = f"{query.strip()}\n{answer_text[:500]}"
        await mem_store.store_memory(
            user_id=user_id,
            template_id=template_id,
            session_key=str(event_id),
            text=store_text,
            conversation_id=str(event_id),
            chat_id=str(chat_id) if chat_id else None,
            source="chat",
        )
    except Exception as exc:
        logger.exception("[MEMORY] store failed event_id=%s: %s", event_id, exc)


async def _run_context(event_id: int, user_id: Any) -> str:
    """What the chat should know when the conversation is about one run.

    Only for the caller's own run conversation, and only for a run the caller
    may see: an event id alone (sequential, guessable) must not pull another
    user's or another app's run output into the prompt.
    """
    if _workflow_redis is None:
        return ""
    try:
        def _ticket_of_own_event() -> str | None:
            with SessionLocal() as db:
                event = db.query(Events).filter(Events.event_id == event_id).first()
                if event is None or str(event.user_id) != str(user_id):
                    return None
                return event.ticket_id

        ticket_id = await asyncio.to_thread(_ticket_of_own_event)
        if not ticket_id:
            return ""
        record = await _workflow_redis.get(ticket_id)
    except Exception:
        logger.warning("Run context unavailable for event %s", event_id, exc_info=True)
        return ""
    if not record or not _visible_to(record, {"user_id": user_id}):
        return ""
    result = record.get("result")
    if not isinstance(result, str):
        result = json.dumps(result, default=str)
    # The record only; _build_additional_context adds the framing, which must
    # stay out of the contract layout's untrusted fence.
    return (
        f"Workflow run: {ticket_id}\nTitle: {record.get('title') or '-'}\n"
        f"Status: {record.get('status')}\n"
        f"Error: {record.get('error') or '-'}\n"
        f"Result: {result[:4000]}"
    )


async def _build_additional_context(
    category_id: int | None,
    workspace_id: int | None,
    event_id: int,
    mem_user_id: str,
    mem_template_id: str,
    query: str,
    memory_mode: str = memory_policy.ALWAYS,
    thread_turns: int = 0,
) -> tuple[str, list[tuple[str, str]], Any]:
    """Category prompt + recalled memory for this turn, plus the memory store.

    ``memory_mode`` / ``thread_turns``: what may be recalled (see
    _retrieve_memory_context); the store is None when nothing may be written.

    Returns the legacy prompt block, the same context as labelled untrusted
    items for the contract layout's fenced user turn, and the memory store.
    The items carry only the data: the run and "Recalled Memory (use this
    ...)" framing is our own instruction, and an instruction inside an
    "untrusted data supplied by a user" fence reads as a prompt injection --
    the ROKGPT gateway answers such a turn with a canned refusal and never
    runs the model. agentHandler's contract layout fences prior_context the
    same way.
    """
    category_context = ""
    if category_id is not None:
        category_context = await _load_category_context(category_id, APP_CONFIG)

    if workspace_id is not None:
        logger.info(
            "Workspace context requested for workspace_id=%s but standalone export has no workspace registry",
            workspace_id,
        )

    run_record = await _run_context(event_id, mem_user_id)

    memory_context_parts, mem_store = await _retrieve_memory_context(
        event_id,
        mem_user_id,
        mem_template_id,
        query,
        SessionLocal,
        memory_mode=memory_mode,
        thread_turns=thread_turns,
    )
    recalled_memory = "\n\n".join(memory_context_parts)
    additional_context_prompt = category_context
    if run_record:
        additional_context_prompt += (
            "\n\n---\n**This conversation is about the workflow run below.**\n"
            + run_record
            + "\n---"
        )
    if recalled_memory:
        additional_context_prompt += (
            "\n\n---\n**Recalled Memory (use this information to answer the user "
            "\u2014 do NOT ask again for facts already present here):**\n"
            + recalled_memory
            + "\n---"
        )
    untrusted_items = [
        ("category files", category_context),
        ("run results", run_record),
        ("recalled memory", recalled_memory),
    ]
    return additional_context_prompt, untrusted_items, mem_store


def _build_supervisor(
    agent_builder: Any,
    agents_array: list[Any],
    base_prompt: str,
    is_single_agent: bool,
    extra_tools: list | None = None,
    features: Any = None,
) -> Any:
    """The graph that runs the turn: the lone agent, or a planning supervisor.

    ``extra_tools`` are supervisor-level tools (the HTML artifact tools when
    the workflow has artifacts on); a lone agent has no supervisor.
    ``features``: the workflow's SupervisorFeatures (plan phase 2C/2D).
    """
    if is_single_agent and len(agents_array) == 1:
        supervisor_app = agents_array[0]
        supervisor_app.checkpointer = memory_saver
        return supervisor_app
    # Planning supervisor: capability-described handoffs + plan-then-act
    # todos + run-to-completion (see _create_planning_supervisor).
    supervisor = _create_planning_supervisor(
        agents_array,
        _apply_supervisor_cache_key(
            _supervisor_llm(
                agent_builder, AGENTS_CONFIG, _workflow_supervisor_model(TEMPLATE_CONFIG)
            )
        ),
        base_prompt,
        extra_tools=extra_tools,
        features=features,
    )
    app = supervisor.compile(checkpointer=memory_saver)
    # Lane names for node-tagged stream frames (see _stream_agent_events).
    app.stream_lanes = stream_lanes_for(agents_array)
    # SUPERVISOR_RUN_LIMIT (the graceful stop) fires before LangGraph's limit.
    app.aos_recursion_limit = supervisor_recursion_limit(
        for_each=harness_flags.supervisor_flag("for_each_step")
        and harness_flags.supervisor_flag("turn_spend_block")
    )
    if features is not None and features.history_budget:
        # history_budget (plan 2.18): read by _trim_thread_state.
        app.aos_history_trim = (supervisor_history_token_budget(), True)
    return app


def _turn_message(config_query: str, query: str) -> HumanMessage:
    """The turn's user message: what the model reads (``config_query``) with
    the user's own ``query`` parked on it, so the stored thread keeps only the
    query (state_trimmer.strip_composed_context; MEMORY_STRIP_STORED_TURNS)."""
    if not memory_policy.strip_stored_turns_enabled():
        return HumanMessage(content=config_query)
    return HumanMessage(
        content=config_query, additional_kwargs={STORED_QUERY_KEY: query}
    )


async def _thread_turns(thread_id: str) -> int:
    """User turns the thread holds before this turn (0 for a new thread, or
    after a restart on the in-process saver): the chat rows memory mode
    ``conversation`` skips. Async: the Redis saver's sync reads would block
    on this event loop."""
    try:
        saved = await memory_saver.aget_tuple({"configurable": {"thread_id": thread_id}})
    except Exception:
        logger.debug("Thread read failed thread=%s", thread_id, exc_info=True)
        return 0
    if saved is None:
        return 0
    values = (saved.checkpoint or {}).get("channel_values") or {}
    return turn_count(values.get("messages") or [])


def _thread_trim_enabled() -> bool:
    """``APP_THREAD_TRIM`` (default true): trim the thread to clean question /
    answer pairs after every turn. ``false`` keeps the whole transcript."""
    return memory_policy.env_bool("APP_THREAD_TRIM", True)


async def _trim_thread_state(app: Any, thread_id: str, as_node: str | None = None):
    """Trim the thread's checkpoint to clean Q&A pairs (the last 10, or a
    token budget under ``history_budget``); returns the state read BEFORE the
    trim (the caller parses the turn's answer from it). ``as_node`` names the
    writer when the last step cannot tell (a run stopped mid-step). Mirror of
    agentbuilder-be AgentHandler._trim_thread_state."""
    from langchain_core.messages import RemoveMessage
    from langgraph.graph.message import REMOVE_ALL_MESSAGES

    config = {"configurable": {"thread_id": thread_id}}
    current_state = await app.aget_state(config)
    if not (current_state and current_state.values) or not _thread_trim_enabled():
        return current_state
    # CONTEXT-RESUME-AFTER-CUT BE-4 (mirror of agentbuilder-be turn_cut
    # open_record): an open cut -- a turn_cut record with a cut_id whose
    # expires_at is still ahead -- keeps its turn whole. Inert in this app,
    # kept so the trim stays the platform's: the app records no cut (it has
    # no Stop route and no turn budget; see README "Resume after a cut"),
    # and no platform thread reaches this saver (its keys carry this app's
    # prefix, _open_checkpointer), so the record is never present here.
    cut = current_state.values.get("turn_cut")
    if isinstance(cut, dict) and cut.get("cut_id"):
        from datetime import datetime, timezone

        try:
            expires = datetime.fromisoformat(str(cut.get("expires_at")).replace("Z", "+00:00"))
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=timezone.utc)
            if expires > datetime.now(timezone.utc):
                return current_state
        except ValueError:
            pass
    messages = current_state.values.get("messages", [])
    history_trim = getattr(app, "aos_history_trim", None)
    if isinstance(history_trim, tuple):
        trim_stats: dict = {}
        trimmed = trim_to_qa(
            messages,
            token_budget=history_trim[0],
            compact_answers=history_trim[1],
            stats=trim_stats,
        )
        if trim_stats.get("budget_dropped_pairs"):
            bump_stat("history_trimmed_pairs", trim_stats["budget_dropped_pairs"])
    else:
        trimmed = trim_to_qa(messages)
    # The messages channel upserts by id and never deletes: remove all, then
    # re-add the kept pairs. An empty result (a first turn that failed)
    # still clears the turn's plans and transfers.
    await app.aupdate_state(
        config,
        {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *trimmed]},
        **({"as_node": as_node} if as_node else {}),
    )
    return current_state


async def _close_aborted_turn(
    app: Any,
    thread_id: str,
    *,
    stopped: bool,
    redis_pub: Any = None,
    pub_channel: str | None = None,
    session_id: str | None = None,
    event_id: int | None = None,
    user_id: Any = None,
    query: str | None = None,
    token_buf: list[str] | None = None,
    trace: list[dict[str, Any]] | None = None,
    memory_mode: str | None = None,
) -> None:
    """Clean up a turn that did not finish (plan 0.8 / 2.5; mirror of
    agentbuilder-be AgentHandler._close_aborted_workflow_turn).

    A stop publishes the "Stopped by user" error frame and saves the user's
    query (with any partial answer) to the conversation; a stop and an error
    both trim the thread, which otherwise keeps the turn's plans and transfers
    for every later turn to read. Each step is best-effort: never raises.
    """
    if stopped and redis_pub is not None and session_id is not None:
        await _sse_publish(
            redis_pub,
            pub_channel,
            "error",
            {"error": "Stopped by user", "message_id": session_id},
        )
    # C-46: this turn's visual refs, read before the trim.
    visual_values = None
    if stopped and app is not None and harness_flags.supervisor_flag(member_visuals.FLAG):
        try:
            visual_values = (
                await app.aget_state({"configurable": {"thread_id": thread_id}})
            ).values
        except Exception:
            logger.warning("Visual refs unreadable thread=%s", thread_id, exc_info=True)
    if app is not None:
        # Written as the supervisor: a stopped run's last step can be
        # ambiguous, and a supervisor update leaves no pending task.
        nodes = getattr(app, "nodes", None) or {}
        as_node = SUPERVISOR_NODE if SUPERVISOR_NODE in nodes else None
        try:
            await _trim_thread_state(app, thread_id, as_node=as_node)
        except Exception:
            logger.exception(
                "Thread trim after an unfinished turn failed thread=%s", thread_id
            )
    if stopped and event_id is not None and query is not None:
        try:
            partial = "".join(token_buf or []).strip()
            text = f"{partial}\n\n(Stopped by user.)" if partial else "(Stopped by user.)"
            response_json = _with_member_visuals(
                _parse_final_answer(app, text), app, visual_values
            )
            response_json["stopped"] = True
            if memory_mode == memory_policy.OFF:
                response_json[MEMORY_MODE_KEY] = memory_policy.OFF
            await asyncio.to_thread(
                _save_chat_and_enrich,
                event_id,
                user_id,
                query,
                response_json,
                APP_CONFIG,
                SessionLocal,
                trace,
            )
        except Exception:
            logger.exception("Saving the stopped turn's query failed event_id=%s", event_id)


def _record_supervisor_stats(metrics: Any, stats: Any, event_id: Any, supervisor_ran: bool) -> None:
    """The turn's supervisor counters: one ``[SUPERVISOR]`` INFO line, and
    ``attributes.supervisor_stats`` on the trace's root span. Before the
    metrics are finalised; idempotent; never raises. Mirror of
    agentbuilder-be agentHandler._record_supervisor_stats."""
    if not supervisor_ran or stats is None or getattr(stats, "recorded", False):
        return
    try:
        stats.recorded = True
        logger.info(stats.log_line(event_id))
        if metrics is not None:
            metrics.annotate_root(supervisor_stats=stats.as_dict())
    except Exception:
        logger.debug("Supervisor stats record failed", exc_info=True)


def _member_return(app: Any, messages: Any) -> bool:
    """Whether a workflow turn's answer is a member's own (a direct return),
    which is Markdown under ``member_brief_only``, not an envelope
    (agentbuilder-be: ``_member_return``)."""
    nodes = getattr(app, "nodes", None) or {}
    if not messages or SUPERVISOR_NODE not in nodes:
        return False
    if not harness_flags.supervisor_flag("member_brief_only"):
        return False
    name = getattr(messages[-1], "name", None)
    return name != SUPERVISOR_NODE and name in nodes


def _parse_final_answer(app: Any, text: Any, messages: Any = None) -> dict[str, Any]:
    """The response object for a turn's final answer (agentbuilder-be:
    ``_parse_final_answer``). C-12 (harness flag ``plain_text_reply``): an
    agent built to answer in plain text (``aos_plain_text_reply``, set by
    load_agent; a lone agent is the app itself) gets it built from the text;
    a supervisor, and every other agent, today's envelope parse."""
    if getattr(app, "aos_plain_text_reply", False) is True or _member_return(
        app, messages
    ):
        return AgentResponseParser.build_plain_text_response(text)
    return AgentResponseParser.parse_agent_response(text)


def _with_member_visuals(response_json: Any, app: Any, values: Any) -> Any:
    """C-46 (mirror of agentbuilder-be agentHandler._with_member_visuals): a
    workflow turn's final answer with this turn's visual refs put back to
    their stored payloads (the app's tool-result store), re-validated by the
    same parser; never a ref left in a visual key (state unreadable: every
    ref emptied). Flag off, or ``app`` not a supervisor: unchanged, nothing
    read."""
    from src.engine.supervisor_planning import SUPERVISOR_NODE, SUPERVISOR_TURN_KEY

    if not harness_flags.supervisor_flag(member_visuals.FLAG) or SUPERVISOR_NODE not in (
        getattr(app, "nodes", None) or {}
    ):
        return response_json
    return member_visuals.finish_answer(
        response_json,
        values.get(SUPERVISOR_TURN_KEY) if isinstance(values, dict) else None,
        fetch=_app_tool_result_store().get,
        validate=AgentResponseParser.parse_agent_response,
    )


def _member_visuals_prompt(features: Any) -> list[str]:
    """C-46: the supervisor's sentence on visual refs, only when its members
    can give one (the flag, the typed report and the result contract)."""
    if not (
        harness_flags.supervisor_flag(member_visuals.FLAG)
        and getattr(features, "result_contract", False)
        and harness_flags.supervisor_flag("member_typed_report")
    ):
        return []
    return [member_visuals.PROMPT_ADDENDUM]


def _final_answer_text(result_messages: list, token_buf: list[str]) -> str:
    """The turn's answer: the text blocks of the last message (reasoning
    blocks excluded; a Responses-API model returns a block list), else the
    streamed answer tokens (agentbuilder-be: ``extract_text(...) or final_output``)."""
    streamed = "".join(token_buf or [])
    if not result_messages:
        return streamed
    return extract_text(result_messages[-1]) or streamed


def _turn_notices(agent_builder: Any, messages: list | None = None) -> list[dict[str, Any]]:
    """The turn's notices for the ``done`` (or ``error``) frame: MCP servers
    that did not load, then what the graph raised (src/engine/turn_notices:
    a cut-off tool call or answer), then what the done checks found on the
    final answer (C-16 / C-165 / C-175). Never raises."""
    try:
        loaded = list(agent_builder.tool_load_notices()) if agent_builder is not None else []
        return loaded + turn_notices.collect() + done_checks.done_check_notices(messages or [])
    except Exception:
        logger.exception("Could not collect the turn's notices")
        return []


def _ask_frame(ask: dict, message_id: str, lanes: dict[str, str] | None) -> dict:
    """The ``ask`` stream frame: ``{message_id, question, options}``, tagged
    with the supervisor lane like its other frames (plan 2.16)."""
    frame = {"message_id": message_id, "question": ask["question"], "options": ask["options"]}
    if lanes and SUPERVISOR_NODE in lanes and stream_node_tags_enabled():
        frame.update(node=SUPERVISOR_NODE, node_label=lanes[SUPERVISOR_NODE])
    return frame


async def template_builder_sse(
    event_id: int,
    user_id: int,
    query: str,
    session_id: str,
    category_id: int | None = None,
    workspace_id: int | None = None,
    mcp_login_token: str | None = None,
    telemetry_session_id: str | None = None,
    artifact_ref: dict[str, Any] | None = None,
    memory: str | None = None,
) -> str | None:
    """Run one chat turn and publish token/tool/result frames to Redis for SSE clients.

    ``memory``: the chat request's memory field; only ``"off"`` is honoured
    (src/utility/memory_policy.py). After the turn, and after a stopped or
    failed one, the thread is trimmed to clean question/answer pairs.

    Returns the turn limit that ended a finished turn
    (:func:`_turn_limit_stop`), else None; nothing the browser receives
    changes. Only the scheduled runner reads it.
    """
    import redis.asyncio as aioredis

    from src.observability import telemetry_relay

    pub_channel = app_redis_keys.agent_channel(event_id)
    redis_url = get_redis_url()
    redis_pub: aioredis.Redis | None = None
    run_metrics: Any = None
    run_error: Any = None
    # x-rok-* on every gateway call of this turn: the workflow and who asked.
    attribution = ExitStack()
    # Read when the turn's run is queued for the platform (finally, below).
    relay_session = telemetry_relay.set_session_id(telemetry_session_id)
    thread_id = app_redis_keys.thread_id(event_id)
    # Unfinished-turn cleanup (trim) needs the app; the counters need to know
    # a supervisor ran (a lone agent has none).
    supervisor_app: Any = None
    supervisor_ran = False
    # C-21: a lone agent's ask_user; a scheduled run has nobody to ask.
    lone_agent_ask = agent_ask.UNATTENDED if user_id == SCHEDULE_USER_ID else agent_ask.CHAT
    turn_stats = start_turn_stats()
    token_buf: list[str] = []
    stream_trace: list[dict[str, Any]] = []
    agent_builder: Any = None
    memory_mode: str | None = None
    # Notices the graph raises this turn (item 16); read by _turn_notices.
    notices_token = turn_notices.start_turn()

    try:
        # Opened first: a turn that fails while its agents load must still
        # reach the browser as an error frame.
        redis_pub = aioredis.from_url(redis_url)
        output_prompt_addon = """

                    ## Response Format Requirements
                    **CRITICAL**: Your final response MUST be a valid JSON object with NO additional text before or after it.

                    The JSON structure must contain exactly FOUR fields:

                    1. `text_response`: (REQUIRED) An object with:
                       - `format`: String indicating the format type (e.g., "markdown", "text", "html")
                       - `data`: String containing the actual response content

                    2. `chart_response`: (OPTIONAL) Either an empty object `{}` OR an object with:
                       - `format`: String indicating the chart format (e.g., "echarts", "plotly")
                       - `data`: Object containing the complete chart configuration

                    3. `diagram_response`: (OPTIONAL) Either an empty object `{}` OR an object with:
                       - `type`: String indicating the diagram type (flowchart, sequence, class, er, state, gantt, pie, journey, gitgraph, mindmap, timeline, mermaid)
                       - `data`: Object containing the diagram configuration (format defined by MCP tools)

                    4. `image_response`: (OPTIONAL) Either an empty object `{}` OR an object with:
                       - `data`: String containing the presigned URL to the image
                       - `format`: String indicating the image format (e.g., "png", "jpg", "jpeg", "gif", "webp") - OPTIONAL
                       - `description`: String describing the image content - OPTIONAL
                       - `width`: Number indicating image width in pixels - OPTIONAL
                       - `height`: Number indicating image height in pixels - OPTIONAL
                    """

        _mem_user_id = str(user_id)
        # The app's own memory pool (APP_MEMORY_SCOPE), not the platform
        # workflow's: see memory_policy.memory_scope_key.
        _mem_template_id = memory_policy.memory_scope_key(APP_CONFIG)
        memory_mode = memory_policy.resolve_memory_mode(
            request_memory=memory, template_config=TEMPLATE_CONFIG
        )
        logger.info("[MEMORY] event_id=%s mode=%s", event_id, memory_mode)
        (
            additional_context_prompt,
            untrusted_context_items,
            _mem_store,
        ) = await _build_additional_context(
            category_id,
            workspace_id,
            event_id,
            _mem_user_id,
            _mem_template_id,
            query,
            memory_mode=memory_mode,
            thread_turns=await _thread_turns(thread_id),
        )

        # --- html artifacts ---------------------------------------------------
        # The signed-in user's scope in this conversation (None = off), and
        # what they did on this conversation's pages: untrusted, fenced below.
        # A scheduled run has no person to look at a page: no tools.
        artifact_scope = (
            artifacts_rt.make_scope(user_id=user_id, conversation_key=str(event_id))
            if str(user_id) != str(SCHEDULE_USER_ID)
            else None
        )
        turn_artifacts = artifacts_rt.TurnArtifacts()
        artifact_ctx = (
            await asyncio.to_thread(
                artifacts_rt.build_turn_context,
                user_id=user_id,
                conversation_key=str(event_id),
                artifact_ref=artifact_ref,
                query=query,
            )
            if artifact_scope
            else None
        )
        artifact_context = artifacts_rt.context_text(artifact_ctx)
        # --- end html artifacts -----------------------------------------------

        # Per-session client: MCP tool calls authenticate as THIS user's
        # platform session. Sessions without a credential fall back to the
        # unauthenticated global client and are denied by the MCP servers.
        agent_builder = AgentBuilder(
            mcp_client=await MCPClientManager.client_for_token(mcp_login_token)
        )
        is_single_agent = len(AGENTS_CONFIG) == 1
        # Delegation and interaction features (plan 2C/2D), resolved once for
        # this app build: the workflow's agent_workflow.supervisor_features,
        # then SUPERVISOR_<NAME>, then off.
        supervisor_features = _app_supervisor_features(TEMPLATE_CONFIG)
        # recall_memory (item 10; on_demand only): this user's memory of this
        # app, minus this conversation. A multi-agent app's supervisor gets it,
        # its members never do; a lone agent IS the app and gets it itself.
        memory_tools = memory_recall.recall_tools(
            memory_recall.make_recall_scope(
                mode=memory_mode,
                user_id=user_id,
                scope_key=_mem_template_id,
                conversation_id=event_id,
            )
        )
        # remember (ITMLEDSI-8949 M1a): same reach as recall_memory, in every
        # mode that writes long-term memory; the scope the turn writes to.
        remember_tools = memory_remember.remember_tools(
            memory_remember.make_remember_scope(
                mode=memory_mode,
                user_id=user_id,
                scope_key=_mem_template_id,
                conversation_id=event_id,
            )
        )
        lone_agent_memory_prompt = "\n\n".join(
            addon
            for addon, tools in (
                (memory_recall.PROMPT_ADDON, memory_tools),
                (memory_remember.PROMPT_ADDON, remember_tools),
            )
            if tools
        )
        # --- guardrail contract (guardrail-v1) ---------------------------
        # Untrusted context (category files, run results, recalled memory)
        # goes to the fenced user turn; a lone agent carries the workflow
        # objective as a trusted addendum. Its response format replaces the
        # generic one in its own prompt (response_format), so it has one.
        contract_layout = guardrail_layout.layout_v2_enabled()
        single_agent_addenda = (
            ["---\n## WORKFLOW OBJECTIVE\n" + (TEMPLATE_CONFIG.get("prompt") or "")]
            if contract_layout and is_single_agent
            else None
        )
        # --- end guardrail contract --------------------------------------
        combined_additional_prompt = (
            additional_context_prompt
            if is_single_agent and not contract_layout
            else ""
        )
        agents_array, agents_config_dict = await _load_agents_for_sse(
            agent_builder,
            AGENTS_CONFIG,
            event_id,
            combined_additional_prompt,
            extra_addenda=single_agent_addenda,
            artifact_scope=artifact_scope,
            response_format=output_prompt_addon if is_single_agent else None,
            single_agent_tools=memory_tools + remember_tools,
            single_agent_prompt=lone_agent_memory_prompt,
            single_agent_ask=lone_agent_ask,
        )

        if not agents_array:
            await _sse_publish(
                redis_pub,
                pub_channel,
                "error",
                {"error": "No agents could be loaded.", "message_id": session_id},
            )
            return

        agent_calling_addon = _agent_calling_addon()
        # The supervisor's own artifact tools (a lone agent got them above).
        supervisor_artifact_tools = (
            artifacts_rt.tools_for_scope({**artifact_scope, "node": "supervisor"})
            if artifact_scope and not (is_single_agent and len(agents_array) == 1)
            else []
        )
        supervisor_memory_tools = (
            memory_tools if not (is_single_agent and len(agents_array) == 1) else []
        )
        supervisor_remember_tools = (
            remember_tools if not (is_single_agent and len(agents_array) == 1) else []
        )
        supervisor_addenda = [
            agent_calling_addon,
            output_prompt_addon,
            *_member_visuals_prompt(supervisor_features),
        ]
        if supervisor_artifact_tools:
            supervisor_addenda.append(artifacts_rt.prompt_addon())
        if supervisor_memory_tools:
            supervisor_addenda.append(memory_recall.PROMPT_ADDON)
        if supervisor_remember_tools:
            supervisor_addenda.append(memory_remember.PROMPT_ADDON)
        if contract_layout:
            base_prompt = guardrail_layout.compose(
                guardrail_layout.workflow_policy(TEMPLATE_CONFIG),
                TEMPLATE_CONFIG.get("prompt", "") or "",
                [
                    *supervisor_addenda,
                    _supervisor_addon(
                        supervisor_features, _close_with_answer_middleware() is not None,
                        # C-42: the cap of the members the supervisor is built with.
                        _supervisor_handoff_cap(agents_array),
                    ),
                ],
                orchestrator=True,
                # C-30: env-only, like the supervisor's other harness flags;
                # the approval line only where the supervisor can ask.
                **(
                    {
                        "protocol_v3": True,
                        "approval_line": bool(getattr(supervisor_features, "ask_user", False)),
                    }
                    if harness_flags.supervisor_flag("core_protocol_v3")
                    else {}
                ),
            )
        else:
            base_prompt = (
                f"{TEMPLATE_CONFIG.get('prompt', '')}\n {agent_calling_addon} \n "
                f"{output_prompt_addon}{additional_context_prompt}"
            )
            for visuals_line in _member_visuals_prompt(supervisor_features):
                base_prompt = f"{base_prompt}\n\n{visuals_line}"
            if supervisor_artifact_tools:
                base_prompt = f"{base_prompt}\n\n{artifacts_rt.prompt_addon()}"
            if supervisor_memory_tools:
                base_prompt = f"{base_prompt}\n\n{memory_recall.PROMPT_ADDON}"
            if supervisor_remember_tools:
                base_prompt = f"{base_prompt}\n\n{memory_remember.PROMPT_ADDON}"
        # The prompt add-ons are in; from here the memory tools travel together.
        supervisor_memory_tools = [*supervisor_memory_tools, *supervisor_remember_tools]

        supervisor_app = _build_supervisor(
            agent_builder,
            agents_array,
            base_prompt,
            is_single_agent,
            extra_tools=[*supervisor_artifact_tools, *supervisor_memory_tools] or None,
            features=supervisor_features,
        )
        supervisor_ran = not (is_single_agent and len(agents_array) == 1)

        if artifact_context:
            untrusted_context_items = [
                *untrusted_context_items,
                (artifacts_rt.ARTIFACT_CONTEXT_LABEL, artifact_context),
            ]
        turn_query = (
            guardrail_layout.fenced_turn(query, untrusted_context_items)
            if contract_layout
            else (
                guardrail_layout.fenced_turn(
                    query, [(artifacts_rt.ARTIFACT_CONTEXT_LABEL, artifact_context)]
                )
                if artifact_context
                else query
            )
        )
        # The transfer tools take no configuration argument, so the block is
        # reference only; hide_agent_config (plan 2.9) leaves it out of a
        # supervisor's turn (every member has its own in its system prompt).
        agents_block = (
            ""
            if supervisor_features.hide_agent_config and supervisor_ran
            else (
                "\n ## Here are the available Agents and their configurations for your reference. \n"
                f"```json\n{json.dumps(agents_config_dict, indent=2)}```"
            )
        )
        config_query = (
            f"{turn_query}{agents_block}\n"
            "## STRICT URL PRESERVATION RULE\n"
            "When returning ANY URL (including presigned URLs):\n"
            "1. Return the URL EXACTLY as provided by the tool.\n"
            "2. Do NOT escape or convert characters.\n"
            "3. Do NOT shorten URLs or remove query params.\n"
            "4. Do NOT sanitize URLs.\n"
            "5. Do NOT insert line breaks inside URLs.\n\n"
            "Provide citations and references as provided by the tools with presigned URLs."
        )

        run_metrics = _chat_run_metrics(user_id, event_id, session_id)
        from src.llm_models.gateway_attribution import chat_turn_attribution

        attribution.enter_context(
            chat_turn_attribution(
                AOS_APP_ID,
                APP_CONFIG.get("template", {}).get("template_name"),
                user_id,
                # Sync SQL: off the event loop (one worker serves every session).
                await asyncio.to_thread(_chat_user_email, user_id),
            )
        )
        _, prompt_marketplace_payload, run_trace, run_usage = (
            await _stream_agent_events(
                supervisor_app,
                config_query,
                event_id,
                session_id,
                redis_pub,
                pub_channel,
                callbacks=[run_metrics] if run_metrics is not None else None,
                turn_artifacts=turn_artifacts,
                query=query,
                token_buf=token_buf,
                trace=stream_trace,
            )
        )

        # The state as the turn left it; the thread keeps only clean
        # question/answer pairs from here on.
        current_state = await _trim_thread_state(supervisor_app, thread_id)
        _record_supervisor_stats(run_metrics, turn_stats, event_id, supervisor_ran)
        state_values = current_state.values if current_state else {}
        result_messages = state_values.get("messages", [])

        if not result_messages:
            await _sse_publish(
                redis_pub,
                pub_channel,
                "error",
                {
                    "error": "No response generated by the agent.",
                    "message_id": session_id,
                },
            )
            return

        response_content = _final_answer_text(result_messages, token_buf)
        # C-12: a lone agent built to answer in plain text (the app itself).
        response_json = _parse_final_answer(supervisor_app, response_content, result_messages)
        # C-46: this turn's visual refs resolved before anything reads it.
        response_json = _with_member_visuals(response_json, supervisor_app, state_values)
        response_json = AgentResponseParser.extract_and_move_presigned_urls(
            response_json
        )
        # KG answers carry a ready-made graph; surface it on the same
        # kg_response channel the main app uses.
        response_json["kg_response"] = (
            AgentResponseParser.build_kg_response_from_tool_messages(result_messages)
        )
        prompt_marketplace_response = _build_prompt_marketplace_json_response(
            result_messages, payload=prompt_marketplace_payload
        )
        if prompt_marketplace_response:
            response_json = prompt_marketplace_response
        # Every artifact this turn created or updated (latest version each);
        # attached before saving, so a reloaded thread shows the cards too.
        turn_artifacts.attach(response_json)
        if memory_mode == memory_policy.OFF:
            # Kept for the chat view, never read back as history.
            response_json[MEMORY_MODE_KEY] = memory_policy.OFF
        # Plan 2.16: a turn that ended with the supervisor asking the user;
        # C-21: or the lone agent (its ask carries the metadata only in chat;
        # without agent_ask_user its answers never do).
        ask = ask_of(result_messages)
        if ask is not None:
            response_json["ask_user"] = ask

        # The turn's final usage rides the stored trace, so a reloaded thread
        # shows it the way the live `usage` frames did.
        if run_usage.get("llm_calls"):
            run_trace = [*(run_trace or []), {"event": "usage", "data": {"usage": run_usage}}]

        # Sync SQL and Redis: off the event loop.
        chat_id = await asyncio.to_thread(
            _save_chat_and_enrich,
            event_id,
            user_id,
            query,
            response_json,
            APP_CONFIG,
            SessionLocal,
            run_trace,
        )

        # _mem_store is None unless the memory mode writes the semantic store.
        if _mem_store is not None and memory_policy.writes_semantic(memory_mode):
            await _store_memory_after_response(
                _mem_store,
                _mem_user_id,
                _mem_template_id,
                event_id,
                query,
                response_json,
                chat_id,
            )

        updated_response = dict(response_json)
        if chat_id:
            updated_response["chat_id"] = chat_id
        done_payload: dict[str, Any] = {
            "response": updated_response,
            "message_id": session_id,
        }
        if run_usage.get("llm_calls"):
            done_payload["usage"] = run_usage
        # Platform-level warnings about the run itself (a tool server that
        # was unavailable), from the platform, never from the model.
        notices = _turn_notices(agent_builder, result_messages)
        if notices:
            done_payload["notices"] = notices
        if ask is not None:
            await _sse_publish(
                redis_pub,
                pub_channel,
                "ask",
                _ask_frame(ask, session_id, getattr(supervisor_app, "stream_lanes", None)),
            )
        await _sse_publish(redis_pub, pub_channel, "done", done_payload)
        # The turn completed: its artifact events count as read now.
        await asyncio.to_thread(artifacts_rt.mark_turn_consumed, artifact_ctx)
        return _turn_limit_stop(result_messages)

    except asyncio.CancelledError:
        logger.info(
            "SSE task cancelled for event_id=%s session_id=%s", event_id, session_id
        )
        run_error = "chat turn cancelled"
        turn_stats.bump("stops")
        _record_supervisor_stats(run_metrics, turn_stats, event_id, supervisor_ran)
        # The stopped frame, the query saved, the thread trimmed (plan 2.5).
        await _close_aborted_turn(
            supervisor_app,
            thread_id,
            stopped=True,
            redis_pub=redis_pub,
            pub_channel=pub_channel,
            session_id=session_id,
            event_id=event_id,
            user_id=user_id,
            query=query,
            token_buf=token_buf,
            trace=stream_trace,
            memory_mode=memory_mode,
        )
        raise
    except ToolAccessError as exc:
        # A saved tool is unavailable (plan 1.20): the user gets the reason,
        # and which tool servers were down.
        run_error = exc
        logger.warning("Chat turn refused event_id=%s: %s", event_id, exc)
        error_payload: dict[str, Any] = {"error": str(exc), "message_id": session_id}
        notices = _turn_notices(agent_builder)
        if notices:
            error_payload["notices"] = notices
        await _sse_publish(redis_pub, pub_channel, "error", error_payload)
    except Exception as exc:
        run_error = exc
        logger.exception(
            "SSE agent run failed event_id=%s session_id=%s", event_id, session_id
        )
        _record_supervisor_stats(run_metrics, turn_stats, event_id, supervisor_ran)
        # A failed turn's plans and transfers must not stay in the thread.
        await _close_aborted_turn(supervisor_app, thread_id, stopped=False)
        await _sse_publish(
            redis_pub,
            pub_channel,
            "error",
            {"error": str(exc), "message_id": session_id},
        )
    finally:
        turn_notices.end_turn(notices_token)
        attribution.close()
        _finish_chat_run_metrics(run_metrics, run_error)
        telemetry_relay.reset_session_id(relay_session)
        await _sse_close_publisher(redis_pub)


def _parse_redis_sse_frame(raw: dict) -> str | None:
    """Parse a Redis pubsub message into a formatted SSE line.

    Returns the SSE string on success, or None if the message should be skipped.
    """
    payload_bytes = raw.get("data")
    if not isinstance(payload_bytes, (bytes, str)):
        return None
    payload_str = (
        payload_bytes.decode() if isinstance(payload_bytes, bytes) else payload_bytes
    )
    try:
        frame = json.loads(payload_str)
    except json.JSONDecodeError:
        return None
    event_name = frame.get("event", "message")
    data = json.dumps(frame.get("data", {}))
    return f"event: {event_name}\ndata: {data}\n\n"


async def _replay_buffered_frames(redis_client: Any, channel: str) -> list[str]:
    """Buffered SSE lines for a client reattaching mid-run; empty on failure.

    Replay is best-effort catch-up: a Redis hiccup here must not stop the
    live stream that follows it.
    """
    try:
        buffered = await redis_client.lrange(f"{channel}:events", 0, -1)
    except Exception:
        logger.exception("SSE replay failed for %s", channel)
        return []
    lines = (_parse_redis_sse_frame({"data": raw}) for raw in buffered)
    return [line for line in lines if line]


async def _sse_event_generator(
    redis_url: str, event_id: int, http_request: Request, replay: bool
) -> AsyncGenerator[str, None]:
    """Forward this conversation's Redis pub/sub frames as SSE lines."""
    import redis.asyncio as aioredis

    redis_client = aioredis.from_url(redis_url)
    pubsub = redis_client.pubsub()
    channel = app_redis_keys.agent_channel(event_id)
    try:
        await pubsub.subscribe(channel)
        if replay:
            for line in await _replay_buffered_frames(redis_client, channel):
                yield line
        while True:
            if await http_request.is_disconnected():
                break
            raw = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
            if raw is None:
                # Comment frame: keeps proxies from closing an idle stream.
                yield ": ping\n\n"
                continue
            sse_line = _parse_redis_sse_frame(raw)
            if sse_line:
                yield sse_line
    finally:
        await pubsub.unsubscribe(channel)
        await pubsub.aclose()
        await redis_client.aclose()


def _require_own_user_id(session_payload: dict | None, requested_user_id):
    """Return the caller's own user id, rejecting a mismatched request (f097/f099).

    Several handlers accepted ``user_id`` as a query parameter and used it as
    the scope -- one of them defaulting it to ``1``, the seeded admin. The token
    is the only acceptable source of identity here.
    """
    authenticated = (session_payload or {}).get("user_id")
    if authenticated is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    if requested_user_id is not None and str(requested_user_id) != str(authenticated):
        raise HTTPException(
            status_code=403, detail="Access denied for this user's data"
        )
    return authenticated


def _assert_chat_owned_by(db: Session, chat_id: int, user_id) -> None:
    """Raise unless ``chat_id`` belongs to ``user_id`` (f099).

    ``EventChat.user_id`` is NOT NULL, so ownership is modelled; the feedback and
    pin endpoints just wrote by raw primary key without consulting it.
    """
    if user_id is None:
        raise HTTPException(status_code=401, detail="Authentication required")

    chat = db.query(EventChat).filter(EventChat.id == chat_id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat message not found")
    if str(getattr(chat, "user_id", "")) != str(user_id):
        raise HTTPException(status_code=403, detail="Access denied for this chat")


def _is_event_participant(db: Session, event_id: int, user_id) -> bool:
    """Whether ``user_id`` wrote a message in the conversation ``event_id``."""
    return (
        db.query(EventChat.id)
        .filter(EventChat.event_id == event_id, EventChat.user_id == user_id)
        .first()
        is not None
    )


def _assert_event_visible_to(db: Session, event_id: int, user_id) -> None:
    """Raise 403/404 unless ``user_id`` owns ``event_id`` (f096).

    Events carry a user_id, and this app is genuinely multi-user (local AppUser
    logins plus platform-bridged tokens), so ownership is both modelled and
    meaningful -- it was simply never consulted on the stream routes.
    """
    if user_id is None:
        raise HTTPException(status_code=401, detail="Authentication required")

    # Events' primary key is `event_id`, not `id` -- `Events.id` raises
    # AttributeError at query build time, so this check 500'd on every call
    # and the stream route was unreachable even once it was routed correctly.
    event = db.query(Events).filter(Events.event_id == event_id).first()
    if not event:
        raise HTTPException(status_code=404, detail="Event not found")

    # A conversation with no owner is no one's: refused like someone else's,
    # except to a user who wrote in it. Older app versions left some without an
    # owner that the boot backfill cannot give one (several people wrote in it);
    # refusing those to everyone would lock its writers out of their own history.
    owner_id = getattr(event, "user_id", None)
    if owner_id is not None and str(owner_id) == str(user_id):
        return
    if owner_id is None and _is_event_participant(db, event_id, user_id):
        return
    raise HTTPException(status_code=403, detail="Access denied for this event")


@app.get("/api/v1/agent/builder/templates/sse/chat")
@app.get("/sse/chat")
async def sse_chat_stream(
    event_id: int,
    http_request: Request,
    db: Annotated[Session, Depends(get_db)],
    session_payload: Annotated[dict[str, Any], Depends(get_current_user)],
    replay: bool = False,
) -> StreamingResponse:
    """Persistent SSE stream that forwards Redis pub/sub frames for a conversation.

    With ``replay=true`` the buffered frame tail is replayed first so a client
    reattaching mid-run catches up on missed thinking/plan/tool frames.

    f096: these routes used the ``dependencies=[...]`` form, which validates the
    token and DISCARDS the payload, and the handler performed no Events lookup
    at all -- not even an existence check. The raw integer went straight to
    ``agent:{event_id}`` on Redis, so any account holder could iterate a
    sequential primary key and read every other user's live agent stream plus
    the last hour of buffered frames (thinking, plan, tool traces, and the final
    response). Live subscription had no window limit either: an attacker could
    pre-attach to event ids not yet created.
    """
    _assert_event_visible_to(db, event_id, (session_payload or {}).get("user_id"))

    return StreamingResponse(
        _sse_event_generator(get_redis_url(), event_id, http_request, replay),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def run_question_hook(
    user: dict[str, Any] | None,
    *,
    event_id: Any,
    workspace_id: Any,
    message_id: Any,
    question: Any,
) -> None:
    """Call the app's on_question_accepted (src/app_hooks.py) for one accepted
    question, with a session of its own. The chat route calls it here; in the
    App Studio preview the chat route runs on the platform, so the preview
    layer (aos_preview.py) calls this same function. Never raises."""
    def _int(value: Any) -> int | None:
        try:
            return int(value) if value is not None and str(value).strip() != "" else None
        except (TypeError, ValueError):
            return None

    try:
        from src import app_hooks
    except Exception:  # noqa: BLE001 - an app without the hook file has nothing to run
        return
    hook = getattr(app_hooks, "on_question_accepted", None)
    if hook is None:
        return
    db = SessionLocal()
    try:
        hook(
            db,
            # Who asked - never the session's tokens.
            user={k: (user or {}).get(k) for k in ("user_id", "username", "email", "role") if (user or {}).get(k) is not None},
            event_id=_int(event_id),
            workspace_id=_int(workspace_id),
            message_id=str(message_id) if message_id else None,
            question=str(question or ""),
        )
    except Exception:  # noqa: BLE001 - the app's hook never stops a chat
        db.rollback()
        logger.exception("on_question_accepted failed for event_id=%s", event_id)
    finally:
        db.close()


@app.post(
    "/api/v1/agent/builder/templates/sse/chat",
    dependencies=[Depends(get_current_user)],
    responses={
        404: {
            "description": "Not Found",
            500: {"description": "Internal Server Error"},
        },
        500: {"description": "Internal Server Error"},
    },
)
@app.post(
    "/sse/chat",
    dependencies=[Depends(get_current_user)],
    responses={
        404: {
            "description": "Not Found",
            500: {"description": "Internal Server Error"},
        },
        500: {"description": "Internal Server Error"},
    },
)
async def sse_chat_post(
    request: SSEChatRequest,
    db: Annotated[Session, Depends(get_db)],
    session_payload: Annotated[dict[str, Any], Depends(get_current_user)],
) -> dict[str, Any]:
    """Accept a stateless chat turn and process it in the background for SSE delivery."""
    # f095: SSEChatRequest.user_id is a client-settable body field defaulting to
    # 1, and it ALONE scoped semantic-memory reads and writes -- so one request
    # both pulled another user's recalled memories into the attacker's prompt
    # and wrote the attacker's turn under the victim's id. The route-level
    # dependency validated a token and discarded it. Take the identity from the
    # token and ignore what the body claims.
    authenticated_user_id = (session_payload or {}).get("user_id")
    if authenticated_user_id is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    if request.user_id is not None and str(request.user_id) != str(authenticated_user_id):
        logger.warning(
            "Ignoring body user_id=%s on /sse/chat; using authenticated user_id=%s",
            request.user_id,
            authenticated_user_id,
        )
    request.user_id = authenticated_user_id

    try:
        event_id = request.event_id
        template_id = (
            request.template_id or APP_CONFIG["metadata"]["original_template_id"]
        )
        project_id = request.project_id or APP_CONFIG["metadata"]["original_project_id"]

        if not event_id:
            event_record = Events(
                template_id=template_id,
                app_id=template_id,
                project_id=project_id,
                # Owned by the caller, so a later turn can be ownership-checked.
                user_id=authenticated_user_id,
                title=f"Chat Session {uuid4().hex[:8]}",
                description="Auto-generated chat session",
                status="open",
                priority="medium",
                source="sse",
            )
            db.add(event_record)
            db.commit()
            db.refresh(event_record)
            event_id = event_record.event_id
        else:
            # A body-supplied event_id must be the caller's own conversation:
            # otherwise its history and recalled memory are read into the
            # attacker's turn.
            _assert_event_visible_to(db, event_id, authenticated_user_id)

        # f101: this fetched ANY workspace by body-supplied id and mutated it.
        # Workspace ids are sequential integers, and the UI drives message
        # fetching and the SSE stream off workspace.event_id -- so rebinding
        # severed a victim's conversation and pointed it at an attacker-created
        # event. Every other workspace endpoint here 403s on an owner mismatch.
        if request.workspace_id:
            workspace = (
                db.query(Workspace).filter(Workspace.id == request.workspace_id).first()
            )
            if workspace:
                if str(workspace.user_id) != str(authenticated_user_id):
                    raise HTTPException(
                        status_code=403, detail=_ERR_UNAUTHORIZED_WORKSPACE
                    )
                workspace.event_id = event_id
                db.commit()

        # Before the turn is accepted: is this person still allowed, on the
        # platform, to run this app's agents on their datasources? A 403 here
        # carries the datasources to request access to.
        await _assert_platform_access(session_payload, template_id)

        message_id = str(uuid4())
        # Decrypted here — request scope — and handed to the background task
        # by value, so the platform credential never rides on shared state.
        mcp_login_token = decrypt_mcp_token(session_payload.get("mcp_tok") or "")
        task = asyncio.create_task(
            template_builder_sse(
                event_id=event_id,
                user_id=request.user_id,
                query=request.query,
                session_id=message_id,
                category_id=request.category_id,
                workspace_id=request.workspace_id,
                mcp_login_token=mcp_login_token,
                telemetry_session_id=session_payload.get("telemetry_session_id"),
                # Checked against the caller's own artifacts in this
                # conversation before it is used (artifacts_app).
                artifact_ref=request.artifact_ref,
                memory=request.memory,
            )
        )
        _sse_tasks.add(task)
        task.add_done_callback(_sse_tasks.discard)

        # The app's own per-question code (src/app_hooks.py), off the event loop.
        await asyncio.to_thread(
            run_question_hook,
            session_payload,
            event_id=event_id,
            workspace_id=request.workspace_id,
            message_id=message_id,
            question=request.query,
        )

        return {
            "status": "success",
            "message": "Message accepted",
            "data": {"message_id": message_id, "event_id": event_id},
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Exception in standalone SSE chat POST handler")
        raise HTTPException(status_code=500, detail=f"Exception: {exc}")


# ---------------------------------------------------------------------------
# Workflow endpoints
# ---------------------------------------------------------------------------


def _assert_workflow_owner(record, session_payload) -> None:
    """Raise 403 unless the caller owns this workflow ticket (f100).

    Records written before this change carry no ``owner_user_id``. Those are
    allowed through rather than refused: workflows in flight at the moment of
    deploy would otherwise fail mid-run for their legitimate owner, and the
    records age out on the Redis TTL, so the unowned set is small and
    self-clearing. Everything created from now on carries an owner and is
    strictly checked, which is where the finding's exposure actually lived.
    """
    if not record:
        return  # the caller's own 404 path handles this

    caller = (session_payload or {}).get("user_id")
    if caller is None:
        raise HTTPException(status_code=401, detail="Authentication required")

    owner = record.get("owner_user_id")
    if owner == SCHEDULE_OWNER:
        return  # submitted by the app's schedule: any signed-in user may see it
    if owner is None:
        logger.warning(
            "Workflow %s predates owner tracking; allowing access for user %s "
            "(record will age out on TTL)",
            record.get("ticket_id"),
            caller,
        )
        return

    if str(owner) != str(caller):
        raise HTTPException(
            status_code=403, detail="Access denied for this workflow"
        )


#: Ticket fields the server owns. A caller-supplied metadata dict may not set
#: these, whatever it claims (f102).
_RESERVED_TICKET_FIELDS = frozenset(
    {
        "app_id",
        "project_id",
        "title",
        "description",
        "status",
        "assigned_to",
        "created_by",
        "ticket_id",
    }
)


@app.post(
    "/workflows/execute",
    status_code=202,
    responses={
        502: {
            "description": "Bad Gateway",
            503: {"description": "Service Unavailable"},
        },
        503: {"description": "Service Unavailable"},
    },
)
async def execute_workflow(
    request: ExecuteWorkflowRequest,
    session_payload: Annotated[dict[str, Any], Depends(get_current_user)] = None,
) -> ExecuteWorkflowResponse:
    """Submit a new workflow ticket through eventhub-be and start tracking it."""
    import httpx

    if not EVENTHUB_URL:
        raise HTTPException(status_code=503, detail="EVENTHUB_URL is not configured")
    if _workflow_redis is None or _workflow_hil is None:
        raise HTTPException(status_code=503, detail=_ERR_WORKFLOW_NOT_READY)

    payload: dict[str, Any] = {
        "title": request.title,
        "description": request.description,
        "app_id": str(AOS_APP_ID),
    }
    if request.priority:
        payload["priority"] = request.priority
    if request.metadata:
        # f102: this was a bare payload.update(), last-writer-wins, over a
        # payload whose app_id had been DELIBERATELY pinned to this app's own
        # identity two lines above. request.metadata is an unconstrained
        # dict[str, Any], so metadata["app_id"] silently overwrote the pin and
        # the forged ticket landed in another tenant's queue and executed under
        # that app's project and datasource context. Downstream re-forces
        # status and assigned_to but not app_id -- exactly the field this
        # protects. Reserved keys are dropped, not merged.
        rejected = [key for key in request.metadata if key in _RESERVED_TICKET_FIELDS]
        if rejected:
            logger.warning(
                "Ignoring reserved field(s) %s supplied in workflow metadata",
                ", ".join(sorted(rejected)),
            )
        payload.update(
            {
                key: value
                for key, value in request.metadata.items()
                if key not in _RESERVED_TICKET_FIELDS
            }
        )

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                f"{EVENTHUB_URL.rstrip('/')}/api/tickets/", json=payload
            )
            response.raise_for_status()
            ticket_data = response.json()
    except httpx.HTTPStatusError as exc:
        logger.exception("eventhub-be ticket creation failed: %s", exc)
        raise HTTPException(
            status_code=502, detail=f"eventhub-be error: {exc.response.text}"
        )
    except Exception as exc:
        logger.exception("Failed to reach eventhub-be: %s", exc)
        raise HTTPException(
            status_code=502, detail=f"Failed to reach eventhub-be: {exc}"
        )

    ticket_id = str(ticket_data.get("ticket_id") or ticket_data.get("id"))
    # f100: remember who submitted this, so status and HIL approval can be
    # scoped to them. execute_workflow previously discarded the submitter.
    await _workflow_redis.create(
        ticket_id,
        owner_user_id=(session_payload or {}).get("user_id"),
        title=request.title,
        description=request.description,
    )
    await _workflow_hil.add_ticket(ticket_id)

    return ExecuteWorkflowResponse(
        ticket_id=ticket_id,
        status=WorkflowStatus.PENDING,
        message="Workflow submitted successfully",
    )


def _schedule_response() -> dict[str, Any]:
    if _app_schedule is None:
        return {"schedule": None, "next_run_at": None, "paused": False}
    return {
        "schedule": _app_schedule.schedule,
        "next_run_at": _app_schedule.next_run_at(),
        "paused": _app_schedule.is_paused,
    }


@app.get("/api/v1/agent/builder/workflows/schedule")
@app.get("/workflows/schedule")
async def get_app_schedule(
    session_payload: Annotated[dict[str, Any], Depends(get_current_user)],  # noqa: ARG001
) -> dict[str, Any]:
    """This app's run schedule, next run and whether it is paused; ``schedule``
    is null when the app has none."""
    return _schedule_response()


class ScheduleUpdateRequest(BaseModel):
    """A replacement schedule, in the shape the deploy shipped (APP_SCHEDULE)."""

    start_at: str
    timezone: str = "UTC"
    repeat: str
    #: Every N minutes / hours: the N (minutes 1-59, hours 1-24).
    interval: int | None = None
    #: Weekly: the days. Every N: optional, the days it runs on.
    weekly_days: list[int] | None = None
    #: Every N only: run for this many hours (1-23) from the start time each day.
    window_hours: int | None = None
    monthly_day: int | str | None = None
    end_date: str | None = None
    ticket_title: str
    ticket_description: str | None = None


def _validated_schedule(body: ScheduleUpdateRequest) -> dict[str, Any]:
    """The request as a schedule the runner accepts, or a 422 saying why not."""
    cfg = load_schedule(json.dumps(body.model_dump()))
    if cfg is None:
        raise HTTPException(
            status_code=422,
            detail=(
                "The schedule is not valid: check repeat, interval (minutes 1-59, "
                "hours 1-24), hours a day (1-23), days, timezone, start and run name"
            ),
        )
    if cfg["repeat"] == "weekly":
        try:
            days = sorted({int(d) for d in (cfg.get("weekly_days") or [])})
        except (TypeError, ValueError):
            days = []
        if not days or any(d < 0 or d > 6 for d in days):
            raise HTTPException(
                status_code=422, detail="Weekly needs at least one weekday (0 = Monday .. 6 = Sunday)"
            )
        cfg["weekly_days"] = days
    elif cfg["repeat"] in ("minutes", "hours") and cfg.get("weekly_days"):
        days = sorted(set(cfg["weekly_days"]))
        # Every day is the same as no day filter.
        cfg["weekly_days"] = None if len(days) == 7 else days
    else:
        cfg["weekly_days"] = None
    if cfg["repeat"] == "monthly":
        day = cfg.get("monthly_day")
        if isinstance(day, str) and day.strip().isdigit():
            day = int(day.strip())
        if day != "last" and not (isinstance(day, int) and 1 <= day <= 28):
            raise HTTPException(status_code=422, detail="Monthly needs a day 1-28 or 'last'")
        cfg["monthly_day"] = day
    else:
        cfg["monthly_day"] = None
    if cfg["repeat"] not in ("minutes", "hours"):
        # Only an every-N schedule has these; load_schedule checked them.
        cfg["interval"] = None
        cfg["window_hours"] = None
    if cfg["repeat"] == "once":
        cfg["end_date"] = None
    cfg["ticket_title"] = str(cfg["ticket_title"]).strip()[:200]
    try:
        build_trigger(cfg)
    except Exception as exc:  # noqa: BLE001 - reported to the caller, nothing changed
        raise HTTPException(status_code=422, detail=f"The schedule cannot be built: {exc}")
    return cfg


def _require_schedule() -> AppScheduleRunner:
    if _app_schedule is None:
        raise HTTPException(
            status_code=404, detail="This app has no run schedule; deploy it with one"
        )
    return _app_schedule


async def _set_schedule_paused(paused: bool) -> dict[str, Any]:
    runner = _require_schedule()
    if paused:
        runner.pause()
    else:
        runner.resume()
    await _save_schedule_state(runner.schedule, paused)
    logger.info("Schedule %s from Run History", "paused" if paused else "resumed")
    return _schedule_response()


@app.post("/api/v1/agent/builder/workflows/schedule/pause")
@app.post("/workflows/schedule/pause")
async def pause_app_schedule(
    session_payload: Annotated[dict[str, Any], Depends(get_current_user)],  # noqa: ARG001
) -> dict[str, Any]:
    """Stop scheduled runs until resumed; the schedule itself is kept."""
    return await _set_schedule_paused(True)


@app.post("/api/v1/agent/builder/workflows/schedule/resume")
@app.post("/workflows/schedule/resume")
async def resume_app_schedule(
    session_payload: Annotated[dict[str, Any], Depends(get_current_user)],  # noqa: ARG001
) -> dict[str, Any]:
    return await _set_schedule_paused(False)


@app.put("/api/v1/agent/builder/workflows/schedule")
@app.put("/workflows/schedule")
async def update_app_schedule(
    body: ScheduleUpdateRequest,
    session_payload: Annotated[dict[str, Any], Depends(get_current_user)],  # noqa: ARG001
) -> dict[str, Any]:
    """Replace the schedule in the running app - no redeploy. Kept across
    restarts and applied by every replica; a redeploy with a new schedule
    resets it."""
    runner = _require_schedule()
    cfg = _validated_schedule(body)
    try:
        runner.update(cfg)
    except Exception as exc:  # noqa: BLE001 - reported to the caller, nothing changed
        raise HTTPException(status_code=422, detail=f"The schedule could not be applied: {exc}")
    await _save_schedule_state(cfg, runner.is_paused)
    logger.info("Schedule replaced from Run History; next run %s", runner.next_run_at())
    return _schedule_response()


def _local_day(value: Any, tz_offset_minutes: int) -> str:
    """The calendar day (yyyy-MM-dd) of a stored UTC timestamp, ``tz_offset_minutes`` east of UTC.

    Empty when the timestamp is missing or unreadable, which leaves the run in.
    """
    from datetime import timedelta, timezone

    parsed = _parse_iso(value) if value else None
    if parsed is None:
        return ""
    return parsed.astimezone(timezone(timedelta(minutes=tz_offset_minutes))).strftime("%Y-%m-%d")


_RUN_FIELDS = (
    "ticket_id",
    "title",
    "description",
    "status",
    "trigger",
    "scheduled_for",
    "submitted_at",
    "updated_at",
    "result",
    "error",
)


def _visible_to(record: dict[str, Any], session_payload: dict[str, Any]) -> bool:
    """Runs a user sees: this app's runs that are theirs or its schedule's."""
    if str(record.get("app_id")) != str(AOS_APP_ID):
        return False
    owner = record.get("owner_user_id")
    return owner == SCHEDULE_OWNER or (
        owner is not None and str(owner) == str((session_payload or {}).get("user_id"))
    )


@app.get("/api/v1/agent/builder/workflows/runs")
@app.get("/workflows/runs")
async def list_workflow_runs(
    session_payload: Annotated[dict[str, Any], Depends(get_current_user)],
    search: str | None = None,
    status: str | None = None,
    trigger: str | None = None,
    date_from: Annotated[str | None, Query(pattern=r"^\d{4}-\d{2}-\d{2}$")] = None,
    date_to: Annotated[str | None, Query(pattern=r"^\d{4}-\d{2}-\d{2}$")] = None,
    tz_offset: Annotated[int, Query(ge=-840, le=840)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
) -> dict[str, Any]:
    """This app's recent runs (manual and scheduled) for the Run History screen.

    ``date_from`` / ``date_to`` bound the day a run was submitted, inclusive, in
    the viewer's zone: ``tz_offset`` is their minutes east of UTC, so the days
    match the ones the date pickers show rather than UTC days.
    """
    if _workflow_redis is None:
        raise HTTPException(status_code=503, detail=_ERR_WORKFLOW_NOT_READY)
    needle = (search or "").strip().lower()
    runs = []
    for record in await _workflow_redis.list_recent():
        if not _visible_to(record, session_payload):
            continue
        if status and record.get("status") != status:
            continue
        if trigger and (record.get("trigger") or "manual") != trigger:
            continue
        submitted_day = _local_day(record.get("submitted_at"), tz_offset)
        if date_from and submitted_day and submitted_day < date_from:
            continue
        if date_to and submitted_day and submitted_day > date_to:
            continue
        if needle and needle not in " ".join(
            str(record.get(k) or "") for k in ("ticket_id", "title", "description")
        ).lower():
            continue
        runs.append({k: record.get(k) for k in _RUN_FIELDS})
        if len(runs) >= limit:
            break
    return {"runs": runs, "total": len(runs)}


async def _run_update_generator(
    http_request: Request, session_payload: dict[str, Any]
) -> AsyncGenerator[str, None]:
    """Forward this app's run changes the caller may see, as SSE `run` frames."""
    client = _workflow_redis.new_client()
    pubsub = client.pubsub()
    channel = _workflow_redis.updates_channel()
    try:
        await pubsub.subscribe(channel)
        yield "event: ready\ndata: {}\n\n"
        while True:
            if await http_request.is_disconnected():
                break
            raw = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
            if raw is None:
                # Comment frame: keeps proxies from closing an idle stream.
                yield ": ping\n\n"
                continue
            try:
                record = json.loads(raw.get("data") or "")
            except (TypeError, ValueError):
                continue
            if not isinstance(record, dict) or not _visible_to(record, session_payload):
                continue
            run = {k: record.get(k) for k in _RUN_FIELDS}
            # Per-node states ride on the frame, so the open graph updates
            # its nodes without refetching the flow.
            run["node_states"] = node_states(record.get("progress"))
            yield f"event: run\ndata: {json.dumps(run, default=str)}\n\n"
    finally:
        await pubsub.unsubscribe(channel)
        await pubsub.aclose()
        await client.aclose()


@app.get("/api/v1/agent/builder/workflows/stream")
async def stream_workflow_runs(
    http_request: Request,
    session_payload: Annotated[dict[str, Any], Depends(get_current_user)],
) -> StreamingResponse:
    """Run History's live feed: one frame per run created or changed.

    Replaces polling. Only this app's runs the caller may see are sent; a
    reconnecting client refetches ``/workflows/runs`` to catch up.
    """
    if _workflow_redis is None:
        raise HTTPException(status_code=503, detail=_ERR_WORKFLOW_NOT_READY)
    return StreamingResponse(
        _run_update_generator(http_request, session_payload),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/v1/agent/builder/workflows/runs/{ticket_id}/chat")
@app.post("/workflows/runs/{ticket_id}/chat")
async def open_run_chat(
    ticket_id: str,
    db: Annotated[Session, Depends(get_db)],
    session_payload: Annotated[dict[str, Any], Depends(get_current_user)],
) -> dict[str, Any]:
    """The caller's conversation about one run; created on first use."""
    if _workflow_redis is None:
        raise HTTPException(status_code=503, detail=_ERR_WORKFLOW_NOT_READY)
    record = await _workflow_redis.get(ticket_id)
    if record is None or not _visible_to(record, session_payload):
        raise HTTPException(status_code=404, detail=f"Ticket '{ticket_id}' not found")
    user_id = int(session_payload["user_id"])
    event = (
        db.query(Events)
        .filter(Events.ticket_id == ticket_id, Events.user_id == user_id)
        .first()
    )
    if event is None:
        template_id = APP_CONFIG["metadata"]["original_template_id"]
        event = Events(
            template_id=template_id,
            app_id=template_id,
            project_id=APP_CONFIG["metadata"]["original_project_id"],
            user_id=user_id,
            ticket_id=ticket_id,
            title=(record.get("title") or ticket_id)[:200],
            description=f"Insights chat for run {ticket_id}",
            status="open",
            priority="medium",
            source="run",
        )
        db.add(event)
        db.commit()
        db.refresh(event)
    return {"event_id": event.event_id, "ticket_id": ticket_id}


@app.get("/api/v1/agent/builder/workflows/runs/{ticket_id}/flow")
async def get_run_flow(
    ticket_id: str,
    session_payload: Annotated[dict[str, Any], Depends(get_current_user)],
) -> dict[str, Any]:
    """Plan steps (from the export) and the engine's progress for one run."""
    if _workflow_redis is None:
        raise HTTPException(status_code=503, detail=_ERR_WORKFLOW_NOT_READY)
    record = await _workflow_redis.get(ticket_id)
    if record is None or not _visible_to(record, session_payload):
        raise HTTPException(status_code=404, detail=f"Ticket '{ticket_id}' not found")
    plan = APP_CONFIG.get("plan") or {}
    return {
        "steps": plan.get("steps") or [],
        "edges": plan.get("edges") or [],
        # Recorded by a scheduled run; the app has none for other runs.
        "progress": record.get("progress") or [],
        "node_states": node_states(record.get("progress")),
    }


@app.get("/api/v1/agent/builder/workflows/{ticket_id}/status")
@app.get(
    "/workflows/{ticket_id}/status",
    responses={
        404: {"description": "Not Found", 503: {"description": "Service Unavailable"}},
        503: {"description": "Service Unavailable"},
    },
)
async def get_workflow_status(
    ticket_id: str,
    session_payload: Annotated[dict[str, Any], Depends(get_current_user)],
) -> WorkflowStatusResponse:
    """Poll the current status of a workflow ticket. Returns HIL payload when AWAITING_HIL."""
    if _workflow_redis is None:
        raise HTTPException(status_code=503, detail=_ERR_WORKFLOW_NOT_READY)

    record = await _workflow_redis.get(ticket_id)
    # f100: this response carries result, error and hil_payload.context.
    _assert_workflow_owner(record, session_payload)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Ticket '{ticket_id}' not found")

    hil_request: HILPayload | None = None
    if record["status"] == WorkflowStatus.AWAITING_HIL and record.get("hil_payload"):
        raw = record["hil_payload"]
        normalized_options: list[HILOption] = []
        for option in raw.get("options", []):
            if isinstance(option, dict):
                normalized_options.append(
                    HILOption(
                        label=str(option.get("label", option.get("value", ""))),
                        value=str(option.get("value", option.get("label", ""))),
                    )
                )
            elif isinstance(option, str):
                normalized_options.append(HILOption(label=option, value=option))
            else:
                text = str(option)
                normalized_options.append(HILOption(label=text, value=text))

        hil_request = HILPayload(
            hil_id=raw.get("hil_id", ""),
            node_id=raw.get("node_id", ""),
            description=raw.get("description", ""),
            options=normalized_options,
            context=raw.get("context", {}),
            response_topic=raw.get("response_topic", ""),
        )

    return WorkflowStatusResponse(
        ticket_id=ticket_id,
        status=WorkflowStatus(record["status"]),
        submitted_at=record.get("submitted_at"),
        updated_at=record.get("updated_at"),
        result=record.get("result"),
        error=record.get("error"),
        hil_request=hil_request,
    )


@app.post("/api/v1/agent/builder/workflows/{ticket_id}/hil/respond")
@app.post(
    "/workflows/{ticket_id}/hil/respond",
    responses={
        404: {
            "description": "Not Found",
            409: {"description": "Conflict"},
            500: {"description": "Internal Server Error"},
            502: {"description": "Bad Gateway"},
            503: {"description": "Service Unavailable"},
        },
        409: {"description": "Conflict"},
        500: {"description": "Internal Server Error"},
        502: {"description": "Bad Gateway"},
        503: {"description": "Service Unavailable"},
    },
)
async def respond_to_hil(
    ticket_id: str,
    request: HILRespondRequest,
    session_payload: Annotated[dict[str, Any], Depends(get_current_user)] = None,
) -> HILRespondResponse:
    """Submit a Human-in-the-Loop response for a paused workflow."""
    import aiomqtt

    if _workflow_redis is None:
        raise HTTPException(status_code=503, detail=_ERR_WORKFLOW_NOT_READY)

    record = await _workflow_redis.get(ticket_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Ticket '{ticket_id}' not found")

    # f100: approving somebody else's paused workflow is an integrity break of
    # the human-approval control itself, not just a data leak. The AWAITING_HIL
    # check below is a STATE gate, not an authorization one -- it is precisely
    # the window an attacker wants.
    _assert_workflow_owner(record, session_payload)
    if record["status"] != WorkflowStatus.AWAITING_HIL:
        raise HTTPException(
            status_code=409,
            detail=f"Ticket is not awaiting HIL (current status: {record['status']})",
        )

    hil_raw = record.get("hil_payload") or {}
    response_topic = record.get("response_topic") or hil_raw.get("response_topic", "")
    if not response_topic:
        raise HTTPException(
            status_code=500, detail="No response_topic stored for this HIL request"
        )

    context = hil_raw.get("context", {})
    run_id = context.get("run_id", "")

    hil_response_payload = {
        "action": request.action,
        "feedback": request.feedback,
        "hil_id": hil_raw.get("hil_id", ""),
        "run_id": run_id,
    }

    try:
        async with aiomqtt.Client(
            hostname=MQTT_HOST,
            port=MQTT_PORT,
            username=os.getenv("MQTT_USERNAME") or None,
            password=os.getenv("MQTT_PASSWORD") or None,
        ) as client:
            await client.publish(response_topic, json.dumps(hil_response_payload))
    except Exception as exc:
        logger.exception(
            "Failed to publish HIL response for ticket %s: %s", ticket_id, exc
        )
        raise HTTPException(status_code=502, detail=f"MQTT publish failed: {exc}")

    await _workflow_redis.update_status(ticket_id, WorkflowStatus.IN_PROGRESS)

    return HILRespondResponse(
        ticket_id=ticket_id,
        status=WorkflowStatus.IN_PROGRESS,
        message="HIL response submitted; workflow resuming",
    )


# ---------------------------------------------------------------------------
# HTML artifacts REST (contract §4): /api/v1/agent/builder/artifacts..., which
# the frontend reaches as ${APP_BASE_HREF}api/v1/agent/builder/artifacts...
# ---------------------------------------------------------------------------


def _artifact_user_gate(token: dict[str, Any]) -> None:
    """Raise unless this session's person may still see their artifacts.

    The account must still be active, and the platform must not have refused
    this person for this app (the verdict _assert_platform_access cached on
    their last turn). No network call: a page loads several routes per view.
    """
    user_id = (token or {}).get("user_id")
    if not _user_is_active(user_id):
        raise HTTPException(status_code=404, detail="Artifact not found")
    for (cached_user, _template, _fingerprint), verdict in list(
        _platform_access_cache.items()
    ):
        if cached_user == str(user_id) and not verdict[0]:
            raise HTTPException(status_code=404, detail="Artifact not found")


_artifact_router = artifacts_rt.build_router(
    auth=get_current_user, get_db=get_db, user_gate=_artifact_user_gate
)
if _artifact_router is not None:
    app.include_router(_artifact_router, prefix="/api/v1/agent/builder")


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host=os.getenv(
            "HOST", "0.0.0.0"
        ),  # nosec B104 - intentional: containerized service must bind all interfaces
        port=int(os.getenv("PORT", 8000)),
        workers=1,
    )
