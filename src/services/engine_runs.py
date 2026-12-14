"""Hand a scheduled run to the runtime engines, the way the platform does.

On the platform a run is one Kafka message from agent-builder to the planner
(``project.planner``, type ``execution``): the planner reuses the workflow's
stored plan and forwards it to the execution engine, which runs the solution
graph node by node and reports each step over MQTT. A runtime app deployed to
another cluster sends that same message itself, to the planner deployed next
to it, so its scheduled runs execute exactly as a platform run does.

The message body mirrors ``AgentHandler.execute_plan_via_kafka`` field for
field, and carries the same HMAC envelope (``_env``) agent-builder signs its
messages with, when BUS_ENVELOPE_SIGNING_KEY is configured - the planner's
``observe`` mode accepts unsigned messages, ``enforce`` needs the signature.

Settings (set by the deploy, the platform's own): KAFKA_BOOTSTRAP_SERVERS,
KAFKA_TOPIC_PLANNER (default ``project.planner``), KAFKA_SECURITY_PROTOCOL and
the KAFKA_SASL_* trio, BUS_ENVELOPE_SIGNING_KEY, BUS_ENVELOPE_PRODUCER.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

logger = logging.getLogger(__name__)

# Byte-for-byte the platform's src/utility/security_utils/bus_envelope.py.
ENVELOPE_KEY = "_env"
ENVELOPE_VERSION = 1
DEFAULT_PRODUCER = "agent-builder"
DEFAULT_TOPIC = "project.planner"
MESSAGE_TYPE_EXECUTION = "execution"
RUN_SOURCE = "schedule"


def kafka_bootstrap_servers() -> str:
    return (os.getenv("KAFKA_BOOTSTRAP_SERVERS") or "").strip()


def kafka_configured() -> bool:
    return bool(kafka_bootstrap_servers())


def planner_topic() -> str:
    return (os.getenv("KAFKA_TOPIC_PLANNER") or DEFAULT_TOPIC).strip()


def _kafka_security_kwargs() -> dict[str, Any]:
    protocol = (os.getenv("KAFKA_SECURITY_PROTOCOL") or "").strip()
    if not protocol:
        return {}
    kwargs: dict[str, Any] = {"security_protocol": protocol}
    if "SASL" in protocol.upper():
        kwargs["sasl_mechanism"] = os.getenv("KAFKA_SASL_MECHANISM", "PLAIN")
        kwargs["sasl_plain_username"] = os.getenv("KAFKA_SASL_USERNAME", "")
        kwargs["sasl_plain_password"] = os.getenv("KAFKA_SASL_PASSWORD", "")
    return kwargs


def _canonical(payload: dict[str, Any], src: str, ts: int) -> bytes:
    body = {k: v for k, v in payload.items() if k != ENVELOPE_KEY}
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)
    return f"{ENVELOPE_VERSION}\n{src}\n{ts}\n{encoded}".encode("utf-8")


def sign_envelope(payload: dict[str, Any], *, now: int | None = None) -> dict[str, Any]:
    """``payload`` with the platform's signed envelope; unchanged without a key."""
    key = (os.getenv("BUS_ENVELOPE_SIGNING_KEY") or "").strip()
    if not key:
        return dict(payload)
    src = (os.getenv("BUS_ENVELOPE_PRODUCER") or DEFAULT_PRODUCER).strip()
    ts = int(now if now is not None else time.time())
    signature = hmac.new(
        key.encode("utf-8"), _canonical(payload, src, ts), hashlib.sha256
    ).hexdigest()
    signed = dict(payload)
    signed[ENVELOPE_KEY] = {"v": ENVELOPE_VERSION, "src": src, "ts": ts, "sig": signature}
    return signed


#: Redis database the engines read a run's platform session from, and how long
#: the entry is kept. Both engines hardcode db 7 ("agent interactions"), as the
#: platform's own writer does.
AUTH_TOKEN_REDIS_DB_ENV = "ENGINE_AUTH_TOKEN_REDIS_DB"
DEFAULT_AUTH_TOKEN_REDIS_DB = 7
DEFAULT_AUTH_TOKEN_TTL_SECONDS = 3600


def store_run_credential(
    ticket_id: str, template_id: int, token: str, ttl_seconds: int | None = None
) -> None:
    """Leave the run's platform session where the execution engine looks for it.

    The engine does not read the credential from the run message. It reads
    ``auth_token:<id>`` out of Redis, and resolves ``<id>`` from whatever it
    can find - the ticket when the execution config carries one, otherwise the
    run's project, which for a run with no grant is this template's id. Both
    keys are written, so either resolution finds it.

    Without this the engine calls every first-party MCP server with no
    credential at all and each one answers "Access denied", which the agent
    reports as a database it could not reach.

    Best effort by design: the caller has already decided the run needs a
    sign-in, and a run that goes out without the credential fails visibly at
    the first tool call rather than silently here.
    """
    import redis

    host = os.getenv("MCP_SESSION_REDIS_HOST", "").strip()
    if not host or not token:
        logger.warning(
            "No MCP session Redis configured; the engines will call MCP servers "
            "with no credential"
        )
        return
    try:
        db = int(os.getenv(AUTH_TOKEN_REDIS_DB_ENV, DEFAULT_AUTH_TOKEN_REDIS_DB))
    except ValueError:
        db = DEFAULT_AUTH_TOKEN_REDIS_DB
    ttl = int(ttl_seconds or DEFAULT_AUTH_TOKEN_TTL_SECONDS)
    client = redis.Redis(
        host=host,
        port=int(os.getenv("MCP_SESSION_REDIS_PORT", "6379")),
        db=db,
        username=os.getenv("MCP_SESSION_REDIS_USERNAME") or None,
        password=os.getenv("MCP_SESSION_REDIS_PASSWORD") or None,
        ssl=str(os.getenv("MCP_SESSION_REDIS_TLS", "")).strip().lower()
        in {"1", "true", "yes"},
        socket_connect_timeout=5,
        socket_timeout=5,
        decode_responses=True,
    )
    try:
        for key in (f"auth_token:{ticket_id}", f"auth_token:{template_id}"):
            client.setex(key, ttl, token)
        # The platform's memory routes accept only the ticket's own workflow.
        for key in (f"auth_template:{ticket_id}", f"auth_template:{template_id}"):
            client.setex(key, ttl, str(template_id))
        logger.info(
            "Run credential left for the engines (db %s, %ss)", db, ttl
        )
    finally:
        try:
            client.close()
        except Exception:  # noqa: BLE001
            pass


def new_ticket_id(template_id: int) -> str:
    """Same shape as the platform's: ``TEMPLATE-<id>-<8 hex>``."""
    return f"TEMPLATE-{template_id}-{uuid4().hex[:8]}"


def build_execution_message(
    *,
    template_id: int,
    project_id: int,
    title: str,
    description: str,
    plan_type: str = "static",
    app_type: str = "runtime",
    datasource: dict[str, Any] | None = None,
    model: str = "openai",
    requested_by: Any = None,
    ticket_id: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """The planner message for one run, as ``execute_plan_via_kafka`` builds it.

    No orchestration grant travels: there is no platform here to mint one, and
    the engines deployed with the app run with ORCHESTRATION_GRANT_REQUIRED
    off, as the platform's do today.
    """
    ticket_id = ticket_id or new_ticket_id(template_id)
    datasource = datasource or {"graph": [], "vector": []}
    payload = {
        "ticket_id": ticket_id,
        "app_id": template_id,
        "project_id": project_id,
        "type": MESSAGE_TYPE_EXECUTION,
        "plan_type": plan_type,
        "title": title,
        "description": description,
        "enrichment": {},
        "ticket_data": {
            "app_id": template_id,
            "project_id": project_id,
            "requested_by": requested_by,
            "model": model,
            "title": title,
            "description": description,
            "datasource": datasource,
            "auth_token": None,
            "plan_type": plan_type,
            "type": MESSAGE_TYPE_EXECUTION,
            "app_type": app_type,
            # Tells the engines (and the audit trail) this run came from the
            # deployed app's schedule, not a person on the platform.
            "source": RUN_SOURCE,
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    return ticket_id, payload


async def publish_execution(payload: dict[str, Any], *, key: str) -> None:
    """Send one signed run message to the planner's topic; raises on failure."""
    try:
        from aiokafka import AIOKafkaProducer  # only a runtime app with a schedule needs it
    except ImportError as exc:
        raise RuntimeError(
            "aiokafka is not installed in this image; rebuild the backend base image"
        ) from exc

    servers = kafka_bootstrap_servers()
    if not servers:
        raise RuntimeError("KAFKA_BOOTSTRAP_SERVERS is not set")
    producer = AIOKafkaProducer(
        bootstrap_servers=servers,
        value_serializer=lambda value: json.dumps(value, default=str).encode("utf-8"),
        key_serializer=lambda value: str(value).encode("utf-8"),
        request_timeout_ms=15000,
        **_kafka_security_kwargs(),
    )
    await producer.start()
    try:
        await producer.send_and_wait(planner_topic(), sign_envelope(payload), key=key)
    finally:
        await producer.stop()
    logger.info(
        "Run %s handed to the planner on %s", payload.get("ticket_id"), planner_topic()
    )
