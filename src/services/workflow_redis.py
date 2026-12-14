from __future__ import annotations

"""
Redis-backed workflow state store.

Redis key:  workflow:ticket:{ticket_id}
Value:      JSON blob holding status, timestamps, result, error, hil_payload, response_topic.

Uses redis.asyncio so it is compatible with FastAPI's async event loop.
"""

import asyncio
import json
import re
import time
import logging
from datetime import datetime, timezone
from typing import Any

import redis.asyncio as aioredis

logger = logging.getLogger(__name__)


def _step_state(said: str) -> str | None:
    """What an engine event says about the step it names."""
    value = said.lower()
    if re.search(r"fail|error", value):
        return "failed"
    if re.search(r"complet|success|succeed|finish|done", value):
        return "completed"
    if re.search(r"start|running|progress", value):
        return "running"
    return None


def node_states(progress: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Each engine node's latest state and when it was reported.

    Read from the step lines the MQTT listener appends: the engine names the
    node (the plan step id) on step_started / step_completed / step_failed.
    A later line for a node replaces an earlier one, so a node that failed
    and was retried ends with its retry's state.
    """
    states: dict[str, dict[str, Any]] = {}
    for line in progress or []:
        node = line.get("node_id")
        state = _step_state(str(line.get("type") or ""))
        if node and state:
            states[str(node)] = {"state": state, "at": line.get("timestamp") or None}
    return states


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class WorkflowRedisService:
    """Async Redis client for persisting per-ticket workflow state."""

    KEY_PREFIX = "workflow:ticket:"

    def __init__(
        self,
        host: str,
        port: int,
        db: int,
        ttl_seconds: int,
        password: str | None = None,
        app_id: Any = None,
    ) -> None:
        self._host = host
        self._port = port
        self._db = db
        self._ttl = ttl_seconds
        self._password = password
        # Every deployed app shares this Redis database, so records carry the
        # app id and each app lists its runs from its own index.
        self._app_id = None if app_id is None else str(app_id)
        self._client: aioredis.Redis | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def _get_client(self) -> aioredis.Redis:
        def _sync():
            if self._client is None:
                self._client = aioredis.Redis(
                    host=self._host,
                    port=self._port,
                    db=self._db,
                    password=self._password,
                    decode_responses=True,
                )
            return self._client

        return await asyncio.to_thread(_sync)

    async def close(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception:
                pass
            self._client = None

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def _key(self, ticket_id: str) -> str:
        return f"{self.KEY_PREFIX}{ticket_id}"

    def _index_key(self) -> str:
        return f"workflow:app:{self._app_id}:tickets"

    def updates_channel(self) -> str:
        """Pub/sub channel carrying this app's run changes (Run History SSE)."""
        return f"workflow:app:{self._app_id}:updates"

    def new_client(self) -> aioredis.Redis:
        """A separate connection, for a long-lived subscription."""
        return aioredis.Redis(
            host=self._host,
            port=self._port,
            db=self._db,
            password=self._password,
            decode_responses=True,
        )

    async def _announce(self, client: aioredis.Redis, record: dict[str, Any]) -> None:
        """Tell open Run History streams a run changed; never fails the write."""
        if self._app_id is None:
            return
        try:
            await client.publish(self.updates_channel(), json.dumps(record))
        except Exception:
            logger.warning("Run update not published for %s", record.get("ticket_id"), exc_info=True)

    async def create(
        self,
        ticket_id: str,
        owner_user_id: Any = None,
        *,
        title: str | None = None,
        description: str | None = None,
        trigger: str = "manual",
        scheduled_for: str | None = None,
    ) -> None:
        """Initialise a new workflow entry in PENDING state.

        f100: ``owner_user_id`` is new. Without it there was no field to check,
        so every workflow's status and HIL approval were reachable by any
        account holder who knew the ticket id -- and ticket ids circulate in
        listings, logs and shared UIs, so they are not capability secrets.
        """
        client = await self._get_client()
        record: dict[str, Any] = {
            "ticket_id": ticket_id,
            "owner_user_id": None if owner_user_id is None else str(owner_user_id),
            "status": "PENDING",
            "submitted_at": _now_iso(),
            "updated_at": _now_iso(),
            "result": None,
            "error": None,
            "hil_payload": None,
            "response_topic": None,
            # What Run History shows; older records simply lack them.
            "title": title,
            "description": description,
            "trigger": trigger,
            "scheduled_for": scheduled_for,
            "app_id": self._app_id,
        }
        await client.set(self._key(ticket_id), json.dumps(record), ex=self._ttl)
        if self._app_id is not None:
            index = self._index_key()
            await client.zadd(index, {ticket_id: time.time()})
            await client.expire(index, self._ttl)
        await self._announce(client, record)

    async def get_json(self, key: str) -> Any:
        """A JSON value kept under ``key`` (no TTL), or None."""
        client = await self._get_client()
        raw = await client.get(key)
        if not raw:
            return None
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            return None

    async def set_json(self, key: str, value: Any) -> None:
        client = await self._get_client()
        await client.set(key, json.dumps(value, default=str))

    async def claim(self, key: str, ttl_seconds: int) -> bool:
        """Set ``key`` only if absent; True for the one caller that set it."""
        client = await self._get_client()
        return bool(await client.set(key, "1", nx=True, ex=ttl_seconds))

    async def list_recent(self, limit: int = 500) -> list[dict[str, Any]]:
        """This app's ticket records still held (within the TTL), newest first.

        Reads only this app's index, never other apps' tickets in the shared
        database. Index entries whose record expired are dropped on the way.
        """
        if self._app_id is None:
            return []
        client = await self._get_client()
        index = self._index_key()
        ticket_ids = await client.zrevrange(index, 0, limit - 1)
        if not ticket_ids:
            return []
        records, expired = [], []
        for ticket_id, raw in zip(ticket_ids, await client.mget([self._key(t) for t in ticket_ids])):
            record = _parse_record(raw)
            if record is None:
                expired.append(ticket_id)
            elif str(record.get("app_id")) == self._app_id:
                records.append(record)
        if expired:
            await client.zrem(index, *expired)
        return records

    async def get(self, ticket_id: str) -> dict[str, Any] | None:
        client = await self._get_client()
        raw = await client.get(self._key(ticket_id))
        if raw is None:
            return None
        return json.loads(raw)


    async def exists(self, ticket_id: str) -> bool:
        client = await self._get_client()
        return bool(await client.exists(self._key(ticket_id)))

    async def update_status(
        self,
        ticket_id: str,
        status: str,
        *,
        result: Any = None,
        error: str | None = None,
        hil_payload: dict[str, Any] | None = None,
        response_topic: str | None = None,
        progress: list[dict[str, Any]] | None = None,
    ) -> None:
        """Patch specific fields without overwriting the whole record."""
        record = await self.get(ticket_id)
        if record is None:
            logger.warning("update_status called for unknown ticket_id=%s", ticket_id)
            return
        record["status"] = status
        record["updated_at"] = _now_iso()
        if result is not None:
            record["result"] = result
        if error is not None:
            record["error"] = error
        if hil_payload is not None:
            record["hil_payload"] = hil_payload
        if response_topic is not None:
            record["response_topic"] = response_topic
        if progress is not None:
            record["progress"] = progress
        client = await self._get_client()
        await client.set(self._key(ticket_id), json.dumps(record), ex=self._ttl)
        await self._announce(client, record)

    async def append_progress(
        self, ticket_id: str, line: dict[str, Any], limit: int = 500
    ) -> None:
        """Add one step-level line to a run (what Run History's step view shows).

        Written by the MQTT listener for every status event the execution
        engine publishes; the newest ``limit`` lines are kept.
        """
        record = await self.get(ticket_id)
        if record is None:
            return
        progress = list(record.get("progress") or [])
        progress.append(line)
        record["progress"] = progress[-limit:]
        record["updated_at"] = datetime.now(timezone.utc).isoformat()
        client = await self._get_client()
        await client.set(self._key(ticket_id), json.dumps(record), ex=self._ttl)
        await self._announce(client, record)


def _parse_record(raw: Any) -> dict[str, Any] | None:
    """A stored record, or None when missing or not a JSON object."""
    if not raw:
        return None
    try:
        record = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return record if isinstance(record, dict) else None
