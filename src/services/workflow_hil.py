"""
MQTT subscriber that surfaces Human-in-the-Loop (HIL) requests for tracked tickets.

Subscribes dynamically to:
    solution_graph/hil/request/{app_id}/{ticket_id}

When a HIL request arrives the payload is stored in Redis and the ticket
transitions to AWAITING_HIL.  The caller is then expected to poll
GET /workflows/{ticket_id}/status, see the hil_request, and POST back via
POST /workflows/{ticket_id}/hil/respond.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os

import aiomqtt

from src.services.workflow_redis import WorkflowRedisService

logger = logging.getLogger(__name__)


class WorkflowHILService:
    """Subscribe to per-ticket HIL topics and store payloads in Redis."""

    def __init__(
        self,
        app_id: int,
        mqtt_host: str,
        mqtt_port: int,
        redis: WorkflowRedisService,
    ) -> None:
        self._app_id = app_id
        self._mqtt_host = mqtt_host
        self._mqtt_port = mqtt_port
        self._redis = redis

        self._tracked: set[str] = set()
        self._lock = asyncio.Lock()
        self._task: asyncio.Task | None = None
        self._sub_queue: asyncio.Queue = asyncio.Queue()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def add_ticket(self, ticket_id: str) -> None:
        async with self._lock:
            if ticket_id not in self._tracked:
                self._tracked.add(ticket_id)
                await self._sub_queue.put(("subscribe", ticket_id))

    async def remove_ticket(self, ticket_id: str) -> None:
        async with self._lock:
            self._tracked.discard(ticket_id)
            await self._sub_queue.put(("unsubscribe", ticket_id))

    async def start(self) -> None:
        if self._task and not self._task.done():
            return
        self._task = asyncio.create_task(self._run(), name="workflow-hil-mqtt")
        await asyncio.sleep(0)
        logger.info("WorkflowHILService started (app_id=%s)", self._app_id)

    async def stop(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        logger.info("WorkflowHILService stopped")

    # ------------------------------------------------------------------
    # Internal MQTT loop
    # ------------------------------------------------------------------

    def _topic(self, ticket_id: str) -> str:
        return f"solution_graph/hil/request/{self._app_id}/{ticket_id}"

    async def _run(self) -> None:
        """Reconnect loop — restart on transient MQTT errors."""
        while True:
            try:
                await self._mqtt_loop()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("WorkflowHILService MQTT error, reconnecting: %s", exc)
                await asyncio.sleep(5)

    async def _mqtt_loop(self) -> None:
        async with aiomqtt.Client(
            hostname=self._mqtt_host,
            port=self._mqtt_port,
            username=os.getenv("MQTT_USERNAME") or None,
            password=os.getenv("MQTT_PASSWORD") or None,
        ) as client:
            # Re-subscribe for any tickets already being tracked at reconnect time
            async with self._lock:
                for ticket_id in self._tracked:
                    await client.subscribe(self._topic(ticket_id))

            async def _process_queue() -> None:
                while True:
                    action, ticket_id = await self._sub_queue.get()
                    topic = self._topic(ticket_id)
                    if action == "subscribe":
                        await client.subscribe(topic)
                        logger.debug("HIL subscribed to %s", topic)
                    else:
                        await client.unsubscribe(topic)
                        logger.debug("HIL unsubscribed from %s", topic)

            queue_task = asyncio.create_task(_process_queue())
            _pending: set[asyncio.Task] = set()
            try:
                async for message in client.messages:
                    _task = asyncio.create_task(
                        self._handle(str(message.topic), message.payload)
                    )
                    _pending.add(_task)
                    _task.add_done_callback(_pending.discard)
            finally:
                queue_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await queue_task

    def _safe_response_topic(self, requested: str, ticket_id: str) -> str:
        """Return a response topic inside this app's namespace (f106).

        A caller-supplied topic is honoured only when it is the exact topic this
        app would itself use for the ticket. Anything else -- including a
        wildcard, a foreign app_id, or a topic in another service's tree -- is
        replaced with the canonical one and logged.
        """
        canonical = (
            f"solution_graph/hil/response/{self._app_id}/{ticket_id}"
        )
        if requested and requested != canonical:
            logger.warning(
                "Ignoring caller-supplied HIL response_topic %r for ticket %s; "
                "using %r",
                requested,
                ticket_id,
                canonical,
            )
        return canonical

    async def _handle(self, topic: str, payload: bytes) -> None:
        try:
            data = json.loads(payload)
            # Extract ticket_id from topic: …/hil/request/{app_id}/{ticket_id}
            ticket_id = topic.split("/")[-1]
            if not await self._redis.exists(ticket_id):
                return

            # f106: response_topic arrived in the payload and was stored
            # verbatim, and the authenticated human's approval was later
            # published to it -- so whoever sent the HIL request also chose
            # where the approval would land. Confine it to this app's own
            # response namespace; a topic outside it is dropped and the
            # canonical one is used instead.
            requested_topic = str(data.get("response_topic", "") or "")
            response_topic = self._safe_response_topic(requested_topic, ticket_id)

            hil_payload = {
                "hil_id": data.get("hil_id", ""),
                "node_id": data.get("node_id", ""),
                "description": data.get("description", ""),
                "options": data.get("options", []),
                "context": data.get("context", {}),
                "response_topic": response_topic,
            }
            await self._redis.update_status(
                ticket_id,
                "AWAITING_HIL",
                hil_payload=hil_payload,
                response_topic=response_topic,
            )
            logger.info("Ticket %s → AWAITING_HIL", ticket_id)
        except Exception as exc:
            logger.exception("Error handling HIL message on topic %s: %s", topic, exc)
