"""
MQTT wildcard subscriber that tracks ticket completion / failure events.

Subscribes to:   solution_graph/status/{app_id}/#

Only acts on tickets that this app submitted (i.e. present in WorkflowRedisService).
Drives the workflow state machine:
  • any status event on PENDING ticket  → IN_PROGRESS
  • event_type == workflow_completed    → COMPLETED (stores result)
  • event_type == workflow_failed, or a
    failed/error event naming no step   → FAILED   (stores error)

A step that fails is not a run that failed: the engine retries a failed node
and a successful retry still ends in workflow_completed, so only a
workflow-level event settles the run.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os

import aiomqtt

from src.services.workflow_hil import WorkflowHILService
from src.services.workflow_redis import WorkflowRedisService

logger = logging.getLogger(__name__)

_TERMINAL = {"COMPLETED", "FAILED", "SKIPPED"}


class WorkflowCompletionService:
    """Wildcard MQTT subscriber that drives workflow terminal transitions."""

    def __init__(
        self,
        app_id: int,
        mqtt_host: str,
        mqtt_port: int,
        redis: WorkflowRedisService,
        hil_service: WorkflowHILService,
    ) -> None:
        self._app_id = app_id
        self._mqtt_host = mqtt_host
        self._mqtt_port = mqtt_port
        self._redis = redis
        self._hil = hil_service
        self._task: asyncio.Task | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        if self._task and not self._task.done():
            return
        self._task = asyncio.create_task(self._run(), name="workflow-completion-mqtt")
        await asyncio.sleep(0)
        logger.info("WorkflowCompletionService started (app_id=%s)", self._app_id)

    async def stop(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        logger.info("WorkflowCompletionService stopped")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @property
    def _wildcard_topic(self) -> str:
        return f"solution_graph/status/{self._app_id}/#"

    async def _run(self) -> None:
        while True:
            try:
                await self._mqtt_loop()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception(
                    "WorkflowCompletionService MQTT error, reconnecting: %s", exc
                )
                await asyncio.sleep(5)

    async def _mqtt_loop(self) -> None:
        async with aiomqtt.Client(
            hostname=self._mqtt_host,
            port=self._mqtt_port,
            username=os.getenv("MQTT_USERNAME") or None,
            password=os.getenv("MQTT_PASSWORD") or None,
        ) as client:
            await client.subscribe(self._wildcard_topic)
            _pending: set[asyncio.Task] = set()
            async for message in client.messages:
                _task = asyncio.create_task(
                    self._handle(str(message.topic), message.payload)
                )
                _pending.add(_task)
                _task.add_done_callback(_pending.discard)

    async def _handle(self, topic: str, payload: bytes) -> None:
        try:
            data = json.loads(payload)
            # Last segment is ticket_id (wildcard match)
            ticket_id = str(topic.split("/")[-1])

            if not await self._redis.exists(ticket_id):
                return  # not our ticket

            record = await self._redis.get(ticket_id)
            if record is None:
                return
            current_status = record.get("status", "")
            if current_status in _TERMINAL:
                return  # already done

            event_type = data.get("event_type", "")
            status_field = data.get("status", "")

            # The execution engine names the node on every step event; Run
            # History's step view is drawn from these lines.
            step = data.get("step_name") or data.get("node_id")
            if step:
                detail = data.get("error_message")
                await self._redis.append_progress(
                    ticket_id,
                    {
                        "timestamp": data.get("timestamp") or "",
                        "type": event_type or status_field or "step",
                        "node_id": str(step),
                        "message": f"{step}: {status_field or event_type or 'update'}"
                        + (f" - {detail}" if detail else ""),
                    },
                )

            if event_type == "workflow_completed":
                await self._redis.update_status(
                    ticket_id,
                    "COMPLETED",
                    result=data.get("result"),
                )
                await self._hil.remove_ticket(ticket_id)
                logger.info("Ticket %s → COMPLETED", ticket_id)

            # A step's own failure is not the run's: the engine retries a
            # failed node, and a retry that succeeds still ends in
            # workflow_completed. Treating a step failure as terminal marked
            # the run FAILED on the first attempt and, being terminal, made
            # the later completion unreachable - so a run that finished and
            # returned data was shown as failed with no result and no summary.
            # Only a workflow-level event settles the run; a step event says
            # so by naming its node.
            elif event_type == "workflow_failed" or (
                not step and status_field in {"failed", "error"}
            ):
                await self._redis.update_status(
                    ticket_id,
                    "FAILED",
                    error=data.get("error")
                    or data.get("error_message")
                    or data.get("message")
                    or "Workflow failed",
                )
                await self._hil.remove_ticket(ticket_id)
                logger.info("Ticket %s → FAILED", ticket_id)

            elif current_status == "PENDING":
                # Any status event on a PENDING ticket means execution has started
                await self._redis.update_status(ticket_id, "IN_PROGRESS")
                logger.info("Ticket %s → IN_PROGRESS", ticket_id)

        except Exception as exc:
            logger.exception(
                "Error handling completion message on topic %s: %s", topic, exc
            )
