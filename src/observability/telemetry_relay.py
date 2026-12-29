"""Send finished chat runs to the platform this app was deployed from.

The app may run on any cluster; the platform's metrics tables, Zerobus and OTel
Collector may be unreachable from it and their credentials are not given to
it. The platform itself always is (``AGENTOS_PLATFORM_BASE_URL``: sign-in
depends on it), so each finished run goes there, authenticated by the key the
deploy minted for this app (``AGENTOS_APP_TELEMETRY_KEY`` with
``AGENTOS_DEPLOYMENT_ID``). The platform prices it and ships it on.

Fire and forget, by design: one background thread, a bounded queue, a short
timeout, and a run that cannot be delivered is dropped and logged. A chat turn
never waits on any of it. Unset configuration (a local run, an app deployed
before this existed) means nothing is sent at all.
"""

import json
import logging
import os
import queue
import threading
from contextvars import ContextVar, Token
from datetime import date, datetime
from typing import Any, Optional

import httpx

from src.utility.mcp_auth import _verify_ssl, platform_base_url

logger = logging.getLogger(__name__)

RUNS_PATH = "/api/v1/agent/builder/app-telemetry/runs"
KEY_ENV = "AGENTOS_APP_TELEMETRY_KEY"
DEPLOYMENT_ID_ENV = "AGENTOS_DEPLOYMENT_ID"
_MAX_QUEUE = 200
_TIMEOUT_SECONDS = 10.0

_queue: "queue.Queue[dict[str, Any]]" = queue.Queue(maxsize=_MAX_QUEUE)
_thread: Optional[threading.Thread] = None
_lock = threading.Lock()

#: The product-event session of the chat turn being recorded: the one the
#: platform handed this app at launch (``telemetry_session_id`` claim). Bound
#: around a turn by the chat route and read when its run is queued, so the
#: platform files the turn's events under that session.
_session_id: ContextVar[Optional[str]] = ContextVar(
    "app_telemetry_session_id", default=None
)


def set_session_id(value: Any) -> Token:
    """Bind the turn's product-event session (None leaves it unset)."""
    return _session_id.set(str(value)[:128] if value not in (None, "") else None)


def reset_session_id(token: Token) -> None:
    try:
        _session_id.reset(token)
    except (ValueError, LookupError):
        pass


def _config() -> Optional[tuple[str, str, str]]:
    """(runs url, deployment id, key), or None when this app is not set up."""
    base = platform_base_url()
    deployment_id = os.getenv(DEPLOYMENT_ID_ENV, "").strip()
    key = os.getenv(KEY_ENV, "").strip()
    if not (base and deployment_id and key):
        return None
    return f"{base}{RUNS_PATH}", deployment_id, key


def enabled() -> bool:
    return _config() is not None


def _json_default(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value)


#: A report is sent whole: spans keep full prompts and answers
#: (AGENTOS_SPAN_CONTENT_CHARS), as the platform's own runs do. The platform's
#: gateway accepts 100 MB (nginx client_max_body_size on dev and QA); a report
#: bigger than this half of it is sent with short previews instead, so the run
#: still arrives rather than being refused.
MAX_REPORT_BYTES = 50_000_000
#: The previews of that fallback: the size every report had before.
RELAY_PREVIEW_CHARS = 2000


def _relayed_span(span: dict[str, Any]) -> dict[str, Any]:
    """One span of an oversized report: previews trimmed, prompt content out."""
    from src.observability.message_preview import shorten_preview
    from src.observability.metrics_callback import CONTENT_ATTRIBUTES

    out = dict(span)
    for key in ("input_preview", "output_preview"):
        if isinstance(out.get(key), str):
            out[key] = shorten_preview(out[key], RELAY_PREVIEW_CHARS)
    if isinstance(out.get("attributes"), dict):
        out["attributes"] = {
            k: v for k, v in out["attributes"].items() if k not in CONTENT_ATTRIBUTES
        } or None
    return out


def _report(
    trace_row: dict[str, Any], span_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """The request body: the rows, plus who and which conversation.

    Every other identity the platform takes from its own deployment record.
    """

    def text(value: Any) -> Optional[str]:
        return str(value)[:64] if value not in (None, "") else None

    user_id = trace_row.get("user_id")
    return {
        "trace": trace_row,
        "spans": span_rows,
        "user_id": user_id if isinstance(user_id, int) and user_id > 0 else None,
        "conversation_id": text(trace_row.get("thread_id")),
        "message_id": text(trace_row.get("message_id")),
        "session_id": _session_id.get(),
    }


def enqueue(
    trace_row: Optional[dict[str, Any]], span_rows: list[dict[str, Any]]
) -> None:
    """Queue one finished run for the platform (never raises, never blocks)."""
    try:
        if not trace_row or not enabled():
            return
        encoded = json.dumps(_report(trace_row, span_rows), default=_json_default)
        if len(encoded) > MAX_REPORT_BYTES:
            logger.warning(
                "[APP_TELEMETRY] run of %d bytes; sending it with short previews",
                len(encoded),
            )
            encoded = json.dumps(
                _report(trace_row, [_relayed_span(span) for span in span_rows]),
                default=_json_default,
            )
        body = json.loads(encoded)
        _ensure_started()
        _queue.put_nowait(body)
    except queue.Full:
        logger.warning("[APP_TELEMETRY] queue full; dropping one run")
    except Exception:
        logger.exception("[APP_TELEMETRY] could not queue a run")


def _ensure_started() -> None:
    global _thread
    with _lock:
        if _thread is None or not _thread.is_alive():
            _thread = threading.Thread(
                target=_run, name="app-telemetry-relay", daemon=True
            )
            _thread.start()


def _send(client: httpx.Client, body: dict[str, Any]) -> None:
    config = _config()
    if config is None:
        return
    url, deployment_id, key = config
    try:
        response = client.post(
            url,
            json=body,
            headers={"X-AOS-Deployment-Id": deployment_id, "X-AOS-Telemetry-Key": key},
        )
    except httpx.HTTPError as exc:
        logger.warning("[APP_TELEMETRY] platform unreachable; run dropped: %s", exc)
        return
    if response.status_code >= 400:
        logger.warning(
            "[APP_TELEMETRY] platform answered %s; run dropped", response.status_code
        )


def _run() -> None:
    with httpx.Client(timeout=_TIMEOUT_SECONDS, verify=_verify_ssl()) as client:
        while True:
            body = _queue.get()
            try:
                _send(client, body)
            except Exception:
                logger.exception("[APP_TELEMETRY] sending a run failed")
            finally:
                _queue.task_done()
