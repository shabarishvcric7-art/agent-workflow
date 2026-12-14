"""Standalone wiring of the HTML artifacts core (plan: AgentOS-Taskboard
plans/HTML-ARTIFACTS-PLAN.md, "Standalone apps").

The core package ``src/artifacts/`` is NOT kept in this template: the export
copies the platform's own ``src/artifacts/`` (minus its platform glue,
``integration.py``) into the app's ``src/`` (``TemplateExportService.
_copy_artifact_core``), so an exported app always runs the core of the
platform that exported it. This module is the app's counterpart of
``integration.py``: the app's database session, its user, its Redis.

Everything here is FAIL-OPEN and imports the core lazily: a template run
without the core (a local ``docker compose`` of the bare template), with
``ARTIFACTS_ENABLED`` off, or with the workflow's ``artifacts_enabled`` off,
simply has no artifacts. Nothing here may stop the app from starting.

Scope: an app's artifacts are named by ``app_slug`` (never agent_id /
template_id), owned by the app's signed-in user (``AppUser.id`` from the
session token), and visible to that user only.
"""

from __future__ import annotations

import hashlib
import hmac
import importlib.util
import json
import logging
import os
import re
from typing import Any, Callable

logger = logging.getLogger("aos.artifacts")

ARTIFACT_CONTEXT_LABEL = "artifact context"
#: Same names as ``src.artifacts.tools`` (kept here so frames can be redacted
#: without importing the core).
WRITE_TOOL_NAMES = ("create_artifact", "update_artifact")
ARTIFACT_TOOL_NAMES = (*WRITE_TOOL_NAMES, "read_artifact", "list_artifacts")

_RENDER_SECRET_CONTEXT = b"aos-artifacts-standalone-render-v1"

_state: dict[str, Any] = {
    "session_factory": None,
    "slug": None,
    "template_enabled": False,
    "store": None,
    "store_built": False,
    "draft_store": None,
}


# ------------------------------------------------------------------ setup
def core_available() -> bool:
    """True when the export copied ``src/artifacts/`` into this app."""
    try:
        return importlib.util.find_spec("src.artifacts.service") is not None
    except (ImportError, ValueError):
        return False


def flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value) if isinstance(value, (int, float)) else False


def app_slug(template_config: dict | None = None) -> str:
    """The app's name as the deploy knew it (``ARTIFACTS_APP_SLUG``), else one
    derived from the template."""
    explicit = (os.environ.get("ARTIFACTS_APP_SLUG") or "").strip().lower()
    template = (template_config or {}).get("template") or {}
    raw = explicit or str(template.get("template_name") or "")
    slug = re.sub(r"[^a-z0-9-]+", "-", raw.lower()).strip("-")[:63]
    if slug:
        return slug
    return f"template-{template.get('id') or 'app'}"


def prepare_environment(slug: str, agent_schema: str | None) -> None:
    """Environment the core reads at import. Call before importing it.

    * the artifact tables live in the app's own builder schema;
    * render tokens are signed with a key derived from ``APP_AUTH_SECRET``
      (one per deploy, shared by every replica), never the secret itself.
    """
    if agent_schema and not os.environ.get("ARTIFACTS_DB_SCHEMA"):
        os.environ["ARTIFACTS_DB_SCHEMA"] = agent_schema
    if not os.environ.get("ARTIFACT_RENDER_SECRET"):
        secret = (os.environ.get("APP_AUTH_SECRET") or "").strip()
        if secret:
            os.environ["ARTIFACT_RENDER_SECRET"] = hmac.new(
                secret.encode("utf-8"), _RENDER_SECRET_CONTEXT, hashlib.sha256
            ).hexdigest()
    if not os.environ.get("ARTIFACTS_ENV_PREFIX"):
        os.environ["ARTIFACTS_ENV_PREFIX"] = f"app-{slug}"


def _adls_libraries_present() -> bool:
    try:
        return (
            importlib.util.find_spec("azure.storage.filedatalake") is not None
            and importlib.util.find_spec("azure.identity") is not None
        )
    except (ImportError, ValueError):
        return False


def init(
    *,
    session_factory: Callable,
    engine: Any,
    template_config: dict | None,
    agent_schema: str | None = None,
) -> bool:
    """Wire the core into this app; True when artifacts are on for it.

    On = the core was copied in, ``ARTIFACTS_ENABLED`` is true AND the
    workflow was exported with ``artifacts_enabled``. The tables are created
    whenever the core is present, so turning the switch on later needs no
    migration. Never raises.
    """
    _state.update(session_factory=session_factory, store=None, store_built=False)
    if not core_available():
        logger.info("[ARTIFACTS] core not bundled in this image; artifacts are off")
        _state["template_enabled"] = False
        return False
    try:
        slug = app_slug(template_config)
        _state["slug"] = slug
        prepare_environment(slug, agent_schema)

        from src.artifacts import settings as settings_mod

        settings_mod.reset()
        current = settings_mod.get_settings()
        template = (template_config or {}).get("template") or {}
        workflow_on = flag(template.get("artifacts_enabled"))
        overrides: dict[str, Any] = {}
        if current.enabled and not workflow_on:
            overrides["enabled"] = False
        # auto: ADLS only when the service principal is set AND this image has
        # the SDK; otherwise the app's own Postgres (artifact_blobs).
        if current.storage == "auto" and not _adls_libraries_present():
            overrides["storage"] = "postgres"
        if overrides:
            current = settings_mod.configure(**overrides)
        _state["template_enabled"] = bool(current.enabled)

        from src.artifacts.models import create_tables

        create_tables(engine)
        logger.info(
            "[ARTIFACTS] app=%s enabled=%s storage=%s prefix=%s",
            slug,
            current.enabled,
            current.storage,
            current.env_prefix,
        )
        return bool(current.enabled)
    except Exception:
        logger.exception("[ARTIFACTS] initialisation failed; artifacts are off")
        _state["template_enabled"] = False
        return False


def enabled() -> bool:
    if not _state.get("template_enabled"):
        return False
    try:
        from src.artifacts.settings import get_settings

        return bool(get_settings().enabled)
    except Exception:
        return False


def get_store():
    """The blob store, built once (``None`` when it cannot be built)."""
    if not _state["store_built"]:
        _state["store_built"] = True
        try:
            from src.artifacts.settings import get_settings
            from src.artifacts.storage import build_store

            _state["store"] = build_store(get_settings(), _state["session_factory"])
        except Exception:
            logger.exception("[ARTIFACTS] storage unavailable")
            _state["store"] = None
    return _state["store"]


def service_for(session):
    from src.artifacts.service import ArtifactService
    from src.artifacts.settings import get_settings

    return ArtifactService(session, get_store(), get_settings())


# ------------------------------------------------------------------ scope
def make_scope(
    *,
    user_id: Any,
    conversation_key: Any,
    node: str | None = None,
    node_label: str | None = None,
) -> dict[str, Any] | None:
    """This app's scope for one turn, or None (feature off / no user)."""
    if not enabled() or user_id is None or not conversation_key:
        return None
    try:
        return {
            "user_id": int(user_id),
            "conversation_key": str(conversation_key),
            "agent_id": None,
            "template_id": None,
            "app_slug": _state["slug"],
            "project_id": None,
            "node": node,
            "node_label": node_label,
        }
    except (TypeError, ValueError):
        return None


def _tool_service_factory():
    session = _state["session_factory"]()

    def _close():
        try:
            if session.in_transaction():
                session.rollback()
        finally:
            session.close()

    return service_for(session), _close


def _draft_redis():
    """This app's Redis for page drafts (the agent-interaction DB)."""
    from src.db.redis_connection import agent_interaction_redis

    return agent_interaction_redis


def draft_store():
    """The store for refused pages (drafts): this app's Redis under this app's
    key prefix (``app_redis_keys``), built once. None when the core copied in
    has no drafts (an export from an older platform)."""
    if _state.get("draft_store") is None:
        try:
            from src.artifacts import drafts
        except ImportError:
            return None
        try:
            from src.utility import app_redis_keys

            prefix = app_redis_keys.key("")
        except Exception:
            logger.warning("[ARTIFACTS] app Redis prefix unavailable; drafts stay in this process")
            _state["draft_store"] = drafts.DraftStore()
        else:
            _state["draft_store"] = drafts.DraftStore(redis_factory=_draft_redis, key_prefix=prefix)
    return _state["draft_store"]


def tools_for_scope(scope: Any) -> list:
    """The four artifact tools, or [] when they cannot be used."""
    try:
        if not enabled() or not scope or get_store() is None:
            return []
        from src.artifacts.tools import build_artifact_tools

        store = draft_store()
        if store is None:
            return build_artifact_tools(scope, _tool_service_factory)
        return build_artifact_tools(scope, _tool_service_factory, store)
    except Exception:
        logger.warning("Artifact tools not attached", exc_info=True)
        return []


def prompt_addon() -> str:
    try:
        from src.artifacts.prompt import ARTIFACTS_PROMPT_ADDON

        return ARTIFACTS_PROMPT_ADDON
    except Exception:
        return ""


# ---------------------------------------------------------------- per turn
class TurnArtifacts:
    """Artifacts created/updated in one turn (latest version each)."""

    def __init__(self):
        self._refs: dict[str, dict[str, Any]] = {}

    def add(self, ref: dict[str, Any]) -> None:
        artifact_id = ref.get("artifact_id")
        if not artifact_id:
            return
        current = self._refs.get(artifact_id)
        if current is None or int(ref.get("version") or 0) >= int(current.get("version") or 0):
            self._refs[artifact_id] = {
                "artifact_id": artifact_id,
                "version": int(ref.get("version") or 0),
                "title": ref.get("title") or "",
                "expires_at": ref.get("expires_at"),
            }

    def response(self) -> list[dict[str, Any]]:
        return list(self._refs.values())

    def attach(self, response_json: Any) -> None:
        """``artifact_response`` on the done envelope; absent when none."""
        refs = self.response()
        if refs and isinstance(response_json, dict):
            response_json["artifact_response"] = refs


def redacted_tool_input(name: Any, tool_input: Any) -> dict[str, Any] | None:
    """``{title, bytes}`` for create/update (the HTML never enters a frame)."""
    if name not in WRITE_TOOL_NAMES:
        return None
    try:
        from src.artifacts.tools import tool_input_summary

        return tool_input_summary(name, tool_input)
    except Exception:
        return {"title": "", "bytes": 0}


def artifact_frame(name: Any, output: Any, message_id: str, fields: dict | None) -> dict | None:
    """The ``artifact`` SSE payload for a successful create/update, else None."""
    if name not in WRITE_TOOL_NAMES:
        return None
    try:
        from src.artifacts.tools import parse_write_output

        ref = parse_write_output(name, output)
    except Exception:
        return None
    if ref is None:
        return None
    payload = {"message_id": message_id, **ref}
    for key in ("node", "node_label"):
        if fields and fields.get(key):
            payload[key] = fields[key]
    return payload


def build_turn_context(
    *,
    user_id: Any,
    conversation_key: Any,
    artifact_ref: Any = None,
    query: str | None = None,
):
    """Record ``artifact_ref`` (kind 'message') and build this turn's context.

    Returns a ``TurnArtifactContext`` (``.text`` may be empty) or None.
    """
    if not enabled() or user_id is None or not conversation_key:
        return None
    session = None
    try:
        from src.artifacts.context import ArtifactContextBuilder
        from src.artifacts.settings import get_settings

        session = _state["session_factory"]()
        service = service_for(session)
        ref = artifact_ref if isinstance(artifact_ref, dict) else None
        if ref is not None:
            try:
                row = service.load_owned(ref.get("artifact_id"), int(user_id))
            except Exception:
                row = None
            if (
                row is None
                or row.conversation_key != str(conversation_key)
                or row.app_slug != _state["slug"]
            ):
                ref = None  # foreign, expired or another conversation's page
            elif service.record_message(ref, int(user_id), text=query) is None:
                ref = None
        return ArtifactContextBuilder(session, get_settings()).for_turn(
            int(user_id), str(conversation_key), artifact_ref=ref, message_text=query
        )
    except Exception:
        logger.warning("Artifact context unavailable for this turn", exc_info=True)
        return None
    finally:
        if session is not None:
            session.close()


def mark_turn_consumed(ctx) -> None:
    """After the turn completed: its events are read, its state consumed."""
    if ctx is None or (not getattr(ctx, "event_ids", None) and not getattr(ctx, "state_keys", None)):
        return
    session = None
    try:
        from src.artifacts.context import ArtifactContextBuilder
        from src.artifacts.settings import get_settings

        session = _state["session_factory"]()
        ArtifactContextBuilder(session, get_settings()).mark_consumed(ctx)
    except Exception:
        logger.warning("Artifact events not marked read", exc_info=True)
    finally:
        if session is not None:
            session.close()


def context_text(ctx) -> str:
    return (getattr(ctx, "text", "") or "") if ctx is not None else ""


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


# ------------------------------------------------------------- REST + jobs
def build_router(*, auth: Any, get_db: Callable, user_gate: Callable[[dict], None] | None = None):
    """The contract §4 routes for this app, or None without the core.

    Owner-only (the service filters on the token's ``user_id``) and gated:
    the artifact must be THIS app's (``app_slug``), and ``user_gate(token)``
    must not raise (the app passes its "account still active / platform has
    not refused this person" check).
    """
    if not core_available():
        return None
    try:
        from fastapi import HTTPException

        from src.artifacts.routes import build_artifact_router

        def _source_gate(_session, token: dict, row: Any) -> None:
            if row.app_slug != _state["slug"] or row.agent_id is not None or row.template_id is not None:
                raise HTTPException(status_code=404, detail="Artifact not found")
            if user_gate is not None:
                user_gate(token or {})

        return build_artifact_router(
            auth=auth,
            get_db=get_db,
            service_factory=service_for,
            source_gate=_source_gate,
        )
    except Exception:
        logger.exception("[ARTIFACTS] routes not mounted")
        return None


def start_sweeper(redis_client: Any):
    """Start the daily retention sweep (app lifespan). Never raises.

    Runs whether or not the feature is on: turning it off must not stop
    expired pages from being deleted. One replica per day (Redis lock).
    """
    if not core_available() or _state["session_factory"] is None:
        return None
    try:
        import asyncio

        from src.artifacts.sweeper import daily_sweep_runner

        return asyncio.create_task(
            daily_sweep_runner(_state["session_factory"], get_store, redis_client),
            name="artifact-retention-sweep",
        )
    except Exception:
        logger.exception("Artifact retention sweep failed to start")
        return None
