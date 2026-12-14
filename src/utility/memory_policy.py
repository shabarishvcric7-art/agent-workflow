"""Which long-term memory a standalone-app chat turn may read and write.

The app's own copy of the platform's memory modes (memory recall plan, Phase 3);
it imports nothing from the platform.

Modes
-----
  off           thread only; nothing read from or written to long-term stores
  conversation  thread + this conversation's own earlier chat rows that the
                thread no longer holds; no semantic search, no semantic write
                (default)
  on_demand     reads as ``conversation``; the semantic store IS written. The
                app has no recall tool yet, so nothing reads it back here.
  always        the app's behaviour before this change: the last chat rows of
                the conversation and a semantic search, every turn written

Resolution (:func:`resolve_memory_mode`), first match wins:
  1. the chat request said ``memory: "off"`` (only "off" is honoured), or the
     platform's lock is set (env ``MEMORY_ENABLED=false``, forwarded at deploy)
  2. the exported workflow's ``agent_workflow.memory.mode``
  3. env ``MEMORY_DEFAULT_MODE``
  4. ``conversation``

Scope (:func:`memory_scope_key`): the value stored in, and filtered on, the
semantic store's ``template_id`` field. ``APP_MEMORY_SCOPE=app`` (default)
gives the deployed app its own pool, ``app:<template id>:<app slug>``, which
no platform chat or test run writes; ``template`` is the value used before
(the exported workflow's id, shared with the platform).

Retention: ``MEMORY_RETENTION_DAYS`` (default 180; 0 or negative disables) is
the age window of a semantic read.

A missing or invalid value never raises: it logs one warning and falls through.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Any

logger = logging.getLogger(__name__)

OFF = "off"
CONVERSATION = "conversation"
ON_DEMAND = "on_demand"
ALWAYS = "always"
MODES: frozenset[str] = frozenset({OFF, CONVERSATION, ON_DEMAND, ALWAYS})
DEFAULT_MODE = CONVERSATION

DEFAULT_RETENTION_DAYS = 180

SCOPE_APP = "app"
SCOPE_TEMPLATE = "template"
DEFAULT_SCOPE = SCOPE_APP
#: The semantic store's template_id field holds at most 64 characters (Milvus).
SCOPE_KEY_MAX_CHARS = 64

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})

_warned: set[tuple[str, str]] = set()


def _warn_once(name: str, value: Any, fallback: Any) -> None:
    key = (name, str(value))
    if key in _warned:
        return
    _warned.add(key)
    logger.warning("[MEMORY] invalid %s=%r; using %r", name, value, fallback)


def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    _warn_once(name, raw, default)
    return default


def _normalise_mode(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    mode = value.strip().lower().replace("-", "_")
    return mode if mode in MODES else None


def _env_mode() -> str | None:
    raw = os.getenv("MEMORY_DEFAULT_MODE")
    if raw is None or not raw.strip():
        return None
    mode = _normalise_mode(raw)
    if mode is None:
        _warn_once("MEMORY_DEFAULT_MODE", raw, DEFAULT_MODE)
    return mode


def workflow_mode(template_config: Any) -> str | None:
    """``agent_workflow.memory.mode`` of the exported workflow, if valid."""
    if not isinstance(template_config, Mapping):
        return None
    workflow = template_config.get("agent_workflow")
    if isinstance(workflow, str):
        try:
            workflow = json.loads(workflow)
        except ValueError:
            return None
    if not isinstance(workflow, Mapping):
        return None
    memory = workflow.get("memory")
    if not isinstance(memory, Mapping) or memory.get("mode") is None:
        return None
    mode = _normalise_mode(memory.get("mode"))
    if mode is None:
        _warn_once("agent_workflow.memory.mode", memory.get("mode"), "next rule")
    return mode


def resolve_memory_mode(*, request_memory: Any = None, template_config: Any = None) -> str:
    """The memory mode of one chat turn (see the module docstring)."""
    if isinstance(request_memory, str) and request_memory.strip().lower() == OFF:
        return OFF
    if not env_bool("MEMORY_ENABLED", True):
        return OFF
    return workflow_mode(template_config) or _env_mode() or DEFAULT_MODE


def reads_episodic(mode: str) -> bool:
    return mode != OFF


def reads_semantic(mode: str) -> bool:
    return mode == ALWAYS


def writes_semantic(mode: str) -> bool:
    return mode in (ON_DEMAND, ALWAYS)


def skips_thread_turns(mode: str) -> bool:
    """``conversation`` / ``on_demand`` read only the chat rows the thread no
    longer holds; ``always`` reads the latest rows as before."""
    return mode in (CONVERSATION, ON_DEMAND)


def strip_stored_turns_enabled() -> bool:
    """``MEMORY_STRIP_STORED_TURNS`` (default true): the stored user turn keeps
    only the query, not the recalled memory or the agents block."""
    return env_bool("MEMORY_STRIP_STORED_TURNS", True)


def retention_days() -> int:
    """``MEMORY_RETENTION_DAYS`` (default 180); 0 or negative disables."""
    raw = os.getenv("MEMORY_RETENTION_DAYS")
    if raw is None or not raw.strip():
        return DEFAULT_RETENTION_DAYS
    try:
        return int(raw.strip())
    except ValueError:
        _warn_once("MEMORY_RETENTION_DAYS", raw, DEFAULT_RETENTION_DAYS)
        return DEFAULT_RETENTION_DAYS


def retention_cutoff_iso(now: datetime | None = None) -> str | None:
    """Oldest write time a semantic read still returns, in the format the
    store writes ``timestamp`` in (``datetime.now(timezone.utc).isoformat()``),
    so a string compare is exact. None = no limit."""
    days = retention_days()
    if days <= 0:
        return None
    now = now or datetime.now(timezone.utc)
    return (now - timedelta(days=days)).isoformat()


def memory_scope() -> str:
    """``APP_MEMORY_SCOPE``: ``app`` (default) or ``template``."""
    raw = os.getenv("APP_MEMORY_SCOPE")
    if raw is None or not raw.strip():
        return DEFAULT_SCOPE
    value = raw.strip().lower()
    if value in (SCOPE_APP, SCOPE_TEMPLATE):
        return value
    _warn_once("APP_MEMORY_SCOPE", raw, DEFAULT_SCOPE)
    return DEFAULT_SCOPE


def app_slug(app_config: Any) -> str:
    """The app's name as the deploy knew it (``ARTIFACTS_APP_SLUG``, set on
    every deploy), else one derived from the exported workflow's name. Same
    rule as src/services/artifacts_app.app_slug."""
    template = (app_config or {}).get("template") if isinstance(app_config, Mapping) else None
    template = template if isinstance(template, Mapping) else {}
    explicit = (os.environ.get("ARTIFACTS_APP_SLUG") or "").strip().lower()
    raw = explicit or str(template.get("template_name") or "")
    slug = re.sub(r"[^a-z0-9-]+", "-", raw.lower()).strip("-")[:63]
    return slug or f"template-{template.get('id') or 'app'}"


def memory_scope_key(app_config: Any) -> str:
    """The semantic store's ``template_id`` value for this app's reads and
    writes: ``app:<original_template_id>:<app slug>`` (at most 64 characters),
    or under ``APP_MEMORY_SCOPE=template`` the bare original_template_id."""
    metadata = (app_config or {}).get("metadata") if isinstance(app_config, Mapping) else None
    template_id = str((metadata or {}).get("original_template_id") or "")
    if memory_scope() == SCOPE_TEMPLATE:
        return template_id
    return f"app:{template_id}:{app_slug(app_config)}"[:SCOPE_KEY_MAX_CHARS]
