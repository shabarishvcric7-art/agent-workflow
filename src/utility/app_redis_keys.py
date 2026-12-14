"""The names of everything this app keeps in Redis, under one per-app prefix.

A deployed app shares its Redis host with the platform (the deploy copies the
platform's REDIS_HOST) and with every other app deployed there, and each app
numbers its conversations from 1. Without a prefix, app A's conversation 7
and app B's conversation 7 (and the platform's event 7) published on the same
``agent:7`` channel, buffered into the same ``agent:7:events`` list and cached
their chat pages under the same ``event:chats:7:*`` keys.

The prefix is ``aosapp:<template id>:<app slug>:``: the template the app was
exported from and the name it was deployed as (``ARTIFACTS_APP_SLUG``, set by
the deploy; else derived from the template name). Both survive a redeploy, so
a conversation's checkpoint outlives the pod. ``APP_REDIS_KEY_PREFIX``
replaces it outright.

Under the prefix: the stream channel and its replay buffer, the checkpointer's
keys and thread ids, the chat-page cache, the artifact sweep's daily lock and
the artifact page drafts (``artifact_draft:*``, src/artifacts/drafts.py).
Not under it, on purpose: names another service reads (the MCP session the
platform's servers verify, the run credential the engines read, the
workflow-run records, already ``workflow:app:<id>:``) and the semantic
memory dedup keys (already scoped by the app's memory key).
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_prefix: str | None = None


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9-]+", "-", str(text or "").lower()).strip("-")[:63]


def build_prefix(template_id: Any, slug: str) -> str:
    explicit = (os.getenv("APP_REDIS_KEY_PREFIX") or "").strip()
    if explicit:
        return explicit if explicit.endswith(":") else f"{explicit}:"
    return f"aosapp:{template_id or 'app'}:{_slug(slug) or 'app'}:"


def configure(template_id: Any, slug: str) -> str:
    """Set the prefix once at startup (app.py); returns it."""
    global _prefix
    _prefix = build_prefix(template_id, slug)
    return _prefix


def _from_export() -> str:
    """The prefix when configure() was not called (a module used on its
    own): read from the exported template_config.json, as app.py does."""
    template: dict = {}
    metadata: dict = {}
    try:
        path = Path(__file__).resolve().parents[2] / "data" / "template_config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        template = config.get("template") or {}
        metadata = config.get("metadata") or {}
    except Exception:
        logger.warning("template_config.json unreadable; Redis prefix uses defaults")
    slug = (os.getenv("ARTIFACTS_APP_SLUG") or "").strip() or str(
        template.get("template_name") or ""
    )
    return build_prefix(metadata.get("original_template_id") or template.get("id"), slug)


def prefix() -> str:
    global _prefix
    if _prefix is None:
        _prefix = _from_export()
    return _prefix


def key(name: str) -> str:
    return f"{prefix()}{name}"


def agent_channel(event_id: Any) -> str:
    """Pub/sub channel of one conversation's stream; its replay buffer is
    ``<channel>:events``."""
    return key(f"agent:{event_id}")


def events_buffer(event_id: Any) -> str:
    return f"{agent_channel(event_id)}:events"


def thread_id(event_id: Any) -> str:
    """The checkpointer thread of one conversation."""
    return key(f"thread:{event_id}")


class PrefixedLockClient:
    """A Redis client whose ``set`` writes under the prefix: hands the
    artifact sweeper (a platform module, keys fixed) a per-app daily lock."""

    def __init__(self, client: Any) -> None:
        self._client = client

    def set(self, name: str, *args: Any, **kwargs: Any) -> Any:
        return self._client.set(key(name), *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)
