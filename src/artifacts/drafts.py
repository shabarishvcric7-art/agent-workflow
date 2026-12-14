"""Page drafts (plan ITMLEDSI-8949, A3): a refused page, kept for correction.

When ``create_artifact`` / ``update_artifact`` refuse a page for the AgentOS
page format, the tool keeps the checked page (normalised and auto-fixed) as a
draft for 30 minutes and answers with every rule to fix and the draft id. The
model then fixes the draft with small ``update_artifact(artifact_id="d_...",
edits=[...])`` calls instead of sending the whole page again; when the draft
passes it becomes the page (version 1 of a new artifact, or the next version
of the artifact whose update was refused).

A draft is not an artifact: no row, no version, nothing the user can open.

Storage: Redis key ``{prefix}artifact_draft:{user_id}:{conversation_key}:{id}``
(one JSON value, TTL 1800 s). The user and the conversation come from the
bound ``ArtifactScope``, never from the model, and an id is checked for its
format before any lookup, so a draft can only be read in the chat that made
it. The Redis client is injected (``DraftStore(redis_factory=...)``): the
platform passes its agent-interaction client (``integration.py``), an exported
app its own client and its per-app key prefix (``artifacts_app.py``). Without a client, or while
Redis fails, drafts live in a bounded in-process store. Nothing here raises
into a tool: a failure means no draft, and the tool answers as before.

No platform imports: this module is copied into exported apps.
"""

import json
import logging
import re
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any, Callable

logger = logging.getLogger("aos.artifacts")

DRAFT_TTL_S = 1800
DRAFT_PREFIX = "d_"
_DRAFT_ID_RE = re.compile(r"^d_[A-Za-z0-9_-]{20}$")
KEY_NAME = "artifact_draft"
#: The in-process store: at most this many drafts and characters.
MEMORY_MAX_DRAFTS = 256
MEMORY_MAX_CHARS = 32 * 1024 * 1024
#: After a Redis error, Redis is not tried again for this many seconds.
REDIS_RETRY_AFTER_S = 30.0


def new_draft_id() -> str:
    """``d_`` + 20 url-safe characters (120 random bits)."""
    return DRAFT_PREFIX + secrets.token_urlsafe(15)


def is_draft_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_DRAFT_ID_RE.match(value))


def looks_like_draft_id(value: Any) -> bool:
    """A value the model meant as a draft id (well formed or not)."""
    return isinstance(value, str) and value.strip().startswith(DRAFT_PREFIX)


@dataclass
class Draft:
    draft_id: str
    html: str
    title: str | None = None
    description: str | None = None
    #: The artifact a refused ``update_artifact`` belongs to; None = a new page.
    target: str | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: Any) -> "Draft | None":
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8", "replace")
        if not isinstance(raw, str):
            return None
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            return None
        if not isinstance(data, dict) or not is_draft_id(data.get("draft_id")):
            return None
        if not isinstance(data.get("html"), str):
            return None
        return cls(
            draft_id=data["draft_id"],
            html=data["html"],
            title=data.get("title") if isinstance(data.get("title"), str) else None,
            description=data.get("description") if isinstance(data.get("description"), str) else None,
            target=data.get("target") if isinstance(data.get("target"), str) else None,
        )


def _owner(scope: Any) -> tuple[str, str] | None:
    """(user id, conversation key) from a bound scope, or None."""
    try:
        user_id = int(getattr(scope, "user_id"))
        conversation = str(getattr(scope, "conversation_key") or "").strip()
    except (AttributeError, TypeError, ValueError):
        return None
    return (str(user_id), conversation) if conversation else None


class DraftStore:
    """Drafts in Redis, with a bounded in-process store as the fallback.

    ``redis_factory`` returns a Redis client (or raises); None keeps drafts in
    this process only. ``key_prefix`` is put before every key (an exported
    app's per-app prefix).
    """

    def __init__(
        self,
        redis_factory: Callable[[], Any] | None = None,
        key_prefix: str = "",
        ttl_s: int = DRAFT_TTL_S,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._redis_factory = redis_factory
        self._redis = None
        self._redis_down_until = 0.0
        self.key_prefix = key_prefix or ""
        self.ttl_s = int(ttl_s)
        self._clock = clock
        self._memory: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._memory_chars = 0
        self._lock = threading.Lock()

    def key(self, scope: Any, draft_id: str) -> str | None:
        owner = _owner(scope)
        if owner is None or not is_draft_id(draft_id):
            return None
        return f"{self.key_prefix}{KEY_NAME}:{owner[0]}:{owner[1]}:{draft_id}"

    # ------------------------------------------------------------ redis
    def _client(self):
        if self._redis_factory is None or self._clock() < self._redis_down_until:
            return None
        if self._redis is None:
            try:
                self._redis = self._redis_factory()
            except Exception as exc:
                self._mark_down(exc)
                return None
        return self._redis

    def _mark_down(self, exc: Exception) -> None:
        logger.warning("artifact drafts: Redis unavailable (%s); using the in-process store", type(exc).__name__)
        self._redis = None
        self._redis_down_until = self._clock() + REDIS_RETRY_AFTER_S

    # ------------------------------------------------------------ memory
    def _memory_put(self, key: str, value: str) -> bool:
        if len(value) > MEMORY_MAX_CHARS:
            return False
        with self._lock:
            self._memory_drop_locked(key)
            self._memory[key] = (self._clock() + self.ttl_s, value)
            self._memory_chars += len(value)
            while (
                len(self._memory) > MEMORY_MAX_DRAFTS or self._memory_chars > MEMORY_MAX_CHARS
            ) and len(self._memory) > 1:
                _, (_, evicted) = self._memory.popitem(last=False)
                self._memory_chars -= len(evicted)
        return True

    def _memory_get(self, key: str) -> str | None:
        with self._lock:
            found = self._memory.get(key)
            if found is None:
                return None
            if found[0] <= self._clock():
                self._memory_drop_locked(key)
                return None
            return found[1]

    def _memory_drop_locked(self, key: str) -> None:
        old = self._memory.pop(key, None)
        if old is not None:
            self._memory_chars -= len(old[1])

    def _memory_drop(self, key: str) -> None:
        with self._lock:
            self._memory_drop_locked(key)

    # ------------------------------------------------------------ public
    def put(self, scope: Any, draft: Draft) -> bool:
        """Keep ``draft`` for ``ttl_s`` seconds; False when it could not be kept."""
        try:
            key = self.key(scope, draft.draft_id)
            if key is None:
                return False
            value = draft.to_json()
            client = self._client()
            if client is not None:
                try:
                    client.set(key, value, ex=self.ttl_s)
                    self._memory_drop(key)  # Redis holds it; no stale copy here
                    return True
                except Exception as exc:
                    self._mark_down(exc)
            return self._memory_put(key, value)
        except Exception:
            logger.warning("artifact draft not kept", exc_info=True)
            return False

    def get(self, scope: Any, draft_id: Any) -> Draft | None:
        """The caller's draft, or None (unknown, expired, another user's or
        another conversation's, or a malformed id)."""
        try:
            key = self.key(scope, draft_id) if is_draft_id(draft_id) else None
            if key is None:
                return None
            client = self._client()
            if client is not None:
                try:
                    raw = client.get(key)
                except Exception as exc:
                    self._mark_down(exc)
                    raw = None
                if raw is not None:
                    found = Draft.from_json(raw)
                    return found if found is not None and found.draft_id == draft_id else None
            found = Draft.from_json(self._memory_get(key))
            return found if found is not None and found.draft_id == draft_id else None
        except Exception:
            logger.warning("artifact draft not read", exc_info=True)
            return None

    def delete(self, scope: Any, draft_id: Any) -> None:
        try:
            key = self.key(scope, draft_id) if is_draft_id(draft_id) else None
            if key is None:
                return
            self._memory_drop(key)
            client = self._client()
            if client is not None:
                try:
                    client.delete(key)
                except Exception as exc:
                    self._mark_down(exc)
        except Exception:
            logger.warning("artifact draft not deleted", exc_info=True)


_shared: DraftStore | None = None
_shared_lock = threading.Lock()


def shared_store() -> DraftStore:
    """An in-process store for tools built without one (tests, scripts)."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = DraftStore()
        return _shared
