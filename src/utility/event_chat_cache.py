"""Redis read-through cache for event chat listings (standalone mirror).

Chat history is read on every timeline poll but only changes when a turn
finishes. Cache the per-event chat list in Redis and invalidate on writes.

All operations are fail-open: a Redis outage degrades to plain DB reads.
Keys sit under the app's Redis prefix (src/utility/app_redis_keys): the
platform and other apps cache their own ``event:chats:<id>`` pages on the
same Redis, with the same small event ids.
"""

import json
import logging
from typing import Any

from src.db.redis_connection import login_db
from src.utility import app_redis_keys

logger = logging.getLogger(__name__)

CHAT_CACHE_PREFIX = "event:chats:"
CHAT_CACHE_TTL = 60 * 30  # session-length; refreshed on every cache fill


def _key(event_id: int, user_id: int | None, limit: int, offset: int) -> str:
    user = user_id if user_id is not None else "all"
    return app_redis_keys.key(f"{CHAT_CACHE_PREFIX}{event_id}:{user}:{limit}:{offset}")


def get_cached_chats(
    event_id: int, user_id: int | None, limit: int, offset: int
) -> tuple[list[dict[str, Any]], int] | None:
    """Return cached (chats, total_count) for an event page, or None."""
    try:
        raw = login_db.get(_key(event_id, user_id, limit, offset))
        if not raw:
            return None
        payload = json.loads(raw)
        return payload["chats"], payload["total"]
    except Exception:
        logger.exception("Chat cache read failed event_id=%s", event_id)
        return None


def set_cached_chats(
    event_id: int,
    user_id: int | None,
    limit: int,
    offset: int,
    chats: list[dict[str, Any]],
    total: int,
) -> None:
    """Cache one page of chats (datetimes stored as ISO strings)."""
    try:
        login_db.set(
            _key(event_id, user_id, limit, offset),
            json.dumps({"chats": chats, "total": total}, default=str),
            ex=CHAT_CACHE_TTL,
        )
    except Exception:
        logger.exception("Chat cache write failed event_id=%s", event_id)


def invalidate_event_chats(event_id: int) -> None:
    """Drop every cached chat page for an event."""
    try:
        pattern = app_redis_keys.key(f"{CHAT_CACHE_PREFIX}{event_id}:*")
        for key in login_db.scan_iter(pattern):
            login_db.delete(key)
    except Exception:
        logger.exception("Chat cache invalidation failed event_id=%s", event_id)
