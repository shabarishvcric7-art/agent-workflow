"""
src/agent_memory/semantic_store.py

Long-term semantic memory backed by AgentMemoryV2:
Milvus in DEV_MODE, Azure AI Search in production (DEV_MODE=false).

Scoping (standalone app — orchestration only):
  All conversations for the same app share one memory pool per user.
  Scope filter: user_id + template_id. The template_id value is the app's memory
  scope key (memory_policy.memory_scope_key): app:<original_template_id>:<slug>
  by default, the bare original_template_id under APP_MEMORY_SCOPE=template.
  A read leaves out entries older than MEMORY_RETENTION_DAYS (``since``).
  Writes are tagged with session_key (event_id) for tracing.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import threading as _threading
from datetime import datetime, timezone

from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)

logger = logging.getLogger(__name__)

AGENT_MEMORY_V2_COLLECTION = "AgentMemoryV2"


def _is_dev_mode() -> bool:
    """Milvus is DEV_MODE-only; production uses Azure AI Search."""
    return os.environ.get("DEV_MODE", "").strip().lower() in ("true", "1", "yes")


_TOP_K = 10
_MIN_STORE_CHARS: int = 20
_DEDUP_TTL_SECONDS: int = 30 * 24 * 3600

# Rolling cap: keep at most this many entries per user+template scope.
_MAX_ENTRIES_PER_SCOPE: int = 200
_EVICT_BATCH: int = 20

_NOISE_PHRASES: frozenset[str] = frozenset(
    {
        "ok",
        "okay",
        "sure",
        "got it",
        "thanks",
        "thank you",
        "noted",
        "understood",
        "alright",
        "great",
        "perfect",
        "sounds good",
        "yes",
        "no",
        "yep",
        "nope",
    }
)

# Atomic SISMEMBER+SADD via Lua — prevents concurrent workers both passing the
# membership check before either registers the hash.
_DEDUP_LUA = """
local key = KEYS[1]
local member = ARGV[1]
local ttl = tonumber(ARGV[2])
if redis.call('SISMEMBER', key, member) == 1 then
    return 1
end
redis.call('SADD', key, member)
redis.call('EXPIRE', key, ttl)
return 0
"""


def _is_worth_storing(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < _MIN_STORE_CHARS:
        return False
    return stripped.lower().rstrip(".!?,") not in _NOISE_PHRASES


def _content_hash(text: str) -> str:
    normalised = " ".join(text[:500].lower().split())
    return hashlib.sha256(normalised.encode()).hexdigest()[:32]


def _dedup_key(user_id: str, template_id: str) -> str:
    scope = template_id or "global"
    return f"mem:hash:{user_id}:{scope}"


def _scope_filter(user_id: str, template_id: str) -> str:
    parts: list[str] = [f'user_id == "{user_id}"']
    if template_id:
        parts.append(f'template_id == "{template_id}"')
    return " and ".join(parts)


def _evict_oldest(collection, user_id: str, template_id: str) -> None:
    """Delete entries beyond _MAX_ENTRIES_PER_SCOPE for this scope (oldest first)."""
    try:
        expr = _scope_filter(user_id, template_id)
        # The AgentMemoryV2 primary key is "pk" (auto_id INT64).
        candidates = collection.query(
            expr=expr,
            output_fields=["pk", "timestamp"],
            limit=_MAX_ENTRIES_PER_SCOPE + _EVICT_BATCH,
        )
        if len(candidates) <= _MAX_ENTRIES_PER_SCOPE:
            return
        candidates.sort(key=lambda x: x.get("timestamp", ""))
        to_delete = candidates[: len(candidates) - _MAX_ENTRIES_PER_SCOPE]
        ids = [str(r["pk"]) for r in to_delete]
        collection.delete(expr=f"pk in [{', '.join(ids)}]")
        collection.flush()
        logger.info(
            "[SemanticMemoryStore] evicted %d old entries for user=%s template=%s",
            len(ids),
            user_id,
            template_id or "global",
        )
    except Exception as exc:
        logger.exception("[SemanticMemoryStore] evict_oldest failed: %s", exc)


# RLock, not Lock: _ensure_collection holds this while calling _ensure_connected,
# which takes it again on a cold connection. A plain Lock deadlocks there.
_milvus_lock = _threading.RLock()


def _ensure_connected() -> None:
    if connections.has_connection("default"):
        return
    with _milvus_lock:
        if connections.has_connection("default"):
            return
        connections.connect(
            "default",
            host=os.getenv("MILVUS_HOST", "localhost"),
            port=os.getenv("MILVUS_PORT", "19530"),
            user=os.getenv("MILVUS_USER", ""),
            password=os.getenv("MILVUS_PASSWORD", ""),
        )
        logger.info("[SemanticMemoryStore] Milvus connection established.")


# Set once the collection is known to exist and be loaded, to avoid a
# has_collection round-trip on every store/search. Stays False on failure so the
# next call retries.
_collection_ready: bool = False


def _ensure_collection() -> None:
    """Create AgentMemoryV2 if this Milvus has never seen it.

    Only agentbuilder-be's setup_milvus() creates this collection, and that runs
    against the PLATFORM's Milvus. A standalone app deployed elsewhere points at
    a different Milvus that nobody bootstraps, so every store/search raised
    SchemaNotReadyException and memory silently did nothing. Postgres is already
    bootstrapped this way (init_database); this closes the same gap for Milvus.

    The schema is copied verbatim from agentbuilder-be
    src/db/psql/../db/milvus/__init__.py:_setup_agent_memory_v2_collection —
    it must stay identical or cross-environment reads break.
    """
    global _collection_ready
    if _collection_ready:
        return
    with _milvus_lock:
        if _collection_ready:
            return
        _ensure_connected()
        if not utility.has_collection(AGENT_MEMORY_V2_COLLECTION, using="default"):
            logger.info(
                "[SemanticMemoryStore] Collection '%s' not found; creating it.",
                AGENT_MEMORY_V2_COLLECTION,
            )
            fields = [
                FieldSchema(
                    name="pk", dtype=DataType.INT64, is_primary=True, auto_id=True
                ),
                FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
                FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=1536),
                FieldSchema(name="user_id", dtype=DataType.VARCHAR, max_length=64),
                FieldSchema(name="agent_id", dtype=DataType.VARCHAR, max_length=64),
                FieldSchema(name="template_id", dtype=DataType.VARCHAR, max_length=64),
                FieldSchema(name="session_key", dtype=DataType.VARCHAR, max_length=64),
                FieldSchema(name="memory_type", dtype=DataType.VARCHAR, max_length=32),
                FieldSchema(name="timestamp", dtype=DataType.VARCHAR, max_length=50),
            ]
            schema = CollectionSchema(
                fields,
                "Scoped long-term agent memory (V2)",
                enable_dynamic_field=True,
            )
            collection = Collection(
                AGENT_MEMORY_V2_COLLECTION, schema, using="default"
            )
            collection.create_index(
                field_name="vector",
                index_params={
                    "metric_type": "IP",
                    "index_type": "HNSW",
                    "params": {"M": 16, "efConstruction": 200},
                },
            )
            logger.info(
                "[SemanticMemoryStore] Created '%s' (HNSW/IP).",
                AGENT_MEMORY_V2_COLLECTION,
            )
        else:
            collection = Collection(AGENT_MEMORY_V2_COLLECTION, using="default")
        collection.load()
        _collection_ready = True


_embedding_lock = _threading.Lock()
_embedding_singleton = None


def _get_embedding():
    global _embedding_singleton
    if _embedding_singleton is not None:
        return _embedding_singleton
    with _embedding_lock:
        if _embedding_singleton is None:
            from src.llm_models.openai import ModelUtils

            _embedding_singleton = ModelUtils().embedding
        return _embedding_singleton


def _is_duplicate(user_id: str, template_id: str, text: str) -> bool:
    from src.db.redis_connection import agent_interaction_redis

    d_key = _dedup_key(user_id, template_id)
    return bool(
        agent_interaction_redis.eval(
            _DEDUP_LUA, 1, d_key, _content_hash(text), _DEDUP_TTL_SECONDS
        )
    )


def _insert_memory_azure(
    user_id: str,
    template_id: str,
    session_key: str,
    memory_type: str,
    text: str,
    vector: list,
    links: dict[str, str | None] | None = None,
) -> bool:
    from src.agent_memory import azure_search_store

    return azure_search_store.insert_memory(
        user_id=str(user_id),
        template_id=str(template_id) if template_id else "",
        session_key=str(session_key) if session_key else "",
        memory_type=memory_type,
        text=text,
        vector=vector,
        timestamp=datetime.now(timezone.utc).isoformat(),
        **(links or {}),
    )


def _insert_memory_milvus(
    user_id: str,
    template_id: str,
    session_key: str,
    memory_type: str,
    text: str,
    vector: list,
    links: dict[str, str | None] | None = None,
) -> bool:
    # DEV_MODE (laptop) only: the collection has no link fields; ``links`` is
    # accepted so both inserts take the same call and is not stored.
    _ensure_collection()
    collection = Collection(AGENT_MEMORY_V2_COLLECTION, using="default")
    collection.insert(
        [
            {
                "text": text[:65000],
                "vector": vector,
                "user_id": str(user_id),
                "agent_id": "",
                "template_id": str(template_id) if template_id else "",
                "session_key": str(session_key) if session_key else "",
                "memory_type": memory_type,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        ]
    )
    collection.flush()
    _evict_oldest(collection, user_id, template_id)
    return True


class SemanticMemoryStore:
    """Async semantic memory store for use in standalone app SSE handler."""

    def __init__(self) -> None:
        self._embedding = _get_embedding()

    async def store_memory(
        self,
        user_id: str,
        template_id: str,
        session_key: str,
        text: str,
        memory_type: str = "episodic",
        conversation_id: str | None = None,
        chat_id: str | None = None,
        source: str | None = None,
    ) -> bool:
        """``conversation_id`` / ``chat_id`` / ``source`` link the entry to the
        turn it came from (the event, the saved chat row, where it ran)."""
        if not text or not text.strip():
            return False
        if not _is_worth_storing(text):
            return False
        links = {
            "conversation_id": conversation_id,
            "chat_id": chat_id,
            "source": source,
        }

        def _write() -> bool:
            try:
                if _is_duplicate(user_id, template_id, text):
                    return False
                vectors = self._embedding.embed_documents([text])
                if not vectors:
                    return False
                insert = (
                    _insert_memory_milvus if _is_dev_mode() else _insert_memory_azure
                )
                return insert(
                    user_id,
                    template_id,
                    session_key,
                    memory_type,
                    text,
                    vectors[0],
                    links,
                )
            except Exception as exc:
                logger.exception("SemanticMemoryStore.store_memory failed: %s", exc)
                return False

        return await asyncio.to_thread(_write)

    async def store_note(
        self,
        user_id: str,
        template_id: str,
        session_key: str,
        text: str,
        conversation_id: str | None = None,
        source: str | None = None,
    ) -> str:
        """One deliberate note (the ``remember`` tool): ``memory_type="note"``.

        ``store_memory``'s dedup hash and per-scope cap apply, its minimum
        length does not. Returns ``saved``, ``duplicate`` or ``failed`` (never
        raises); a failed write releases the hash so a retry is not refused
        as a duplicate.
        """
        if not text or not text.strip():
            return "failed"

        def _write() -> str:
            try:
                if _is_duplicate(user_id, template_id, text):
                    return "duplicate"
            except Exception as exc:
                logger.exception("SemanticMemoryStore.store_note dedup failed: %s", exc)
                return "failed"
            try:
                vectors = self._embedding.embed_documents([text])
                insert = (
                    _insert_memory_milvus if _is_dev_mode() else _insert_memory_azure
                )
                ok = bool(vectors) and insert(
                    user_id,
                    template_id,
                    session_key,
                    "note",
                    text,
                    vectors[0],
                    {"conversation_id": conversation_id, "source": source},
                )
            except Exception as exc:
                logger.exception("SemanticMemoryStore.store_note failed: %s", exc)
                ok = False
            if ok:
                return "saved"
            try:
                from src.db.redis_connection import agent_interaction_redis

                agent_interaction_redis.srem(
                    _dedup_key(user_id, template_id), _content_hash(text)
                )
            except Exception:
                logger.warning("SemanticMemoryStore.store_note hash release failed", exc_info=True)
            return "failed"

        return await asyncio.to_thread(_write)

    async def search_memory(
        self,
        user_id: str,
        template_id: str,
        query: str,
        k: int = _TOP_K,
        since: str | None = None,
    ) -> list[str]:
        """``since``: ISO-8601 UTC cutoff (memory_policy.retention_cutoff_iso);
        an entry written before it is left out. None = no age limit."""
        if not query or not query.strip():
            return []

        def _search() -> list[str]:
            try:
                vectors = self._embedding.embed_documents([query])
                if not vectors:
                    return []

                if not _is_dev_mode():
                    from src.agent_memory import azure_search_store

                    return azure_search_store.search_memory(
                        user_id=str(user_id),
                        template_id=str(template_id) if template_id else "",
                        vector=vectors[0],
                        k=k,
                        since=since,
                    )

                _ensure_collection()
                collection = Collection(AGENT_MEMORY_V2_COLLECTION, using="default")
                expr = _scope_filter(user_id, template_id)
                results = collection.search(
                    data=[vectors[0]],
                    anns_field="vector",
                    param={"metric_type": "IP", "params": {"ef": 64}},
                    limit=k,
                    expr=expr,
                    output_fields=["text", "timestamp"],
                )
                return [
                    hit.entity.get("text", "")
                    for hits in results
                    for hit in hits
                    if hit.distance >= 0.60
                    and hit.entity.get("text", "")
                    and not (since and str(hit.entity.get("timestamp") or "") < since)
                ]
            except Exception as exc:
                logger.exception("SemanticMemoryStore.search_memory failed: %s", exc)
                return []

        return await asyncio.to_thread(_search)

    async def recall_memories(
        self,
        user_id: str,
        template_id: str,
        query: str,
        k: int,
        *,
        exclude_session_key: str | None = None,
        min_similarity: float = 0.70,
        since: str | None = None,
    ) -> list[dict]:
        """Hits for the recall_memory tool, ``{id, text, timestamp, score}``,
        without the current conversation (``exclude_session_key``). Raises
        when the store fails: the tool answers "unavailable"."""
        if not query or not query.strip():
            return []

        def _recall() -> list[dict]:
            vectors = self._embedding.embed_documents([query])
            if not vectors:
                return []
            if not _is_dev_mode():
                from src.agent_memory import azure_search_store

                return azure_search_store.recall_memory(
                    user_id=str(user_id),
                    template_id=str(template_id) if template_id else "",
                    vector=vectors[0],
                    k=k,
                    min_similarity=min_similarity,
                    since=since,
                    exclude_session_key=exclude_session_key,
                )
            _ensure_collection()
            collection = Collection(AGENT_MEMORY_V2_COLLECTION, using="default")
            expr = _scope_filter(user_id, template_id)
            if exclude_session_key:
                expr += f' and session_key != "{exclude_session_key}"'
            results = collection.search(
                data=[vectors[0]],
                anns_field="vector",
                param={"metric_type": "IP", "params": {"ef": 64}},
                limit=k,
                expr=expr,
                output_fields=["pk", "text", "timestamp"],
            )
            return [
                {
                    "id": hit.entity.get("pk"),
                    "text": hit.entity.get("text", ""),
                    "timestamp": hit.entity.get("timestamp"),
                    "score": float(hit.distance),
                }
                for hits in results
                for hit in hits
                if hit.distance >= min_similarity
                and hit.entity.get("text", "")
                and not (since and str(hit.entity.get("timestamp") or "") < since)
            ]

        return await asyncio.to_thread(_recall)
