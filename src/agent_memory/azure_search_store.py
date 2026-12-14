"""Azure AI Search backend for standalone-app semantic memory (DEV_MODE=false).

Self-contained, env-driven mirror of the platform's ``src/db/azure_search``
AgentMemoryV2 operations. The deploy service injects the env vars
(``AI_SEARCH_ENDPOINT``, ``AI_SEARCH_API_KEY``, optional
``AI_SEARCH_API_VERSION`` / ``AI_SEARCH_INDEX_PREFIX``) alongside
``DEV_MODE``; both backends share the index, so memories written by the
platform and by deployed apps stay in one place.

Scores: Azure returns ``1 / (1 + (1 - cosine))`` for cosine vector queries;
``_cosine_from_score`` converts back so the 0.60 similarity cutoff matches
the Milvus IP threshold.
"""

from __future__ import annotations

import logging
import os
import re
import time
import uuid

import httpx

logger = logging.getLogger(__name__)

_TIMEOUT_SECONDS = 30
_MAX_ATTEMPTS = 3
_MAX_ENTRIES_PER_SCOPE = 200
_EVICT_BATCH = 20
_VECTOR_ALGO = "aos-hnsw"
_VECTOR_PROFILE = "aos-vec-profile"

_ensured = False

# The turn a memory came from (platform AgentMemoryV2 carries the same three).
# Added to a live index that lacks them; written only when the index has them.
_LINK_FIELDS = ("conversation_id", "chat_id", "source")
# Index name -> (the link fields it is known to have, when to check again);
# absent = not checked yet.
_link_fields_known: dict[str, tuple[frozenset[str], float]] = {}
# A failed check is tried again after this long (platform: _ensure_memory_fields).
_LINK_FIELDS_RETRY_SECONDS = 60.0


def _endpoint() -> str:
    return (os.getenv("AI_SEARCH_ENDPOINT") or "").rstrip("/")


def _api_version() -> str:
    return os.getenv("AI_SEARCH_API_VERSION") or "2024-07-01"


def index_name() -> str:
    raw = f"{os.getenv('AI_SEARCH_INDEX_PREFIX') or ''}AgentMemoryV2".lower()
    return re.sub(r"[^a-z0-9-]+", "-", raw).strip("-")


_msal_app = None


def _bearer_token() -> str:
    global _msal_app
    import msal

    if _msal_app is None:
        _msal_app = msal.ConfidentialClientApplication(
            os.getenv("AI_SEARCH_CLIENT_ID") or "",
            authority=(
                "https://login.microsoftonline.com/"
                + (os.getenv("AI_SEARCH_TENANT_ID") or "")
            ),
            client_credential=os.getenv("AI_SEARCH_CLIENT_SECRET") or "",
        )
    result = _msal_app.acquire_token_for_client(
        scopes=["https://search.azure.com/.default"]
    )
    token = result.get("access_token")
    if not token:
        raise RuntimeError(
            "AAD token for Azure AI Search failed: "
            f"{result.get('error_description') or result.get('error')}"
        )
    return token


def _headers() -> dict[str, str]:
    api_key = os.getenv("AI_SEARCH_API_KEY") or ""
    if api_key:
        return {"api-key": api_key, "Content-Type": "application/json"}
    return {
        "Authorization": f"Bearer {_bearer_token()}",
        "Content-Type": "application/json",
    }


def _send(method: str, path: str, json_body: dict | None = None) -> httpx.Response:
    endpoint = _endpoint()
    if not endpoint:
        raise RuntimeError("AI_SEARCH_ENDPOINT is not configured")
    url = f"{endpoint}{path}"
    params = {"api-version": _api_version()}
    last_error: Exception | None = None
    for attempt in range(_MAX_ATTEMPTS):
        try:
            with httpx.Client(timeout=_TIMEOUT_SECONDS) as client:
                response = client.request(
                    method, url, headers=_headers(), params=params, json=json_body
                )
            if response.status_code >= 500:
                last_error = RuntimeError(
                    f"Azure AI Search {method} {path} -> {response.status_code}"
                )
            else:
                return response
        except httpx.HTTPError as exc:
            last_error = exc
        if attempt < _MAX_ATTEMPTS - 1:
            time.sleep(0.5 * (2**attempt))
    raise RuntimeError(
        f"Azure AI Search request failed after {_MAX_ATTEMPTS} attempts: {last_error}"
    ) from last_error


def _index_definition() -> dict:
    def field(name: str, **flags) -> dict:
        return {"name": name, "type": "Edm.String", **flags}

    return {
        "name": index_name(),
        "fields": [
            field("id", key=True, filterable=True),
            field("text", searchable=True),
            field("user_id", filterable=True),
            field("agent_id", filterable=True),
            field("template_id", filterable=True),
            field("session_key", filterable=True),
            field("memory_type", filterable=True),
            field("timestamp", filterable=True, sortable=True),
            *(field(name, filterable=True) for name in _LINK_FIELDS),
            {
                "name": "vector",
                "type": "Collection(Edm.Single)",
                "searchable": True,
                "retrievable": False,
                "dimensions": 1536,
                "vectorSearchProfile": _VECTOR_PROFILE,
            },
        ],
        "vectorSearch": {
            "algorithms": [
                {
                    "name": _VECTOR_ALGO,
                    "kind": "hnsw",
                    "hnswParameters": {
                        "m": 16,
                        "efConstruction": 200,
                        "efSearch": 200,
                        "metric": "cosine",
                    },
                }
            ],
            "profiles": [{"name": _VECTOR_PROFILE, "algorithm": _VECTOR_ALGO}],
        },
    }


def _ensure_index() -> None:
    global _ensured
    if _ensured:
        return
    name = index_name()
    response = _send("GET", f"/indexes/{name}")
    if response.status_code == 404:
        create = _send("PUT", f"/indexes/{name}", _index_definition())
        if create.is_error:
            raise RuntimeError(
                f"Failed to create index '{name}': {create.status_code} "
                f"{create.text[:300]}"
            )
        logger.info("Created Azure AI Search index '%s'", name)
    elif response.is_error:
        raise RuntimeError(
            f"Failed to inspect index '{name}': {response.status_code}"
        )
    _ensured = True


def _ensure_link_fields() -> frozenset[str]:
    """The link fields the live index has, adding missing ones.

    Any failure logs an error and returns what the index is known to have, so
    writes go on without the link fields instead of being rejected for unknown
    ones. Checked once per process; a failed check is tried again after
    ``_LINK_FIELDS_RETRY_SECONDS``.
    """
    name = index_name()
    cached = _link_fields_known.get(name)
    if cached is not None and time.monotonic() < cached[1]:
        return cached[0]
    recheck_at = float("inf")
    try:
        response = _send("GET", f"/indexes/{name}")
        if response.status_code != 200:
            raise RuntimeError(f"GET index -> {response.status_code}")
        live = response.json()
        fields = live.get("fields") or []
        have = {f.get("name") for f in fields if isinstance(f, dict)}
        missing = [n for n in _LINK_FIELDS if n not in have]
        if missing:
            body = {k: v for k, v in live.items() if not k.startswith("@odata")}
            body["fields"] = [
                *fields,
                *({"name": n, "type": "Edm.String", "filterable": True} for n in missing),
            ]
            put = _send("PUT", f"/indexes/{name}", body)
            if put.is_error:
                raise RuntimeError(f"index update -> {put.status_code} {put.text[:300]}")
            logger.info("Added fields %s to Azure AI Search index '%s'", missing, name)
        known = frozenset(_LINK_FIELDS)
    except Exception as exc:
        logger.error(
            "[MEMORY] could not add link fields to index '%s'; memory is stored "
            "without conversation_id/chat_id/source: %s",
            name,
            exc,
        )
        known = frozenset()
        recheck_at = time.monotonic() + _LINK_FIELDS_RETRY_SECONDS
    _link_fields_known[name] = (known, recheck_at)
    return known


def _search(body: dict) -> dict:
    response = _send("POST", f"/indexes/{index_name()}/docs/search", body)
    if response.is_error:
        raise RuntimeError(
            f"Azure AI Search query failed: {response.status_code} "
            f"{response.text[:300]}"
        )
    return response.json()


def _upload(documents: list[dict]) -> None:
    response = _send(
        "POST", f"/indexes/{index_name()}/docs/index", {"value": documents}
    )
    if response.is_error:
        raise RuntimeError(
            f"Azure AI Search upload failed: {response.status_code} "
            f"{response.text[:300]}"
        )


def _odata_str(value: str) -> str:
    return str(value).replace("'", "''")


def _cosine_from_score(score: float) -> float:
    if not score:
        return -1.0
    return 2.0 - 1.0 / float(score)


def _scope_filter(user_id: str, template_id: str) -> str:
    flt = f"user_id eq '{_odata_str(user_id)}'"
    if template_id:
        flt += f" and template_id eq '{_odata_str(template_id)}'"
    return flt


def _evict_oldest(user_id: str, template_id: str) -> None:
    """Delete entries beyond the per-scope cap (oldest first). Best-effort."""
    try:
        result = _search(
            {
                "search": "*",
                "filter": _scope_filter(user_id, template_id),
                "select": "id,timestamp",
                "orderby": "timestamp asc",
                "top": _MAX_ENTRIES_PER_SCOPE + _EVICT_BATCH,
                "count": True,
            }
        )
        total = int(result.get("@odata.count") or 0)
        if total <= _MAX_ENTRIES_PER_SCOPE:
            return
        rows = result.get("value", [])[: max(0, total - _MAX_ENTRIES_PER_SCOPE)]
        if rows:
            _upload(
                [{"@search.action": "delete", "id": row["id"]} for row in rows]
            )
            logger.info(
                "[SemanticMemoryStore] evicted %d old entries (azure) for user=%s",
                len(rows),
                user_id,
            )
    except Exception as exc:
        logger.exception("[SemanticMemoryStore] azure evict failed: %s", exc)


def insert_memory(
    user_id: str,
    template_id: str,
    session_key: str,
    memory_type: str,
    text: str,
    vector: list[float],
    timestamp: str,
    conversation_id: str | None = None,
    chat_id: str | None = None,
    source: str | None = None,
) -> bool:
    """``conversation_id`` (the event), ``chat_id`` (the saved turn) and
    ``source`` link the entry to its turn; each is written only when given and
    when the index has the field."""
    _ensure_index()
    document = {
        "@search.action": "upload",
        "id": uuid.uuid4().hex,
        "text": text[:65000],
        "vector": vector,
        "user_id": str(user_id),
        "agent_id": "",
        "template_id": str(template_id) if template_id else "",
        "session_key": str(session_key) if session_key else "",
        "memory_type": memory_type,
        "timestamp": timestamp,
    }
    links = {
        "conversation_id": conversation_id,
        "chat_id": chat_id,
        "source": source,
    }
    if any(links.values()):
        have = _ensure_link_fields()
        document.update({k: str(v) for k, v in links.items() if v and k in have})
    _upload([document])
    _evict_oldest(user_id, template_id)
    return True


def search_memory(
    user_id: str,
    template_id: str,
    vector: list[float],
    k: int,
    min_similarity: float = 0.60,
    since: str | None = None,
) -> list[str]:
    """``since``: ISO-8601 UTC cutoff; documents written before it are left
    out (``timestamp`` is written in the same format, so the compare is exact)."""
    _ensure_index()
    flt = _scope_filter(user_id, template_id)
    if since:
        flt += f" and timestamp ge '{_odata_str(since)}'"
    # No "search" text alongside vectorQueries — that would make this a
    # hybrid query scored with RRF and break the cosine threshold below.
    result = _search(
        {
            "filter": flt,
            "select": "text,timestamp",
            "top": k,
            "vectorQueries": [
                {"kind": "vector", "vector": vector, "fields": "vector", "k": k}
            ],
        }
    )
    return [
        row.get("text", "")
        for row in result.get("value", [])
        if _cosine_from_score(row.get("@search.score") or 0.0) >= min_similarity
        and row.get("text", "")
    ]


def recall_memory(
    user_id: str,
    template_id: str,
    vector: list[float],
    k: int,
    min_similarity: float,
    since: str | None = None,
    exclude_session_key: str | None = None,
) -> list[dict]:
    """``search_memory`` for the recall_memory tool: hits as
    ``{id, text, timestamp, score}``, leaving out ``exclude_session_key``
    (the current conversation)."""
    _ensure_index()
    flt = _scope_filter(user_id, template_id)
    if since:
        flt += f" and timestamp ge '{_odata_str(since)}'"
    if exclude_session_key:
        flt += f" and session_key ne '{_odata_str(exclude_session_key)}'"
    result = _search(
        {
            "filter": flt,
            "select": "id,text,timestamp",
            "top": k,
            "vectorQueries": [
                {"kind": "vector", "vector": vector, "fields": "vector", "k": k}
            ],
        }
    )
    hits = []
    for row in result.get("value", []):
        score = _cosine_from_score(row.get("@search.score") or 0.0)
        if score >= min_similarity and row.get("text"):
            hits.append(
                {
                    "id": row.get("id"),
                    "text": row["text"],
                    "timestamp": row.get("timestamp"),
                    "score": score,
                }
            )
    return hits
