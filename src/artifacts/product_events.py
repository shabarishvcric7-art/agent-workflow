"""Product-usage events of HTML artifacts (the "Artifacts" sheet of the Event Instrumentation contract, v1).

Five server rows, each an ``action_completed`` event with ``product_area:
"artifacts"`` and an ``artifact`` entity (``artifacts.id``, ``artifacts.title``)
whose ``identifiers`` name the workflow or the agent the page belongs to:

* ``view_artifact``                 - a render token was minted for a version
* ``download_artifact``             - the page was downloaded as an HTML file
* ``delete_artifact``               - the page was deleted
* ``record_artifact_interactions``  - one batch of page actions was recorded
* ``set_artifact_visibility``       - the creator shared a workflow page or made it private

The routes (``src/artifacts/routes.py``) call ``emit_artifact_event`` through the
``on_event`` hook the platform passes to ``build_artifact_router``; the
standalone apps pass none, so they send nothing. One request is one event.

What is never sent: the render token or URL, the file name, the page HTML, the
names or data of the page's actions, and exception text (an error carries a
fixed message per code). On an error the entity is left out, so an event never
confirms that an artifact the caller may not see exists; for the two routes
that take a batch or a value (interactions, visibility) it is only left out on
NOT_FOUND, as the contract says.

Telemetry is fail-open: ``emit_artifact_event`` never raises and never changes
what the route returns.
"""

import logging
from typing import Any, Optional

from src.artifacts.errors import (
    ArtifactError,
    ArtifactExpired,
    ArtifactInvalid,
    ArtifactNotFound,
    ArtifactsDisabled,
    ArtifactStorageUnavailable,
    ArtifactTooLarge,
)

logger = logging.getLogger("aos.artifacts")

PRODUCT_AREA = "artifacts"
ENTITY_TYPE = "artifact"

VIEW = "view_artifact"
DOWNLOAD = "download_artifact"
DELETE = "delete_artifact"
INTERACTIONS = "record_artifact_interactions"
VISIBILITY = "set_artifact_visibility"

NOT_FOUND = "NOT_FOUND"
EXPIRED = "EXPIRED"
VALIDATION_FAILED = "VALIDATION_FAILED"
TOO_LARGE = "TOO_LARGE"
STORAGE_UNAVAILABLE = "STORAGE_UNAVAILABLE"

# Fixed text per code: never the exception's own text.
ERROR_MESSAGES = {
    NOT_FOUND: "Artifact not found",
    EXPIRED: "This artifact expired",
    VALIDATION_FAILED: "The request was not valid",
    TOO_LARGE: "The request was too large",
    STORAGE_UNAVAILABLE: "Artifact storage is unavailable",
}

# A refused request is answered like a missing one, so ids never leak (routes.py);
# the contract names that code NOT_FOUND.
_STATUS_CODES = {
    400: VALIDATION_FAILED,
    401: NOT_FOUND,
    403: NOT_FOUND,
    404: NOT_FOUND,
    410: EXPIRED,
    413: TOO_LARGE,
    422: VALIDATION_FAILED,
    503: STORAGE_UNAVAILABLE,
}

# Operations whose error event keeps the entity unless the artifact was not found.
_KEEP_ENTITY_UNLESS_NOT_FOUND = {INTERACTIONS, VISIBILITY}


def error_code_for(exc: BaseException) -> Optional[str]:
    """The contract's ``state.code`` for a refused request; None when the contract has no code for it."""
    if isinstance(exc, (ArtifactNotFound, ArtifactsDisabled)):
        return NOT_FOUND
    if isinstance(exc, ArtifactExpired):
        return EXPIRED
    if isinstance(exc, ArtifactTooLarge):
        return TOO_LARGE
    if isinstance(exc, ArtifactInvalid):
        return VALIDATION_FAILED
    if isinstance(exc, ArtifactStorageUnavailable):
        return STORAGE_UNAVAILABLE
    status = getattr(exc, "status_code", None)
    if isinstance(exc, ArtifactError) or status is not None:
        return _STATUS_CODES.get(status)
    return None


def _user_id(token: Optional[dict]) -> Optional[int]:
    try:
        return int((token or {}).get("user_id"))
    except (TypeError, ValueError):
        return None


def _is_owner(row: Any, token: Optional[dict]) -> Optional[bool]:
    user_id = _user_id(token)
    owner_id = getattr(row, "owner_user_id", None)
    if user_id is None or owner_id is None:
        return None
    return int(owner_id) == user_id


def _visibility(row: Any) -> str:
    return getattr(row, "visibility", None) or "private"


def _identifiers(row: Any) -> Optional[list[dict]]:
    if getattr(row, "template_id", None) is not None:
        return [{"type": "workflow", "id": str(row.template_id)}]
    if getattr(row, "agent_id", None) is not None:
        return [{"type": "agent", "id": str(row.agent_id)}]
    return None


def _custom(operation: str, row: Any, token: Optional[dict], details: dict) -> dict:
    """The ``custom`` block of a success event, as the sheet lists it for each operation."""
    version = details.get("version")
    if version is None:
        version = getattr(row, "current_version", None)
    custom: dict[str, Any] = {"artifact_version_number": int(version) if version is not None else None}
    if operation in (VIEW, DOWNLOAD):
        custom["visibility"] = _visibility(row)
        custom["is_owner"] = _is_owner(row, token)
    elif operation == DELETE:
        custom["is_owner"] = _is_owner(row, token)
    elif operation == INTERACTIONS:
        custom["action_count"] = details.get("action_count")
    elif operation == VISIBILITY:
        custom["visibility_before"] = details.get("visibility_before")
        custom["visibility_after"] = details.get("visibility_after")
    return {key: value for key, value in custom.items() if value is not None}


def emit_artifact_event(
    operation: str,
    *,
    token: Optional[dict],
    row: Any = None,
    details: Optional[dict] = None,
    exc: Optional[BaseException] = None,
) -> None:
    """One artifact event. Never raises.

    ``row`` is what the route knew about the page when it finished (id, title,
    project, workflow or agent, creator, visibility, current version);
    ``details`` the values only the route has (``version``, ``action_count``,
    ``visibility_before``, ``visibility_after``). ``exc`` makes it the error event.
    """
    try:
        from src.observability.product_events_writer import emit_product_event

        details = details or {}
        failed = exc is not None
        if not failed and operation == INTERACTIONS and not details.get("action_count"):
            return  # an empty batch recorded nothing; the contract's action_count is 1 to 50
        code = None
        if failed:
            code = error_code_for(exc)
            if code is None:
                return  # a failure the contract has no code for sends nothing
        with_entity = row is not None
        if failed and with_entity:
            if operation in _KEEP_ENTITY_UNLESS_NOT_FOUND:
                with_entity = code != NOT_FOUND
            else:
                with_entity = False

        emit_product_event(
            operation=operation,
            product_area=PRODUCT_AREA,
            auth_data=token,
            project_id=getattr(row, "project_id", None) if with_entity else None,
            entity_type=ENTITY_TYPE if with_entity else None,
            entity_id=str(row.id) if with_entity else None,
            entity_name=getattr(row, "title", None) if with_entity else None,
            identifiers=_identifiers(row) if with_entity else None,
            status="error" if failed else "success",
            error_code=code,
            error_message=ERROR_MESSAGES.get(code) if failed else None,
            custom=None if failed else (_custom(operation, row, token, details) if row is not None else None),
        )
    except Exception:  # noqa: BLE001 - telemetry is fail-open
        logger.debug("%s event failed", operation, exc_info=True)
