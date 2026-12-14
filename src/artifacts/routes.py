"""REST routes for artifacts (contract §4), built for a host app by a factory.

The host supplies its authentication dependency, its DB-session dependency, a
service factory and the gates:

* SOURCE GATE - the creator may still use the agent or workflow the artifact
  came from. Revoking someone's access to an agent also takes away its
  artifacts.
* VIEW GATE (optional) - someone else may see a SHARED workflow page
  (``visibility='workflow'``): the platform checks the workflow's reach and the
  department the page was made in. Without it only creators see pages.
* MANAGE GATE (optional) - someone else may delete a shared page (the
  workflow's editors). Without it only creators delete.

Every denial is the same 404 "Artifact not found", so ids never leak. The
render route is authorized by its token alone; tokens are minted only after the
gates above passed.

No ``from __future__ import annotations`` here: FastAPI must see the real
``Annotated[..., Depends(auth)]`` objects to resolve class-based dependencies.
"""

import logging
from types import SimpleNamespace
from typing import Annotated, Any, Callable

from fastapi import APIRouter, Body, Depends, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from src.artifacts import product_events as events
from src.artifacts.errors import ArtifactError, ArtifactExpired, ArtifactsDisabled
from src.artifacts.render import (
    FORMAT_AOS1,
    RENDER_HEADERS,
    RenderTokenError,
    download_filename,
    inject,
    render_url,
    sign_render_token,
    verify_render_token,
    wrap_shell,
)
from src.artifacts.service import VISIBILITIES, ArtifactService, aware, iso
from src.artifacts.settings import get_settings

logger = logging.getLogger("aos.artifacts")

_NOT_FOUND = "Artifact not found"


class RenderTokenRequest(BaseModel):
    version: int | None = None


class StateRequest(BaseModel):
    data: dict[str, Any]


class InteractionEvent(BaseModel):
    kind: str = "action"
    name: str
    data: Any = None


class InteractionsRequest(BaseModel):
    version: int | None = None
    events: list[InteractionEvent] = Field(default_factory=list)


class VisibilityRequest(BaseModel):
    visibility: str


def _http(exc: ArtifactError) -> HTTPException:
    return HTTPException(status_code=exc.status_code, detail=exc.detail)


def page_meta(row, version, extra: dict | None = None) -> dict:
    """What the AgentOS page header and footer show for one version."""
    meta = {
        "title": row.title,
        "version": int(version.n),
        "updated_at": iso(version.created_at),
        "expires_at": iso(version.expires_at),
    }
    for key in ("source", "created_by", "logo_path"):
        if extra and extra.get(key):
            meta[key] = extra[key]
    return meta


_EVENT_ROW_FIELDS = (
    "id", "title", "project_id", "template_id", "agent_id", "owner_user_id", "visibility", "current_version",
)


def _row_facts(row) -> SimpleNamespace:
    """What an event needs from a page row, read now: a delete or a later commit cannot change it."""
    return SimpleNamespace(**{name: getattr(row, name, None) for name in _EVENT_ROW_FIELDS})


class _Tracked:
    """The event of one request, for ``with`` around the route's work.

    The route says what it learned (``see(row, ...)``, ``details``); leaving the
    block sends the event: a success event when the block returned, an error
    event when it raised. It never swallows the route's exception and never
    raises itself. Without a hook (the standalone apps) it does nothing.
    """

    def __init__(self, hook: Callable[..., None] | None, operation: str, token: dict | None):
        self._hook = hook
        self._operation = operation
        self._token = token
        self.row = None
        self.details: dict[str, Any] = {}

    def see(self, row, **details) -> None:
        self.row = _row_facts(row)
        self.details.update(details)

    def __enter__(self) -> "_Tracked":
        return self

    def __exit__(self, exc_type, exc, _traceback) -> bool:
        if self._hook is not None and (exc is None or isinstance(exc, Exception)):
            try:
                self._hook(self._operation, token=self._token, row=self.row, details=self.details, exc=exc)
            except Exception:  # noqa: BLE001 - telemetry must not break a request
                logger.debug("Artifact event %s failed", self._operation, exc_info=True)
        return False


def build_artifact_router(
    *,
    auth: Any,
    get_db: Callable,
    service_factory: Callable[[Any], ArtifactService],
    source_gate: Callable[[Any, dict, Any], None],
    prefix: str = "/artifacts",
    tags: list[str] | None = None,
    describe: Callable[[Any, Any], dict] | None = None,
    view_gate: Callable[[Any, dict, Any], None] | None = None,
    manage_gate: Callable[[Any, dict, Any], None] | None = None,
    on_event: Callable[..., None] | None = None,
) -> APIRouter:
    """Every gate is ``gate(session, token, artifact_row)`` and raises (any
    exception) to deny.

    ``describe(session, artifact_row)`` returns names for the page header and
    the list (``source``: the agent / workflow / app name, ``created_by``: the
    person); optional, and a failure only leaves them out.

    ``on_event(operation, *, token, row, details, exc)`` (optional) is told how
    five routes ended (render token, download, delete, interactions,
    visibility): ``exc`` is None on success. It must never raise; a host that
    sends no usage events leaves it out.
    """
    router = APIRouter(prefix=prefix, tags=tags or ["Artifacts"])

    def _tracked(operation: str, token: dict | None) -> _Tracked:
        return _Tracked(on_event, operation, token)

    def _user_id(token: dict | None) -> int:
        user_id = (token or {}).get("user_id")
        if user_id is None:
            raise HTTPException(status_code=401, detail="Authenticated user is required")
        try:
            return int(user_id)
        except (TypeError, ValueError):
            raise HTTPException(status_code=401, detail="Authenticated user is required") from None

    def _require_enabled() -> None:
        if not get_settings().enabled:
            raise _http(ArtifactsDisabled())

    def _passes(gate, session, token, row, cache: dict | None, key) -> bool:
        if gate is None:
            return False
        if cache is not None and key in cache:
            return cache[key]
        try:
            gate(session, token, row)
            allowed = True
        except Exception:
            allowed = False
        if cache is not None:
            cache[key] = allowed
        return allowed

    def _gate_ok(session, token, row, cache: dict | None = None) -> bool:
        key = ("source", row.agent_id, row.template_id, row.app_slug)
        return _passes(source_gate, session, token, row, cache, key)

    def _view_ok(session, token, row, cache: dict | None = None) -> bool:
        if not ArtifactService.is_shared(row):
            return False
        key = ("view", row.template_id, row.project_id)
        return _passes(view_gate, session, token, row, cache, key)

    def _manage_ok(session, token, row, cache: dict | None = None) -> bool:
        key = ("manage", row.template_id)
        return _passes(manage_gate, session, token, row, cache, key)

    def _describe(session, row, cache: dict | None = None) -> dict:
        if describe is None:
            return {}
        key = ("names", row.owner_user_id, row.agent_id, row.template_id, row.app_slug)
        if cache is not None and key in cache:
            return cache[key]
        try:
            names = describe(session, row) or {}
        except Exception:
            logger.warning("Artifact names unavailable", exc_info=True)
            names = {}
        if cache is not None:
            cache[key] = names
        return names

    def _readable(session, token: dict, row, cache: dict | None = None) -> bool | None:
        """True = the caller made it (and may still use its source); False = a
        shared page the caller may view; None = no access."""
        if int(row.owner_user_id) == _user_id(token):
            return True if _gate_ok(session, token, row, cache) else None
        return False if _view_ok(session, token, row, cache) else None

    def _access(session, token: dict, artifact_id: str):
        """(service, row, mine). 404 not found / no access, 410 expired - in
        that order, so an expired page is only reported to someone who may see it."""
        service = service_factory(session)
        try:
            row = service._load(artifact_id, None)
        except ArtifactError as exc:
            raise _http(exc) from None
        mine = _readable(session, token, row)
        if mine is None:
            raise HTTPException(status_code=404, detail=_NOT_FOUND)
        if aware(row.expires_at) <= service.now():
            raise _http(ArtifactExpired())
        return service, row, mine

    def _decorate(session, token, row, item: dict, mine: bool, cache: dict | None = None) -> dict:
        names = _describe(session, row, cache)
        item["is_mine"] = mine
        item["created_by"] = {"user_id": int(row.owner_user_id), "name": names.get("created_by")}
        item["can_delete"] = mine or _manage_ok(session, token, row, cache)
        return item

    def _served(session, row, version, data: bytes, *, bridge: bool) -> str:
        """The page as served: the AgentOS shell around aos1 content, else as stored."""
        text = data.decode("utf-8", errors="replace")
        if (getattr(version, "format", None) or "") == FORMAT_AOS1:
            return wrap_shell(text, page_meta(row, version, _describe(session, row)), bridge=bridge)
        return inject(text) if bridge else text

    @router.get("/config")
    def artifacts_config(token: Annotated[dict, Depends(auth)] = None):
        settings = get_settings()
        return {
            "enabled": bool(settings.enabled),
            "retention_days": int(settings.retention_days),
            "max_bytes": int(settings.max_bytes),
        }

    @router.get("")
    def list_artifacts(
        session: Annotated[Any, Depends(get_db)],
        token: Annotated[dict, Depends(auth)] = None,
        agent_id: int | None = None,
        template_id: int | None = None,
        conversation_key: str | None = None,
        shared: bool = False,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ):
        """The caller's own pages; with ``template_id`` + ``shared=true`` also the
        pages others shared in that workflow which the caller may see."""
        if not get_settings().enabled:
            return {"items": []}
        user_id = _user_id(token)
        service = service_factory(session)
        if shared and template_id is not None:
            rows = service.list_workflow(template_id, user_id, limit=limit)
        else:
            rows = service.list_owned(
                user_id,
                agent_id=agent_id,
                template_id=template_id,
                conversation_key=conversation_key,
                limit=limit,
            )
        cache: dict = {}
        items = []
        for row in rows:
            mine = _readable(session, token, row, cache)
            if mine is None:
                continue
            items.append(_decorate(session, token, row, service.summary(row), mine, cache))
        return {"items": items}

    # Literal paths before /{artifact_id}.
    @router.get("/render")
    def render_artifact(session: Annotated[Any, Depends(get_db)], t: str | None = None):
        """The page itself. Token-authorized only; no cookie is read. Tokens are
        minted only after the caller passed the gates, for one version."""

        def _error(status: int, message: str) -> Response:
            headers = dict(RENDER_HEADERS)
            headers["Content-Type"] = "text/plain; charset=utf-8"
            headers["Cache-Control"] = "no-store"
            return Response(content=message, status_code=status, headers=headers)

        if not get_settings().enabled:
            return _error(404, "Artifacts are not enabled")
        try:
            claims = verify_render_token(t)
        except RenderTokenError as exc:
            return _error(401, str(exc))
        service = service_factory(session)
        try:
            row, version, data = service.page_for(claims["artifact_id"], None, claims["version"])
        except ArtifactError as exc:
            return _error(exc.status_code, exc.detail)
        # Defence in depth: a private page opens only for its creator's token,
        # whoever minted it; a shared page for any token the gates let through.
        if int(row.owner_user_id) != int(claims["user_id"]) and not ArtifactService.is_shared(row):
            return _error(404, _NOT_FOUND)
        body = _served(session, row, version, data, bridge=True).encode("utf-8")
        return Response(content=body, status_code=200, headers=dict(RENDER_HEADERS))

    @router.get("/{artifact_id}")
    def get_artifact(
        artifact_id: str,
        session: Annotated[Any, Depends(get_db)],
        token: Annotated[dict, Depends(auth)] = None,
    ):
        _require_enabled()
        service, row, mine = _access(session, token, artifact_id)
        try:
            detail = service.detail(row.id, None)
        except ArtifactError as exc:
            raise _http(exc) from None
        return _decorate(session, token, row, detail, mine)

    @router.patch("/{artifact_id}")
    def set_visibility(
        artifact_id: str,
        request: VisibilityRequest,
        session: Annotated[Any, Depends(get_db)],
        token: Annotated[dict, Depends(auth)] = None,
    ):
        """The creator shares a workflow page with the workflow's users, or makes it private."""
        _require_enabled()
        with _tracked(events.VISIBILITY, token) as event:
            if request.visibility not in VISIBILITIES:
                try:  # for the event only: name the page when the caller may see it
                    event.see(_access(session, token, artifact_id)[1])
                except Exception:  # noqa: BLE001 - the answer below is the same either way
                    pass
                raise HTTPException(status_code=422, detail=f"visibility must be one of {', '.join(VISIBILITIES)}")
            service, row, mine = _access(session, token, artifact_id)
            event.see(row, visibility_before=row.visibility or "private")
            if not mine:
                raise HTTPException(status_code=403, detail="Only the person who made this page can change who sees it")
            try:
                row = service.set_visibility(row.id, _user_id(token), request.visibility)
            except ArtifactError as exc:
                raise _http(exc) from None
            event.details["visibility_after"] = request.visibility
            return _decorate(session, token, row, service.summary(row), True)

    @router.post("/{artifact_id}/render-token")
    def mint_render_token(
        artifact_id: str,
        session: Annotated[Any, Depends(get_db)],
        token: Annotated[dict, Depends(auth)] = None,
        request: Annotated[RenderTokenRequest | None, Body()] = None,
    ):
        _require_enabled()
        with _tracked(events.VIEW, token) as event:
            service, row, _mine = _access(session, token, artifact_id)
            version = (request.version if request else None) or int(row.current_version)
            try:
                service._version(row, version)  # 404 unknown / 410 expired version
            except ArtifactError as exc:
                raise _http(exc) from None
            ttl = int(get_settings().render_token_ttl_s)
            signed = sign_render_token(_user_id(token), row.id, int(version), ttl)
            event.see(row, version=int(version))
            return {"url": render_url(signed), "expires_in": ttl, "version": int(version)}

    @router.get("/{artifact_id}/state")
    def get_state(
        artifact_id: str,
        session: Annotated[Any, Depends(get_db)],
        token: Annotated[dict, Depends(auth)] = None,
    ):
        """The caller's OWN saved page state (each viewer has their own)."""
        _require_enabled()
        service, row, _mine = _access(session, token, artifact_id)
        return service.get_state(row.id, _user_id(token))

    @router.put("/{artifact_id}/state")
    def put_state(
        artifact_id: str,
        request: StateRequest,
        session: Annotated[Any, Depends(get_db)],
        token: Annotated[dict, Depends(auth)] = None,
    ):
        _require_enabled()
        service, row, _mine = _access(session, token, artifact_id)
        try:
            service.put_state(row.id, _user_id(token), request.data, authorized=True)
        except ArtifactError as exc:
            raise _http(exc) from None
        return {"ok": True}

    @router.post("/{artifact_id}/interactions")
    def post_interactions(
        artifact_id: str,
        request: InteractionsRequest,
        session: Annotated[Any, Depends(get_db)],
        token: Annotated[dict, Depends(auth)] = None,
    ):
        """Recorded under the CALLER: a viewer's clicks only ever reach their own chats."""
        _require_enabled()
        with _tracked(events.INTERACTIONS, token) as event:
            service, row, _mine = _access(session, token, artifact_id)
            event.see(row, version=request.version if request.version else int(row.current_version))
            batch = [e.model_dump() for e in request.events]
            try:
                accepted = service.add_interactions(
                    row.id, _user_id(token), request.version, batch, authorized=True
                )
            except ArtifactError as exc:
                raise _http(exc) from None
            event.details["action_count"] = int(accepted)
            return {"accepted": accepted}

    @router.get("/{artifact_id}/download")
    def download_artifact(
        artifact_id: str,
        session: Annotated[Any, Depends(get_db)],
        token: Annotated[dict, Depends(auth)] = None,
        version: int | None = None,
    ):
        _require_enabled()
        with _tracked(events.DOWNLOAD, token) as event:
            service, row, _mine = _access(session, token, artifact_id)
            try:
                _row, found, data = service.page_for(row.id, None, version)
            except ArtifactError as exc:
                raise _http(exc) from None
            html = _served(session, row, found, data, bridge=False).encode("utf-8")
            event.see(row, version=int(found.n))
            return Response(
                content=html,
                media_type="application/octet-stream",
                headers={
                    "Content-Disposition": f'attachment; filename="{download_filename(row.title)}"',
                    "X-Content-Type-Options": "nosniff",
                    "Cache-Control": "private, no-store",
                },
            )

    @router.delete("/{artifact_id}")
    def delete_artifact(
        artifact_id: str,
        session: Annotated[Any, Depends(get_db)],
        token: Annotated[dict, Depends(auth)] = None,
    ):
        """The creator, or (for a shared page) someone the manage gate allows.
        Works on an expired page too, so it can be cleaned up."""
        _require_enabled()
        with _tracked(events.DELETE, token) as event:
            service = service_factory(session)
            try:
                row = service._load(artifact_id, None)
            except ArtifactError as exc:
                raise _http(exc) from None
            mine = _readable(session, token, row)
            if mine is None:
                raise HTTPException(status_code=404, detail=_NOT_FOUND)
            event.see(row)  # read now: the delete removes the page's data
            if not mine and not _manage_ok(session, token, row):
                raise HTTPException(status_code=403, detail="Only the person who made this page or the workflow's editors can delete it")
            service.delete(row.id, None)
            return {"ok": True}

    return router
