"""The four artifact tools an agent (or a workflow supervisor) is given.

Every tool is bound to one :class:`ArtifactScope` when it is built -- the
user, the conversation and the agent / workflow come from the authenticated
turn, never from the model -- so an agent can only ever see and change the
caller's own artifacts of that agent or workflow.

``create_artifact`` / ``update_artifact`` return a small JSON object; the chat
handler reads it on ``tool_end`` to publish the ``artifact`` SSE frame.

A page refused for the AgentOS page format is kept as a draft (``drafts.py``,
``ARTIFACTS_FORMAT_DRAFTS``): the reply lists every rule with the exact text
to change and the draft id, and ``update_artifact`` / ``read_artifact`` accept
that id. An off-format page is never stored unless
``ARTIFACTS_FORMAT_STORE_AFTER_REFUSALS`` asks for the old fallback; after
``ARTIFACTS_FORMAT_MAX_CORRECTIONS`` failed corrections in a turn the model is
told to stop and tell the user.
"""

import asyncio
import json
import logging
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from src.artifacts import drafts as drafts_mod
from src.artifacts.drafts import Draft, DraftStore, is_draft_id, looks_like_draft_id, new_draft_id
from src.artifacts.errors import ArtifactError, ArtifactFormatInvalid
from src.artifacts.format import describe_refusal
from src.artifacts.service import ArtifactScope, ArtifactService, apply_edits, html_page

logger = logging.getLogger("aos.artifacts")

CREATE_TOOL = "create_artifact"
UPDATE_TOOL = "update_artifact"
READ_TOOL = "read_artifact"
LIST_TOOL = "list_artifacts"
ARTIFACT_TOOL_NAMES = (CREATE_TOOL, UPDATE_TOOL, READ_TOOL, LIST_TOOL)
WRITE_TOOL_NAMES = (CREATE_TOOL, UPDATE_TOOL)


class CreateArtifactArgs(BaseModel):
    title: str = Field(description="Short title; shown in the page header next to the AgentOS logo")
    html: str = Field(
        description=(
            "BODY CONTENT only, in the AgentOS page format: aos-* components, "
            "var(--aos-*) tokens, no <html>/<head>/<body>, no colours or fonts, no "
            "external URLs. The header, logo, theme and footer are added for you. "
            "Keep it under 40 KB."
        )
    )
    description: str | None = Field(default=None, description="Optional one-line summary")


class ArtifactEdit(BaseModel):
    old: str = Field(description="Exact text in the current version; must match exactly once (unless all=true)")
    new: str = Field(description="Replacement text")
    all: bool = Field(
        default=False,
        description="true = replace every occurrence of `old` (e.g. one colour used many times)",
    )


class UpdateArtifactArgs(BaseModel):
    artifact_id: str = Field(
        description="The artifact_id returned by create_artifact, or the draft id (d_...) of a refused page"
    )
    edits: list[ArtifactEdit] | None = Field(
        default=None,
        description="Preferred: exact find-and-replace edits, applied in order",
    )
    html: str | None = Field(
        default=None,
        description="Full replacement body content (only for big rewrites), same format as create_artifact",
    )
    title: str | None = Field(default=None, description="New title")


class ReadArtifactArgs(BaseModel):
    artifact_id: str = Field(description="An artifact_id, or a draft id (d_...; part=html only)")
    part: Literal["summary", "html", "state", "events"] = Field(
        default="summary",
        description="summary | html (paged, 20000 chars) | state (what the page saved) | events",
    )
    offset: int = Field(default=0, ge=0, description="html: character offset; events: skip")
    limit: int | None = Field(default=None, ge=1, description="html: chars (≤ 20000); events: count")


class ListArtifactsArgs(BaseModel):
    scope: Literal["conversation", "agent", "workflow"] = Field(
        default="conversation",
        description=(
            "conversation = this chat; agent = this user's artifacts with this agent/workflow; "
            "workflow = also pages other users shared in this workflow (mine=false: read only)"
        ),
    )


def tool_input_summary(tool_name: str, tool_input: Any) -> dict[str, Any] | None:
    """What a ``tool_start`` frame shows for a write tool: ``{title, bytes}``
    (plus ``draft: true`` for the correction of a draft), never the HTML."""
    if tool_name not in WRITE_TOOL_NAMES:
        return None
    args = tool_input
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (TypeError, ValueError):
            args = {}
    if not isinstance(args, dict):
        args = {}
    size = 0
    html = args.get("html")
    if isinstance(html, str):
        size = len(html.encode("utf-8"))
    for edit in args.get("edits") or []:
        if isinstance(edit, dict):
            size += len(str(edit.get("new") or "").encode("utf-8"))
        elif hasattr(edit, "new"):
            size += len(str(getattr(edit, "new", "") or "").encode("utf-8"))
    title = args.get("title")
    if not title and args.get("artifact_id"):
        title = str(args.get("artifact_id"))
    summary = {"title": str(title or "")[:200], "bytes": size}
    if is_draft_id(args.get("artifact_id")):
        summary["draft"] = True
    return summary


def parse_write_output(tool_name: str | None, output: Any) -> dict[str, Any] | None:
    """The artifact ref a successful create/update returned, else None.

    ``op`` is the result's own when it carries one (a draft that became a new
    page is a create although ``update_artifact`` saved it), else the tool's.
    """
    if tool_name not in WRITE_TOOL_NAMES:
        return None
    text = output
    if hasattr(text, "content"):
        text = text.content
    if isinstance(text, list):
        text = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in text)
    if isinstance(text, dict):
        data = text
    else:
        try:
            data = json.loads(str(text or ""))
        except (TypeError, ValueError):
            return None
    if not isinstance(data, dict) or not data.get("artifact_id") or not data.get("version"):
        return None
    try:
        version = int(data["version"])
    except (TypeError, ValueError):
        return None
    op = data.get("op")
    if op not in ("create", "update"):
        op = "create" if tool_name == CREATE_TOOL else "update"
    return {
        "artifact_id": str(data["artifact_id"]),
        "version": version,
        "title": str(data.get("title") or ""),
        "expires_at": data.get("expires_at"),
        "op": op,
    }


def _draft_missing(draft_id: Any) -> str:
    return (
        f"Error: there is no draft {str(draft_id)[:40]} in this chat (drafts are kept for 30 minutes, "
        "only in the chat that made them). Call create_artifact again with the whole page."
    )


def build_artifact_tools(
    scope: ArtifactScope | dict,
    service_factory: Callable[[], tuple[ArtifactService, Callable[[], None]]],
    draft_store: DraftStore | None = None,
) -> list:
    """The four tools for ``scope``.

    ``service_factory()`` returns ``(service, close)`` -- a service on a fresh
    DB session and the function that closes it; each tool call gets its own,
    run in a worker thread so the event loop never blocks on the database.
    ``draft_store`` keeps refused pages (default: the process's store).
    """
    from langchain_core.tools import StructuredTool

    bound = ArtifactScope.from_value(scope)
    if bound is None:
        return []
    store = draft_store or drafts_mod.shared_store()

    # Pages refused for the page format in this turn (the tools are built per turn).
    format_refusals = {"n": 0}

    def _lenient(service: ArtifactService) -> bool:
        after = int(service.settings.format_store_after_refusals or 0)
        return after > 0 and format_refusals["n"] >= after

    def _refused(service: ArtifactService, exc: ArtifactFormatInvalid, tool: str, ctx: dict) -> str:
        """The reply for a refused page; keeps it as a draft when drafts are on."""
        settings = service.settings
        format_refusals["n"] += 1
        draft_id = None
        if settings.format_drafts and exc.content is not None and exc.report is not None:
            if len(exc.content.encode("utf-8")) <= int(settings.max_bytes):
                candidate = ctx.get("draft_id") or new_draft_id()
                kept = store.put(
                    bound,
                    Draft(
                        draft_id=candidate,
                        html=exc.content,
                        title=ctx.get("title"),
                        description=ctx.get("description"),
                        target=ctx.get("target"),
                    ),
                )
                draft_id = candidate if kept else None
        give_up = format_refusals["n"] > int(settings.format_max_corrections)
        logger.info(
            "artifact.refused op=%s refusals=%d draft=%s give_up=%s",
            tool,
            format_refusals["n"],
            "yes" if draft_id else "no",
            give_up,
        )
        if give_up:
            kept_note = (
                f" The page is kept as draft {draft_id} for 30 minutes, so it can be fixed in the next turn."
                if draft_id
                else ""
            )
            return (
                f"Error: the page could not be saved in the AgentOS page format after "
                f"{format_refusals['n']} attempts in this turn, so it was NOT saved.{kept_note} "
                "Stop calling create_artifact and update_artifact now: tell the user the page could "
                "not be saved in the AgentOS format and give the answer in the chat instead."
            )
        if draft_id is None:
            return f"Error: {exc.detail}"
        listing, _points = describe_refusal(exc.content, exc.report, exc.fixed)
        return (
            f"Error: {listing}\n"
            f"The page is kept as draft {draft_id} (30 minutes). Fix it with "
            f'update_artifact(artifact_id="{draft_id}", edits=[{{"old": "...", "new": "...", "all": true}}, ...]): '
            "copy each `old` from the quotes above; "
            f'read_artifact(artifact_id="{draft_id}", part="html") shows the draft. '
            "Do not send the page again."
        )

    def _write(
        fn: Callable[[ArtifactService], dict[str, Any]],
        tool: str,
        ctx: dict,
        promote: str | None = None,
    ) -> str:
        service, close = service_factory()
        try:
            result = _strip(fn(service))
            if ctx.get("draft_id"):
                store.delete(bound, ctx["draft_id"])
                result["op"] = promote or result.get("op") or "update"
                result["from_draft"] = ctx["draft_id"]
            return json.dumps(result, ensure_ascii=False, default=str)
        except ArtifactFormatInvalid as exc:
            return _refused(service, exc, tool, ctx)
        except ArtifactError as exc:
            return f"Error: {exc.detail}"
        except Exception:
            logger.exception("Artifact tool failed")
            return "Error: the artifact could not be saved or read; try again later"
        finally:
            close()

    def _call(fn: Callable[[ArtifactService], Any]) -> str:
        service, close = service_factory()
        try:
            result = fn(service)
            return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
        except ArtifactError as exc:
            return f"Error: {exc.detail}"
        except Exception:
            logger.exception("Artifact tool failed")
            return "Error: the artifact could not be saved or read; try again later"
        finally:
            close()

    def _fix_draft(draft_id: str, edits: list, html: str | None, title: str | None) -> str:
        draft = store.get(bound, draft_id) if is_draft_id(draft_id) else None
        if draft is None:
            return _draft_missing(draft_id)
        if html is not None and edits:
            return "Error: give either html or edits, not both"
        if html is None and not edits:
            return f"Error: give edits (or html) that fix draft {draft_id}"
        try:
            page = apply_edits(draft.html, edits) if edits else html
        except ArtifactError as exc:
            return (
                f"Error: {exc.detail} (in draft {draft_id}; nothing was changed. "
                f'read_artifact(artifact_id="{draft_id}", part="html") shows its text)'
            )
        new_title = title if title is not None else draft.title
        ctx = {
            "draft_id": draft_id,
            "title": new_title,
            "description": draft.description,
            "target": draft.target,
        }
        if draft.target:
            return _write(
                lambda s: s.update(bound, draft.target, html=page, title=new_title, lenient=_lenient(s)),
                UPDATE_TOOL,
                ctx,
                promote="update",
            )
        return _write(
            lambda s: s.create(bound, new_title or "", page, draft.description, lenient=_lenient(s)),
            UPDATE_TOOL,
            ctx,
            promote="create",
        )

    def _read_draft(draft_id: str, part: str, offset: int, limit: int | None) -> str:
        draft = store.get(bound, draft_id) if is_draft_id(draft_id) else None
        if draft is None:
            return _draft_missing(draft_id)
        part = (part or "summary").lower()
        if part == "html":
            return html_page(f"{draft_id} draft", draft.html, offset, limit)
        if part == "summary":
            return json.dumps(
                {
                    "draft_id": draft_id,
                    "title": draft.title,
                    "for_artifact": draft.target,
                    "bytes": len(draft.html.encode("utf-8")),
                    "hint": "a refused page: read part=html, fix it with update_artifact edits",
                },
                ensure_ascii=False,
            )
        return "Error: a draft has only html; read it with part=html"

    async def _create(title: str, html: str, description: str | None = None) -> str:
        ctx = {"title": title, "description": description}
        return await asyncio.to_thread(
            _write,
            lambda s: s.create(bound, title, html, description, lenient=_lenient(s)),
            CREATE_TOOL,
            ctx,
        )

    async def _update(
        artifact_id: str,
        edits: list | None = None,
        html: str | None = None,
        title: str | None = None,
    ) -> str:
        plain = [e.model_dump() if hasattr(e, "model_dump") else e for e in (edits or [])]
        if looks_like_draft_id(artifact_id):
            return await asyncio.to_thread(_fix_draft, str(artifact_id).strip(), plain, html, title)
        ctx = {"title": title, "target": artifact_id}
        return await asyncio.to_thread(
            _write,
            lambda s: s.update(
                bound, artifact_id, html=html, edits=plain or None, title=title, lenient=_lenient(s)
            ),
            UPDATE_TOOL,
            ctx,
        )

    async def _read(artifact_id: str, part: str = "summary", offset: int = 0, limit: int | None = None) -> str:
        if looks_like_draft_id(artifact_id):
            return await asyncio.to_thread(_read_draft, str(artifact_id).strip(), part, offset, limit)
        return await asyncio.to_thread(
            _call, lambda s: s.read_for_scope(bound, artifact_id, part, offset, limit)
        )

    async def _list(scope: str = "conversation") -> str:
        return await asyncio.to_thread(_call, lambda s: s.list_for_scope(bound, scope))

    return [
        StructuredTool.from_function(
            coroutine=_create,
            name=CREATE_TOOL,
            description=(
                "Create an interactive page (an artifact) shown beside the chat, in the "
                "AgentOS page format. Use for visual or interactive output the user will "
                "work with: dashboards, charts, tables to pick from, forms, checklists. "
                "Returns artifact_id. A page that breaks the format is refused and kept as a "
                "draft (d_...): fix the draft with update_artifact edits, never by sending it again."
            ),
            args_schema=CreateArtifactArgs,
        ),
        StructuredTool.from_function(
            coroutine=_update,
            name=UPDATE_TOOL,
            description=(
                "Change an existing artifact, or fix a refused draft (artifact_id d_...). Prefer "
                "`edits` (exact find-and-replace; each `old` must match once, or set all=true to "
                "replace every occurrence) over sending the whole page again."
            ),
            args_schema=UpdateArtifactArgs,
        ),
        StructuredTool.from_function(
            coroutine=_read,
            name=READ_TOOL,
            description=(
                "Read an artifact: part=summary, html (paged 20000 chars; use offset), "
                "state (what the page saved), or events (what the user did on it). "
                "A draft id (d_...) reads the refused page (part=html)."
            ),
            args_schema=ReadArtifactArgs,
        ),
        StructuredTool.from_function(
            coroutine=_list,
            name=LIST_TOOL,
            description=(
                "List artifacts: scope=conversation (this chat), agent (this user's "
                "earlier artifacts with this agent or workflow, to reuse one) or workflow "
                "(also pages colleagues shared in this workflow; read them, never update them)."
            ),
            args_schema=ListArtifactsArgs,
        ),
    ]


def _strip(result: dict[str, Any]) -> dict[str, Any]:
    """Tool result for the model: the ref plus a hint, no internals."""
    out = {
        "artifact_id": result.get("artifact_id"),
        "version": result.get("version"),
        "title": result.get("title"),
        "expires_at": result.get("expires_at"),
        "bytes": result.get("bytes"),
    }
    if result.get("format_fixed"):
        out["format_fixed"] = result["format_fixed"]
    if result.get("format_warnings"):
        out["format_warnings"] = result["format_warnings"]
    return out
