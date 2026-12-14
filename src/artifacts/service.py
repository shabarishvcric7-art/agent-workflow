"""ArtifactService: create, update, read, list and delete artifacts, with the caps.

Caps (plan "Retention" 4, ``ArtifactSettings``): ``max_bytes`` per version
(2 MB), 50 versions per artifact (the oldest are pruned), 64 KB of page state,
16 KB per interaction event, 50 events per batch and 1,000 stored events per
artifact. Expiry: every version expires ``retention_days`` after it was
written; the artifact expires with its latest version, and the API answers 410
from then on whatever the storage lifecycle rule has done yet.

Pure SQLAlchemy + a ``BlobStore``: no platform imports, so the package can be
copied into the standalone app unchanged.
"""

import hashlib
import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable

from sqlalchemy import func
from sqlalchemy.orm import Session

from src.artifacts.errors import (
    ArtifactExpired,
    ArtifactFormatInvalid,
    ArtifactInvalid,
    ArtifactLimitReached,
    ArtifactNotFound,
    ArtifactStorageUnavailable,
    ArtifactTooLarge,
)
from src.artifacts.format import FormatReport, autofix, lint, normalise
from src.artifacts.models import (
    Artifact,
    ArtifactInteraction,
    ArtifactState,
    ArtifactVersion,
)
from src.artifacts.render import FORMAT_AOS1, FORMAT_LEGACY
from src.artifacts.settings import ArtifactSettings, get_settings
from src.artifacts.storage import BlobNotFound, BlobStore, blob_path

logger = logging.getLogger("aos.artifacts")

#: Who may see an artifact besides its creator.
VISIBILITY_PRIVATE = "private"
VISIBILITY_WORKFLOW = "workflow"
VISIBILITIES = (VISIBILITY_PRIVATE, VISIBILITY_WORKFLOW)

#: HTML is paged to the model at this many characters (same as the EE read_artifact).
HTML_PAGE_CHARS = 20000
_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_ID_RE = re.compile(r"^art_[0-9A-Z]{20}$")


def new_artifact_id(now_ms: int | None = None) -> str:
    """``art_`` + 20 Crockford base32 chars: 10 of millisecond time, 10 random."""
    stamp = int(time.time() * 1000) if now_ms is None else int(now_ms)
    chars = []
    for _ in range(10):
        chars.append(_CROCKFORD[stamp & 31])
        stamp >>= 5
    head = "".join(reversed(chars))
    rand = int.from_bytes(os.urandom(7), "big")
    tail = "".join(_CROCKFORD[(rand >> (5 * i)) & 31] for i in range(10))
    return f"art_{head}{tail}"


def is_artifact_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_ID_RE.match(value))


def aware(dt: datetime | None) -> datetime | None:
    """SQLite hands timestamps back naive; they were written in UTC."""
    if dt is None:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def iso(dt: datetime | None) -> str | None:
    dt = aware(dt)
    if dt is None:
        return None
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def json_size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8"))


@dataclass
class ArtifactScope:
    """Who and where a tool call acts for. Set by the handler, never by the model.

    Exactly one of ``agent_id`` / ``template_id`` / ``app_slug`` names the source.
    ``conversation_key`` is the agent session_key or str(event_id).
    """

    user_id: int
    conversation_key: str
    agent_id: int | None = None
    template_id: int | None = None
    app_slug: str | None = None
    project_id: int | None = None
    node: str | None = None
    node_label: str | None = None
    # Visibility of pages created in this turn ('workflow' only for a workflow
    # whose artifacts_sharing is on); None = private.
    visibility: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_value(cls, value: Any) -> "ArtifactScope | None":
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            return None
        try:
            user_id = int(value.get("user_id"))
        except (TypeError, ValueError):
            return None
        conversation_key = str(value.get("conversation_key") or "").strip()
        if not conversation_key:
            return None
        known = {
            f: value.get(f)
            for f in ("agent_id", "template_id", "app_slug", "project_id", "node", "node_label", "visibility")
        }
        return cls(user_id=user_id, conversation_key=conversation_key, **known)


def apply_edits(html: str, edits: Iterable[dict[str, Any]]) -> str:
    """Exact find-and-replace, in order; every ``old`` must match exactly once,
    or, with ``all: true``, at least once (every occurrence is replaced).

    All or nothing: the first edit that does not match raises and the page is
    unchanged.
    """
    result = html
    for index, edit in enumerate(edits or [], start=1):
        if not isinstance(edit, dict):
            raise ArtifactInvalid(f"edit {index}: must be an object with 'old' and 'new'")
        old = edit.get("old")
        new = edit.get("new")
        if not isinstance(old, str) or old == "":
            raise ArtifactInvalid(f"edit {index}: 'old' must be a non-empty string")
        if not isinstance(new, str):
            raise ArtifactInvalid(f"edit {index}: 'new' must be a string")
        count = result.count(old)
        if count == 0:
            raise ArtifactInvalid(
                f"edit {index}: 'old' text was not found in the current version; "
                "read the html and copy the exact text"
            )
        if edit.get("all") is True:
            result = result.replace(old, new)
            continue
        if count > 1:
            raise ArtifactInvalid(
                f"edit {index}: 'old' text matches {count} times; include more "
                "surrounding text so it matches exactly once"
            )
        result = result.replace(old, new, 1)
    return result


def html_page(label: str, text: str, offset: int = 0, limit: int | None = None) -> str:
    """One page of ``text`` for the model: ``[label html chars a-b of n. ...]``."""
    start = max(0, int(offset or 0))
    size = max(1, min(int(limit or HTML_PAGE_CHARS), HTML_PAGE_CHARS))
    chunk = text[start : start + size]
    end = start + len(chunk)
    more = f" Next offset: {end}." if end < len(text) else " End of page."
    return f"[{label} html chars {start}-{end} of {len(text)}.{more}]\n{chunk}"


class ArtifactService:
    """One DB session's worth of artifact operations. Commits its own writes."""

    def __init__(
        self,
        session: Session,
        store: BlobStore | None,
        settings: ArtifactSettings | None = None,
        clock: Callable[[], datetime] | None = None,
    ):
        self.session = session
        self.store = store
        self.settings = settings or get_settings()
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    # ------------------------------------------------------------ helpers
    def now(self) -> datetime:
        return aware(self._clock())

    def _require_store(self) -> BlobStore:
        if self.store is None:
            raise ArtifactStorageUnavailable()
        return self.store

    def _retention(self) -> timedelta:
        return timedelta(days=max(0, int(self.settings.retention_days)))

    @staticmethod
    def _require_html(html: Any) -> None:
        if not isinstance(html, str) or not html.strip():
            raise ArtifactInvalid("html must be a non-empty string")

    def _encode(self, html: str) -> bytes:
        if not isinstance(html, str) or not html.strip():
            raise ArtifactInvalid("html must be a non-empty string")
        data = html.encode("utf-8")
        if len(data) > self.settings.max_bytes:
            raise ArtifactTooLarge(
                f"The page is {len(data)} bytes; the limit is {self.settings.max_bytes} bytes"
            )
        return data

    def _clean_title(self, title: Any) -> str:
        text = " ".join(str(title or "").split())
        if not text:
            raise ArtifactInvalid("title must not be empty")
        return text[: self.settings.max_title_chars]

    def _clean_description(self, description: Any) -> str | None:
        if description is None:
            return None
        text = str(description).strip()
        return text[: self.settings.max_description_chars] or None

    def _load(self, artifact_id: str, owner_user_id: int | None, *, lock: bool = False) -> Artifact:
        """The row, 404 unless it exists, is not deleted and (when
        ``owner_user_id`` is given) belongs to that user. ``None`` is passed
        ONLY by callers that already authorized the request another way: the
        route's view gate for a shared page, or a signed render token."""
        if not is_artifact_id(artifact_id):
            raise ArtifactNotFound()
        query = self.session.query(Artifact).filter(Artifact.id == artifact_id)
        if lock:
            query = query.with_for_update()
        row = query.one_or_none()
        if row is None or row.is_deleted:
            raise ArtifactNotFound()
        if owner_user_id is not None and int(row.owner_user_id) != int(owner_user_id):
            raise ArtifactNotFound()
        return row

    def load_live(self, artifact_id: str) -> Artifact:
        """The live row whoever made it (404 / 410). The caller authorizes."""
        return self._live(artifact_id, None)

    @staticmethod
    def is_shared(row: Artifact) -> bool:
        return row.template_id is not None and (row.visibility or VISIBILITY_PRIVATE) == VISIBILITY_WORKFLOW

    def set_visibility(self, artifact_id: str, owner_user_id: int, visibility: str) -> Artifact:
        """The creator switches a workflow page between private and shared."""
        if visibility not in VISIBILITIES:
            raise ArtifactInvalid(f"visibility must be one of {', '.join(VISIBILITIES)}")
        row = self._live(artifact_id, owner_user_id, lock=True)
        if row.template_id is None:
            raise ArtifactInvalid("Only pages made in a workflow can be shared")
        row.visibility = visibility
        self.session.commit()
        return row

    def _live(self, artifact_id: str, owner_user_id: int | None, *, lock: bool = False) -> Artifact:
        row = self._load(artifact_id, owner_user_id, lock=lock)
        if aware(row.expires_at) <= self.now():
            raise ArtifactExpired()
        return row

    def load_owned(self, artifact_id: str, owner_user_id: int) -> Artifact:
        """The live row (404 not found / not owner / deleted, 410 expired)."""
        return self._live(artifact_id, owner_user_id)

    def _in_scope(self, row: Artifact, scope: ArtifactScope) -> bool:
        if int(row.owner_user_id) != int(scope.user_id):
            return False
        if scope.template_id is not None:
            return row.template_id is not None and int(row.template_id) == int(scope.template_id)
        if scope.agent_id is not None:
            return row.agent_id is not None and int(row.agent_id) == int(scope.agent_id)
        if scope.app_slug:
            return row.app_slug == scope.app_slug
        return row.conversation_key == scope.conversation_key

    def _shared_in_scope(self, row: Artifact, scope: ArtifactScope) -> bool:
        """Someone else's page that this workflow chat may read: shared, same
        workflow, made in the caller's department (the turn's project)."""
        return (
            self.is_shared(row)
            and scope.template_id is not None
            and int(row.template_id) == int(scope.template_id)
            and row.project_id is not None
            and scope.project_id is not None
            and int(row.project_id) == int(scope.project_id)
        )

    def _scoped(
        self, artifact_id: str, scope: ArtifactScope, *, lock: bool = False, write: bool = False
    ) -> Artifact:
        row = self._live(artifact_id, None, lock=lock)
        if int(row.owner_user_id) == int(scope.user_id):
            if not self._in_scope(row, scope):
                raise ArtifactNotFound()
            return row
        if self._shared_in_scope(row, scope):
            if write:
                raise ArtifactInvalid(
                    "This page belongs to another user, so it cannot be changed here. "
                    "Read it if you need its content, then make your own with create_artifact."
                )
            return row
        raise ArtifactNotFound()

    def _versions(self, artifact_id: str) -> list[ArtifactVersion]:
        return (
            self.session.query(ArtifactVersion)
            .filter(ArtifactVersion.artifact_id == artifact_id)
            .order_by(ArtifactVersion.n.asc())
            .all()
        )

    def _version(self, row: Artifact, version: int | None) -> ArtifactVersion:
        n = row.current_version if version in (None, "", 0) else int(version)
        found = (
            self.session.query(ArtifactVersion)
            .filter(ArtifactVersion.artifact_id == row.id, ArtifactVersion.n == n)
            .one_or_none()
        )
        if found is None:
            raise ArtifactNotFound("Artifact version not found")
        if aware(found.expires_at) <= self.now():
            raise ArtifactExpired()
        return found

    def _write_version(
        self, row: Artifact, n: int, data: bytes, when: datetime, fmt: str = FORMAT_AOS1
    ) -> ArtifactVersion:
        store = self._require_store()
        path = blob_path(self.settings.env_prefix, row.id, n, when)
        store.put(path, data)
        version = ArtifactVersion(
            artifact_id=row.id,
            n=n,
            blob_path=path,
            bytes=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
            created_at=when,
            expires_at=when + self._retention(),
            format=fmt,
        )
        self.session.add(version)
        return version

    def _prune_versions(self, artifact_id: str) -> list[str]:
        versions = self._versions(artifact_id)
        excess = len(versions) - int(self.settings.max_versions)
        removed: list[str] = []
        for version in versions[: max(0, excess)]:
            removed.append(version.blob_path)
            self.session.delete(version)
        return removed

    def _delete_blobs(self, paths: Iterable[str]) -> None:
        if self.store is None:
            return
        for path in paths:
            try:
                self.store.delete(path)
            except Exception:
                logger.warning("Artifact blob delete failed for %s", path, exc_info=True)

    def _commit_or_cleanup(self, written: list[str]) -> None:
        try:
            self.session.commit()
        except Exception:
            self.session.rollback()
            self._delete_blobs(written)
            raise

    def _prepare(
        self, html: Any, tool: str, lenient: bool, artifact_id: str | None = None
    ) -> tuple[str, str | None, FormatReport, list[str]]:
        """Normalise, auto-fix and lint a page for the AgentOS page format.

        (content, title found, report, what the auto-fix changed). The auto-fix
        (``format_autofix``) runs in enforce mode only: warn mode stores the page
        as sent. Raises ``ArtifactFormatInvalid`` (listing every rule broken and
        its fix, and carrying the checked content) unless the format is in
        ``warn`` mode or the caller is ``lenient`` (the tool's opt-in fallback,
        ``format_store_after_refusals``); then the page is stored and the
        problems come back as warnings.
        """
        self._require_html(html)
        content, found_title = normalise(html)
        enforce = self.settings.format_enforce == "enforce"
        fixed: list[str] = []
        if enforce and self.settings.format_autofix:
            content, fixed = autofix(content)
        report = lint(content, self.settings.max_page_css_bytes)
        logger.info(
            "artifact.lint op=%s artifact=%s errors=%d warnings=%d fixed=%d first_error=%r",
            tool,
            artifact_id or "-",
            len(report.errors),
            len(report.warnings),
            len(fixed),
            report.errors[0][:120] if report.errors else "",
        )
        if report.errors:
            if enforce and not lenient:
                raise ArtifactFormatInvalid(
                    report.error_message(tool), report=report, content=content, fixed=fixed
                )
            report.warnings[:0] = [f"Stored although it breaks the format: {e}" for e in report.errors]
        return content, found_title, report, fixed

    @staticmethod
    def _with_warnings(
        result: dict[str, Any], report: FormatReport, fixed: list[str] | None = None
    ) -> dict[str, Any]:
        if report.warnings:
            result["format_warnings"] = report.warnings[:8]
        if fixed:
            result["format_fixed"] = list(fixed)
        return result

    @staticmethod
    def ref(row: Artifact) -> dict[str, Any]:
        """The small reference the stream, the thread and the done frame carry."""
        return {
            "artifact_id": row.id,
            "version": int(row.current_version),
            "title": row.title,
            "expires_at": iso(row.expires_at),
        }

    @staticmethod
    def summary(row: Artifact) -> dict[str, Any]:
        return {
            "artifact_id": row.id,
            "title": row.title,
            "current_version": int(row.current_version),
            "agent_id": row.agent_id,
            "template_id": row.template_id,
            "visibility": row.visibility or VISIBILITY_PRIVATE,
            "conversation_key": row.conversation_key,
            "created_at": iso(row.created_at),
            "updated_at": iso(row.updated_at),
            "expires_at": iso(row.expires_at),
        }

    # ------------------------------------------------------------ writes
    def create(
        self,
        scope: ArtifactScope,
        title: str,
        html: str,
        description: str | None = None,
        *,
        lenient: bool = False,
    ) -> dict[str, Any]:
        """A new artifact. ``html`` is body content in the AgentOS page format
        (a full document is reduced to its body); see ``format.py``."""
        clean_title = self._clean_title(title)
        content, _found, report, fixed = self._prepare(html, "create_artifact", lenient)
        data = self._encode(content)
        now = self.now()
        row = Artifact(
            id=new_artifact_id(),
            owner_user_id=int(scope.user_id),
            project_id=scope.project_id,
            agent_id=None if scope.template_id is not None else scope.agent_id,
            template_id=scope.template_id,
            app_slug=None if (scope.template_id is not None or scope.agent_id is not None) else scope.app_slug,
            conversation_key=str(scope.conversation_key),
            title=clean_title,
            description=self._clean_description(description),
            current_version=1,
            visibility=(
                VISIBILITY_WORKFLOW
                if scope.template_id is not None and scope.visibility == VISIBILITY_WORKFLOW
                else VISIBILITY_PRIVATE
            ),
            created_by_node=scope.node,
            expires_at=now + self._retention(),
            is_deleted=False,
            created_at=now,
            updated_at=now,
        )
        self.session.add(row)
        version = self._write_version(row, 1, data, now, FORMAT_AOS1)
        self._commit_or_cleanup([version.blob_path])
        return self._with_warnings({**self.ref(row), "op": "create", "bytes": len(data)}, report, fixed)

    def update(
        self,
        scope: ArtifactScope,
        artifact_id: str,
        html: str | None = None,
        edits: list[dict[str, Any]] | None = None,
        title: str | None = None,
        *,
        lenient: bool = False,
    ) -> dict[str, Any]:
        """A new version (or only a new title). Every new version is written in
        the AgentOS page format, including one made from a legacy page."""
        if html is None and not edits and title is None:
            raise ArtifactInvalid("give html, edits or a new title")
        if html is not None and edits:
            raise ArtifactInvalid("give either html or edits, not both")
        row = self._scoped(artifact_id, scope, lock=True, write=True)
        # A page reused from an earlier conversation now lives in this one:
        # the page's messages and events route to the chat that last changed it.
        row.conversation_key = str(scope.conversation_key)
        if title is not None:
            row.title = self._clean_title(title)
        if html is None and not edits:
            row.updated_at = self.now()
            self.session.commit()
            return {**self.ref(row), "op": "update"}
        if edits:
            current = self.get_html_text(row, None)
            new_html = apply_edits(current, edits)
        else:
            self._require_html(html)
            new_html = html
        try:
            content, _found, report, fixed = self._prepare(new_html, "update_artifact", lenient, row.id)
        except ArtifactFormatInvalid as exc:
            if (self._version(row, None).format or FORMAT_LEGACY) == FORMAT_LEGACY:
                raise ArtifactFormatInvalid(
                    exc.detail
                    + "\nThis page was made before the AgentOS page format: rewrite it once with "
                    "html= (body content built from aos-* components), not with edits.",
                    report=exc.report,
                    content=exc.content,
                    fixed=exc.fixed,
                ) from None
            raise
        data = self._encode(content)
        now = self.now()
        n = int(row.current_version) + 1
        version = self._write_version(row, n, data, now, FORMAT_AOS1)
        row.current_version = n
        row.updated_at = now
        row.expires_at = version.expires_at
        self.session.flush()
        pruned = self._prune_versions(row.id)
        self._commit_or_cleanup([version.blob_path])
        self._delete_blobs(pruned)
        return self._with_warnings({**self.ref(row), "op": "update", "bytes": len(data)}, report, fixed)

    def delete(self, artifact_id: str, owner_user_id: int) -> None:
        row = self._load(artifact_id, owner_user_id)
        paths = [v.blob_path for v in self._versions(row.id)]
        row.is_deleted = True
        row.updated_at = self.now()
        self.session.query(ArtifactState).filter(ArtifactState.artifact_id == row.id).delete(
            synchronize_session=False
        )
        self.session.query(ArtifactInteraction).filter(
            ArtifactInteraction.artifact_id == row.id
        ).delete(synchronize_session=False)
        self.session.query(ArtifactVersion).filter(ArtifactVersion.artifact_id == row.id).delete(
            synchronize_session=False
        )
        self.session.commit()
        self._delete_blobs(paths)

    # ------------------------------------------------------------ reads
    def get_html_text(self, row: Artifact, version: int | None) -> str:
        return self.get_html_bytes(row, version).decode("utf-8", errors="replace")

    def get_html_bytes(self, row: Artifact, version: int | None) -> bytes:
        found = self._version(row, version)
        try:
            return self._require_store().get(found.blob_path)
        except BlobNotFound:
            # The lifecycle rule (or the sweeper) got there first.
            raise ArtifactExpired() from None

    def page_for(
        self, artifact_id: str, owner_user_id: int | None, version: int | None
    ) -> tuple[Artifact, ArtifactVersion, bytes]:
        """(row, version row, stored bytes): the version row carries the format."""
        row = self._live(artifact_id, owner_user_id)
        found = self._version(row, version)
        return row, found, self.get_html_bytes(row, found.n)

    def html_for(self, artifact_id: str, owner_user_id: int, version: int | None) -> tuple[Artifact, int, bytes]:
        row, found, data = self.page_for(artifact_id, owner_user_id, version)
        return row, int(found.n), data

    def detail(self, artifact_id: str, owner_user_id: int | None) -> dict[str, Any]:
        row = self._live(artifact_id, owner_user_id)
        now = self.now()
        versions = [
            {
                "version": int(v.n),
                "bytes": int(v.bytes),
                "created_at": iso(v.created_at),
                "expires_at": iso(v.expires_at),
                "format": v.format or FORMAT_LEGACY,
            }
            for v in self._versions(row.id)
            if aware(v.expires_at) > now
        ]
        current = next((v for v in versions if v["version"] == int(row.current_version)), None)
        return {
            **self.summary(row),
            "description": row.description,
            "format": current["format"] if current else FORMAT_LEGACY,
            "versions": versions,
        }

    def list_owned(
        self,
        owner_user_id: int,
        *,
        agent_id: int | None = None,
        template_id: int | None = None,
        conversation_key: str | None = None,
        app_slug: str | None = None,
        limit: int = 50,
    ) -> list[Artifact]:
        query = self.session.query(Artifact).filter(
            Artifact.owner_user_id == int(owner_user_id),
            Artifact.is_deleted.is_(False),
            Artifact.expires_at > self.now(),
        )
        if agent_id is not None:
            query = query.filter(Artifact.agent_id == int(agent_id))
        if template_id is not None:
            query = query.filter(Artifact.template_id == int(template_id))
        if app_slug:
            query = query.filter(Artifact.app_slug == app_slug)
        if conversation_key:
            query = query.filter(Artifact.conversation_key == str(conversation_key))
        limit = max(1, min(int(limit or 50), 200))
        return query.order_by(Artifact.updated_at.desc()).limit(limit).all()

    def list_workflow(self, template_id: int, viewer_user_id: int, *, limit: int = 50) -> list[Artifact]:
        """Live pages of one workflow the viewer made, or anyone shared; newest
        first. The caller still gates each row (workflow reach, department)."""
        from sqlalchemy import or_

        limit = max(1, min(int(limit or 50), 200))
        return (
            self.session.query(Artifact)
            .filter(
                Artifact.template_id == int(template_id),
                Artifact.is_deleted.is_(False),
                Artifact.expires_at > self.now(),
                or_(
                    Artifact.owner_user_id == int(viewer_user_id),
                    Artifact.visibility == VISIBILITY_WORKFLOW,
                ),
            )
            .order_by(Artifact.updated_at.desc())
            .limit(limit)
            .all()
        )

    def list_for_scope(self, scope: ArtifactScope, which: str = "conversation") -> list[dict[str, Any]]:
        kwargs: dict[str, Any] = {}
        if scope.template_id is not None:
            kwargs["template_id"] = scope.template_id
        elif scope.agent_id is not None:
            kwargs["agent_id"] = scope.agent_id
        elif scope.app_slug:
            kwargs["app_slug"] = scope.app_slug
        if which == "workflow" and scope.template_id is not None:
            rows = [
                r
                for r in self.list_workflow(scope.template_id, scope.user_id, limit=50)
                if int(r.owner_user_id) == int(scope.user_id) or self._shared_in_scope(r, scope)
            ]
        else:
            if which == "conversation":
                kwargs["conversation_key"] = scope.conversation_key
            rows = self.list_owned(scope.user_id, limit=50, **kwargs)
        return [
            {
                "id": r.id,
                "title": r.title,
                "version": int(r.current_version),
                "mine": int(r.owner_user_id) == int(scope.user_id),
                "updated_at": iso(r.updated_at),
                "expires_at": iso(r.expires_at),
            }
            for r in rows
        ]

    def read_for_scope(
        self,
        scope: ArtifactScope,
        artifact_id: str,
        part: str = "summary",
        offset: int = 0,
        limit: int | None = None,
    ) -> str:
        row = self._scoped(artifact_id, scope)
        part = (part or "summary").lower()
        if part == "html":
            return html_page(f"{row.id} v{row.current_version}", self.get_html_text(row, None), offset, limit)
        if part == "state":
            state = self.get_state(row.id, scope.user_id)
            return json.dumps(state, ensure_ascii=False, default=str)
        if part == "events":
            size = max(1, min(int(limit or 50), 200))
            events = (
                self.session.query(ArtifactInteraction)
                .filter(
                    ArtifactInteraction.artifact_id == row.id,
                    ArtifactInteraction.user_id == int(scope.user_id),
                )
                .order_by(ArtifactInteraction.id.desc())
                .offset(max(0, int(offset or 0)))
                .limit(size)
                .all()
            )
            return json.dumps(
                [
                    {
                        "at": iso(e.created_at),
                        "kind": e.kind,
                        "name": e.name,
                        "version": e.version,
                        "data": e.data,
                        "read": e.read_at is not None,
                    }
                    for e in reversed(events)
                ],
                ensure_ascii=False,
                default=str,
            )
        if part != "summary":
            raise ArtifactInvalid("part must be one of summary, html, state, events")
        current = self._version(row, None)
        unread = (
            self.session.query(func.count(ArtifactInteraction.id))
            .filter(ArtifactInteraction.artifact_id == row.id, ArtifactInteraction.read_at.is_(None))
            .scalar()
        )
        state = self.get_state(row.id, scope.user_id)
        return json.dumps(
            {
                **self.ref(row),
                "description": row.description,
                "bytes": int(current.bytes),
                "format": current.format or FORMAT_LEGACY,
                "chars_hint": "read part=html in pages of 20000 chars",
                "has_state": state.get("data") is not None,
                "unread_events": int(unread or 0),
            },
            ensure_ascii=False,
        )

    # ------------------------------------------------------------ state
    def get_state(self, artifact_id: str, user_id: int) -> dict[str, Any]:
        row = self.session.get(ArtifactState, (artifact_id, int(user_id)))
        if row is None:
            return {"data": None, "updated_at": None}
        return {"data": row.data, "updated_at": iso(row.updated_at)}

    def put_state(self, artifact_id: str, user_id: int, data: Any, *, authorized: bool = False) -> None:
        """Save ``user_id``'s own page state. ``authorized``: the route's view
        gate already let a non-creator in (a shared workflow page)."""
        if not isinstance(data, dict):
            raise ArtifactInvalid("data must be an object")
        if json_size(data) > self.settings.max_state_bytes:
            raise ArtifactTooLarge(
                f"State is limited to {self.settings.max_state_bytes} bytes"
            )
        self._live(artifact_id, None if authorized else user_id)
        now = self.now()
        row = self.session.get(ArtifactState, (artifact_id, int(user_id)))
        if row is None:
            self.session.add(
                ArtifactState(artifact_id=artifact_id, user_id=int(user_id), data=data, updated_at=now)
            )
        else:
            row.data = data
            row.updated_at = now
        self.session.commit()

    # ------------------------------------------------------------ interactions
    def _make_room(self, artifact_id: str, incoming: int, user_id: int | None = None) -> None:
        """Keep ≤ ``max_events_per_artifact`` rows PER USER: drop the oldest READ
        events, never an unread one; 429 when unread events alone fill the cap.
        Per user, so viewers of a shared page never crowd out its creator."""
        cap = int(self.settings.max_events_per_artifact)
        mine = [ArtifactInteraction.artifact_id == artifact_id]
        if user_id is not None:
            mine.append(ArtifactInteraction.user_id == int(user_id))
        stored = (
            self.session.query(func.count(ArtifactInteraction.id))
            .filter(*mine)
            .scalar()
        ) or 0
        overflow = stored + incoming - cap
        if overflow <= 0:
            return
        read_ids = [
            rid
            for (rid,) in self.session.query(ArtifactInteraction.id)
            .filter(*mine, ArtifactInteraction.read_at.isnot(None))
            .order_by(ArtifactInteraction.id.asc())
            .limit(overflow)
            .all()
        ]
        if len(read_ids) < overflow:
            raise ArtifactLimitReached(
                f"This artifact already holds {stored} events (limit {cap})"
            )
        self.session.query(ArtifactInteraction).filter(
            ArtifactInteraction.id.in_(read_ids)
        ).delete(synchronize_session=False)

    def add_interactions(
        self, artifact_id: str, user_id: int, version: Any, events: Any, *, authorized: bool = False
    ) -> int:
        if not isinstance(events, list):
            raise ArtifactInvalid("events must be a list")
        if len(events) > self.settings.max_events_per_batch:
            raise ArtifactTooLarge(
                f"At most {self.settings.max_events_per_batch} events per batch"
            )
        clean: list[tuple[str, Any]] = []
        for index, event in enumerate(events, start=1):
            if not isinstance(event, dict):
                raise ArtifactInvalid(f"event {index} must be an object")
            kind = event.get("kind", "action")
            if kind != "action":
                raise ArtifactInvalid(f"event {index}: kind must be 'action'")
            name = str(event.get("name") or "").strip()[:200]
            if not name:
                raise ArtifactInvalid(f"event {index}: name is required")
            data = event.get("data") if event.get("data") is not None else {}
            if json_size(data) > self.settings.max_event_bytes:
                raise ArtifactTooLarge(
                    f"event {index}: data is limited to {self.settings.max_event_bytes} bytes"
                )
            clean.append((name, data))
        row = self._live(artifact_id, None if authorized else user_id, lock=True)
        try:
            version_n = int(version) if version is not None else int(row.current_version)
        except (TypeError, ValueError):
            raise ArtifactInvalid("version must be an integer") from None
        if not clean:
            return 0
        self._make_room(row.id, len(clean), user_id)
        now = self.now()
        for name, data in clean:
            self.session.add(
                ArtifactInteraction(
                    artifact_id=row.id,
                    version=version_n,
                    user_id=int(user_id),
                    kind="action",
                    name=name,
                    data=data,
                    created_at=now,
                )
            )
        self.session.commit()
        return len(clean)

    def record_message(self, artifact_ref: Any, user_id: int, text: str | None = None) -> Artifact | None:
        """Record a chat turn the page proposed (``artifact_ref``) as kind 'message'.

        Never raises: a bad, foreign or expired reference is dropped, so the
        chat turn itself always runs.
        """
        try:
            if not isinstance(artifact_ref, dict):
                return None
            artifact_id = artifact_ref.get("artifact_id")
            row = self._live(artifact_id, user_id)
            data = artifact_ref.get("data")
            if data is None:
                data = {}
            if json_size(data) > self.settings.max_event_bytes:
                data = {"truncated": True}
            try:
                version_n = int(artifact_ref.get("version") or row.current_version)
            except (TypeError, ValueError):
                version_n = int(row.current_version)
            payload = {"data": data}
            if text:
                payload["text"] = str(text)[:2000]
            self._make_room(row.id, 1, user_id)
            self.session.add(
                ArtifactInteraction(
                    artifact_id=row.id,
                    version=version_n,
                    user_id=int(user_id),
                    kind="message",
                    name="message",
                    data=payload,
                    created_at=self.now(),
                )
            )
            self.session.commit()
            return row
        except Exception:
            self.session.rollback()
            logger.info("artifact_ref not recorded", exc_info=True)
            return None
