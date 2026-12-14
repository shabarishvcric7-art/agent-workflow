"""Artifact settings, read once and overridable.

The platform reads them from ``src.config.Artifacts`` (conf/application.conf);
a copy of this package outside the platform (the standalone app) has no
``src.config`` and reads the same names from the environment. Nothing here
may raise: a missing or malformed value falls back to its default, so the
feature can never stop the API from starting.
"""

import os
from dataclasses import dataclass, replace

DEFAULT_CONTAINER = "aos-artifacts"
STORAGE_MODES = ("auto", "adls", "postgres")
#: enforce = a page that breaks the AgentOS page format is not stored (the tool
#: tells the model what to fix); warn = it is stored and the problems are logged.
FORMAT_MODES = ("enforce", "warn")
#: Page CSS limit (bytes) when nothing configures one.
DEFAULT_MAX_PAGE_CSS_BYTES = 8192


@dataclass(frozen=True)
class ArtifactSettings:
    enabled: bool = False
    storage: str = "auto"
    container: str = DEFAULT_CONTAINER
    env_prefix: str = "dev"
    retention_days: int = 180
    max_bytes: int = 2 * 1024 * 1024
    render_token_ttl_s: int = 300
    context_max_chars: int = 6000
    format_enforce: str = "enforce"
    #: Bytes of page CSS (all <style> blocks) a page may carry.
    max_page_css_bytes: int = DEFAULT_MAX_PAGE_CSS_BYTES
    #: Make the mechanical format fixes (frame selectors, fonts, @import,
    #: @font-face, several <style> blocks) before the check, and say so.
    format_autofix: bool = True
    #: Keep a refused page as a draft the model corrects with edits.
    format_drafts: bool = True
    #: Failed corrections allowed in one turn: the next refusal (with 3, the 4th
    #: refusal of the turn) tells the model to stop and tell the user; nothing
    #: off-format is stored.
    format_max_corrections: int = 3
    #: 0 = never store an off-format page; N > 0 = store it (with the problems
    #: as warnings) once N pages were refused in the turn (the old fallback).
    format_store_after_refusals: int = 0
    # Fixed caps (plan "Retention" 4). Not configuration: the API contract
    # states them and the frontend relies on them.
    max_versions: int = 50
    max_state_bytes: int = 64 * 1024
    max_event_bytes: int = 16 * 1024
    max_events_per_artifact: int = 1000
    max_events_per_batch: int = 50
    max_title_chars: int = 200
    max_description_chars: int = 2000


def _as_bool(value, default=False) -> bool:
    if value is None or str(value).strip() == "":
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _as_int(value, default: int, minimum: int = 0) -> int:
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        return default
    return number if number >= minimum else default


def _clean_prefix(value: str | None) -> str:
    raw = (value or "").strip().lower()
    cleaned = "".join(ch for ch in raw if ch.isalnum() or ch in "-_")
    return cleaned or "dev"


def _clean_storage(value: str | None) -> str:
    mode = (value or "").strip().lower()
    return mode if mode in STORAGE_MODES else "auto"


def _clean_format(value: str | None) -> str:
    mode = (value or "").strip().lower()
    return mode if mode in FORMAT_MODES else "enforce"


def _from_platform_config() -> ArtifactSettings | None:
    try:
        from src.config import Artifacts  # platform only
    except Exception:
        return None
    try:
        return ArtifactSettings(
            enabled=bool(Artifacts.enabled),
            storage=_clean_storage(Artifacts.storage),
            container=(Artifacts.container or DEFAULT_CONTAINER).strip(),
            env_prefix=_clean_prefix(Artifacts.env_prefix),
            retention_days=_as_int(Artifacts.retention_days, 180),
            max_bytes=_as_int(Artifacts.max_bytes, 2 * 1024 * 1024, 1),
            render_token_ttl_s=_as_int(Artifacts.render_token_ttl_s, 300, 1),
            context_max_chars=_as_int(Artifacts.context_max_chars, 6000, 1),
            format_enforce=_clean_format(getattr(Artifacts, "format_enforce", None)),
            max_page_css_bytes=_as_int(
                getattr(Artifacts, "max_page_css_bytes", None), DEFAULT_MAX_PAGE_CSS_BYTES, 1
            ),
            format_autofix=_as_bool(getattr(Artifacts, "format_autofix", None), True),
            format_drafts=_as_bool(getattr(Artifacts, "format_drafts", None), True),
            format_max_corrections=_as_int(getattr(Artifacts, "format_max_corrections", None), 3),
            format_store_after_refusals=_as_int(
                getattr(Artifacts, "format_store_after_refusals", None), 0
            ),
        )
    except Exception:
        return None


def _from_environment() -> ArtifactSettings:
    env = os.environ
    return ArtifactSettings(
        enabled=_as_bool(env.get("ARTIFACTS_ENABLED")),
        storage=_clean_storage(env.get("ARTIFACTS_STORAGE")),
        container=(env.get("ARTIFACTS_CONTAINER") or DEFAULT_CONTAINER).strip(),
        env_prefix=_clean_prefix(
            env.get("ARTIFACTS_ENV_PREFIX") or env.get("ENVIRONMENT") or "dev"
        ),
        retention_days=_as_int(env.get("ARTIFACTS_RETENTION_DAYS"), 180),
        max_bytes=_as_int(env.get("ARTIFACT_MAX_BYTES"), 2 * 1024 * 1024, 1),
        render_token_ttl_s=_as_int(env.get("ARTIFACT_RENDER_TOKEN_TTL_S"), 300, 1),
        context_max_chars=_as_int(env.get("ARTIFACT_CONTEXT_MAX_CHARS"), 6000, 1),
        format_enforce=_clean_format(env.get("ARTIFACTS_FORMAT_ENFORCE")),
        max_page_css_bytes=_as_int(
            env.get("ARTIFACTS_MAX_PAGE_CSS_BYTES"), DEFAULT_MAX_PAGE_CSS_BYTES, 1
        ),
        format_autofix=_as_bool(env.get("ARTIFACTS_FORMAT_AUTOFIX"), True),
        format_drafts=_as_bool(env.get("ARTIFACTS_FORMAT_DRAFTS"), True),
        format_max_corrections=_as_int(env.get("ARTIFACTS_FORMAT_MAX_CORRECTIONS"), 3),
        format_store_after_refusals=_as_int(env.get("ARTIFACTS_FORMAT_STORE_AFTER_REFUSALS"), 0),
    )


_current: ArtifactSettings | None = None


def get_settings() -> ArtifactSettings:
    """The process-wide settings (platform config first, then environment)."""
    global _current
    if _current is None:
        _current = _from_platform_config() or _from_environment()
    return _current


def configure(**overrides) -> ArtifactSettings:
    """Replace selected settings (tests, and the standalone app at start-up)."""
    global _current
    _current = replace(get_settings(), **overrides)
    return _current


def reset() -> None:
    """Forget overrides; the next ``get_settings`` reads the config again."""
    global _current
    _current = None
