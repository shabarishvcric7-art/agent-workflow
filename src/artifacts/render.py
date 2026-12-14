"""Rendering an artifact: the render token, the injected bridge/libraries, the headers.

The iframe ``src`` is ``/artifacts/render?t=<token>``. The token alone
authorizes the request (no cookie): HMAC-SHA256 over
``{user_id, artifact_id, version, exp}``, signed with a key DERIVED from an
existing app secret (no new required setting). The response carries
``Content-Security-Policy: sandbox allow-scripts allow-forms; ...`` so even a
page opened top-level gets an opaque origin and cannot reach AgentOS cookies,
storage or APIs.
"""

import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import time
from functools import lru_cache
from pathlib import Path

from src.artifacts.format import has_own_colours

logger = logging.getLogger("aos.artifacts")

STATIC_DIR = Path(__file__).resolve().parent / "static"
BRIDGE_PATH = STATIC_DIR / "aos-bridge.js"

#: ``<script data-aos-lib="NAME"></script>`` is replaced by this vendored file.
VENDORED_LIBS = {
    "echarts": "vendor/echarts.min.js",  # ECharts 5.6.0 (Apache-2.0)
    "chartjs": "vendor/chart.umd.min.js",  # Chart.js 4.4.7 (MIT)
}

CSP = (
    "sandbox allow-scripts allow-forms; default-src 'none'; "
    "script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; "
    "font-src data:; media-src data: blob:; connect-src 'none'; form-action 'none'; "
    "base-uri 'none'; frame-ancestors 'self'"
)

#: Contract §6, exactly.
RENDER_HEADERS = {
    "Content-Type": "text/html; charset=utf-8",
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cache-Control": "private, max-age=300",
}

RENDER_PATH = "/api/v1/agent/builder/artifacts/render"

_TOKEN_CONTEXT = b"aos-artifacts-render-token-v1"
#: Existing secrets the signing key may be derived from, in order of preference.
#: Every agent-builder replica carries the credential-encryption keys (the
#: process refuses to start without them), so tokens minted on one pod verify
#: on any other.
_SECRET_ENV_VARS = (
    "ARTIFACT_RENDER_SECRET",
    "CREDENTIAL_ENCRYPTION_KEY_V2",
    "CREDENTIAL_ENCRYPTION_KEY_V1",
    "CREDENTIAL_ENCRYPTION_KEY",
    "INTERNAL_API_SECRET",
    "LICENSE_ENCRYPTION_KEY",
)
_PROCESS_SECRET = secrets.token_bytes(32)


class RenderTokenError(Exception):
    """Missing, malformed, tampered or expired render token (401)."""


@lru_cache(maxsize=4)
def _derive(secret: bytes) -> bytes:
    return hmac.new(secret, _TOKEN_CONTEXT, hashlib.sha256).digest()


def signing_key() -> bytes:
    for name in _SECRET_ENV_VARS:
        value = (os.environ.get(name) or "").strip()
        if value:
            return _derive(value.encode("utf-8"))
    logger.warning(
        "No app secret found for artifact render tokens; using a per-process key "
        "(tokens will not verify on other replicas)"
    )
    return _derive(_PROCESS_SECRET)


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def sign_render_token(
    user_id: int, artifact_id: str, version: int, ttl_s: int, now: float | None = None
) -> str:
    issued = time.time() if now is None else now
    claims = {
        "u": int(user_id),
        "a": str(artifact_id),
        "v": int(version),
        "exp": int(issued) + int(ttl_s),
    }
    body = _b64(json.dumps(claims, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    sig = _b64(hmac.new(signing_key(), body.encode("ascii"), hashlib.sha256).digest())
    return f"{body}.{sig}"


def verify_render_token(token: str | None, now: float | None = None) -> dict:
    """``{"user_id", "artifact_id", "version", "exp"}`` or RenderTokenError."""
    if not token or not isinstance(token, str) or token.count(".") != 1 or len(token) > 1024:
        raise RenderTokenError("Invalid render token")
    body, sig = token.split(".", 1)
    expected = hmac.new(signing_key(), body.encode("ascii", "replace"), hashlib.sha256).digest()
    try:
        presented = _unb64(sig)
    except Exception:
        raise RenderTokenError("Invalid render token") from None
    if not hmac.compare_digest(expected, presented):
        raise RenderTokenError("Invalid render token")
    try:
        claims = json.loads(_unb64(body))
        result = {
            "user_id": int(claims["u"]),
            "artifact_id": str(claims["a"]),
            "version": int(claims["v"]),
            "exp": int(claims["exp"]),
        }
    except Exception:
        raise RenderTokenError("Invalid render token") from None
    current = time.time() if now is None else now
    if result["exp"] < int(current):
        raise RenderTokenError("Render token expired")
    return result


def render_url(token: str) -> str:
    return f"{RENDER_PATH}?t={token}"


@lru_cache(maxsize=1)
def bridge_source() -> str:
    """aos-bridge.js exactly as the contract states it (line endings normalised:
    a Windows checkout may have rewritten them)."""
    return BRIDGE_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")


@lru_cache(maxsize=4)
def vendored_source(name: str) -> str | None:
    rel = VENDORED_LIBS.get(name)
    if not rel:
        return None
    path = STATIC_DIR / rel
    if not path.is_file():
        logger.warning("Vendored artifact library %s is missing at %s", name, path)
        return None
    return path.read_text(encoding="utf-8")


def _inline_script(source: str) -> str:
    # A literal "</script" would end the element early; the vendored files and
    # the bridge contain none, this keeps it that way for any future update.
    return "<script>" + re.sub(r"</(script)", r"<\\/\1", source, flags=re.IGNORECASE) + "</script>"


_LIB_TAG_RE = re.compile(
    r"<script\b[^>]*\bdata-aos-lib\s*=\s*([\"']?)([A-Za-z0-9_-]+)\1[^>]*>\s*</script\s*>",
    re.IGNORECASE,
)
_HEAD_OPEN_RE = re.compile(r"<head\b[^>]*>", re.IGNORECASE)
_HTML_OPEN_RE = re.compile(r"<html\b[^>]*>", re.IGNORECASE)
_DOCTYPE_RE = re.compile(r"^\s*<!doctype[^>]*>", re.IGNORECASE)

META = (
    '<meta charset="utf-8">'
    '<meta name="viewport" content="width=device-width, initial-scale=1">'
)


def _replace_libs(html: str) -> tuple[str, list[str]]:
    used: list[str] = []

    def _sub(match: re.Match) -> str:
        name = match.group(2).lower()
        source = vendored_source(name)
        if source is None:
            return f"<!-- aos: unknown library {name} -->"
        used.append(name)
        return _inline_script(source)

    return _LIB_TAG_RE.sub(_sub, html), used


def inject(html: str) -> str:
    """Stored HTML -> served HTML: meta + bridge first in ``<head>``, libraries inlined.

    The stored page is never modified; this runs per render.
    """
    body, _ = _replace_libs(html)
    injected = META + _inline_script(bridge_source())
    head = _HEAD_OPEN_RE.search(body)
    if head:
        return body[: head.end()] + injected + body[head.end():]
    html_open = _HTML_OPEN_RE.search(body)
    if html_open:
        return (
            body[: html_open.end()] + "<head>" + injected + "</head>" + body[html_open.end():]
        )
    doctype = _DOCTYPE_RE.match(body)
    prefix = body[: doctype.end()] if doctype else ""
    rest = body[doctype.end():] if doctype else body
    return f"{prefix}<html><head>{injected}</head>{rest}</html>"


def download_filename(title: str | None) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", (title or "").strip()).strip("-").lower()
    return f"{(slug or 'artifact')[:80]}.html"


# --------------------------------------------------------------- page format v1
#: Format of a version written in the AgentOS page format: the stored blob is body
#: content only and the shell below is added at render and download time.
FORMAT_AOS1 = "aos1"
#: Versions written before the format existed: full documents, rendered as stored.
FORMAT_LEGACY = "legacy"

SHELL_CSS_PATH = STATIC_DIR / "aos-shell.css"
SHELL_JS_PATH = STATIC_DIR / "aos-shell.js"
LOGO_PATH = STATIC_DIR / "aos-logo.png"

_CHART_RE = re.compile(r"\baos-chart\b")
_ECHARTS_TAG_RE = re.compile(
    r"<script\b[^>]*\bdata-aos-lib\s*=\s*([\"']?)echarts\1[^>]*>\s*</script\s*>",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def shell_css() -> str:
    return SHELL_CSS_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")


@lru_cache(maxsize=1)
def shell_js() -> str:
    return SHELL_JS_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")


@lru_cache(maxsize=4)
def logo_data_uri(path: str | None = None) -> str:
    """The header logo as a ``data:`` URI (the render CSP allows images only so)."""
    target = Path(path) if path else LOGO_PATH
    try:
        data = target.read_bytes()
    except OSError:
        logger.warning("Artifact header logo missing at %s", target)
        return ""
    mime = "image/svg+xml" if target.suffix.lower() == ".svg" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def _esc(value) -> str:
    return (
        str(value if value is not None else "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _day(value) -> str:
    """'2026-11-12T10:00:00Z' -> '12 Nov 2026'; anything else as given."""
    if not value:
        return ""
    try:
        from datetime import datetime

        text = str(value).replace("Z", "+00:00")
        moment = datetime.fromisoformat(text)
        return f"{moment.day} {moment.strftime('%b %Y')}"
    except Exception:
        return str(value)


_HEADER_CSS = (
    ":host{display:block}"
    ".bar{display:flex;align-items:center;gap:12px;min-height:52px;"
    "padding:8px max(16px,env(safe-area-inset-right,0px)) 8px max(16px,env(safe-area-inset-left,0px));"
    "background:#222429;color:#f5f6fa;border-bottom:2px solid #f26435;"
    "border-image:linear-gradient(90deg,#f26435,#d83a25 55%,#c2417a) 1;"
    "font-family:\"Inter\",\"Segoe UI\",system-ui,-apple-system,Roboto,\"Helvetica Neue\",Arial,sans-serif}"
    "img{display:block;height:24px;width:auto;flex:none}"
    ".sep{flex:none;width:1px;height:28px;background:#343844}"
    ".txt{min-width:0;display:flex;flex-direction:column;gap:1px}"
    "h1{margin:0;font-size:15px;line-height:20px;font-weight:650;color:#f8f9ff;"
    "white-space:nowrap;overflow:hidden;text-overflow:ellipsis}"
    ".meta{font-size:12px;line-height:16px;color:#bac0c9;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}"
)

_FOOTER_CSS = (
    ":host{display:block}"
    "footer{max-width:1200px;margin:0 auto;padding:0 max(16px,env(safe-area-inset-right,0px)) 16px max(16px,env(safe-area-inset-left,0px));"
    "font:400 11px/16px \"Inter\",\"Segoe UI\",system-ui,-apple-system,Roboto,Arial,sans-serif;"
    "color:var(--aos-muted,#6a7383)}"
    "@media (min-width:720px){footer{padding:0 24px 20px}}"
)


def header_html(meta: dict) -> str:
    """``<aos-header>`` with a closed declarative shadow root: page CSS cannot reach it."""
    title = _esc(meta.get("title") or "Untitled")
    parts = []
    if meta.get("source"):
        parts.append(_esc(meta["source"]))
    if meta.get("created_by"):
        parts.append("by " + _esc(meta["created_by"]))
    if meta.get("version"):
        parts.append(f"v{int(meta['version'])}")
    if meta.get("updated_at"):
        parts.append("updated " + _esc(_day(meta["updated_at"])))
    meta_line = f'<div class="meta">{" · ".join(parts)}</div>' if parts else ""
    logo = logo_data_uri(meta.get("logo_path"))
    logo_html = f'<img alt="AgentOS" src="{logo}"><span class="sep"></span>' if logo else ""
    return (
        '<aos-header><template shadowrootmode="closed">'
        f"<style>{_HEADER_CSS}</style>"
        f'<header class="bar" role="banner">{logo_html}'
        f'<div class="txt"><h1>{title}</h1>{meta_line}</div></header>'
        "</template></aos-header>"
    )


def footer_html(meta: dict) -> str:
    text = "Generated by AI · check important figures before acting on them"
    if meta.get("expires_at"):
        text += " · expires " + _esc(_day(meta["expires_at"]))
    return (
        '<aos-footer><template shadowrootmode="closed">'
        f"<style>{_FOOTER_CSS}</style><footer>{text}</footer>"
        "</template></aos-footer>"
    )


def wrap_shell(content: str, meta: dict, *, bridge: bool = True) -> str:
    """Stored ``aos1`` body content -> the complete page.

    ``meta``: ``title`` (required), optional ``source``, ``created_by``,
    ``version``, ``updated_at``, ``expires_at``. ``bridge=False`` is the
    downloaded file: no host to talk to, so no bridge, and the theme follows
    the OS (``data-aos-standalone``).

    A page that sets its own colours (stored past the format check) is shown
    in light only (``data-aos-own-colors``): its backgrounds were drawn for
    light, and following a dark host would put light text on them.
    """
    body, _used = _replace_libs(_ECHARTS_TAG_RE.sub("", content))
    needs_charts = bool(_CHART_RE.search(content)) or bool(_ECHARTS_TAG_RE.search(content))
    head = [META, '<meta name="color-scheme" content="light dark">']
    head.append(f"<title>{_esc(meta.get('title') or 'Untitled')}</title>")
    head.append(f"<style>{shell_css()}</style>")
    if bridge:
        head.append(_inline_script(bridge_source()))
    if needs_charts:
        echarts = vendored_source("echarts")
        if echarts:
            head.append(_inline_script(echarts))
    head.append(_inline_script(shell_js()))
    standalone = "" if bridge else " data-aos-standalone"
    own_colours = " data-aos-own-colors" if has_own_colours(content) else ""
    return (
        f'<!DOCTYPE html>\n<html lang="en" data-aos-format="{FORMAT_AOS1}"{standalone}{own_colours}>'
        f"<head>{''.join(head)}</head>"
        f'<body class="aos-page">{header_html(meta)}'
        f'<main class="aos-main">\n{body}\n</main>'
        f"{footer_html(meta)}</body></html>"
    )
