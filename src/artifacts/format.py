"""AgentOS page format v1 (``aos1``): normalise and lint what a model sends.

An artifact page is BODY CONTENT. The platform adds the document, the head, the
AgentOS header with the logo, the design tokens, the components and the footer
(``render.wrap_shell``). So every page looks like AgentOS whichever model wrote
it, and a page cannot break the frame.

``normalise`` makes the mechanical fixes silently (it strips a doctype, ``<html>``,
``<head>`` and ``<body>`` wrapper and keeps the head's styles and scripts).
``autofix`` (``ARTIFACTS_FORMAT_AUTOFIX``) then makes the fixes that need no
judgement and reports them: it drops plain html / body / :root rules, fonts,
``@import`` and ``@font-face`` and merges the ``<style>`` blocks; it never
changes a colour or ``position``.
``lint`` then returns ERRORS, which stop the version from being stored (the tool
answers with the rule and the fix, and the model tries again), and WARNINGS,
which are stored and reported back so the model does better next time.
``describe_refusal`` lists every error of a refused page grouped by kind, with
the offending text quoted exactly as it stands, so the model can fix the page
with small edits.

Plain regular expressions over the text, no HTML parser: the input is small
(< 2 MB), the rules are about what the text contains, and a regex miss only
ever means a page is stored with a CSP-blocked feature, as before this module.
"""

import colorsys
import json
import re
from collections import Counter
from dataclasses import dataclass, field

from src.artifacts.settings import DEFAULT_MAX_PAGE_CSS_BYTES

#: Page CSS is for layout tweaks; the look comes from the shell. The limit in
#: force is ``ArtifactSettings.max_page_css_bytes`` (ARTIFACTS_MAX_PAGE_CSS_BYTES);
#: this is its default.
MAX_PAGE_CSS_BYTES = DEFAULT_MAX_PAGE_CSS_BYTES
#: Pages above this many bytes get a warning (the hard cap is ``max_bytes``).
SOFT_PAGE_BYTES = 40 * 1024
MAX_TABLE_ROWS = 200
MAX_DATA_IMAGE_BYTES = 200 * 1024
#: At most this many errors are listed back to the model (the reply without a draft).
MAX_LISTED = 8
#: The grouped reply for a refused page (``describe_refusal``) stays under this.
MAX_REFUSAL_CHARS = 6000
#: Lines listed per group in that reply.
MAX_GROUP_LINES = 40

_FLAGS = re.IGNORECASE | re.DOTALL

_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_DOCTYPE_RE = re.compile(r"<!doctype[^>]*>", re.IGNORECASE)
_HEAD_RE = re.compile(r"<head\b[^>]*>(.*?)</head\s*>", _FLAGS)
_BODY_RE = re.compile(r"<body\b[^>]*>(.*?)(?:</body\s*>|$)", _FLAGS)
_WRAPPER_TAG_RE = re.compile(r"</?(?:html|head|body)\b[^>]*>", re.IGNORECASE)
_TITLE_RE = re.compile(r"<title\b[^>]*>(.*?)</title\s*>", _FLAGS)
_META_RE = re.compile(r"<meta\b[^>]*>", re.IGNORECASE)

_STYLE_RE = re.compile(r"<style\b[^>]*>(.*?)</style\s*>", _FLAGS)
_STYLE_ATTR_RE = re.compile(r"\sstyle\s*=\s*(?:\"([^\"]*)\"|'([^']*)')", re.IGNORECASE)
_SCRIPT_RE = re.compile(r"<script\b([^>]*)>(.*?)</script\s*>", _FLAGS)
_HANDLER_ATTR_RE = re.compile(r"\son[a-z]+\s*=\s*(?:\"([^\"]*)\"|'([^']*)')", re.IGNORECASE)
_CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)

_FORBIDDEN_TAGS = ("link", "meta", "base", "iframe", "frame", "frameset", "object", "embed", "applet")
_FORBIDDEN_TAG_RE = re.compile(r"<(" + "|".join(_FORBIDDEN_TAGS) + r")\b", re.IGNORECASE)
_SCRIPT_SRC_RE = re.compile(r"<script\b[^>]*\bsrc\s*=", re.IGNORECASE)
_REMOTE_SRC_RE = re.compile(r"<(?:img|video|audio|source|track|input)\b[^>]*\b(?:src|poster)\s*=\s*[\"']?\s*(?:https?:|//)", re.IGNORECASE)
_FORM_ACTION_RE = re.compile(r"<form\b[^>]*\baction\s*=", re.IGNORECASE)
_REMOTE_LINK_RE = re.compile(r"<a\b[^>]*\bhref\s*=\s*[\"']?\s*(?:https?:|//|mailto:|tel:)", re.IGNORECASE)
_DATA_IMAGE_RE = re.compile(r"data:image/[a-z0-9.+-]+;base64,([A-Za-z0-9+/=\s]+)", re.IGNORECASE)
_SVG_PAINT_RE = re.compile(r"\s(?:fill|stroke|stop-color)\s*=\s*[\"']\s*(#[0-9a-f]{3,8}|rgba?\(|hsla?\()", re.IGNORECASE)
_TR_RE = re.compile(r"<tr\b", re.IGNORECASE)
_H1_RE = re.compile(r"<h1\b", re.IGNORECASE)
_AOS_CLASS_RE = re.compile(r"\bclass\s*=\s*[\"'][^\"']*\baos-", re.IGNORECASE)

_JS_RULES = (
    (re.compile(r"(?:(?<![\w.$])|\bwindow\.)(alert|confirm|prompt)\s*\("),
     "{0}() never shows in the page frame. Build the step into the page (an aos-callout, a button)."),
    (re.compile(r"(?:(?<![\w.$])|\bwindow\.)print\s*\("),
     "print() does nothing in the page frame. Remove the print button."),
    (re.compile(r"(?<![\w.$])fetch\s*\(|\bXMLHttpRequest\b|\bnew\s+WebSocket\b|\bnew\s+EventSource\b|\bsendBeacon\s*\("),
     "The page has no network: put the data in the page (a JS array or a JSON script block)."),
    (re.compile(r"\b(?:localStorage|sessionStorage|indexedDB)\b|\bdocument\.cookie\b"),
     "Browser storage throws in the page frame. Save page state with aos.setContext(obj) and read aos.state."),
    (re.compile(r"\bwindow\.(?:open|top|parent)\b|\btop\.location\b"),
     "The page cannot open windows or reach the app. Use aos.openLink(url) for links and aos.sendMessage for chat."),
)

_SELECTOR_BLOCKED_RE = re.compile(
    r"(?:^|[\s,>+~(])(?:html|body)(?![\w-])|:root\b|\baos-(?:header|footer)\b|\.aos-(?:page|main)\b",
    re.IGNORECASE,
)
_HEX_RE = re.compile(r"(?<![\w&])#(?:[0-9a-f]{8}|[0-9a-f]{6}|[0-9a-f]{3,4})(?![\w-])", re.IGNORECASE)
_COLOR_FN_RE = re.compile(r"\b(?:rgba?|hsla?|hwb|lab|lch|oklab|oklch|color|color-mix)\s*\(", re.IGNORECASE)
_COLOR_PROPS_RE = re.compile(
    r"(?:^|-)(?:color|background|border|outline|shadow|fill|stroke|caret|accent|decoration|rule)(?:$|-)"
    r"|^(?:background|border|outline|box-shadow|text-shadow|fill|stroke|color)$",
    re.IGNORECASE,
)
# CSS named colours (CSS Color 4), minus the keywords that carry no colour.
_NAMED_COLORS = frozenset(
    """aliceblue antiquewhite aqua aquamarine azure beige bisque black blanchedalmond blue
    blueviolet brown burlywood cadetblue chartreuse chocolate coral cornflowerblue cornsilk
    crimson cyan darkblue darkcyan darkgoldenrod darkgray darkgreen darkgrey darkkhaki
    darkmagenta darkolivegreen darkorange darkorchid darkred darksalmon darkseagreen
    darkslateblue darkslategray darkslategrey darkturquoise darkviolet deeppink deepskyblue
    dimgray dimgrey dodgerblue firebrick floralwhite forestgreen fuchsia gainsboro ghostwhite
    gold goldenrod gray green greenyellow grey honeydew hotpink indianred indigo ivory khaki
    lavender lavenderblush lawngreen lemonchiffon lightblue lightcoral lightcyan
    lightgoldenrodyellow lightgray lightgreen lightgrey lightpink lightsalmon lightseagreen
    lightskyblue lightslategray lightslategrey lightsteelblue lightyellow lime limegreen linen
    magenta maroon mediumaquamarine mediumblue mediumorchid mediumpurple mediumseagreen
    mediumslateblue mediumspringgreen mediumturquoise mediumvioletred midnightblue mintcream
    mistyrose moccasin navajowhite navy oldlace olive olivedrab orange orangered orchid
    palegoldenrod palegreen paleturquoise palevioletred papayawhip peachpuff peru pink plum
    powderblue purple rebeccapurple red rosybrown royalblue saddlebrown salmon sandybrown
    seagreen seashell sienna silver skyblue slateblue slategray slategrey snow springgreen
    steelblue tan teal thistle tomato turquoise violet wheat white whitesmoke yellow
    yellowgreen""".split()
)
_WORD_RE = re.compile(r"[a-z]+", re.IGNORECASE)
#: A whole colour function without nested parentheses, as written.
_COLOR_FN_FULL_RE = re.compile(
    r"\b(?:rgba?|hsla?|hwb|lab|lch|oklab|oklch|color|color-mix)\s*\([^()]*\)", re.IGNORECASE
)
_IMPORTANT_RE = re.compile(r"\s*!\s*important\s*$", re.IGNORECASE)
#: The font tokens a page may name (A1): the AgentOS font and the mono font.
_FONT_TOKEN_RE = re.compile(r"var\(\s*--aos-(?:font|font-mono|mono)\s*\)", re.IGNORECASE)


@dataclass
class FormatReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    #: Every offending CSS occurrence (not de-duplicated like ``errors``):
    #: ``{"kind", "text", "prop", "literals"}`` with ``text`` the declaration or
    #: selector exactly as written. ``describe_refusal`` builds on it.
    issues: list[dict] = field(default_factory=list)
    #: The kind of each entry of ``errors`` (same order).
    kinds: list[str] = field(default_factory=list)

    def add(self, kind: str, message: str) -> None:
        self.errors.append(message)
        self.kinds.append(kind)

    @property
    def ok(self) -> bool:
        return not self.errors

    def error_message(self, tool: str = "create_artifact") -> str:
        listed = self.errors[:MAX_LISTED]
        more = len(self.errors) - len(listed)
        lines = [
            "The page does not follow the AgentOS page format, so it was NOT saved. "
            f"Fix every point below and call {tool} again:"
        ]
        lines += [f"{i}. {text}" for i, text in enumerate(listed, start=1)]
        if more > 0:
            lines.append(f"(and {more} more of the same kinds)")
        lines.append(
            "Reminder: send body content only; style with aos-* classes and var(--aos-*) "
            "tokens; the header, logo, title, fonts, colours and theme are added for you."
        )
        return "\n".join(lines)


def _snippet(text: str, limit: int = 70) -> str:
    one = " ".join(str(text).split())
    return one if len(one) <= limit else one[: limit - 1] + "…"


def normalise(html: str) -> tuple[str, str | None]:
    """(body content, title found in the document or None).

    A full document becomes its body content. Styles and scripts in its head
    are kept (moved before the body content) so the linter sees them; ``<meta>``
    and ``<title>`` are dropped (the shell writes both).
    """
    text = (html or "").lstrip("﻿")
    title = None
    match = _TITLE_RE.search(text)
    if match:
        found = " ".join(re.sub(r"<[^>]+>", "", match.group(1)).split())
        title = found or None
    has_document = bool(re.search(r"<(?:!doctype|html|head|body)\b", text, re.IGNORECASE))
    if not has_document:
        return text.strip(), title
    head = _HEAD_RE.search(text)
    head_keep = ""
    if head:
        inner = _TITLE_RE.sub("", head.group(1))
        inner = _META_RE.sub("", inner)
        head_keep = inner.strip()
        text = text[: head.start()] + text[head.end():]
    body = _BODY_RE.search(text)
    content = body.group(1) if body else text
    content = _DOCTYPE_RE.sub("", content)
    content = _WRAPPER_TAG_RE.sub("", content)
    content = _TITLE_RE.sub("", content)
    joined = "\n".join(part for part in (head_keep, content.strip()) if part)
    return joined.strip(), title


def _declaration_blocks(css: str) -> list[str]:
    """Innermost ``{ ... }`` blocks: declarations, whatever @media nests them."""
    return re.findall(r"\{([^{}]*)\}", css)


def _selectors(css: str) -> list[str]:
    out = []
    for raw in re.findall(r"([^{}]+)\{", css):
        sel = raw.strip()
        if not sel or sel.startswith("@"):
            continue
        out.append(sel)
    return out


def _font_ok(prop: str, value: str) -> bool:
    """A font declaration the format allows: the AgentOS font tokens only."""
    bare = _IMPORTANT_RE.sub("", value).strip()
    if prop == "font-family":
        return bool(_FONT_TOKEN_RE.fullmatch(bare))
    return bool(re.search(r"var\(--aos-(?:font|mono)\b|^(?:inherit|initial|unset)$", bare))


def _colour_literals(prop: str, value: str) -> list[tuple[str, str]]:
    """Every literal colour the lint objects to in one declaration, as
    ``(kind, text)``: kind ``hex`` / ``fn`` (the literal as written) or
    ``named`` (a CSS colour name). Same conditions as the lint."""
    hexes = _HEX_RE.findall(value)
    if hexes:
        return [("hex", h) for h in hexes]
    if _COLOR_FN_RE.search(value) and "var(--aos-" not in value.replace(" ", ""):
        found = [("fn", m.group(0)) for m in _COLOR_FN_FULL_RE.finditer(value)]
        return found or [("fn", _COLOR_FN_RE.search(value).group(0) + "…)")]
    if _COLOR_PROPS_RE.search(prop):
        words = _WORD_RE.findall(re.sub(r"url\([^)]*\)", "", value))
        return [("named", w) for w in words if w.lower() in _NAMED_COLORS]
    return []


def _check_declarations(decls: str, where: str, errors, seen: set) -> None:
    """Lint one declaration block. ``errors`` is the ``FormatReport`` (or a
    plain list of error strings)."""
    report = errors if isinstance(errors, FormatReport) else None

    def _add(kind: str, message: str) -> None:
        if report is not None:
            report.add(kind, message)
        else:
            errors.append(message)

    def _issue(kind: str, raw: str, prop: str, literals=None) -> None:
        if report is not None:
            report.issues.append({"kind": kind, "text": raw, "prop": prop, "literals": literals or []})

    for decl in decls.split(";"):
        if ":" not in decl:
            continue
        prop, _, value = decl.partition(":")
        prop = prop.strip().lower()
        value = value.strip()
        if not prop or not value:
            continue
        raw = decl.strip()
        if prop.startswith("--aos-"):
            _issue("token", raw, prop)
            key = ("token", prop)
            if key not in seen:
                seen.add(key)
                _add("token", f"{where}: `{prop}` redefines an AgentOS token. Use the tokens as they are.")
            continue
        if prop in ("font-family", "font") and not _font_ok(prop, value):
            _issue("font", raw, prop)
            if ("font",) not in seen:
                seen.add(("font",))
                _add(
                    "font",
                    f"{where}: `{_snippet(prop + ': ' + value, 50)}` sets a font. Remove it: the page uses the AgentOS font.",
                )
            continue
        if prop == "position" and value.lower().startswith("fixed"):
            _issue("fixed", raw, prop)
            if ("fixed",) not in seen:
                seen.add(("fixed",))
                _add("fixed", f"{where}: `position: fixed` covers the header in the side pane. Use the normal flow or `sticky`.")
            continue
        found = _colour_literals(prop, value)
        if found:
            _issue("colour", raw, prop, found)
            kind, literal = found[0]
            if kind == "fn" and not literal.endswith("…)"):
                literal = _COLOR_FN_RE.search(literal).group(0) + "…)"
            key = ("color", literal.lower())
            if key not in seen:
                seen.add(key)
                _add(
                    "colour",
                    f"{where}: colour `{literal}` in `{_snippet(prop + ': ' + value, 50)}`. "
                    "Use a token instead, e.g. var(--aos-fg), var(--aos-muted), var(--aos-accent), "
                    "var(--aos-ok|warn|risk|info), var(--aos-chart-1..8), var(--aos-scale-1..9).",
                )


def has_own_colours(content: str) -> bool:
    """Whether the page's CSS sets literal colours, so it was drawn for one theme.

    Such a page reaches the store only past the format check (warn mode, or the
    tool's opt-in store-anyway fallback, ``format_store_after_refusals``). Its
    own backgrounds do not follow the theme while the shell's text colours do,
    so in dark mode its text turns light on its own white cards. The shell
    shows it in light, the theme it was drawn for.

    Same scan and the same colour rule as ``lint`` (``_check_declarations`` /
    ``_colour_literals``): true exactly when the lint would report a literal
    colour, so a page that passes the lint is never marked.
    """
    text = _COMMENT_RE.sub("", content or "")
    report = FormatReport()
    seen: set = set()
    for css in _STYLE_RE.findall(text):
        for block in _declaration_blocks(_CSS_COMMENT_RE.sub("", css)):
            _check_declarations(block, "<style>", report, seen)
    for match in _STYLE_ATTR_RE.finditer(text):
        _check_declarations(match.group(1) or match.group(2) or "", 'style=""', report, seen)
    return any(issue["kind"] == "colour" for issue in report.issues)


def _css_limit(max_css_bytes: int | None) -> int:
    if max_css_bytes is not None:
        return int(max_css_bytes)
    try:
        from src.artifacts.settings import get_settings

        return int(get_settings().max_page_css_bytes)
    except Exception:
        return MAX_PAGE_CSS_BYTES


def lint(content: str, max_css_bytes: int | None = None) -> FormatReport:
    """Errors and warnings for body content. ``max_css_bytes`` defaults to the
    configured page CSS limit."""
    report = FormatReport()
    warnings = report.warnings
    css_limit = _css_limit(max_css_bytes)
    text = _COMMENT_RE.sub("", content or "")

    if not re.search(r"\S", re.sub(r"<(?:style|script)\b.*?</(?:style|script)\s*>", "", text, flags=_FLAGS)):
        report.add("other", "The page has no content. Send the body of the page (sections, cards, tables).")
        return report

    # Tags and resources the page frame blocks.
    seen_tags = set()
    for match in _FORBIDDEN_TAG_RE.finditer(text):
        tag = match.group(1).lower()
        if tag in seen_tags:
            continue
        seen_tags.add(tag)
        if tag in ("meta", "link", "base"):
            fix = "Remove it: the shell writes the head; no external stylesheets or fonts."
        else:
            fix = "Remove it: other sites cannot be embedded. Link to them with aos.openLink(url)."
        report.add("other", f"<{tag}> is not allowed. {fix}")
    if _SCRIPT_SRC_RE.search(text):
        report.add(
            "other",
            "<script src=…> is blocked: no external scripts. For charts use "
            "<div class=\"aos-chart\" data-aos-chart='{…}'> (or <script data-aos-lib=\"echarts\"></script>); "
            "write any other code inline."
        )
    if _REMOTE_SRC_RE.search(text):
        report.add("other", "Remote images or media are blocked. Use inline SVG or a data: URI.")
    if _FORM_ACTION_RE.search(text):
        report.add("other", "<form action=…> cannot submit anywhere. Handle the submit event in script (preventDefault) and call aos.action or aos.sendMessage.")

    # CSS: <style> blocks and style="" attributes.
    styles = _STYLE_RE.findall(text)
    seen: set = set()
    if len(styles) > 1:
        report.add("styles", f"{len(styles)} <style> blocks. Use at most one, for layout only.")
    css_bytes = sum(len(s.encode("utf-8")) for s in styles)
    if css_bytes > css_limit:
        report.add(
            "size",
            f"{css_bytes} bytes of page CSS (limit {css_limit}). The look comes from aos-* "
            "classes; keep page CSS to layout tweaks.",
        )
    for css in styles:
        css = _CSS_COMMENT_RE.sub("", css)
        if re.search(r"@import\b", css, re.IGNORECASE):
            report.add("other", "@import is blocked. Remove it.")
        if re.search(r"@font-face\b", css, re.IGNORECASE) and ("font",) not in seen:
            seen.add(("font",))
            report.add("font", "@font-face is not allowed. Remove it: the page uses the AgentOS font.")
        if re.search(r"url\(\s*[\"']?\s*(?:https?:|//)", css, re.IGNORECASE):
            report.add("other", "url(http…) is blocked. Use a data: URI or none.")
        for sel in _selectors(css):
            if _SELECTOR_BLOCKED_RE.search(sel):
                report.issues.append({"kind": "selector", "text": sel, "prop": "", "literals": []})
                if ("sel", sel) not in seen:
                    seen.add(("sel", sel))
                    report.add(
                        "selector",
                        f"<style>: selector `{_snippet(sel, 50)}` styles the page frame "
                        "(html, body, :root, aos-header, aos-footer, .aos-page, .aos-main). Style your own elements only.",
                    )
        for block in _declaration_blocks(css):
            _check_declarations(block, "<style>", report, seen)
    for match in _STYLE_ATTR_RE.finditer(text):
        _check_declarations(match.group(1) or match.group(2) or "", 'style=""', report, seen)

    # Script (inline <script> bodies and on* attributes).
    code_parts = []
    for attrs, body in _SCRIPT_RE.findall(text):
        if re.search(r"\btype\s*=\s*[\"']?application/(?:ld\+)?json", attrs, re.IGNORECASE):
            continue
        code_parts.append(body)
    handlers = [m.group(1) or m.group(2) or "" for m in _HANDLER_ATTR_RE.finditer(text)]
    code = "\n".join(code_parts + handlers)
    for pattern, message in _JS_RULES:
        found = pattern.search(code)
        if found:
            name = found.group(1) if found.groups() and found.group(1) else ""
            report.add("other", message.format(name))

    # Warnings.
    if not _AOS_CLASS_RE.search(text):
        warnings.append("No aos-* component is used. Build the page from aos-card, aos-grid, aos-kpi, aos-table, aos-badge, aos-btn so it matches AgentOS.")
    if _H1_RE.search(text):
        warnings.append("<h1> found: the header already shows the title. Start sections at <h2>.")
    if handlers:
        warnings.append("Inline on…= handlers found. Prefer data-aos-action or addEventListener in one <script>.")
    rows = len(_TR_RE.findall(text))
    if rows > MAX_TABLE_ROWS:
        warnings.append(f"{rows} table rows. Show the top {MAX_TABLE_ROWS} and summarise the rest, or page them with tabs.")
    if _REMOTE_LINK_RE.search(text):
        warnings.append("Plain links do not open from the page. Use a button that calls aos.openLink(url).")
    if _SVG_PAINT_RE.search(text):
        warnings.append("SVG fill/stroke colours are literal. Use fill=\"currentColor\" or style=\"fill: var(--aos-chart-1)\".")
    for data in _DATA_IMAGE_RE.findall(text):
        if len(data) * 3 // 4 > MAX_DATA_IMAGE_BYTES:
            warnings.append("An embedded image is over 200 KB. Use a smaller image or inline SVG.")
            break
    size = len((content or "").encode("utf-8"))
    if size > SOFT_PAGE_BYTES:
        warnings.append(f"The page is {size // 1024} KB. Keep pages under 40 KB: less markup, data as a JS array.")
    return report


# ------------------------------------------------------------------ autofix (A2)
_PLAIN_FRAME_RE = re.compile(r"^(?:html|body|:root)$", re.IGNORECASE)
_RULE_RE = re.compile(r"([^{}]+)\{([^{}]*)\}")
#: A whole @import statement: its url(...) or quoted string read as one token
#: (a URL may hold ';'), then up to the closing ';' (or the end of the CSS). A
#: statement that does not read cleanly is left for the lint.
_IMPORT_RE = re.compile(
    r"@import\s*(?:url\(\s*(?:\"[^\"]*\"|'[^']*'|[^)\"']*)\s*\)|\"[^\"]*\"|'[^']*')"
    r"[^;{}\"']*(?:;|\s*$)",
    re.IGNORECASE,
)
#: HTML character references in a style="" value (&quot; holds a ';').
_ENTITY_RE = re.compile(r"&(?:#\d+|#x[0-9a-f]+|[a-z][a-z0-9]*);", re.IGNORECASE)
_FONT_FACE_RE = re.compile(r"@font-face\s*\{[^{}]*\}", re.IGNORECASE)
_EMPTY_GROUP_RE = re.compile(r"@(?:media|supports|container|layer)\b[^{};]*\{\s*\}", re.IGNORECASE)
_CUSTOM_PROP_RE = re.compile(r"(?:^|;)\s*--")
_MONO_RE = re.compile(r"(?<![\w-])(?:ui-)?monospace(?![\w-])", re.IGNORECASE)
_FONT_SIZE_RE = re.compile(
    r"(?:^|\s)((?:\d*\.?\d+)(?:px|rem|em|%|pt|pc|ex|ch|vw|vh|vmin|vmax|cm|mm|in|q)"
    r"|xx-small|x-small|small|medium|large|x-large|xx-large|xxx-large|smaller|larger|0)"
    r"(?:\s*/\s*([^\s,]+))?\s+(\S.*)$",
    re.IGNORECASE,
)
_FONT_WEIGHT_RE = re.compile(r"(?<![\w-])(bold|bolder|lighter|[1-9]00)(?![\w-])", re.IGNORECASE)
_FONT_STYLE_RE = re.compile(r"(?<![\w-])(italic|oblique)(?![\w-])", re.IGNORECASE)
_FONT_VARIANT_RE = re.compile(r"(?<![\w-])(small-caps)(?![\w-])", re.IGNORECASE)
_MEDIA_ATTR_RE = re.compile(r"\bmedia\s*=", re.IGNORECASE)


def _split_selectors(selector: str) -> list[str]:
    """A selector list split at its top-level commas (``:is(a, b)`` stays whole)."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(selector):
        if ch in "([":
            depth += 1
        elif ch in ")]" and depth:
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(selector[start:i])
            start = i + 1
    parts.append(selector[start:])
    return parts


def _font_parts(value: str) -> list[str] | None:
    """``font:`` shorthand -> its size / line-height / weight / style / variant
    declarations (and the mono token for a monospace family); None when the
    value cannot be read safely (then the lint reports it)."""
    important = " !important" if _IMPORTANT_RE.search(value) else ""
    bare = _IMPORTANT_RE.sub("", value).strip()
    match = _FONT_SIZE_RE.search(bare)
    if not match:
        return None
    before = bare[: match.start(1)]
    size, line_height, family = match.group(1), match.group(2), match.group(3)
    out = []
    style = _FONT_STYLE_RE.search(before)
    if style:
        out.append(f"font-style: {style.group(1)}")
    variant = _FONT_VARIANT_RE.search(before)
    if variant:
        out.append(f"font-variant: {variant.group(1)}")
    weight = _FONT_WEIGHT_RE.search(before)
    if weight:
        out.append(f"font-weight: {weight.group(1)}")
    out.append(f"font-size: {size}")
    if line_height:
        out.append(f"line-height: {line_height}")
    if _MONO_RE.search(family):
        out.append("font-family: var(--aos-font-mono)")
    return [part + important for part in out]


def _fix_declarations(block: str, counts: Counter) -> str:
    """Fonts out of one declaration block; every other declaration is kept
    exactly as written (the block is split and re-joined on ``;``)."""
    pieces = block.split(";")
    out = []
    changed = False
    for piece in pieces:
        if ":" not in piece:
            out.append(piece)
            continue
        prop_raw, _, value_raw = piece.partition(":")
        prop = prop_raw.strip().lower()
        value = value_raw.strip()
        if prop not in ("font-family", "font") or not value or _font_ok(prop, value):
            out.append(piece)
            continue
        lead = prop_raw[: len(prop_raw) - len(prop_raw.lstrip())]
        if prop == "font-family":
            changed = True
            if _MONO_RE.search(value):
                important = " !important" if _IMPORTANT_RE.search(value) else ""
                out.append(f"{lead}font-family: var(--aos-font-mono){important}")
                counts["mono"] += 1
            else:
                counts["family"] += 1
            continue
        parts = _font_parts(value)
        if parts is None:
            out.append(piece)  # not readable: left for the lint
            continue
        changed = True
        counts["shorthand"] += 1
        if any("--aos-font-mono" in p for p in parts):
            counts["mono"] += 1
        out.append(lead + ";".join(parts))
    if not changed:
        return block
    if not any(p.strip() for p in out):
        return ""
    return ";".join(out)


def _fix_css(css: str, counts: Counter) -> str:
    css, imports = _IMPORT_RE.subn("", css)
    counts["import"] += imports
    css, faces = _FONT_FACE_RE.subn("", css)
    counts["fontface"] += faces
    dropped = {"n": 0}

    def _rule(match: re.Match) -> str:
        head, body = match.group(1), match.group(2)
        prefix = ""
        if ";" in head:  # e.g. a statement such as @charset before the selector
            cut = head.rindex(";") + 1
            prefix, head = head[:cut], head[cut:]
        selector = head
        if not _CSS_COMMENT_RE.sub("", selector).strip().startswith("@") and not _CUSTOM_PROP_RE.search(
            _CSS_COMMENT_RE.sub("", body)
        ):
            items = _split_selectors(selector)
            keep = [i for i in items if not _PLAIN_FRAME_RE.match(_CSS_COMMENT_RE.sub("", i).strip())]
            if len(keep) < len(items):
                counts["frame"] += len(items) - len(keep)
                if not keep:
                    dropped["n"] += 1
                    return prefix
                selector = ",".join(keep)
        new_body = _fix_declarations(body, counts)
        if not new_body.strip() and body.strip():
            dropped["n"] += 1
            return prefix
        return f"{prefix}{selector}{{{new_body}}}"

    css = _RULE_RE.sub(_rule, css)
    if dropped["n"] or faces:
        while True:
            css, n = _EMPTY_GROUP_RE.subn("", css)
            if not n:
                break
    return css


def _outside_comments(text: str):
    """A predicate: is offset ``i`` outside every HTML comment?"""
    spans = [(m.start(), m.end()) for m in _COMMENT_RE.finditer(text)]
    return lambda i: not any(a <= i < b for a, b in spans)


def autofix(content: str) -> tuple[str, list[str]]:
    """(content, what was changed) after the fixes that need no judgement.

    Drops rules whose selector is plainly ``html``, ``body`` or ``:root`` (a
    selector list loses only those; a compound selector or a block of custom
    properties is left for the lint), drops ``font-family`` (a monospace family
    becomes ``var(--aos-font-mono)``), reduces a ``font:`` shorthand to its
    size and weight, drops ``@import`` and ``@font-face`` and merges several
    ``<style>`` blocks into one. Colours and ``position`` are never changed.
    Idempotent; a page with nothing to fix comes back unchanged.
    """
    text = content or ""
    counts: Counter = Counter()
    outside = _outside_comments(text)
    blocks = [m for m in _STYLE_RE.finditer(text) if outside(m.start())]
    merged = 0
    if blocks:
        fixed_css = [_fix_css(m.group(1), counts) for m in blocks]
        can_merge = len(blocks) > 1 and not any(
            _MEDIA_ATTR_RE.search(text[m.start(): m.start(1)]) for m in blocks
        )
        pieces = []
        last = 0
        for index, (match, css) in enumerate(zip(blocks, fixed_css)):
            pieces.append(text[last: match.start()])
            if can_merge and index > 0:
                last = match.end()
                continue
            body = "\n".join(c.strip("\n") for c in fixed_css) if can_merge else css
            pieces.append(text[match.start(): match.start(1)] + body + text[match.end(1): match.end()])
            last = match.end()
        pieces.append(text[last:])
        text = "".join(pieces)
        if can_merge:
            merged = len(blocks)

    def _attr(match: re.Match) -> str:
        value = match.group(1) if match.group(1) is not None else match.group(2)
        # Character references hold a ';': keep them whole while the value is
        # split into declarations, then put them back.
        refs: list[str] = []

        def _hold(found: re.Match) -> str:
            refs.append(found.group(0))
            return f"\0{len(refs) - 1}\0"

        held = _ENTITY_RE.sub(_hold, value)
        new = _fix_declarations(held, counts)
        new = re.sub(r"\0(\d+)\0", lambda m: refs[int(m.group(1))], new)
        if new == value:
            return match.group(0)
        if not new.strip():
            return ""
        quote = '"' if match.group(1) is not None else "'"
        head = match.group(0)[: match.group(0).index(quote)]
        return f"{head}{quote}{new}{quote}"

    text = _STYLE_ATTR_RE.sub(_attr, text)
    fixed = []
    if counts["frame"]:
        fixed.append(f"removed {counts['frame']} html/body/:root selector(s): the shell styles the page frame")
    if counts["family"]:
        fixed.append(f"removed {counts['family']} font-family declaration(s)")
    if counts["shorthand"]:
        fixed.append(f"reduced {counts['shorthand']} font: shorthand(s) to size and weight")
    if counts["mono"]:
        fixed.append(f"set {counts['mono']} monospace font(s) to var(--aos-font-mono)")
    if counts["import"]:
        fixed.append(f"removed {counts['import']} @import")
    if counts["fontface"]:
        fixed.append(f"removed {counts['fontface']} @font-face")
    if merged:
        fixed.append(f"merged {merged} <style> blocks into one")
    return (text if fixed else (content or "")), fixed


# ------------------------------------------------------------------ refusal reply (A3)
_NAMED_RGB = {
    "white": "ffffff", "black": "000000", "red": "ff0000", "green": "008000", "blue": "0000ff",
    "gray": "808080", "grey": "808080", "silver": "c0c0c0", "orange": "ffa500", "yellow": "ffff00",
    "purple": "800080", "navy": "000080", "teal": "008080", "maroon": "800000", "lime": "00ff00",
    "olive": "808000", "crimson": "dc143c", "gold": "ffd700", "pink": "ffc0cb", "darkred": "8b0000",
    "darkgreen": "006400", "lightgray": "d3d3d3", "lightgrey": "d3d3d3", "darkgray": "a9a9a9",
    "darkgrey": "a9a9a9", "whitesmoke": "f5f5f5", "tomato": "ff6347", "orangered": "ff4500",
    "dodgerblue": "1e90ff", "royalblue": "4169e1", "steelblue": "4682b4", "slategray": "708090",
    "slategrey": "708090", "gainsboro": "dcdcdc", "indigo": "4b0082", "coral": "ff7f50",
    "firebrick": "b22222", "forestgreen": "228b22", "seagreen": "2e8b57", "goldenrod": "daa520",
    "darkorange": "ff8c00", "skyblue": "87ceeb", "lightblue": "add8e6", "ghostwhite": "f8f8ff",
    "snow": "fffafa", "ivory": "fffff0", "aliceblue": "f0f8ff", "dimgray": "696969", "dimgrey": "696969",
}
_SOFT = {
    "risk": "var(--aos-risk-bg)", "warn": "var(--aos-warn-bg)", "ok": "var(--aos-ok-bg)",
    "info": "var(--aos-info-bg)", "accent": "var(--aos-accent-soft)",
}
_NUM_RE = re.compile(r"[-+]?\d*\.?\d+%?")


def _num(text: str, scale: float) -> float:
    return float(text[:-1]) * scale / 100 if text.endswith("%") else float(text)


def _parse_colour(literal: str) -> tuple[float, float, float, float] | None:
    """(r, g, b, alpha) with r, g, b in 0..255, or None when not understood."""
    lit = literal.strip().lower()
    if lit in _NAMED_RGB:
        lit = "#" + _NAMED_RGB[lit]
    if lit.startswith("#"):
        digits = lit[1:]
        if len(digits) in (3, 4):
            digits = "".join(ch * 2 for ch in digits)
        if len(digits) not in (6, 8):
            return None
        try:
            r, g, b = (int(digits[i: i + 2], 16) for i in (0, 2, 4))
            a = int(digits[6:8], 16) / 255 if len(digits) == 8 else 1.0
        except ValueError:
            return None
        return r, g, b, a
    try:
        numbers = _NUM_RE.findall(lit[lit.index("(") + 1:])
        if lit.startswith("rgb") and len(numbers) >= 3:
            r, g, b = (_num(n, 255) for n in numbers[:3])
            a = _num(numbers[3], 1) if len(numbers) > 3 else 1.0
            return r, g, b, a
        if lit.startswith("hsl") and len(numbers) >= 3:
            h = float(numbers[0].rstrip("%")) / 360
            s_, l_ = (_num(n, 1) if n.endswith("%") else float(n) / 100 for n in numbers[1:3])
            r, g, b = colorsys.hls_to_rgb(h % 1, l_, s_)
            a = _num(numbers[3], 1) if len(numbers) > 3 else 1.0
            return r * 255, g * 255, b * 255, a
    except (ValueError, IndexError):
        return None
    return None


def _role(prop: str) -> str:
    prop = (prop or "").lower()
    if re.search(r"border|outline|rule|stroke|shadow|divider", prop):
        return "border"
    if re.search(r"background|fill", prop):
        return "bg"
    return "text"


def suggest_token(literal: str, prop: str = "color") -> str:
    """The AgentOS token nearest in intent to a literal colour (a suggestion)."""
    rgba = _parse_colour(literal)
    if rgba is None:
        return "a var(--aos-*) token"
    r, g, b, a = rgba
    role = _role(prop)
    hue, light, _sat = colorsys.rgb_to_hls(r / 255, g / 255, b / 255)
    chroma = (max(r, g, b) - min(r, g, b)) / 255
    if chroma < 0.12:
        if a < 0.35:
            return "var(--aos-border)"
        if light >= 0.94:
            return "var(--aos-accent-fg)" if role == "text" else "var(--aos-surface)"
        if light >= 0.85:
            return {"bg": "var(--aos-surface-2)", "border": "var(--aos-border)"}.get(role, "var(--aos-muted)")
        if light >= 0.3:
            return "var(--aos-border-strong)" if role == "border" else "var(--aos-muted)"
        return "var(--aos-fg)"
    deg = hue * 360
    if deg < 12 or deg >= 330:
        family = "risk"
    elif deg < 35:
        family = "accent"
    elif deg < 65:
        family = "warn"
    elif deg < 170:
        family = "ok"
    else:
        family = "info"
    if a < 0.35 or (role == "bg" and light >= 0.85):
        return _SOFT[family]
    return f"var(--aos-{family})"


def _q(text: str) -> str:
    """Quoted as a JSON string, ready to paste into an edit's ``old``."""
    return json.dumps(text, ensure_ascii=False)


def _css_text(content: str) -> str:
    parts = _STYLE_RE.findall(content)
    parts += [m.group(1) or m.group(2) or "" for m in _STYLE_ATTR_RE.finditer(content)]
    return "\n".join(parts)


def _capped(lines: list[str]) -> list[str]:
    if len(lines) <= MAX_GROUP_LINES:
        return lines
    return lines[:MAX_GROUP_LINES] + [f"- (and {len(lines) - MAX_GROUP_LINES} more like these)"]


def describe_refusal(content: str, report: FormatReport, fixed: list[str] | None = None) -> tuple[str, int]:
    """(reply text, number of points) for a refused page: EVERY error, grouped
    by kind, the offending text quoted exactly as it stands in ``content`` (a
    JSON string per quote) so that edits on ``content`` match it."""
    content = content or ""
    groups: list[tuple[str, list[str]]] = []

    # Colours: one line per literal, longest first, counted as an all=true
    # edit applied in this order would count them.
    colour_keys: dict[str, tuple[str, str]] = {}
    for issue in report.issues:
        if issue["kind"] != "colour":
            continue
        literals = issue["literals"]
        if any(kind == "named" or text.endswith("…)") for kind, text in literals):
            # A colour name (also a word in prose) or a colour function that
            # could not be cut out: the whole declaration is the edit.
            new = issue["text"]
            for kind, text in literals:
                if kind == "named":
                    word = re.compile(r"(?<![\w-])" + re.escape(text) + r"(?![\w-])")
                    new = word.sub(suggest_token(text, issue["prop"]), new)
            colour_keys.setdefault(issue["text"], ("decl", new if new != issue["text"] else ""))
            continue
        for _kind, literal in literals:
            colour_keys.setdefault(literal, ("literal", suggest_token(literal, issue["prop"])))
    colour_lines = []
    page_left, css_left = content, _css_text(content)
    for key in sorted(colour_keys, key=len, reverse=True):
        kind, suggestion = colour_keys[key]
        count = page_left.count(key)
        in_css = css_left.count(key)
        page_left = page_left.replace(key, "\0")
        css_left = css_left.replace(key, "\0")
        shown = (_q(suggestion) if suggestion else "a var(--aos-*) token") if kind == "decl" else suggestion
        line = f"- {_q(key)} x{count} -> {shown}"
        if count > in_css:
            line += f" ({count - in_css} of them outside CSS: all=true changes those too)"
        if count == 0:
            line = f"- {_q(key)} (not found as written: read the draft) -> {shown}"
        colour_lines.append(line)
    if colour_lines:
        groups.append((
            "Literal colours. Replace each with a token (the token is a suggestion), one edit per line "
            'with "all": true, in this order:',
            _capped(colour_lines),
        ))

    def _decl_lines(kind: str) -> list[str]:
        seen: dict[str, int] = {}
        for issue in report.issues:
            if issue["kind"] == kind and issue["text"] not in seen:
                seen[issue["text"]] = content.count(issue["text"])
        return [f"- {_q(text)} x{n}" if n else f"- {_q(text)} (not found as written: read the draft)"
                for text, n in seen.items()]

    fixed_lines = _decl_lines("fixed")
    if fixed_lines:
        groups.append((
            'position: fixed covers the header. Remove it ("new": ""); to hide an input use '
            'class="aos-sr-only"; for a bar that stays in view use position: sticky:',
            _capped(fixed_lines),
        ))
    font_lines = _decl_lines("font")
    font_lines += [f"- {e}" for e, k in zip(report.errors, report.kinds) if k == "font" and "@font-face" in e]
    if font_lines:
        groups.append((
            "Fonts. Remove them (the page uses the AgentOS font; for code use var(--aos-font-mono)):",
            _capped(font_lines),
        ))
    token_lines = _decl_lines("token")
    if token_lines:
        groups.append(("AgentOS tokens redefined. Remove these declarations:", _capped(token_lines)))
    selectors = []
    for issue in report.issues:
        if issue["kind"] == "selector" and issue["text"] not in selectors:
            selectors.append(issue["text"])
    if selectors:
        groups.append((
            "Selectors that style the page frame (html, body, :root, aos-header, aos-footer, .aos-page, "
            ".aos-main). Change them to your own elements or remove the rule:",
            _capped([f"- {_q(s)}" for s in selectors]),
        ))
    other = [f"- {e}" for e, k in zip(report.errors, report.kinds) if k in ("size", "styles", "other")]
    if other:
        groups.append(("Other rules:", other))

    points = sum(len(lines) for _, lines in groups)
    head = f"The page does not follow the AgentOS page format, so it was NOT saved. {points} point(s) to fix"
    head += (" (already fixed for you: " + "; ".join(fixed) + ")." if fixed else ".")
    head += " Every quote is a JSON string, exactly as it stands in the draft."
    out = [head]
    budget = MAX_REFUSAL_CHARS - len(head)
    left = 0
    for title, lines in groups:
        block = [title] + lines
        size = sum(len(line) + 1 for line in block)
        if size <= budget:
            out += block
            budget -= size
            continue
        for line in block:
            if len(line) + 1 > budget:
                left += 1
                continue
            out.append(line)
            budget -= len(line) + 1
    if left:
        out.append(f"({left} more lines not shown: read the draft with read_artifact part=html.)")
    return "\n".join(out), points
