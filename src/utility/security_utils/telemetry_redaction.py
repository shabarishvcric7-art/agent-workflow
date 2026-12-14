"""Keep stored secrets out of traces and spans, not just out of API responses.

``secret_response_masking`` was added because a config read handed back the
credential it had just decrypted. It was wired into the four config API read
paths and nowhere else, which left the other way out of the platform open: the
observability pipeline.

A tool call carries its resolved arguments. A connector's credential is one of
those arguments. ``on_tool_start`` renders the arguments into
``agent_spans.input_preview``, ``tool_start`` frames render them into
``event_chat.trace``, and both were stored raw — so the same value that the API
returns as ``__set__`` sat in plaintext in two database columns, readable
through ``/metrics/traces/{trace_id}`` by any in-project user holding the
governance role, and readable directly in the database by anyone with a
connection (pentest W3-12).

Two different problems, so two mechanisms:

* **Structured data** — a tool's arguments arrive as a dict, so the field name
  says what the value is. :func:`redact` reuses the response masker's
  ``is_secret_field`` rules, which means one place to add a new credential-shaped
  name and both exits close at once.
* **Free text** — a prompt, a model's reply, a tool's stdout. There are no field
  names, so :func:`redact_text` matches the *shapes* credentials come in: a
  ``key=value`` pair whose key reads as a secret, a bearer token, a JWT, a PEM
  block, a URL with a password in it, an AWS key id, a SAS signature.

What this deliberately does not touch: ``event_chat.user_question`` and
``agent_response``. Those are the conversation, replayed to the user when they
reopen a chat, and rewriting them would change what someone reads back of their
own words. They are already project-scoped and role-gated. The exposure this
module closes is the *platform's* credentials travelling through a tool call
into a column with a different audience.

Redaction is lossy and it is meant to be: a trace exists to show what happened,
not to reproduce the secret that made it happen.
"""

from __future__ import annotations

import re
from typing import Any

from src.utility.security_utils.secret_response_masking import (
    SECRET_MASK,
    is_masked,
    is_secret_field,
    is_stored_reference,
    normalize_field_name,
)

#: Argument names that carry who a connector logs in as: a Jira account
#: e-mail beside its API token, a database user beside its password. Not a
#: credential, so ``is_secret_field`` rightly leaves them alone (the config
#: screens, the prompt and the tool all need the real value), but a trace is
#: read by a wider audience than the person who configured the connector, and
#: an account e-mail is personal data. Used by the trace, span and stream
#: sanitisers only.
IDENTITY_FIELD_NAMES = frozenset(
    {
        "account_email",
        "e_mail",
        "email",
        "login",
        "mail",
        "user_email",
        "user_name",
        "username",
    }
)

IDENTITY_FIELD_SUFFIXES = ("_email", "_username")

#: ``userEmail`` -> ``user_Email``. ``normalize_field_name`` does not split
#: camelCase, and tool schemas written in JavaScript style name the field that
#: way.
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")

#: What replaces a value in free text. Distinct from ``SECRET_MASK`` so a
#: reader can tell "this field held a secret" from "something secret-shaped was
#: found in this text".
TEXT_REDACTION = "[redacted]"

#: A ``key: value`` / ``key=value`` / ``"key": "value"`` pair. The key is
#: checked against the same rules the response masker uses, so the two stay in
#: step; the value is anything up to a delimiter that would end it.
_KEY_VALUE = re.compile(
    r"""(?P<key>["']?[A-Za-z_][A-Za-z0-9_ .\-]{1,60}["']?)
        (?P<sep>\s*[:=]\s*)
        (?P<quote>["']?)
        (?P<value>[^"'\s,;}\]&]{4,})
        (?P=quote)""",
    re.VERBOSE,
)

#: Shapes that are a credential whatever they are called. Ordered most specific
#: first; each replaces only the secret part so the surrounding text still
#: reads.
_PATTERNS = (
    # PEM private key block, newlines and all.
    (
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
            re.S,
        ),
        TEXT_REDACTION,
    ),
    # Authorization headers.
    (re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9\-._~+/=]{8,}"), r"\1 " + TEXT_REDACTION),
    # JWT: three base64url segments. Catches an id_token pasted anywhere.
    (
        re.compile(r"\beyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{4,}"),
        TEXT_REDACTION,
    ),
    # Credentials in a URL: https://user:password@host, git clone's usual shape.
    (re.compile(r"\b([a-zA-Z][a-zA-Z0-9+.\-]*://)[^/\s:@]+:[^/\s@]+@"), r"\1" + TEXT_REDACTION + "@"),
    # Azure storage / service-bus connection string fragments.
    (re.compile(r"(?i)\b(AccountKey|SharedAccessKey|SharedAccessSignature)=[^;\s]+"), r"\1=" + TEXT_REDACTION),
    # SAS signature.
    (re.compile(r"(?i)([?&]sig=)[^&\s]+"), r"\1" + TEXT_REDACTION),
    # AWS access key id, which is self-identifying and names its own secret.
    (re.compile(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b"), TEXT_REDACTION),
    # Azure AD client secrets and the provider-prefixed token formats.
    (re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{16,}|glpat-[A-Za-z0-9_-]{16,}|sk-[A-Za-z0-9]{20,})\b"), TEXT_REDACTION),
    # A stored reference names a Key Vault secret, so it goes the same way the
    # response masker sends it.
    (re.compile(r"\b(keyvault://|keyvault:|encrypted:)[^\s\"',;}\]]+"), TEXT_REDACTION),
)

#: Long enough to be a credential rather than a flag or an id fragment. Short
#: values under a secret-shaped key are still redacted by ``_KEY_VALUE``; this
#: only bounds how eagerly the shape patterns fire.
_MIN_REDACTABLE = 4

#: Recursion guard. A self-referencing structure would otherwise never bottom
#: out; it is not a privacy control.
_MAX_DEPTH = 12


def _is_blank(value: Any) -> bool:
    """True for "not configured", without asking an arbitrary object.

    ``value in (None, "")`` looks equivalent and is not: it invokes ``__eq__``
    and then ``bool()`` on the result, and a DataFrame, a Series or a numpy
    array answers that with "the truth value is ambiguous". Tool arguments in
    this codebase routinely carry exactly those, and this runs on the span and
    SSE write paths - where an exception ends a chat turn.
    """
    return value is None or (isinstance(value, str) and value == "")


def _rebuild_tuple(original: tuple, items: list) -> tuple:
    """Put a tuple back together, including a namedtuple.

    ``type(original)(items)`` is right for a plain tuple and wrong for a
    namedtuple, whose constructor takes one argument per field. ``_make`` is the
    documented way to build one from an iterable; anything stranger falls back
    to a plain tuple, because a readable trace beats a faithful type.
    """
    make = getattr(type(original), "_make", None)
    if callable(make):
        try:
            return make(items)
        except Exception:  # noqa: BLE001 - shape mismatch, not our problem here
            return tuple(items)
    try:
        return type(original)(items)
    except Exception:  # noqa: BLE001
        return tuple(items)


def is_identity_field(name: Any) -> bool:
    """True when a field of this name says who an account is (e-mail, login).

    Deliberately separate from ``is_secret_field``: that one also decides
    what the config API masks and what the prompt renders as a ``<cred:...>``
    token, and an identity has to reach the tool as itself.
    """
    if not isinstance(name, str):
        name = str(name)
    normalized = normalize_field_name(_CAMEL_BOUNDARY.sub("_", name)).replace(".", "_")
    return normalized in IDENTITY_FIELD_NAMES or normalized.endswith(
        IDENTITY_FIELD_SUFFIXES
    )


#: A quoted ``"key": "value"`` pair as JSON (or ``'key': 'value'`` as a Python
#: dict's repr) renders it. Unlike ``_KEY_VALUE`` the value may hold spaces, so
#: ``"username": "Jane Doe"`` in a stored preview is found as a whole.
_QUOTED_PAIRS = (
    re.compile(r'"(?P<key>[^"\\\n]{1,60})"(?P<sep>\s*:\s*)"(?P<value>(?:[^"\\\n]|\\.)*)"'),
    re.compile(r"'(?P<key>[^'\\\n]{1,60})'(?P<sep>\s*:\s*)'(?P<value>(?:[^'\\\n]|\\.)*)'"),
)


def _redact_identity_text(text: str) -> str:
    """Mask the value of every identity-named pair in ``text``.

    Text rather than structure because that is what is stored: a tool span's
    ``input_preview`` and a ``tool_start`` frame's ``input`` are JSON strings,
    and a row written before identity masking existed can only be fixed there.
    """

    def _quoted(match: re.Match) -> str:
        value = match.group("value")
        if not value or value in (SECRET_MASK, TEXT_REDACTION):
            return match.group(0)
        if not is_identity_field(match.group("key")):
            return match.group(0)
        quote = match.group(0)[0]
        return f"{quote}{match.group('key')}{quote}{match.group('sep')}{quote}{TEXT_REDACTION}{quote}"

    for pattern in _QUOTED_PAIRS:
        text = pattern.sub(_quoted, text)
    return _redact_key_values(text, is_identity_field)


def redact_trace_text(value: Any) -> Any:
    """``redact_text`` plus identity-named pairs: for text a trace stores or serves.

    ``redact_text`` itself stays credential-only, because it has callers that
    are not traces (memory refuses to store text it would change; the guardian
    reads SQL through it).
    """
    if not isinstance(value, str) or not value:
        return value
    return _redact_identity_text(redact_text(value))


#: What ``_KEY_VALUE`` sees of a value this module already replaced. The value
#: pattern stops at ``]``, so an unquoted ``key=[redacted]`` reads as
#: ``[redacted`` and, redacted again on the read path, would gain a second
#: bracket.
_ALREADY_REDACTED = frozenset({SECRET_MASK, TEXT_REDACTION, TEXT_REDACTION[:-1]})


def _redact_key_values(text: str, predicate=is_secret_field) -> str:
    def _replace(match: re.Match) -> str:
        key = match.group("key").strip("\"'")
        if not predicate(key):
            return match.group(0)
        value = match.group("value")
        if len(value) < _MIN_REDACTABLE or value in _ALREADY_REDACTED:
            return match.group(0)
        quote = match.group("quote")
        return f"{match.group('key')}{match.group('sep')}{quote}{TEXT_REDACTION}{quote}"

    return _KEY_VALUE.sub(_replace, text)


def redact_text(value: Any) -> Any:
    """Replace credential-shaped substrings in free text.

    Non-strings pass through untouched so this is safe to map over anything.
    """
    if not isinstance(value, str) or not value:
        return value
    redacted = value
    for pattern, replacement in _PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return _redact_key_values(redacted)


def redact(value: Any, *, mask_identity: bool = False, _depth: int = 0) -> Any:
    """Deep-copy ``value`` with secret-typed fields masked and text redacted.

    ``mask_identity`` also masks identity names (``email``, ``username``) and
    identity-named pairs inside strings. It is for a tool's arguments only:
    prompts, answers and tool output are the conversation's content, which
    evaluations read back, and an address a user typed is not a connector's
    login.

    Structure is preserved: a trace that loses its shape is a trace nobody can
    read, and the point is to keep it useful while it stops carrying the
    credential.
    """
    if _depth >= _MAX_DEPTH:
        return value
    if isinstance(value, dict):
        result: dict[Any, Any] = {}
        for key, item in value.items():
            masked_name = is_secret_field(key) or (mask_identity and is_identity_field(key))
            if masked_name and not isinstance(item, (dict, list, tuple)):
                if _is_blank(item) or is_masked(item):
                    result[key] = item
                else:
                    result[key] = SECRET_MASK
                continue
            result[key] = redact(item, mask_identity=mask_identity, _depth=_depth + 1)
        return result
    if isinstance(value, (list, tuple)):
        redacted = [
            redact(item, mask_identity=mask_identity, _depth=_depth + 1) for item in value
        ]
        return _rebuild_tuple(value, redacted) if isinstance(value, tuple) else redacted
    if isinstance(value, str):
        if is_stored_reference(value):
            return TEXT_REDACTION
        return redact_trace_text(value) if mask_identity else redact_text(value)
    return value
